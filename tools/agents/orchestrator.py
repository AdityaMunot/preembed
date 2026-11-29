#!/usr/bin/env python3
"""Thin multi-agent orchestrator for preembed development.

The orchestrator owns the deterministic parts (queue, worktrees, model routing,
validation gates, review verdicts, state) and delegates the actual agent work to
an existing coding-agent CLI (Copilot CLI, Claude Code, Codex, ...) configured in
``agents.toml``. Stdlib only; Python 3.10 additionally needs ``tomli``.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import datetime as dt
import fnmatch
import glob
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError as exc:
        raise SystemExit("Python 3.10 requires `pip install tomli`.") from exc

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "agents.toml"

TASK_ROLES = ("code", "research")
ALL_ROLES = ("orchestrator", "research", "code", "review")
ACTIVE_STATES = ("running", "validating", "review")
TERMINAL_STATES = ("needs_human", "failed", "done")
STATES = ("queued", *ACTIVE_STATES, *TERMINAL_STATES)

APPROVE = {"approve", "approved", "pass", "passed", "lgtm"}
REQUEST_CHANGES = {"request_changes", "changes_requested", "reject", "rejected"}
AGENT_BLOCKED = {"blocked", "needs_human", "escalate"}

# Rewrites every push destination to an invalid URL inside agent processes.
NO_PUSH_URL = "agent-push-disabled:///"
NO_PUSH_PREFIXES = ("https://", "http://", "ssh://", "git://", "git@", "file://", "/")

_print_lock = threading.Lock()


def log(message: str) -> None:
    with _print_lock:
        print(f"[agents] {message}", file=sys.stderr, flush=True)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class ConfigError(Exception):
    """Invalid or incomplete agents.toml."""


class GitError(Exception):
    """A git command failed."""


class BudgetExceeded(Exception):
    """A task used up its wall-clock or agent-call budget."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Runtime:
    name: str
    command: list[str]
    readonly_command: list[str] | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class RoleConfig:
    name: str
    runtime: str
    model: str
    writable: bool
    prompt: Path
    timeout: int


@dataclass(slots=True)
class Gate:
    name: str
    cmd: str
    timeout: int


@dataclass(slots=True)
class RoutingRule:
    model: str | None = None
    runtime: str | None = None
    role: str | None = None
    labels: tuple[str, ...] = ()
    title_regex: str | None = None

    def matches(self, task: Task, role: str) -> bool:
        if self.role is not None and self.role != role:
            return False
        if self.labels and not set(self.labels) & set(task.labels):
            return False
        if self.title_regex is not None and not re.search(
            self.title_regex, task.title, re.IGNORECASE
        ):
            return False
        return True


@dataclass(slots=True)
class Config:
    path: Path
    repo: Path
    runtimes: dict[str, Runtime]
    roles: dict[str, RoleConfig]
    gates: list[Gate]
    gate_python: str
    gate_env: dict[str, str]
    routing: list[RoutingRule]
    max_parallel: int
    max_attempts: int
    budget_seconds: int
    max_agent_calls: int
    protected_paths: list[str]
    state_path: Path
    reports_dir: Path
    runs_dir: Path
    worktrees_dir: Path
    base_ref: str
    pr_base: str
    remote: str
    commit_trailer: str
    copy_from_repo: list[str]
    gh: str
    issue_label: str | None
    research_labels: list[str]
    diff_limit: int
    feedback_limit: int


def _require(table: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in table:
        raise ConfigError(f"missing `{key}` in [{where}]")
    return table[key]


def _str_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"[{where}] must be a list of strings")
    return list(value)


def git_toplevel(path: Path) -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=path,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise ConfigError(f"{path} is not inside a git repository")
    return Path(out.stdout.strip()).resolve()


def load_config(path: Path, repo: Path | None = None) -> Config:
    path = path.resolve()
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    repo = (repo or git_toplevel(path.parent)).resolve()

    runtimes: dict[str, Runtime] = {}
    for name, spec in raw.get("runtime", {}).items():
        readonly = spec.get("readonly_command")
        runtimes[name] = Runtime(
            name=name,
            command=_str_list(_require(spec, "command", f"runtime.{name}"), name),
            readonly_command=None if readonly is None else _str_list(readonly, name),
            env={str(k): str(v) for k, v in spec.get("env", {}).items()},
        )
    if not runtimes:
        raise ConfigError("no [runtime.*] presets defined")

    roles: dict[str, RoleConfig] = {}
    for name in ALL_ROLES:
        spec = raw.get("roles", {}).get(name)
        if spec is None:
            raise ConfigError(f"missing [roles.{name}]")
        runtime = str(_require(spec, "runtime", f"roles.{name}"))
        if runtime not in runtimes:
            raise ConfigError(f"[roles.{name}] uses unknown runtime `{runtime}`")
        roles[name] = RoleConfig(
            name=name,
            runtime=runtime,
            model=str(_require(spec, "model", f"roles.{name}")),
            writable=bool(spec.get("writable", False)),
            prompt=path.parent / str(_require(spec, "prompt", f"roles.{name}")),
            timeout=int(spec.get("timeout", 1800)),
        )
    if roles["review"].writable:
        raise ConfigError("[roles.review] must not be writable")

    gates_raw = raw.get("gates", {})
    default_gate_timeout = int(gates_raw.get("timeout", 900))
    gates = [
        Gate(
            name=str(_require(step, "name", "gates.steps")),
            cmd=str(_require(step, "cmd", "gates.steps")),
            timeout=int(step.get("timeout", default_gate_timeout)),
        )
        for step in gates_raw.get("steps", [])
    ]
    gate_python = sys.executable
    if gates_raw.get("python"):
        candidate = Path(str(gates_raw["python"])).expanduser()
        if not candidate.is_absolute():
            candidate = repo / candidate
        if candidate.exists():
            gate_python = str(candidate)

    routing = []
    for rule in raw.get("routing", {}).get("rules", []):
        role = rule.get("role")
        if role is not None and role not in ALL_ROLES:
            raise ConfigError(f"[[routing.rules]] has unknown role `{role}`")
        runtime = rule.get("runtime")
        if runtime is not None and runtime not in runtimes:
            raise ConfigError(f"[[routing.rules]] has unknown runtime `{runtime}`")
        routing.append(
            RoutingRule(
                model=rule.get("model"),
                runtime=runtime,
                role=role,
                labels=tuple(rule.get("labels", [])),
                title_regex=rule.get("title_regex"),
            )
        )

    limits = raw.get("limits", {})
    paths = raw.get("paths", {})
    git_cfg = raw.get("git", {})
    gh_cfg = raw.get("github", {})

    def resolve(value: str) -> Path:
        candidate = Path(value.replace("{repo_name}", repo.name)).expanduser()
        return (candidate if candidate.is_absolute() else repo / candidate).resolve()

    return Config(
        path=path,
        repo=repo,
        runtimes=runtimes,
        roles=roles,
        gates=gates,
        gate_python=gate_python,
        gate_env={str(k): str(v) for k, v in gates_raw.get("env", {}).items()},
        routing=routing,
        max_parallel=int(limits.get("max_parallel", 2)),
        max_attempts=int(limits.get("max_attempts", 3)),
        budget_seconds=int(limits.get("budget_seconds", 7200)),
        max_agent_calls=int(limits.get("max_agent_calls", 8)),
        protected_paths=_str_list(limits.get("protected_paths", []), "limits"),
        state_path=resolve(paths.get("state", "tools/agents/state.sqlite")),
        reports_dir=resolve(paths.get("reports", "tools/agents/reports")),
        runs_dir=resolve(paths.get("runs", "tools/agents/runs")),
        worktrees_dir=resolve(paths.get("worktrees", "../{repo_name}-agent-worktrees")),
        base_ref=str(git_cfg.get("base_ref", "HEAD")),
        pr_base=str(git_cfg.get("pr_base", "main")),
        remote=str(git_cfg.get("remote", "origin")),
        commit_trailer=str(git_cfg.get("commit_trailer", "")),
        copy_from_repo=_str_list(git_cfg.get("copy_from_repo", []), "git"),
        gh=str(gh_cfg.get("gh", "gh")),
        issue_label=gh_cfg.get("issue_label"),
        research_labels=_str_list(gh_cfg.get("research_labels", []), "github"),
        diff_limit=int(limits.get("diff_limit", 60000)),
        feedback_limit=int(limits.get("feedback_limit", 6000)),
    )


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Task:
    id: int
    title: str
    body: str
    role: str
    model: str | None
    runtime: str | None
    labels: list[str]
    base_ref: str | None
    source: str | None
    state: str
    attempts: int
    agent_calls: int
    started_at: str | None
    branch: str | None
    worktree: str | None
    base_sha: str | None
    result: dict[str, Any] | None
    review: dict[str, Any] | None
    error: str | None
    pr_url: str | None
    created_at: str
    updated_at: str

    @property
    def key(self) -> str:
        return f"task-{self.id}"

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Task:
        values = {name: row[name] for name in row.keys() if name in TASK_FIELDS}
        values["labels"] = json.loads(values["labels"])
        for name in ("result", "review"):
            values[name] = json.loads(values[name]) if values[name] else None
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in TASK_FIELDS}


TASK_FIELDS = tuple(Task.__dataclass_fields__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL,
    model TEXT,
    runtime TEXT,
    labels TEXT NOT NULL DEFAULT '[]',
    base_ref TEXT,
    source TEXT UNIQUE,
    state TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    agent_calls INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    branch TEXT,
    worktree TEXT,
    base_sha TEXT,
    result TEXT,
    review TEXT,
    error TEXT,
    pr_url TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    state TEXT NOT NULL,
    message TEXT NOT NULL
);
"""

_JSON_FIELDS = {"labels", "result", "review"}


class Store:
    """SQLite-backed task queue; one short-lived connection per operation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as conn:
            conn.executescript(SCHEMA)

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def add(
        self,
        title: str,
        role: str,
        body: str = "",
        model: str | None = None,
        runtime: str | None = None,
        labels: Sequence[str] = (),
        base_ref: str | None = None,
        source: str | None = None,
    ) -> int:
        if role not in TASK_ROLES:
            raise ValueError(f"role must be one of {TASK_ROLES}, got {role!r}")
        stamp = now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO tasks (title, body, role, model, runtime, labels,"
                " base_ref, source, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    title,
                    body,
                    role,
                    model,
                    runtime,
                    json.dumps(list(labels)),
                    base_ref,
                    source,
                    stamp,
                    stamp,
                ),
            )
            task_id = int(cur.lastrowid or 0)
            conn.execute(
                "INSERT INTO events (task_id, ts, state, message) VALUES (?,?,?,?)",
                (task_id, stamp, "queued", "created"),
            )
        return task_id

    def get(self, task_id: int) -> Task:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"task {task_id} not found")
        return Task.from_row(row)

    def has_source(self, source: str) -> bool:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE source = ?", (source,)
            ).fetchone()
        return row is not None

    def list_tasks(self, states: Sequence[str] | None = None) -> list[Task]:
        query = "SELECT * FROM tasks"
        params: tuple[str, ...] = ()
        if states:
            query += f" WHERE state IN ({','.join('?' * len(states))})"
            params = tuple(states)
        with self._tx() as conn:
            rows = conn.execute(query + " ORDER BY id", params).fetchall()
        return [Task.from_row(r) for r in rows]

    def events(self, task_id: int) -> list[tuple[str, str, str]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT ts, state, message FROM events WHERE task_id = ? ORDER BY id",
                (task_id,),
            ).fetchall()
        return [(r["ts"], r["state"], r["message"]) for r in rows]

    def update(self, task_id: int, message: str | None = None, **fields: Any) -> Task:
        unknown = set(fields) - set(TASK_FIELDS)
        if unknown:
            raise ValueError(f"unknown task fields: {sorted(unknown)}")
        stamp = now_iso()
        fields["updated_at"] = stamp
        for key in _JSON_FIELDS & fields.keys():
            if fields[key] is not None:
                fields[key] = json.dumps(fields[key])
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self._tx() as conn:
            conn.execute(
                f"UPDATE tasks SET {assignments} WHERE id = ?",
                (*fields.values(), task_id),
            )
            if message is not None or "state" in fields:
                row = conn.execute(
                    "SELECT state FROM tasks WHERE id = ?", (task_id,)
                ).fetchone()
                conn.execute(
                    "INSERT INTO events (task_id, ts, state, message) VALUES (?,?,?,?)",
                    (task_id, stamp, row["state"], message or ""),
                )
        return self.get(task_id)

    def increment_calls(self, task_id: int) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE tasks SET agent_calls = agent_calls + 1 WHERE id = ?",
                (task_id,),
            )

    def claim_next(self) -> Task | None:
        stamp = now_iso()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT id FROM tasks WHERE state = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE tasks SET state = 'running', started_at = ?, attempts = 0,"
                " agent_calls = 0, error = NULL, updated_at = ? WHERE id = ?",
                (stamp, stamp, row["id"]),
            )
            conn.execute(
                "INSERT INTO events (task_id, ts, state, message) VALUES (?,?,?,?)",
                (row["id"], stamp, "running", "claimed"),
            )
        return self.get(int(row["id"]))

    def requeue_stale(self) -> list[int]:
        stale = [t.id for t in self.list_tasks(ACTIVE_STATES)]
        for task_id in stale:
            self.update(task_id, "requeued after interrupted run", state="queued")
        return stale


@contextlib.contextmanager
def run_lock(path: Path) -> Iterator[None]:
    """Prevent two `run` loops from driving the same state database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle: IO[str] = path.open("w")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX
            pass
        except OSError as exc:
            raise SystemExit(f"another orchestrator run holds {path}") from exc
        yield
    finally:
        handle.close()


# --------------------------------------------------------------------------- #
# Processes, git and parsing helpers
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class CmdResult:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration: float = 0.0

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def tail(self, limit: int) -> str:
        text = (self.stdout + "\n" + self.stderr).strip()
        if self.timed_out:
            text += "\n[timed out]"
        return text if len(text) <= limit else "...[truncated]...\n" + text[-limit:]


def run_cmd(
    args: Sequence[str],
    cwd: Path,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> CmdResult:
    """Run a command in its own process group so timeouts kill the whole tree."""
    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            list(args),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        return CmdResult(list(args), 127, "", str(exc))
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - non-POSIX
            proc.kill()
        out, err = proc.communicate()
        timed_out = True
    return CmdResult(
        list(args),
        -9 if timed_out else proc.returncode,
        out or "",
        err or "",
        timed_out,
        time.monotonic() - start,
    )


def git(cwd: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    res = run_cmd(["git", *args], cwd, env=env)
    if not res.ok:
        raise GitError(f"git {' '.join(args)} failed: {res.tail(2000)}")
    return res.stdout.strip()


def no_push_env(repo: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment that makes `git push` from agent processes fail."""
    env = dict(os.environ if base is None else base)
    pairs = [(f"remote.{r}.pushurl", NO_PUSH_URL) for r in git(repo, "remote").split()]
    pairs += [(f"url.{NO_PUSH_URL}.pushInsteadOf", p) for p in NO_PUSH_PREFIXES]
    start = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
    for offset, (key, value) in enumerate(pairs):
        env[f"GIT_CONFIG_KEY_{start + offset}"] = key
        env[f"GIT_CONFIG_VALUE_{start + offset}"] = value
    env["GIT_CONFIG_COUNT"] = str(start + len(pairs))
    env["PREEMBED_AGENT"] = "1"
    return env


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def substitute(template: str, values: Mapping[str, str]) -> str:
    """Single-pass `{name}` substitution; unknown placeholders are kept."""
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def render_prompt(template: str, values: Mapping[str, str]) -> str:
    """Replace `{{name}}` placeholders in a role prompt."""
    return re.sub(
        r"\{\{\s*(\w+)\s*\}\}", lambda m: values.get(m.group(1), m.group(0)), template
    )


_FENCED_JSON = re.compile(r"```json[^\n]*\n(.*?)```", re.DOTALL)


def _normalise_result(obj: dict[str, Any]) -> dict[str, Any]:
    result = dict(obj)
    result["status"] = str(obj.get("status", "")).strip().lower()
    result["summary"] = str(obj.get("summary", ""))
    for key in ("files_changed", "risks", "follow_ups"):
        value = obj.get(key, [])
        result[key] = (
            [str(v) for v in value] if isinstance(value, list) else [str(value)]
        )
    return result


def parse_result(text: str) -> dict[str, Any] | None:
    """Return the last JSON object with a `status` field in agent output."""
    for match in reversed(list(_FENCED_JSON.finditer(text))):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "status" in obj:
            return _normalise_result(obj)
    decoder = json.JSONDecoder()
    idx = text.rfind("{")
    for _ in range(500):
        if idx < 0:
            break
        try:
            obj, _end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "status" in obj:
            return _normalise_result(obj)
        idx = text.rfind("{", 0, idx)
    return None


def review_verdict(result: dict[str, Any] | None) -> str:
    """Map a reviewer result block to approve | request_changes | needs_human."""
    if result is None:
        return "needs_human"
    status = str(result.get("verdict") or result.get("status", "")).strip().lower()
    if status in APPROVE:
        return "approve"
    if status in REQUEST_CHANGES:
        return "request_changes"
    return "needs_human"


def route(cfg: Config, task: Task, role: str) -> tuple[str, str]:
    """Pick (runtime, model): task override > first matching rule > role default."""
    role_cfg = cfg.roles[role]
    runtime, model = role_cfg.runtime, role_cfg.model
    for rule in cfg.routing:
        if rule.matches(task, role):
            runtime = rule.runtime or runtime
            model = rule.model or model
            break
    if role == task.role:
        runtime = task.runtime or runtime
        model = task.model or model
    if runtime not in cfg.runtimes:
        raise ConfigError(f"unknown runtime `{runtime}` for {task.key}")
    return runtime, model


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]..."


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class AgentRun:
    cmd: CmdResult
    result: dict[str, Any] | None
    runtime: str
    model: str
    log_path: Path


class Orchestrator:
    def __init__(self, cfg: Config, store: Store, open_pr: bool = False) -> None:
        self.cfg = cfg
        self.store = store
        self.open_pr = open_pr

    # -- environment ------------------------------------------------------- #

    def _agent_env(self, runtime: Runtime) -> dict[str, str]:
        env = no_push_env(self.cfg.repo)
        env.update(runtime.env)
        return env

    def _gate_env(self) -> dict[str, str]:
        env = no_push_env(self.cfg.repo)
        # Stale .pyc files can mask same-second edits between attempts.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        values = {"repo": str(self.cfg.repo), "python": self.cfg.gate_python}
        env.update({k: substitute(v, values) for k, v in self.cfg.gate_env.items()})
        return env

    # -- worktrees --------------------------------------------------------- #

    def _resolve_base(self, task: Task) -> str:
        ref = task.base_ref or self.cfg.base_ref
        return git(self.cfg.repo, "rev-parse", "--verify", f"{ref}^{{commit}}")

    def _create_worktree(self, task: Task, branch: str | None) -> tuple[Path, str]:
        path = self.cfg.worktrees_dir / task.key
        base_sha = task.base_sha or self._resolve_base(task)
        if path.exists():
            if branch is not None:
                return path, base_sha
            self._remove_worktree(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if branch is None:
            git(self.cfg.repo, "worktree", "add", "--detach", str(path), base_sha)
        elif run_cmd(
            ["git", "rev-parse", "--verify", f"refs/heads/{branch}"], self.cfg.repo
        ).ok:
            git(self.cfg.repo, "worktree", "add", str(path), branch)
        else:
            git(self.cfg.repo, "worktree", "add", "-b", branch, str(path), base_sha)
        for pattern in self.cfg.copy_from_repo:
            for src in glob.glob(str(self.cfg.repo / pattern), recursive=True):
                if not Path(src).is_file():
                    continue
                dest = path / Path(src).relative_to(self.cfg.repo)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
        return path, base_sha

    def _remove_worktree(self, path: Path) -> None:
        res = run_cmd(
            ["git", "worktree", "remove", "--force", str(path)], self.cfg.repo
        )
        if not res.ok and path.exists():
            shutil.rmtree(path, ignore_errors=True)
        run_cmd(["git", "worktree", "prune"], self.cfg.repo)

    @staticmethod
    def _snapshot(path: Path) -> tuple[str, str]:
        return (
            git(path, "rev-parse", "HEAD"),
            git(path, "status", "--porcelain", "--untracked-files=all"),
        )

    @staticmethod
    def _restore(path: Path, head: str) -> None:
        git(path, "reset", "-q", "--hard", head)
        git(path, "clean", "-fdq")

    def _commit(self, path: Path, message: str) -> bool:
        if not git(path, "status", "--porcelain", "--untracked-files=all"):
            return False
        git(path, "add", "-A")
        if self.cfg.commit_trailer:
            message = f"{message}\n\n{self.cfg.commit_trailer}"
        git(path, "commit", "-q", "-m", message)
        return True

    # -- agents ------------------------------------------------------------ #

    def _check_budget(self, task: Task) -> float:
        task = self.store.get(task.id)
        if task.agent_calls >= self.cfg.max_agent_calls:
            raise BudgetExceeded(
                f"agent-call budget ({self.cfg.max_agent_calls}) exhausted"
            )
        started = dt.datetime.fromisoformat(task.started_at or now_iso())
        elapsed = (dt.datetime.now(dt.timezone.utc) - started).total_seconds()
        remaining = self.cfg.budget_seconds - elapsed
        if remaining <= 0:
            raise BudgetExceeded(f"time budget ({self.cfg.budget_seconds}s) exhausted")
        return remaining

    def _command(
        self, runtime: Runtime, writable: bool, values: Mapping[str, str]
    ) -> list[str]:
        template = runtime.command
        if not writable and runtime.readonly_command is not None:
            template = runtime.readonly_command
        return [substitute(arg, values) for arg in template]

    def run_agent(
        self, task: Task, role: str, prompt: str, workdir: Path, label: str
    ) -> AgentRun:
        remaining = self._check_budget(task)
        role_cfg = self.cfg.roles[role]
        runtime_name, model = route(self.cfg, task, role)
        runtime = self.cfg.runtimes[runtime_name]
        run_dir = self.cfg.runs_dir / task.key
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = run_dir / f"{label}.prompt.md"
        prompt_file.write_text(prompt, encoding="utf-8")
        values = {
            "prompt_file": str(prompt_file),
            "prompt": prompt,
            "model": model,
            "workdir": str(workdir),
            "repo": str(self.cfg.repo),
        }
        args = self._command(runtime, role_cfg.writable, values)
        log(f"{task.key}: {role} via {runtime_name}/{model} ({label})")
        self.store.increment_calls(task.id)
        cmd = run_cmd(
            args,
            workdir,
            timeout=min(role_cfg.timeout, remaining),
            env=self._agent_env(runtime),
        )
        shown = ["<prompt>" if a == prompt else a for a in args]
        log_path = run_dir / f"{label}.log"
        log_path.write_text(
            f"$ {shlex.join(shown)}\n# exit={cmd.returncode} timed_out={cmd.timed_out}"
            f" duration={cmd.duration:.1f}s\n\n## stdout\n{cmd.stdout}\n\n"
            f"## stderr\n{cmd.stderr}\n",
            encoding="utf-8",
        )
        return AgentRun(cmd, parse_result(cmd.stdout), runtime_name, model, log_path)

    def _prompt(self, role: str, values: Mapping[str, str]) -> str:
        template = self.cfg.roles[role].prompt.read_text(encoding="utf-8")
        return render_prompt(template, values)

    def _task_values(self, task: Task, workdir: Path) -> dict[str, str]:
        return {
            "task_id": task.key,
            "title": task.title,
            "body": task.body or "(no description)",
            "labels": ", ".join(task.labels) or "(none)",
            "role": task.role,
            "workdir": str(workdir),
            "repo": str(self.cfg.repo),
            "base_ref": task.base_ref or self.cfg.base_ref,
            "max_attempts": str(self.cfg.max_attempts),
            "gates": "\n".join(f"- `{g.cmd}`" for g in self.cfg.gates) or "- (none)",
        }

    # -- gates ------------------------------------------------------------- #

    def run_gates(self, task: Task, workdir: Path, attempt: int) -> tuple[bool, str]:
        """Run gates in order, stopping at the first failure."""
        values = {
            "python": shlex.quote(self.cfg.gate_python),
            "repo": shlex.quote(str(self.cfg.repo)),
            "workdir": shlex.quote(str(workdir)),
        }
        env = self._gate_env()
        lines: list[str] = []
        run_dir = self.cfg.runs_dir / task.key
        run_dir.mkdir(parents=True, exist_ok=True)
        for gate in self.cfg.gates:
            args = shlex.split(substitute(gate.cmd, values))
            res = run_cmd(args, workdir, timeout=gate.timeout, env=env)
            (run_dir / f"gates-{attempt}-{gate.name}.log").write_text(
                res.tail(200_000), encoding="utf-8"
            )
            if not res.ok:
                lines.append(f"FAIL {gate.name}: `{gate.cmd}`")
                return False, (
                    "\n".join(lines)
                    + f"\n\nOutput of `{gate.name}` (tail):\n"
                    + f"```\n{res.tail(self.cfg.feedback_limit)}\n```"
                )
            lines.append(f"PASS {gate.name}")
        return True, "\n".join(lines)

    # -- task processing --------------------------------------------------- #

    def process(self, task: Task) -> Task:
        try:
            if task.role == "code":
                return self.process_code(task)
            return self.process_research(task)
        except BudgetExceeded as exc:
            return self.store.update(task.id, str(exc), state="failed", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - one task must not kill the loop
            log(f"{task.key}: crashed: {exc}")
            return self.store.update(
                task.id,
                f"crashed: {exc}",
                state="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    def process_code(self, task: Task) -> Task:
        branch = f"agent/{task.key}"
        workdir, base_sha = self._create_worktree(task, branch)
        task = self.store.update(
            task.id,
            f"worktree {workdir} on {branch}",
            branch=branch,
            worktree=str(workdir),
            base_sha=base_sha,
        )
        feedback = ""
        final_state = "failed"
        for attempt in range(1, self.cfg.max_attempts + 1):
            task = self.store.update(
                task.id, f"code attempt {attempt}", state="running", attempts=attempt
            )
            values = self._task_values(task, workdir)
            values["attempt"] = str(attempt)
            values["feedback"] = feedback or "(first attempt)"
            prompt = self._prompt("code", values)
            run = self.run_agent(task, "code", prompt, workdir, f"code-{attempt}")
            self.store.update(task.id, result=run.result)
            if not run.cmd.ok:
                feedback = (
                    f"The agent runtime exited with code {run.cmd.returncode}.\n"
                    f"```\n{run.cmd.tail(self.cfg.feedback_limit)}\n```"
                )
                self.store.update(
                    task.id, f"runtime failed (exit {run.cmd.returncode})"
                )
                final_state = "failed"
                continue
            if run.result is not None and run.result["status"] in AGENT_BLOCKED:
                return self.store.update(
                    task.id,
                    f"agent escalated: {run.result['summary']}",
                    state="needs_human",
                    error=run.result["summary"],
                )
            self._commit(
                workdir, f"agent({task.key}): {task.title}\n\nattempt {attempt}"
            )
            if git(workdir, "rev-parse", "HEAD") == base_sha:
                return self.store.update(
                    task.id,
                    "agent made no changes",
                    state="needs_human",
                    error="agent made no changes",
                )

            self.store.update(task.id, f"gates attempt {attempt}", state="validating")
            passed, gate_report = self.run_gates(task, workdir, attempt)
            if not passed:
                feedback = f"Validation gates failed:\n{gate_report}"
                self.store.update(task.id, gate_report.splitlines()[-1][:200])
                final_state = "failed"
                continue

            changed = git(workdir, "diff", "--name-only", f"{base_sha}...HEAD")
            protected = [
                f
                for f in changed.splitlines()
                if any(fnmatch.fnmatch(f, p) for p in self.cfg.protected_paths)
            ]
            if protected:
                reason = f"protected paths changed: {', '.join(protected)}"
                return self.store.update(
                    task.id, reason, state="needs_human", error=reason
                )

            task = self.store.update(
                task.id, f"review attempt {attempt}", state="review"
            )
            verdict, review = self._review(
                task, workdir, base_sha, gate_report, attempt
            )
            task = self.store.update(
                task.id, f"review verdict: {verdict}", review=review
            )
            if verdict == "approve":
                task = self.store.update(task.id, "approved by reviewer", state="done")
                return self._open_pr(task) if self.open_pr else task
            if verdict == "request_changes":
                feedback = self._review_feedback(review)
                final_state = "needs_human"
                continue
            return self.store.update(
                task.id,
                "reviewer escalated",
                state="needs_human",
                error=(review or {}).get("summary") or "no parseable review verdict",
            )
        return self.store.update(
            task.id,
            f"gave up after {self.cfg.max_attempts} attempts",
            state=final_state,
            error=feedback[-2000:] or "attempts exhausted",
        )

    @staticmethod
    def _review_feedback(review: dict[str, Any] | None) -> str:
        review = review or {}
        risks = "\n".join(f"- {r}" for r in review.get("risks", [])) or "- (none)"
        return (
            f"The reviewer requested changes:\n{review.get('summary', '')}\n\n"
            f"Issues:\n{risks}"
        )

    def _review(
        self,
        task: Task,
        workdir: Path,
        base_sha: str,
        gate_report: str,
        attempt: int,
    ) -> tuple[str, dict[str, Any] | None]:
        values = self._task_values(task, workdir)
        diff = git(workdir, "diff", f"{base_sha}...HEAD")
        values["diff"] = truncate(diff, self.cfg.diff_limit)
        values["gates_summary"] = gate_report
        values["attempt"] = str(attempt)
        prompt = self._prompt("review", values)
        before = self._snapshot(workdir)
        run = self.run_agent(task, "review", prompt, workdir, f"review-{attempt}")
        if self._snapshot(workdir) != before:
            self._restore(workdir, before[0])
            return "needs_human", _blocked(
                "reviewer modified the worktree; changes were reverted",
                "read-only reviewer violated its contract",
            )
        if not run.cmd.ok:
            return "needs_human", _blocked(
                f"review runtime failed (exit {run.cmd.returncode})",
                run.cmd.tail(500),
            )
        return review_verdict(run.result), run.result

    def _open_pr(self, task: Task) -> Task:
        if task.branch is None:
            return task
        git(self.cfg.repo, "push", "-u", self.cfg.remote, task.branch)
        body = (
            f"Automated draft from the preembed agent harness ({task.key}).\n\n"
            f"## Task\n{task.body or task.title}\n\n"
            f"## Agent summary\n{(task.result or {}).get('summary', '')}\n\n"
            f"## Review\n{(task.review or {}).get('summary', '')}\n\n"
            "Requires human review before merge."
        )
        res = run_cmd(
            [
                self.cfg.gh,
                "pr",
                "create",
                "--draft",
                "--base",
                self.cfg.pr_base,
                "--head",
                task.branch,
                "--title",
                task.title,
                "--body",
                body,
            ],
            self.cfg.repo,
            timeout=120,
        )
        if not res.ok:
            return self.store.update(task.id, f"gh pr create failed: {res.tail(300)}")
        url = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        return self.store.update(task.id, f"draft PR {url}", pr_url=url)

    def process_research(self, task: Task) -> Task:
        workdir, base_sha = self._create_worktree(task, branch=None)
        self.store.update(task.id, f"read-only worktree {workdir}", base_sha=base_sha)
        try:
            feedback = ""
            for attempt in range(1, self.cfg.max_attempts + 1):
                task = self.store.update(
                    task.id, f"research attempt {attempt}", attempts=attempt
                )
                values = self._task_values(task, workdir)
                values["attempt"] = str(attempt)
                values["feedback"] = feedback or "(first attempt)"
                prompt = self._prompt("research", values)
                before = self._snapshot(workdir)
                run = self.run_agent(
                    task, "research", prompt, workdir, f"research-{attempt}"
                )
                tampered = self._snapshot(workdir) != before
                if tampered:
                    self._restore(workdir, before[0])
                if not run.cmd.ok:
                    feedback = (
                        "The agent runtime failed:\n"
                        f"```\n{run.cmd.tail(self.cfg.feedback_limit)}\n```"
                    )
                    continue
                report = self._write_report(task, run, tampered)
                self.store.update(task.id, f"report {report}", result=run.result)
                reason = None
                if tampered:
                    reason = "research agent modified files (reverted)"
                elif run.result is None:
                    reason = "no parseable result block"
                elif run.result["status"] in AGENT_BLOCKED:
                    reason = run.result["summary"] or "agent escalated"
                if reason:
                    return self.store.update(
                        task.id, reason, state="needs_human", error=reason
                    )
                return self.store.update(task.id, "report written", state="done")
            return self.store.update(
                task.id,
                "research runtime kept failing",
                state="failed",
                error=feedback[-2000:],
            )
        finally:
            self._remove_worktree(workdir)

    def _write_report(self, task: Task, run: AgentRun, tampered: bool) -> Path:
        self.cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg.reports_dir / f"{task.key}.md"
        header = [
            f"# {task.title}",
            "",
            f"- Task: `{task.key}`",
            f"- Model: `{run.runtime}/{run.model}`",
            f"- Generated: {now_iso()}",
        ]
        if tampered:
            header.append("- Warning: the agent modified files; changes were reverted.")
        result_json = json.dumps(run.result, indent=2) if run.result else "null"
        path.write_text(
            "\n".join(header)
            + f"\n\n{run.cmd.stdout.strip()}\n\n## Parsed result\n\n"
            + f"```json\n{result_json}\n```\n",
            encoding="utf-8",
        )
        return path

    # -- planning ---------------------------------------------------------- #

    def plan(self, goal: str, dry_run: bool = False) -> list[dict[str, Any]]:
        """Ask the orchestrator model to split a goal into queued tasks."""
        stamp = now_iso()
        planner = Task(
            id=0,
            title=goal,
            body=goal,
            role="orchestrator",
            model=None,
            runtime=None,
            labels=[],
            base_ref=None,
            source=None,
            state="running",
            attempts=0,
            agent_calls=0,
            started_at=stamp,
            branch=None,
            worktree=None,
            base_sha=None,
            result=None,
            review=None,
            error=None,
            pr_url=None,
            created_at=stamp,
            updated_at=stamp,
        )
        runtime_name, model = route(self.cfg, planner, "orchestrator")
        runtime = self.cfg.runtimes[runtime_name]
        role_cfg = self.cfg.roles["orchestrator"]
        workdir = self.cfg.worktrees_dir / f"plan-{int(time.time())}"
        workdir.parent.mkdir(parents=True, exist_ok=True)
        base = self._resolve_base(planner)
        git(self.cfg.repo, "worktree", "add", "--detach", str(workdir), base)
        try:
            values = self._task_values(planner, workdir)
            values["goal"] = goal
            prompt = self._prompt("orchestrator", values)
            self.cfg.runs_dir.mkdir(parents=True, exist_ok=True)
            prompt_file = self.cfg.runs_dir / f"{workdir.name}.prompt.md"
            prompt_file.write_text(prompt, encoding="utf-8")
            args = self._command(
                runtime,
                role_cfg.writable,
                {
                    "prompt_file": str(prompt_file),
                    "prompt": prompt,
                    "model": model,
                    "workdir": str(workdir),
                    "repo": str(self.cfg.repo),
                },
            )
            log(f"planning via {runtime_name}/{model}")
            cmd = run_cmd(
                args, workdir, timeout=role_cfg.timeout, env=self._agent_env(runtime)
            )
        finally:
            self._remove_worktree(workdir)
        result = parse_result(cmd.stdout)
        if not cmd.ok or result is None:
            raise RuntimeError(f"planning failed: {cmd.tail(1000)}")
        planned = [
            t for t in result.get("tasks", []) if isinstance(t, dict) and t.get("title")
        ]
        if not dry_run:
            for item in planned:
                role = item.get("role", "code")
                item["id"] = self.store.add(
                    title=str(item["title"]),
                    body=str(item.get("body", "")),
                    role=role if role in TASK_ROLES else "code",
                    model=item.get("model"),
                    labels=[str(label) for label in item.get("labels", [])],
                )
        return planned

    # -- scheduling -------------------------------------------------------- #

    def run(
        self, max_parallel: int, once: bool = False, poll: float = 0.0
    ) -> list[Task]:
        """Process queued tasks with up to `max_parallel` concurrent workers."""
        finished: list[Task] = []
        futures: dict[cf.Future[Task], int] = {}
        claimed_batch = False
        with cf.ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
            while True:
                if not (once and claimed_batch):
                    while len(futures) < max_parallel:
                        task = self.store.claim_next()
                        if task is None:
                            break
                        log(f"{task.key}: started ({task.role}) {task.title}")
                        futures[pool.submit(self.process, task)] = task.id
                    claimed_batch = True
                if not futures:
                    if poll > 0 and not once:
                        time.sleep(poll)
                        continue
                    break
                done, _ = cf.wait(futures, return_when=cf.FIRST_COMPLETED)
                for future in done:
                    task = self.store.get(futures.pop(future))
                    log(f"{task.key}: {task.state}")
                    finished.append(task)
        return finished

    def clean(self, include_needs_human: bool, delete_branches: bool) -> list[Task]:
        states = ["done", "failed"] + (["needs_human"] if include_needs_human else [])
        cleaned = []
        for task in self.store.list_tasks(states):
            if task.worktree:
                self._remove_worktree(Path(task.worktree))
                cleaned.append(
                    self.store.update(task.id, "worktree removed", worktree=None)
                )
            if delete_branches and task.branch:
                run_cmd(["git", "branch", "-D", task.branch], self.cfg.repo)
        run_cmd(["git", "worktree", "prune"], self.cfg.repo)
        return cleaned


def _blocked(summary: str, risk: str) -> dict[str, Any]:
    return {
        "status": "blocked",
        "summary": summary,
        "files_changed": [],
        "risks": [risk],
        "follow_ups": [],
    }


# --------------------------------------------------------------------------- #
# GitHub issue import
# --------------------------------------------------------------------------- #


def import_issues(
    cfg: Config, store: Store, label: str | None, limit: int, dry_run: bool
) -> list[tuple[int | None, str]]:
    """Queue open GitHub issues (deduplicated by issue number)."""
    args = [
        cfg.gh,
        "issue",
        "list",
        "--state",
        "open",
        "--limit",
        str(limit),
        "--json",
        "number,title,body,labels,url",
    ]
    label = label or cfg.issue_label
    if label:
        args += ["--label", label]
    res = run_cmd(args, cfg.repo, timeout=120)
    if not res.ok:
        raise RuntimeError(f"gh issue list failed: {res.tail(1000)}")
    imported: list[tuple[int | None, str]] = []
    for issue in json.loads(res.stdout or "[]"):
        source = f"gh#{issue['number']}"
        if store.has_source(source):
            continue
        labels = [str(lbl.get("name", "")) for lbl in issue.get("labels", [])]
        role = "research" if set(labels) & set(cfg.research_labels) else "code"
        body = f"{issue.get('body') or ''}\n\nSource: {issue.get('url', source)}"
        title = f"#{issue['number']}: {issue['title']}"
        task_id: int | None = None
        if not dry_run:
            task_id = store.add(
                title, role, body=body.strip(), labels=labels, source=source
            )
        imported.append((task_id, title))
    return imported


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_task_id(value: str) -> int:
    return int(value.removeprefix("task-"))


def format_table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


HEADERS = ("ID", "ROLE", "STATE", "MODEL", "TRIES", "BRANCH", "UPDATED", "TITLE")


def _task_rows(cfg: Config, tasks: Sequence[Task]) -> list[list[str]]:
    rows = []
    for t in tasks:
        _, model = route(cfg, t, t.role)
        title = t.title if len(t.title) <= 48 else t.title[:45] + "..."
        rows.append(
            [
                t.key,
                t.role,
                t.state,
                model,
                str(t.attempts),
                t.branch or "-",
                t.updated_at[:19],
                title,
            ]
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orchestrator.py", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--repo", type=Path, help="repository root (default: git toplevel)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    tasks = sub.add_parser("tasks", help="manage the task queue")
    tsub = tasks.add_subparsers(dest="tasks_command", required=True)
    add = tsub.add_parser("add", help="queue a task")
    add.add_argument("title")
    add.add_argument("--body", default="")
    add.add_argument("--body-file", type=Path)
    add.add_argument("--role", choices=TASK_ROLES, default="code")
    add.add_argument("--model", help="override the routed model")
    add.add_argument("--runtime", help="override the routed runtime preset")
    add.add_argument("--label", action="append", default=[], dest="labels")
    add.add_argument("--base", help="base ref for the worktree (default from config)")
    imp = tsub.add_parser("import-issues", help="queue open GitHub issues via gh")
    imp.add_argument("--label", help="only issues with this label")
    imp.add_argument("--limit", type=int, default=30)
    imp.add_argument("--dry-run", action="store_true")
    lst = tsub.add_parser("list", help="list tasks")
    lst.add_argument("--state", action="append", choices=STATES)
    show = tsub.add_parser("show", help="show one task with its event log")
    show.add_argument("task_id", type=parse_task_id)
    retry = tsub.add_parser("retry", help="requeue a finished task")
    retry.add_argument("task_id", type=parse_task_id)

    run = sub.add_parser("run", help="process queued tasks")
    run.add_argument("--max-parallel", type=int)
    run.add_argument("--once", action="store_true", help="process one batch, then exit")
    run.add_argument(
        "--poll", type=float, default=0.0, help="keep polling the queue every N seconds"
    )
    run.add_argument(
        "--open-pr",
        action="store_true",
        help="push approved branches and open draft PRs (off by default)",
    )

    plan = sub.add_parser("plan", help="let the orchestrator model split a goal")
    plan.add_argument("goal")
    plan.add_argument("--dry-run", action="store_true")

    sub.add_parser("status", help="print a status table")
    clean = sub.add_parser("clean", help="remove worktrees of finished tasks")
    clean.add_argument("--include-needs-human", action="store_true")
    clean.add_argument("--delete-branches", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, args.repo)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    store = Store(cfg.state_path)

    if args.command == "tasks":
        if args.tasks_command == "add":
            if args.runtime and args.runtime not in cfg.runtimes:
                print(f"unknown runtime {args.runtime!r}", file=sys.stderr)
                return 2
            body = (
                args.body_file.read_text(encoding="utf-8")
                if args.body_file
                else args.body
            )
            task_id = store.add(
                args.title,
                args.role,
                body=body,
                model=args.model,
                runtime=args.runtime,
                labels=args.labels,
                base_ref=args.base,
            )
            print(f"task-{task_id}")
        elif args.tasks_command == "import-issues":
            imported = import_issues(cfg, store, args.label, args.limit, args.dry_run)
            for new_id, title in imported:
                print(f"{'(dry-run)' if new_id is None else f'task-{new_id}'}  {title}")
        elif args.tasks_command == "list":
            print(format_table(_task_rows(cfg, store.list_tasks(args.state)), HEADERS))
        elif args.tasks_command == "show":
            task = store.get(args.task_id)
            print(json.dumps(task.as_dict(), indent=2))
            for ts, state, message in store.events(task.id):
                print(f"{ts}  {state:<12} {message}")
        elif args.tasks_command == "retry":
            task = store.get(args.task_id)
            if task.state not in TERMINAL_STATES:
                print(f"{task.key} is {task.state}; only finished tasks can be retried")
                return 1
            store.update(task.id, "requeued by user", state="queued")
            print(task.key)
        return 0

    if args.command == "run":
        orch = Orchestrator(cfg, store, open_pr=args.open_pr)
        with run_lock(cfg.state_path.with_suffix(".lock")):
            stale = store.requeue_stale()
            if stale:
                log(f"requeued interrupted tasks: {stale}")
            finished = orch.run(
                args.max_parallel or cfg.max_parallel, args.once, args.poll
            )
        print(format_table(_task_rows(cfg, finished), HEADERS) if finished else "idle")
        return 1 if any(t.state == "failed" for t in finished) else 0

    if args.command == "plan":
        planned = Orchestrator(cfg, store).plan(args.goal, args.dry_run)
        print(json.dumps(planned, indent=2))
        return 0

    if args.command == "status":
        all_tasks = store.list_tasks()
        print(format_table(_task_rows(cfg, all_tasks), HEADERS))
        counts = {s: sum(t.state == s for t in all_tasks) for s in STATES}
        print("\n" + ("  ".join(f"{s}={n}" for s, n in counts.items() if n) or "empty"))
        return 0

    if args.command == "clean":
        orch = Orchestrator(cfg, store)
        cleaned = orch.clean(args.include_needs_human, args.delete_branches)
        print(f"removed {len(cleaned)} worktree(s)")
        return 0
    return 2  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":
    sys.exit(main())
