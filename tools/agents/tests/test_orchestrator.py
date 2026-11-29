from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orchestrator as orch
import pytest

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
FAKE_AGENT = HERE / "fake_agent.py"
FAKE_GH = HERE / "fake_gh.py"


def sh(cwd: Path, *args: str) -> str:
    return subprocess.run(
        args, cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@dataclass
class Harness:
    root: Path
    repo: Path
    remote: Path
    script: Path
    agent_log: Path
    gh_log: Path

    def config(self, script: dict[str, list[str]], **overrides: Any) -> orch.Config:
        self.script.write_text(json.dumps(script), encoding="utf-8")
        settings: dict[str, Any] = {
            "max_attempts": 3,
            "max_agent_calls": 10,
            "code_timeout": 60,
            "routing": "",
            "protected": '[".github/workflows/*"]',
        }
        settings.update(overrides)
        q = json.dumps
        fake = [
            sys.executable,
            str(FAKE_AGENT),
            "{prompt_file}",
            "{model}",
            "{workdir}",
        ]
        roles = ""
        for role, model, writable, timeout in [
            ("orchestrator", "plan-model", "false", 60),
            ("research", "research-model", "false", 60),
            ("code", "code-model", "true", settings["code_timeout"]),
            ("review", "review-model", "false", 60),
        ]:
            prompt = AGENTS_DIR / "prompts" / f"{role}.md"
            roles += (
                f'[roles.{role}]\nruntime = "fake"\nmodel = {q(model)}\n'
                f"writable = {writable}\nprompt = {q(str(prompt))}\ntimeout = {timeout}\n\n"
            )
        text = f"""
[runtime.fake]
command = {q(fake)}
env = {{ FAKE_SCRIPT = {q(str(self.script))}, FAKE_LOG = {q(str(self.agent_log))} }}

[runtime.other]
command = {q(fake)}
env = {{ FAKE_SCRIPT = {q(str(self.script))}, FAKE_LOG = {q(str(self.agent_log))} }}

{roles}
{settings["routing"]}

[gates]
timeout = 60

[[gates.steps]]
name = "value-check"
cmd = "{{python}} check.py"

[limits]
max_parallel = 2
max_attempts = {settings["max_attempts"]}
max_agent_calls = {settings["max_agent_calls"]}
budget_seconds = 600
protected_paths = {settings["protected"]}

[paths]
state = {q(str(self.root / "state.sqlite"))}
reports = {q(str(self.root / "reports"))}
runs = {q(str(self.root / "runs"))}
worktrees = {q(str(self.root / "worktrees"))}

[git]
base_ref = "main"
commit_trailer = "Co-authored-by: Test <test@example.invalid>"

[github]
gh = {q(str(self.root / "gh"))}
research_labels = ["research"]
"""
        path = self.root / "agents.toml"
        path.write_text(text, encoding="utf-8")
        return orch.load_config(path, self.repo)

    def calls(self) -> list[dict[str, Any]]:
        if not self.agent_log.exists():
            return []
        lines = self.agent_log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def remote_heads(self) -> list[str]:
        out = sh(self.repo, "git", "ls-remote", "--heads", str(self.remote))
        return sorted(line.split("\t")[1] for line in out.splitlines())


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    repo.mkdir()
    sh(tmp_path, "git", "init", "-q", "--bare", str(remote))
    sh(repo, "git", "init", "-q", "-b", "main")
    sh(repo, "git", "config", "user.name", "Test")
    sh(repo, "git", "config", "user.email", "test@example.invalid")
    sh(repo, "git", "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
    (repo / "check.py").write_text(
        "import sys\nimport value\n\nsys.exit(0 if value.VALUE == 1 else 1)\n",
        encoding="utf-8",
    )
    sh(repo, "git", "add", "-A")
    sh(repo, "git", "commit", "-q", "-m", "init")
    sh(repo, "git", "remote", "add", "origin", str(remote))
    sh(repo, "git", "push", "-q", "origin", "main")

    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_GH}" "$@"\n')
    gh.chmod(0o755)
    h = Harness(
        tmp_path,
        repo,
        remote,
        tmp_path / "script.json",
        tmp_path / "agent.log",
        tmp_path / "gh.log",
    )
    monkeypatch.setenv("FAKE_GH_LOG", str(h.gh_log))
    return h


def add_and_run(
    cfg: orch.Config, role: str = "code", **kwargs: Any
) -> tuple[orch.Store, orch.Task]:
    store = orch.Store(cfg.state_path)
    task_id = store.add("Set VALUE to 1", role, body="make check.py pass", **kwargs)
    orch.Orchestrator(cfg, store).run(max_parallel=1)
    return store, store.get(task_id)


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #


def test_code_task_reaches_done_on_isolated_branch(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    main_head = sh(harness.repo, "git", "rev-parse", "main")
    store, task = add_and_run(cfg)

    assert task.state == "done"
    assert task.attempts == 1
    assert task.branch == "agent/task-1"
    assert task.review is not None and task.review["status"] == "approve"
    states = [state for _, state, _ in store.events(task.id)]
    assert states[0] == "queued"
    assert states.index("running") < states.index("validating")
    assert states.index("validating") < states.index("review") < states.index("done")

    worktree = Path(task.worktree or "")
    assert worktree.parent == harness.root / "worktrees"
    assert (worktree / "value.py").read_text() == "VALUE = 1\n"
    assert sh(harness.repo, "git", "rev-parse", "main") == main_head
    assert not (harness.repo / "value.py").exists()
    message = sh(harness.repo, "git", "log", "-1", "--format=%B", "agent/task-1")
    assert message.startswith("agent(task-1): Set VALUE to 1")
    assert "Co-authored-by: Test <test@example.invalid>" in message
    assert [c["role"] for c in harness.calls()] == ["code", "review"]


def test_gate_failure_is_fed_back_and_retried(harness: Harness) -> None:
    cfg = harness.config({"code": ["bad", "good"], "review": ["approve"]})
    _, task = add_and_run(cfg)

    assert task.state == "done"
    assert task.attempts == 2
    second_prompt = (harness.root / "runs" / "task-1" / "code-2.prompt.md").read_text()
    assert "Validation gates failed" in second_prompt
    assert "FAIL value-check" in second_prompt
    assert (harness.root / "runs" / "task-1" / "gates-1-value-check.log").exists()


def test_gate_failure_exhausts_attempts(harness: Harness) -> None:
    cfg = harness.config({"code": ["bad"]}, max_attempts=2)
    _, task = add_and_run(cfg)

    assert task.state == "failed"
    assert task.attempts == 2
    assert "FAIL value-check" in (task.error or "")
    assert [c["role"] for c in harness.calls()] == ["code", "code"]


def test_review_request_changes_loops_back_to_code_agent(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["request_changes", "approve"]})
    _, task = add_and_run(cfg)

    assert task.state == "done"
    assert task.attempts == 2
    second_prompt = (harness.root / "runs" / "task-1" / "code-2.prompt.md").read_text()
    assert "The reviewer requested changes" in second_prompt
    assert "fake risk" in second_prompt


def test_unparseable_review_needs_human(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["garbage"]})
    _, task = add_and_run(cfg)

    assert task.state == "needs_human"
    assert task.review is None


def test_reviewer_edits_are_reverted(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["tamper"]})
    _, task = add_and_run(cfg)

    assert task.state == "needs_human"
    assert "reviewer modified the worktree" in (task.error or "")
    worktree = Path(task.worktree or "")
    assert not (worktree / "reviewer_was_here.txt").exists()
    assert sh(worktree, "git", "status", "--porcelain") == ""


def test_agent_escalation_needs_human(harness: Harness) -> None:
    cfg = harness.config({"code": ["blocked"]})
    _, blocked = add_and_run(cfg)
    assert blocked.state == "needs_human"
    assert blocked.error == "task is out of scope"


def test_success_without_changes_needs_human(harness: Harness) -> None:
    cfg = harness.config({"code": ["noop"]})
    _, task = add_and_run(cfg)
    assert task.state == "needs_human"
    assert task.error == "agent made no changes"


def test_protected_paths_stop_before_review(harness: Harness) -> None:
    cfg = harness.config({"code": ["protected"]})
    _, task = add_and_run(cfg)

    assert task.state == "needs_human"
    assert ".github/workflows/ci.yml" in (task.error or "")
    assert "review" not in [c["role"] for c in harness.calls()]


def test_runtime_crash_and_timeout_fail_after_retries(harness: Harness) -> None:
    cfg = harness.config({"code": ["crash"]}, max_attempts=2)
    _, crashed = add_and_run(cfg)
    assert crashed.state == "failed"
    assert "exited with code 3" in (crashed.error or "")

    cfg = harness.config({"code": ["sleep"]}, max_attempts=1, code_timeout=1)
    store = orch.Store(cfg.state_path)
    task_id = store.add("slow", "code")
    orch.Orchestrator(cfg, store).run(max_parallel=1)
    slow = store.get(task_id)
    assert slow.state == "failed"
    assert "timed out" in (slow.error or "")


def test_agent_call_budget_is_enforced(harness: Harness) -> None:
    cfg = harness.config({"code": ["bad"]}, max_agent_calls=1)
    _, task = add_and_run(cfg)

    assert task.state == "failed"
    assert "agent-call budget" in (task.error or "")
    assert len(harness.calls()) == 1


def test_parallel_code_tasks_use_separate_worktrees(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    store = orch.Store(cfg.state_path)
    ids = [store.add(f"task {i}", "code") for i in range(3)]
    finished = orch.Orchestrator(cfg, store).run(max_parallel=2)

    tasks = [store.get(i) for i in ids]
    assert len(finished) == 3
    assert all(t.state == "done" for t in tasks)
    assert len({t.worktree for t in tasks}) == 3
    assert len({t.branch for t in tasks}) == 3


def test_run_once_processes_a_single_batch(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    store = orch.Store(cfg.state_path)
    for i in range(3):
        store.add(f"task {i}", "code")
    finished = orch.Orchestrator(cfg, store).run(max_parallel=2, once=True)

    assert len(finished) == 2
    assert [t.state for t in store.list_tasks()] == ["done", "done", "queued"]


# --------------------------------------------------------------------------- #
# Parsing and routing
# --------------------------------------------------------------------------- #


def test_parse_result_prefers_last_fenced_block() -> None:
    text = (
        'Example: ```json\n{"status": "blocked"}\n```\nwork...\n'
        '```json\n{"status": "Success", "summary": "ok", "risks": "one"}\n```\n'
    )
    result = orch.parse_result(text)
    assert result is not None
    assert result["status"] == "success"
    assert result["risks"] == ["one"]
    assert result["files_changed"] == []


def test_parse_result_falls_back_to_bare_json_and_none() -> None:
    bare = orch.parse_result('prose {"status": "approve", "summary": "x"} trailing')
    assert bare is not None and bare["status"] == "approve"
    assert orch.parse_result('no block here {"a": 1}') is None
    assert orch.parse_result("```json\n{broken\n```") is None


@pytest.mark.parametrize(
    ("block", "verdict"),
    [
        ({"status": "approve"}, "approve"),
        ({"status": "LGTM"}, "approve"),
        ({"status": "request_changes"}, "request_changes"),
        ({"status": "success", "verdict": "changes_requested"}, "request_changes"),
        ({"status": "blocked"}, "needs_human"),
        ({"status": "success"}, "needs_human"),
        (None, "needs_human"),
    ],
)
def test_review_verdict_mapping(block: dict[str, str] | None, verdict: str) -> None:
    assert orch.review_verdict(block) == verdict


ROUTING = """
[[routing.rules]]
role = "code"
labels = ["rust"]
model = "strong-model"
runtime = "other"

[[routing.rules]]
title_regex = "docs"
model = "cheap-model"
"""


def _task(store: orch.Store, title: str, **kwargs: Any) -> orch.Task:
    return store.get(store.add(title, kwargs.pop("role", "code"), **kwargs))


def test_model_routing_precedence(harness: Harness) -> None:
    cfg = harness.config({}, routing=ROUTING)
    store = orch.Store(cfg.state_path)

    plain = _task(store, "fix bug")
    rust = _task(store, "speed up", labels=["rust"])
    docs = _task(store, "update docs")
    pinned = _task(store, "speed up", labels=["rust"], model="pinned-model")

    assert orch.route(cfg, plain, "code") == ("fake", "code-model")
    assert orch.route(cfg, rust, "code") == ("other", "strong-model")
    assert orch.route(cfg, rust, "review") == ("fake", "review-model")
    assert orch.route(cfg, docs, "review") == ("fake", "cheap-model")
    assert orch.route(cfg, pinned, "code") == ("other", "pinned-model")
    assert orch.route(cfg, pinned, "review") == ("fake", "review-model")


def test_routed_model_reaches_the_runtime(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]}, routing=ROUTING)
    add_and_run(cfg, labels=["rust"])

    assert [(c["role"], c["model"]) for c in harness.calls()] == [
        ("code", "strong-model"),
        ("review", "review-model"),
    ]


def test_config_rejects_writable_reviewer(harness: Harness) -> None:
    cfg = harness.config({})
    text = cfg.path.read_text().replace(
        'model = "review-model"\nwritable = false',
        'model = "review-model"\nwritable = true',
    )
    cfg.path.write_text(text)
    with pytest.raises(orch.ConfigError, match="review"):
        orch.load_config(cfg.path, harness.repo)


def test_shipped_config_loads() -> None:
    repo = AGENTS_DIR.parent.parent
    cfg = orch.load_config(AGENTS_DIR / "agents.toml", repo)
    assert set(cfg.roles) == set(orch.ALL_ROLES)
    assert not cfg.roles["review"].writable
    assert all(role.prompt.is_file() for role in cfg.roles.values())
    assert [g.name for g in cfg.gates][:2] == ["ruff-check", "ruff-format"]


# --------------------------------------------------------------------------- #
# Research, planning, GitHub integration and safety
# --------------------------------------------------------------------------- #


def test_research_task_writes_report(harness: Harness) -> None:
    cfg = harness.config({"research": ["report"]})
    _, task = add_and_run(cfg, role="research")

    assert task.state == "done"
    report = (harness.root / "reports" / "task-1.md").read_text()
    assert report.startswith("# Set VALUE to 1")
    assert "fake/research-model" in report
    assert "example/chunker" in report
    assert '"summary": "found one similar project"' in report
    assert not (harness.root / "worktrees" / "task-1").exists()
    assert "agent/task-1" not in sh(harness.repo, "git", "branch", "--list")


def test_plan_queues_tasks(harness: Harness) -> None:
    cfg = harness.config({"orchestrator": ["plan"]})
    store = orch.Store(cfg.state_path)
    planned = orch.Orchestrator(cfg, store).plan("make things better")

    assert [t["title"] for t in planned] == ["Add a thing", "Survey things"]
    tasks = store.list_tasks()
    assert [(t.role, t.labels) for t in tasks] == [("code", ["rust"]), ("research", [])]
    assert harness.calls()[0]["model"] == "plan-model"


def test_agents_cannot_push_and_nothing_is_pushed_by_default(harness: Harness) -> None:
    cfg = harness.config({"code": ["push"], "review": ["approve"]})
    _, task = add_and_run(cfg)

    assert task.state == "done"
    assert harness.calls()[0]["push_returncode"] != 0
    assert harness.remote_heads() == ["refs/heads/main"]
    assert task.pr_url is None
    assert not harness.gh_log.exists()


def test_open_pr_pushes_branch_and_creates_draft(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    store = orch.Store(cfg.state_path)
    task_id = store.add("Set VALUE", "code")
    orch.Orchestrator(cfg, store, open_pr=True).run(max_parallel=1)

    task = store.get(task_id)
    assert harness.remote_heads() == ["refs/heads/agent/task-1", "refs/heads/main"]
    gh_call = json.loads(harness.gh_log.read_text().splitlines()[0])
    assert gh_call[:3] == ["pr", "create", "--draft"]
    assert task.pr_url == "https://github.invalid/owner/repo/pull/1"


def test_import_issues_dedupes_and_routes_roles(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    issues = [
        {"number": 7, "title": "Crash", "body": "trace", "labels": [], "url": "u7"},
        {
            "number": 8,
            "title": "Compare",
            "body": None,
            "url": "u8",
            "labels": [{"name": "research"}],
        },
    ]
    monkeypatch.setenv("FAKE_ISSUES", json.dumps(issues))
    cfg = harness.config({})
    store = orch.Store(cfg.state_path)

    first = orch.import_issues(cfg, store, label="agent", limit=5, dry_run=False)
    second = orch.import_issues(cfg, store, label=None, limit=5, dry_run=False)

    assert [title for _, title in first] == ["#7: Crash", "#8: Compare"]
    assert second == []
    assert [(t.role, t.source) for t in store.list_tasks()] == [
        ("code", "gh#7"),
        ("research", "gh#8"),
    ]
    gh_call = json.loads(harness.gh_log.read_text().splitlines()[0])
    assert gh_call[:2] == ["issue", "list"] and gh_call[-2:] == ["--label", "agent"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_add_run_status_clean(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    base = ["--config", str(cfg.path), "--repo", str(harness.repo)]

    assert orch.main([*base, "tasks", "add", "Fix X", "--label", "python"]) == 0
    assert capsys.readouterr().out.strip() == "task-1"
    assert orch.main([*base, "run", "--max-parallel", "2"]) == 0
    assert orch.main([*base, "status"]) == 0
    out = capsys.readouterr().out
    assert "task-1" in out and "done=1" in out

    worktree = harness.root / "worktrees" / "task-1"
    assert worktree.exists()
    assert orch.main([*base, "clean"]) == 0
    assert not worktree.exists()
    assert "removed 1 worktree(s)" in capsys.readouterr().out
    assert "agent/task-1" in sh(harness.repo, "git", "branch", "--list")

    assert orch.main([*base, "tasks", "retry", "task-1"]) == 0
    assert orch.main([*base, "tasks", "list", "--state", "queued"]) == 0
    assert "task-1" in capsys.readouterr().out


def test_run_requeues_tasks_left_running(harness: Harness) -> None:
    cfg = harness.config({"code": ["good"], "review": ["approve"]})
    store = orch.Store(cfg.state_path)
    task_id = store.add("interrupted", "code")
    store.update(task_id, state="validating")

    assert (
        orch.main(["--config", str(cfg.path), "--repo", str(harness.repo), "run"]) == 0
    )
    assert store.get(task_id).state == "done"
