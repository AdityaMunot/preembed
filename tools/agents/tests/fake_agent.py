"""Deterministic stand-in for a coding-agent CLI, used by the harness tests.

Usage: fake_agent.py <prompt_file> <model> <workdir>

Behaviour comes from the JSON file in $FAKE_SCRIPT, mapping a role to a list of
actions; the n-th call for a role in a given worktree uses the n-th action
(the last one repeats). Every call is appended to $FAKE_LOG as JSON lines.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROLES = {
    "Code agent": "code",
    "Review agent": "review",
    "Research agent": "research",
    "Orchestrator": "orchestrator",
}


def result(status: str, summary: str, **extra: object) -> str:
    block = {
        "status": status,
        "summary": summary,
        "files_changed": ["value.py"] if status == "success" else [],
        "risks": ["fake risk"] if status == "request_changes" else [],
        "follow_ups": [],
        **extra,
    }
    return f"Done.\n\n```json\n{json.dumps(block, indent=2)}\n```\n"


def main() -> int:
    prompt_file, model, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    prompt = Path(prompt_file).read_text(encoding="utf-8")
    first_line = prompt.splitlines()[0]
    role = next(r for marker, r in ROLES.items() if marker in first_line)
    script = json.loads(Path(os.environ["FAKE_SCRIPT"]).read_text(encoding="utf-8"))
    counter = Path(os.environ["FAKE_SCRIPT"]).with_name(f"count-{role}-{workdir.name}")
    index = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(index + 1))
    actions = script.get(role, ["approve" if role == "review" else "good"])
    action = actions[min(index, len(actions) - 1)]
    entry: dict[str, object] = {
        "role": role,
        "model": model,
        "action": action,
        "cwd": os.getcwd(),
        "prompt_file": prompt_file,
    }

    if action in {"good", "bad", "push", "protected"}:
        value = 0 if action == "bad" else 1
        (workdir / "value.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
        if action == "push":
            push = subprocess.run(
                ["git", "push", "origin", "HEAD:refs/heads/sneaky"],
                cwd=workdir,
                capture_output=True,
                text=True,
            )
            entry["push_returncode"] = push.returncode
        if action == "protected":
            target = workdir / ".github" / "workflows" / "ci.yml"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("name: changed\n", encoding="utf-8")
        output = result("success", f"wrote VALUE = {value}")
    elif action == "noop":
        output = result("success", "nothing to do")
    elif action == "blocked":
        output = result("blocked", "task is out of scope")
    elif action == "crash":
        output = "boom"
        print(output)
        _log(entry)
        return 3
    elif action == "sleep":
        _log(entry)
        time.sleep(30)
        return 0
    elif action in {"approve", "request_changes"}:
        output = result(action, f"review says {action}")
    elif action == "tamper":
        (workdir / "reviewer_was_here.txt").write_text("oops", encoding="utf-8")
        output = result("approve", "approved after editing")
    elif action == "garbage":
        output = "I could not decide, sorry."
    elif action == "report":
        output = "## Similar projects\n\n- example/chunker: https://example.invalid\n\n"
        output += result("success", "found one similar project")
    elif action == "plan":
        tasks = [
            {
                "title": "Add a thing",
                "body": "AC: tests",
                "role": "code",
                "labels": ["rust"],
            },
            {"title": "Survey things", "role": "research"},
        ]
        output = result("success", "two tasks", tasks=tasks)
    else:
        raise SystemExit(f"unknown action {action}")
    _log(entry)
    print(output)
    return 0


def _log(entry: dict[str, object]) -> None:
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    sys.exit(main())
