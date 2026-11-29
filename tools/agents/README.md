# preembed agent harness

A thin, stdlib-only orchestrator that runs a small team of coding agents on this
repository. It owns the deterministic parts (task queue, isolated worktrees,
model routing, validation gates, review verdicts, state) and delegates the actual
agent work to an existing coding-agent CLI such as GitHub Copilot CLI or Claude
Code. It lives in `tools/` and is not part of the `preembed` wheel.

## Architecture

```text
                       tasks add / import-issues / plan
                                     |
                                     v
 +-----------------------------------------------------------------------+
 | orchestrator.py  (Main agent: queue + routing + gates + state machine) |
 |   state.sqlite   agents.toml   runs/<task>/ (prompts, logs)           |
 +-----------------------------------------------------------------------+
        | ThreadPoolExecutor (max_parallel)                  |
        v                                                    v
  code task                                           research task
  git worktree add -b agent/<task> <base>             detached read-only worktree
        |                                                    |
        v                                                    v
  Code agent (writable runtime)  <-------+            Research agent (read-only)
        | orchestrator commits            |                  |
        v                                 | feedback         v
  gates: ruff, ruff format, mypy,  --fail-+            reports/<task>.md
         pytest, cargo test, clippy       |
        | pass                            |
        v                                 |
  Review agent (read-only, other model) --+ request_changes
        | approve            | blocked / unparseable / tampered
        v                    v
       done             needs_human
        |
        +-- only with `run --open-pr`: git push + gh pr create --draft
```

State machine: `queued -> running -> validating -> review -> done | needs_human | failed`.
Gate failures and reviewer change requests loop back to `running` with the failure
output in the prompt, up to `limits.max_attempts`.

| Role | Default runtime/model | Access | Output |
| --- | --- | --- | --- |
| orchestrator (`plan`) | copilot / claude-sonnet-5 | read-only | JSON task list, queued |
| research | copilot / gpt-5.6-sol | read-only | `reports/<task>.md` |
| code | copilot / claude-sonnet-5 | writes its own worktree | commits on `agent/<task>` |
| review | copilot / gpt-5.3-codex | read-only | approve / request_changes / blocked |

Every agent ends its answer with a fenced JSON block
(`status`, `summary`, `files_changed`, `risks`, `follow_ups`), which the
orchestrator parses. Role prompts are in [`prompts/`](prompts).

## Setup

Requirements: Python 3.11+ (3.10 needs `pip install tomli`), git, and at least one
agent CLI. Gates use `.venv/bin/python` from the repo root (fallback: the
interpreter running the orchestrator), so set up the dev environment first
(see `CONTRIBUTING.md`) and build the native extension once; its compiled
`python/preembed/*.so` is copied into each worktree.

### GitHub Copilot CLI (default)

```bash
npm install -g @github/copilot   # or see GitHub docs
copilot login
```

The preset runs `copilot -p <prompt> --model <model> --silent --no-ask-user
--allow-all-tools` with `--deny-tool` entries for `git push`, `gh pr`, and (for
read-only roles) `write`. Model availability depends on your Copilot plan; edit
`[roles.*].model` and `[[routing.rules]]` in `agents.toml` accordingly.

### Claude Code

```bash
npm install -g @anthropic-ai/claude-code && claude   # log in once
```

Set `runtime = "claude"` on a role (or per task with `--runtime claude`). The preset
uses `claude -p ... --permission-mode acceptEdits` (writable) or `plan` (read-only).

### Codex, OpenHands, others

Presets are included in `agents.toml` but commented out because their flags were
not verified locally. Any CLI works if it accepts a prompt non-interactively,
edits files in its working directory, and prints the JSON result block. Template
placeholders: `{prompt}`, `{prompt_file}`, `{model}`, `{workdir}`, `{repo}`.

## Usage

```bash
# Queue work
python tools/agents/orchestrator.py tasks add "Fix X" --role code --body "Details and acceptance criteria"
python tools/agents/orchestrator.py tasks add "Speed up dedupe" --role code --label rust   # routed to the strong model
python tools/agents/orchestrator.py tasks add "Find similar projects on GitHub" --role research
python tools/agents/orchestrator.py tasks add "Fix Y" --model gpt-6-astra
python tools/agents/orchestrator.py tasks import-issues --label agent      # needs gh auth
python tools/agents/orchestrator.py plan "Improve chunking for Markdown tables" --dry-run

# Process the queue
python tools/agents/orchestrator.py run --max-parallel 2       # until the queue is empty
python tools/agents/orchestrator.py run --once                  # one batch
python tools/agents/orchestrator.py run --poll 60               # keep watching the queue
python tools/agents/orchestrator.py run --open-pr               # explicit opt-in: push + draft PR

# Inspect and tidy up
python tools/agents/orchestrator.py status
python tools/agents/orchestrator.py tasks show task-3           # fields + event log
python tools/agents/orchestrator.py tasks retry task-3
python tools/agents/orchestrator.py clean [--include-needs-human] [--delete-branches]
```

Review a finished code task with `git log -p main..agent/task-3` or open the
worktree in `../preembed-agent-worktrees/task-3`, then merge or open a PR yourself.
Prompts and full agent/gate logs are in `tools/agents/runs/<task>/`.

## Configuration (`agents.toml`)

- `[runtime.<name>]`: `command`, optional `readonly_command`, optional `env`.
- `[roles.<role>]`: `runtime`, `model`, `writable`, `prompt`, `timeout` (seconds).
- `[[routing.rules]]`: `role`, `labels` (any match), `title_regex`, then `model`
  and/or `runtime`. First match wins; `tasks add --model/--runtime` overrides
  rules for the task's own role, never for the reviewer.
- `[gates]`: ordered `[[gates.steps]]` (`name`, `cmd`, `timeout`), `python`, `env`.
- `[limits]`: `max_parallel`, `max_attempts`, `budget_seconds` and
  `max_agent_calls` per task, `protected_paths`, prompt size limits.
- `[paths]`, `[git]` (`base_ref`, `commit_trailer`, `copy_from_repo`), `[github]`.

## Safety model

- **Isolation:** each code task gets its own git worktree and `agent/<task>`
  branch outside the repo (`../<repo>-agent-worktrees/`); the main checkout and
  `main` are never modified, so parallel writers cannot conflict.
- **No push by default:** agent and gate processes run with injected git config
  that rewrites every push URL to an invalid one. The orchestrator itself pushes
  and opens a **draft** PR only with `run --open-pr`.
- **Gates:** all configured checks must pass before review.
- **Read-only reviewer and researcher:** they run with read-only runtime flags,
  and the orchestrator snapshots the worktree before and after. Any change is
  reverted and the task goes to `needs_human`.
- **Protected paths:** diffs touching `limits.protected_paths` (CI workflows, this
  harness, `pyproject.toml`, `LICENSE`) always stop at `needs_human`.
- **Budgets:** per-call timeouts kill the agent's whole process group; each task
  has a wall-clock and agent-call budget.
- **Human approval:** `done` means "gates passed and the reviewer approved". A
  human still reviews and merges every branch.

These guards are defence in depth, not a sandbox: an agent with shell access can
still reach the network or undo environment settings. For untrusted workloads,
run the orchestrator inside a container or VM.

## Tests

```bash
python -m pytest tools/agents/tests -q
```

The tests use a fake runtime (`tests/fake_agent.py`) and a fake `gh`, plus a
temporary git repository with a local bare remote. They need no network or LLM.
