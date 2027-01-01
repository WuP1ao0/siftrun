# siftrun verification feature map

This directory is the maintained source for verifying the user-facing behavior of `siftrun-mcp`. Read this index before driving the server, then open the matching feature file for the exact JSON-RPC frames and expected observations.

## Baseline preconditions

- Launch `target/debug/siftrun-mcp` or `target/debug/siftrun-mcp.exe` with `--workspace "$WS"` on a fresh disposable workspace.
- Build once with `cargo build -p siftrun-mcp`. Run the doctor check in [../SKILL.md](../SKILL.md) before a feature run.
- Confirm `bash scripts/arch_lint.sh` and `sha256sum -c .siftrun-eval.sha256` pass before using a checkout as evidence.
- Keep one fresh workspace per run and keep evidence outside `$WS`.
- Initialize the MCP session with `initialize` and `notifications/initialized` before any `tools/call`.
- Never drive a server started by another run. Never kill by process name.

## Driving conventions

- Send one compact JSON-RPC 2.0 object per line on stdin. Read one line from stdout per request.
- Use numeric request IDs in increasing order. The server returns `request_id` as `rpc_` followed by the numeric id, for example `rpc_3` in the envelope.
- Parse `result.content[0].text` as JSON for every `tools/call` response.
- Set `EXP_ID` to `data.exp_id` from `exp_submit` before sending requests that contain `"exp_id": "$EXP_ID"`.
- Treat `wait_secs` values at or below 45 as the safe bounded wait. Values above 60 are rejected with `INVALID_INPUT`.
- Enable `workspace_status` `include_runtime_env: true` only when you need the Python and PyTorch snapshot.
- Treat every frame and flag as literal. Keep `cwd_rel`, `target`, and `name` values unchanged except when a feature says to vary them.

## Proof and skip reporting

- Capture the action frame, the response frame, and the persisted state.
- Confirm every response envelope is at most 4096 UTF-8 bytes and has `envelope_version: 1`.
- Confirm stdout is pure JSON-RPC with zero stray bytes. Keep server diagnostics on stderr.
- Check `.siftrun/state.sqlite3` rows and `.siftrun/artifacts/<exp_id>.raw.log` for side effects.
- Record the feature ID, workspace path, and server flags with each proof artifact.
- Report an unmet precondition with the attempted command and the missing dependency. Do not mark a feature verified through a different path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph. It then uses exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with siftrun-mcp stdio` starts with `Preconditions:` and pairs each action with an exact frame and observable result.
4. `Gotchas` lists traps that can waste or invalidate a run.

## Features

- [Workspace status and runtime env](./workspace-status-and-runtime-env.md) covers health, schema versions, recent runs, counts, auditor state, and the optional cached runtime snapshot.
- [Experiment submit and bounded wait](./exp-submit-and-bounded-wait.md) covers local runs, argv validation, idempotency, pre-run audit fields, inline summaries, and bounded waits.
- [Experiment control and process tree](./exp-control-and-process-tree.md) covers status long polls, cancel, retry, orphan recovery, and child process tree cleanup.
- [Log distillation and metrics](./log-distillation-and-metrics.md) covers summary, search, tail, metrics, cursor paging, compression stats, and raw artifacts.
- [ManuSift static audit](./manusift-static-audit.md) covers auditor selection, the worker entry protocol, verdicts, audit summary omission, and degraded fallback.
