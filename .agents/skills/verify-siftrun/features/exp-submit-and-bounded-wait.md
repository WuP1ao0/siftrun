# Experiment submit and bounded wait

`exp_submit` starts a local or SSH experiment from an argv array, applies optional pre-run audit and idempotency, and waits up to a bounded number of seconds for a terminal result.

## Sub-features

- `submit-local` starts a command with `kind: "local"`, optional `cwd_rel`, `env`, and `timeout_secs`.
- `submit-argv` runs `command` as an argv array without a shell. The first element must be non-empty.
- `submit-idempotency` reuses an existing run for the same `idempotency_key` and returns `deduplicated: true`.
- `submit-audit` runs the configured pre-run auditor by default, returns `audit_summary`, and omits an unchanged repeated audit summary.
- `submit-bounded-wait` uses `wait_secs` in `0..=60` with a safe bound of 45 seconds and returns an inline summary when the run finishes during the wait.
- `submit-status` returns `queued`, `running`, `succeeded`, `failed`, `cancelled`, `orphaned`, or `timed_out`, plus `exit_code` and `next_hint`.

## How to get to it (user POV)

- Call the MCP tool `exp_submit` with a run `name`, a `command` argv array, and optional `cwd_rel`, `env`, `target`, `timeout_secs`, `run_audit`, `idempotency_key`, and `wait_secs`.
- Set `target` to `{"kind":"local"}` for local runs or `{"kind":"ssh","profile":"gpu0"}` for the `gpu0` SSH profile declared in `siftrun.toml`.
- Set `wait_secs` to `0` for an immediate submission, or to at most `45` for a bounded wait with an inline summary.

## Driving it with siftrun-mcp stdio

Preconditions:

- The server is running on a fresh workspace `$WS` with `--workspace "$WS"`.
- `python` is on `PATH`. Use `python3` in `command[0]` when that is the binary on the system.
- The MCP session has completed `initialize` and `notifications/initialized`.

- **Submit and finish in one bounded wait.** Send this frame. The request emits carriage-return progress noise, metrics `loss=0.412` and `acc=89.5`, and the marker `SMOKE_FTS_MARKER`. With `run_audit: false` the envelope is `status: "ok"`. `data.exp_id` starts with `exp_`. `data.status` is `"succeeded"`, `data.exit_code` is `0`, `data.deduplicated` is `false`, `data.summary.compression.raw_bytes` is greater than 0, `data.summary.artifact_ref` is `.siftrun/artifacts/<exp_id>.raw.log`, and `data.summary.metrics` includes `loss: 0.412` and `acc: 89.5`. `data.next_hint` states that the run completed and includes an inline summary.

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_train","command":["python","-c","import sys; sys.stdout.write('\\x1b[33mEpoch 1/1: 50%|#####     | 50/100\\x1b[0m\\r\\x1b[32mEpoch 1/1: 100%|##########| 100/100\\x1b[0m\\nstep=100 epoch=1 loss=0.412 acc=89.5%\\nSMOKE_FTS_MARKER training_done\\n'); sys.stdout.flush()"],"cwd_rel":".","target":{"kind":"local"},"timeout_secs":30,"run_audit":false,"idempotency_key":"verify_smoke_001","wait_secs":35}}}
```

- **Idempotency dedup.** Send the same frame again with a new request id. The response returns the same `data.exp_id`, sets `data.deduplicated: true`, and does not start a second process. Confirm `experiments` has one row for that `idempotency_key`.

```json
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_train","command":["python","-c","print('never rerun')"],"target":{"kind":"local"},"run_audit":false,"idempotency_key":"verify_smoke_001","wait_secs":0}}}
```

- **Immediate submit without wait.** Send a command that sleeps for 5 seconds with `wait_secs: 0`. The response returns `data.status: "queued"` or `"running"`, no `data.summary`, and `data.next_hint` tells you to poll with `exp_control` or inspect with `log_and_metrics`. Later calls to `exp_control(action=status, wait_secs=30)` reach `"succeeded"`.

```json
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_wait","command":["python","-c","import time; time.sleep(2); print('waited ok')"],"target":{"kind":"local"},"timeout_secs":30,"run_audit":false,"wait_secs":0}}}
```

- **Bounded wait on a slow run.** Submit a command that sleeps longer than the wait with `wait_secs: 1`. The response returns `data.status: "running"`, no `data.summary`, and `data.next_hint` containing `still running`. The response arrives after about 1 second. Confirm `truncated` and `truncation_meta` are consistent when fields are trimmed.

```json
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_slow","command":["python","-c","import time; time.sleep(4); print('slow done')"],"target":{"kind":"local"},"timeout_secs":30,"run_audit":false,"wait_secs":1}}}
```

- **Rejected wait bound.** Send `wait_secs: 61`. The response has `result.isError: true` and envelope `status: "error"` with `error.code: "INVALID_INPUT"`. No experiment row is created.

```json
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_bad_wait","command":["python","-c","print('bad')"],"target":{"kind":"local"},"wait_secs":61}}}
```

- **Empty argv rejected.** Send `command: []`. The response returns `INVALID_INPUT`. Send an `env` entry with a key containing `=` and confirm `INVALID_INPUT`.

- **Non-zero exit.** Submit `["python","-c","import sys; sys.exit(3)"]` with `wait_secs: 30` and `run_audit: false`. The response returns `data.status: "failed"` and `data.exit_code: 3`. The persisted `experiments` row has `status: "failed"` and `exit_code: 3`.

- **Audit default on a file command.** Write a file `train.py` in `$WS` and submit `["python","train.py"]` without `run_audit`. With the default noop auditor, the envelope is `status: "degraded"` and `data.audit_summary.verdict` is `"unavailable"` with `degraded_reason: "no_external_auditor_configured"`. With `require_audit = true`, the same audit state fails with `AUDITOR_UNAVAILABLE`. Configure the ManuSift auditor for real static findings.

- **Proof.** Save the submit frames and response lines under `$EVIDENCE_DIR`. Confirm `.siftrun/state.sqlite3` has the `experiments` row, `experiment_events` transitions, and `log_chunks` and `metrics` rows. Confirm `.siftrun/artifacts/<exp_id>.raw.log` contains the raw output.

## Gotchas

- `command` is an argv array, not a shell string. Pipes, redirections, and `&&` do not work unless you explicitly pass a shell program as `command[0]`.
- `wait_secs: 0` returns before the run finishes and never includes an inline summary. Use `exp_control(action=status, wait_secs=30)` or resubmit with a bounded wait.
- `wait_secs` accepts `0..=60`, but the server caps the actual wait at 45 seconds. Values `46..=60` return after at most 45 seconds. Values above 60 return `INVALID_INPUT`.
- When `run_audit` is omitted, `require_audit` is false, and the command is an inline probe such as `python -c`, `node -e`, `bash -c`, `pwsh -Command`, or `cmd /C`, the server skips the audit. Pass `"run_audit": true` to force it.
- With the default noop auditor, a forced audit returns `verdict: "unavailable"` and sets the envelope status to `"degraded"`. It is not an execution failure unless `require_audit = true`.
- The envelope is capped at 4096 bytes. The server trims the inline summary first, then audit findings, then `next_hint`. A terminal response can set `truncated: true` and `truncation_meta.omitted_items > 0` while still carrying the core status and exit code.
- `cwd_rel` must resolve inside the workspace. Absolute paths and `..` traversal are rejected with `PATH_TRAVERSAL_DENIED` or `INVALID_INPUT`. `env` allows at most 32 entries and each key plus value is at most 1024 bytes.
- `idempotency_key` must be non-empty, at most 128 characters, and free of control characters. Reusing a key returns the original experiment even if the new command differs.
