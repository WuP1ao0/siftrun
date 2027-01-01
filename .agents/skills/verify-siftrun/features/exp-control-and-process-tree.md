# Experiment control and process tree

`exp_control` reports experiment status with bounded long polling, cancels active runs with their child process tree, retries retryable runs as new experiments, and recovers stale running rows as orphaned.

## Sub-features

- `control-status` returns `previous_status`, `current_status`, `exit_code`, and optional inline summary. `wait_secs` bounds the poll on active runs.
- `control-cancel` stops a queued or running experiment, terminates its process tree, and returns `current_status: "cancelled"`.
- `control-retry` creates a new experiment from a `failed`, `cancelled`, `orphaned`, or `timed_out` experiment with `attempt_number` incremented and `parent_exp_id` set.
- `control-recover-orphans` marks stale running rows as `orphaned` and returns their IDs in `recovered_exp_ids`.
- `control-process-tree` terminates the full local child tree on cancel and timeout. On Unix it signals the process group with `TERM` then `KILL`. On Windows it runs `taskkill` with `/PID`, `/T`, and `/F` on the root process ID.

## How to get to it (user POV)

- Call the MCP tool `exp_control` with `action: "status"` and `exp_id` to inspect or wait for a run.
- Call `exp_control` with `action: "cancel"`, `exp_id`, and optional `reason` to stop a run.
- Call `exp_control` with `action: "retry"` and `exp_id` to start a new attempt.
- Call `exp_control` with `action: "recover_orphans"` and optional `exp_id` to mark stale running rows orphaned.

## Driving it with siftrun-mcp stdio

Preconditions:

- The server is running on a fresh workspace `$WS` with `--workspace "$WS"`.
- The MCP session has completed `initialize` and `notifications/initialized`.
- `EXP_ID` is the `data.exp_id` value from a preceding `exp_submit` response.
- `python` is on `PATH`. Use `python3` when needed.

- **Status of a completed run.** Submit a short command with `wait_secs: 0`, then send this frame with `wait_secs: 30`. The response has `data.action: "status"`, `data.exp_id`, `data.previous_status`, `data.current_status: "succeeded"`, `data.exit_code: 0`, and `data.summary`. `data.audit_summary` is present when the experiment has an audit record. `data.summary.compression.raw_bytes` is greater than 0.

```json
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"status","exp_id":"$EXP_ID","wait_secs":30}}}
```

- **Cancel a running process tree.** Submit a Python command that starts a sleeping child process, writes the child PID to `child.pid` in the workspace, prints `PARENT_READY`, and sleeps for 60 seconds:

```json
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_tree","command":["python","-c","import pathlib, subprocess, sys, time; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); pathlib.Path('child.pid').write_text(str(child.pid)); print('PARENT_READY', flush=True); time.sleep(60)"],"cwd_rel":".","target":{"kind":"local"},"timeout_secs":120,"run_audit":false,"wait_secs":0}}}
```

Wait until `child.pid` exists and the status is `running`. Then send the cancel frame:

```json
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"cancel","exp_id":"$EXP_ID","reason":"verify_process_tree"}}}
```

The response has `data.action: "cancel"`, `data.previous_status: "running"`, `data.current_status: "cancelled"`, and an inline `data.summary`. The `experiments` row has `status: "cancelled"` and an event with reason `verify_process_tree`. Read the PID from `$WS/child.pid` and confirm that process no longer exists. On Unix run `kill -0 "$CHILD_PID"` and expect a non-zero exit. On Windows run `tasklist /FI "PID eq $CHILD_PID"` and expect no matching task.

- **Retry a cancelled or failed run.** Send this frame on the cancelled experiment. The response has `data.action: "retry"`, `data.exp_id` equal to the original ID, `data.new_exp_id` with a different ID, `data.previous_status: "cancelled"`, and `data.current_status` equal to the new attempt status. With `wait_secs: 30` the new attempt reaches a terminal state or returns `running` after the bound. Query `experiments` for `new_exp_id` and confirm `attempt_number` is 2 and `parent_exp_id` is the original `exp_id`.

```json
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"retry","exp_id":"$EXP_ID","wait_secs":30}}}
```

- **Retry a terminal success is rejected.** Send `action: "retry"` on a succeeded experiment. The response has `result.isError: true` and `error.code: "INVALID_STATE_TRANSITION"`.

- **Cancel a terminal run is rejected.** Send `action: "cancel"` on a succeeded experiment. The response has `result.isError: true` and `error.code: "INVALID_STATE_TRANSITION"`.

- **Orphan recovery.** The server runs startup orphan recovery before it serves requests. To observe it, start a run, kill only that server process, then start a new server on the same `$WS`. Stderr prints `siftrun-mcp recovered 1 stale running experiment(s) as orphaned`. The new server serves `workspace_status` with `status: "degraded"` and `data.counts.orphaned: 1`. That stale row is already orphaned, so `recover_orphans` returns `recovered_exp_ids: []`. A running row that is not tracked by the live server is marked when present. Calling `recover_orphans` with an actively tracked `exp_id` returns `INVALID_STATE_TRANSITION`.

```json
{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"recover_orphans"}}}
```

- **Proof.** Save the submit, status, cancel, and retry frames with responses under `$EVIDENCE_DIR`. Confirm `experiment_events` rows record the status transitions, `.siftrun/state.sqlite3` records the final status, and the descendant PID from `child.pid` is gone after cancel.

## Gotchas

- The server clamps `wait_secs` to 45 seconds even though the schema accepts up to 60. Values above 60 return `INVALID_INPUT`. `cancel` ignores positive waits and returns immediately.
- The status action requires a valid `exp_id`. Unknown IDs return `NOT_FOUND`. IDs with path separators or `..` return `PATH_TRAVERSAL_DENIED`.
- Retry is allowed only for `failed`, `cancelled`, `orphaned`, and `timed_out` runs. Retrying a `queued`, `running`, or `succeeded` run returns `INVALID_STATE_TRANSITION`.
- A retried run creates a new experiment ID. Subsequent status, log, and artifact checks must use `data.new_exp_id`, not the original `EXP_ID`.
- On Unix the child process tree is cleaned through the process group. A child that moves to a new session or process group can escape that cleanup. On Windows `taskkill` with `/T` kills the process and its descendants rooted at the spawned process ID.
- Startup orphan recovery marks every `running` row in the workspace as `orphaned` because no in-memory task from a dead server can still be tracked. This happens before the server accepts requests and logs to stderr only.
- In-progress `exp_control(action="status", wait_secs > 0)` polls on an active run omit `audit_summary`, while `wait_secs == 0` polls and terminal status responses retain it when an audit record exists. Do not require `audit_summary` on a non-terminal long poll.
- `recover_orphans` with an `exp_id` that the current server is actively tracking returns `INVALID_STATE_TRANSITION`. Use it only for stale rows, not live tasks.
