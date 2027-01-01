---
name: verify-siftrun
description: Verify the siftrun-mcp server over JSON-RPC stdio. Use to launch, check, and drive workspace_status, exp_submit, exp_control, and log_and_metrics on a disposable workspace.
---

# Verify siftrun-mcp

`siftrun-mcp` is a stdio MCP server. It runs experiments, cleans up process trees, distills logs, extracts metrics, and runs optional ManuSift static audits under a 4096 byte response envelope. Read [features/README.md](features/README.md) for the five feature recipes, then use this file to launch the server, check the checkout, drive the four tools, collect proof, and clean up.

## Launch

Build the server binary once from the repository root:

```bash
cargo build -p siftrun-mcp
```

For an optimized binary, run `cargo build --release -p siftrun-mcp`. The debug binary is `target/debug/siftrun-mcp`, or `target/debug/siftrun-mcp.exe` on Windows. The release binary is `target/release/siftrun-mcp`, or `target/release/siftrun-mcp.exe` on Windows.

Create one disposable workspace per verification run. When `siftrun.toml` is absent, the server uses built-in in-memory defaults and does not write `siftrun.toml` to disk. It creates `.siftrun/`, writes SQLite state to `.siftrun/state.sqlite3`, and writes raw logs to `.siftrun/artifacts/<exp_id>.raw.log`.

```bash
WS="$(mktemp -d)"
EVIDENCE_DIR="${TMPDIR:-/tmp}/siftrun-verify-evidence"
mkdir -p "$EVIDENCE_DIR"
```

Start the server with the exact workspace flag:

```bash
target/debug/siftrun-mcp --workspace "$WS" > "$EVIDENCE_DIR/stdout.jsonl" 2> "$EVIDENCE_DIR/stderr.log" &
PID=$!
```

On Windows, use `target/debug/siftrun-mcp.exe`. Other real options from `crates/siftrun-mcp/src/cli.rs`:

- `-w, --workspace <PATH>` sets the workspace root. Env fallback: `SIFTRUN_WORKSPACE`. Default: current directory.
- `-c, --config <PATH>` sets a versioned `siftrun.toml`. Env fallback: `SIFTRUN_CONFIG`.
- `--auditor-kind <noop|manusift>` selects the pre-run auditor. Env fallback: `SIFTRUN_AUDITOR_KIND`. Default: `noop`, or `manusift` when `--auditor-bin` or `--auditor-dir` is set.
- `--auditor-bin <PATH>` overrides the ManuSift executable. Env fallback: `SIFTRUN_AUDITOR_BIN`.
- `--auditor-dir <PATH>` sets the ManuSift repository directory. Env fallback: `SIFTRUN_AUDITOR_DIR`.
- `-h, --help` and `-V, --version` print to stderr and exit. Inline forms such as `--workspace=/path` are accepted.

To enable the ManuSift auditor, add both real flags:

```bash
target/debug/siftrun-mcp --workspace "$WS" --auditor-kind manusift --auditor-dir "$MANUSIFT_DIR"
```

Readiness means the server answers MCP requests, not only that the PID exists. Write one JSON object per line to stdin and read one line from stdout for each request. Confirm readiness with `initialize`, `notifications/initialized`, and `workspace_status`:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"verify-siftrun","version":"0.1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":5,"include_runtime_env":true}}}
```

The `initialize` response has `result.serverInfo.name` equal to `"siftrun-mcp"` and a `tools` capability. `notifications/initialized` has no response. The `workspace_status` response has a JSON-RPC `result.content[0].text` string that parses as an envelope with `envelope_version: 1`, `tool: "workspace_status"`, `request_id: "rpc_3"`, and `data.sqlite_schema_version: 1`. The server is ready when that envelope returns.

Teardown closes stdin first, waits briefly for exit, and terminates only the spawned PID when it is still alive. Never kill by process name.

## Doctor

Run this read-only check whenever a checkout or server looks wrong. It verifies the binary, architecture lint, eval lock digests, and a healthy `workspace_status` response on a fresh scratch workspace.

```bash
BIN="target/debug/siftrun-mcp"
[ -f "$BIN" ] || BIN="target/debug/siftrun-mcp.exe"
[ -f "$BIN" ] || { echo "missing siftrun-mcp binary"; exit 1; }
bash scripts/arch_lint.sh
sha256sum -c .siftrun-eval.sha256
WS="$(mktemp -d)"
"$BIN" --workspace "$WS" 2> "$WS/doctor.stderr" <<'JSONL' > "$WS/doctor.stdout"
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"verify-siftrun-doctor","version":"0.1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":5,"include_runtime_env":true}}}
JSONL
PYTHON_BIN=$(command -v python3 || command -v python)
"$PYTHON_BIN" - "$WS/doctor.stdout" <<'PY'
import json
import sys
from pathlib import Path

lines = [ln for ln in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(lines) == 2, lines
frames = [json.loads(ln) for ln in lines]
assert all(frame.get("jsonrpc") == "2.0" for frame in frames)
assert frames[0]["result"]["serverInfo"]["name"] == "siftrun-mcp"
text = frames[1]["result"]["content"][0]["text"]
assert len(text.encode("utf-8")) <= 4096
envelope = json.loads(text)
assert envelope["status"] == "ok", envelope
assert envelope["data"]["sqlite_schema_version"] == 1, envelope
assert envelope["data"]["config_version"] == 1, envelope
print("doctor ok", envelope["data"]["workspace_id"], envelope["data"]["sqlite_schema_version"])
PY
rm -rf "$WS"
```

Expected results:

- `bash scripts/arch_lint.sh` exits 0, prints `[PASS]` for all 14 rules, and ends with `arch_lint passed: all 14 rules (SR001-SR014) 14/14 green`.
- `sha256sum -c .siftrun-eval.sha256` exits 0 and prints `OK` for all 15 locked files.
- The JSON-RPC check prints `doctor ok default 1`, where `default` is the default workspace ID and `1` is the SQLite schema version.
- `workspace_status` returns envelope `status: "ok"` on a clean workspace. It returns `status: "degraded"` when `counts.orphaned > 0` or when `require_audit` is true and the configured auditor is unavailable.

On Windows, run the scripts through Git Bash with cargo on `PATH`:

```bash
"C:/Program Files/Git/bin/bash.exe" -c 'export PATH="$HOME/.cargo/bin:$PATH"; bash scripts/arch_lint.sh && sha256sum -c .siftrun-eval.sha256'
```

## Drive

Send every request as one compact JSON-RPC 2.0 line on stdin. The server writes one JSON-RPC line on stdout per request. Tool responses wrap the bounded envelope in `result.content[0].text` as a JSON string and set `result.isError` when the envelope status is `error`.

All four tools use `tools/call`:

### workspace_status

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":5,"include_runtime_env":true}}}
```

Check `data.workspace_id`, `data.sqlite_schema_version: 1`, `data.config_version: 1`, `data.counts`, `data.auditor`, and `data.recent_experiments`. With `include_runtime_env: true`, check `data.runtime_env`. Its fields are `python_version`, `torch_version`, `cuda_available`, `gpu_name`, `gpu_vram_mb`, `bf16_supported`, `triton_available`, and `probe_error`. The probe runs once per server process with a 5 second timeout and caches the result. With `include_runtime_env` omitted or false, `data.runtime_env` is absent.

### exp_submit

This request submits a local command, waits up to 35 seconds, and returns an inline summary if it finishes:

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_train","command":["python","-c","import sys; sys.stdout.write('\\x1b[33mEpoch 1/1: 50%|#####     | 50/100\\x1b[0m\\r\\x1b[32mEpoch 1/1: 100%|##########| 100/100\\x1b[0m\\nstep=100 epoch=1 loss=0.412 acc=89.5%\\nSMOKE_FTS_MARKER training_done\\n'); sys.stdout.flush()"],"cwd_rel":".","target":{"kind":"local"},"timeout_secs":30,"run_audit":false,"idempotency_key":"verify_smoke_001","wait_secs":35}}}
```

Use `python3` instead of `python` when that is the Python binary on `PATH`. On success, read `data.exp_id`. The response has `data.status: "succeeded"`, `data.exit_code: 0`, `data.summary.artifact_ref` equal to `.siftrun/artifacts/<exp_id>.raw.log`, `data.summary.compression.raw_bytes > 0`, and `data.summary.metrics` containing `loss` with `value_f64: 0.412` and `acc` with `value_f64: 89.5`. `wait_secs` accepts `0..=60`. Use `wait_secs: 0` through `wait_secs: 45` for bounded waits. The server clamps any requested wait to `SAFE_RPC_WAIT_SECS` (45) and rejects values above 60 with `INVALID_INPUT`.

Set `EXP_ID` to the returned `data.exp_id` string for the next requests. Replace `$EXP_ID` in the frames below with that exact value before sending.

### exp_control

Status check with a bounded long poll:

```json
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"status","exp_id":"$EXP_ID","wait_secs":30}}}
```

The response has `data.action: "status"`, `data.previous_status`, `data.current_status`, and `data.exit_code`. When the run reaches a terminal state during the wait, the response also includes a bounded inline `data.summary` and, when an audit record exists, a bounded `data.audit_summary`.

Cancel, retry, and orphan recovery:

```json
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"cancel","exp_id":"$EXP_ID","reason":"verify_cleanup"}}}
{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"retry","exp_id":"$EXP_ID","wait_secs":30}}}
{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"exp_control","arguments":{"action":"recover_orphans"}}}
```

Cancel returns `data.current_status: "cancelled"` with an inline `data.summary`. Retry returns a new `data.new_exp_id` and leaves `data.exp_id` set to the original ID. `recover_orphans` returns `data.recovered_exp_ids` with any stale running IDs marked `orphaned`. `exp_control` accepts the four actions `status`, `cancel`, `retry`, and `recover_orphans`. Only `status` and `retry` use `wait_secs`. The action enum and tool schema reject other values.

### log_and_metrics

Run all four modes. `mode` is one of `summary`, `metrics`, `search`, and `tail`:

```json
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"summary","limit":20}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"search","query":"SMOKE_FTS_MARKER","stream":"stdout","limit":10}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"metrics","metric_names":["loss","acc"],"limit":20}}}
{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"tail","stream":"stdout","limit":20}}}
```

Check each response `data.mode` matches the request. Check `data.compression` has `raw_bytes`, `compacted_bytes`, `compression_ratio`, and `has_fatal_trace`. Check `data.log_lines` entries have `seq`, `stream`, and `text`. Check `data.metrics` entries have `name`, optional `step` and `epoch`, `value_f64` or `special_value`, optional `unit`, and `is_anomaly`. For `mode: "search"`, require a non-empty `query`. For `mode: "tail"`, pass `truncation_meta.next_cursor` back as `cursor` to read the next page. `limit` defaults to 20 and is capped at 100. Values above 100 are clamped to 100. Zero returns `INVALID_INPUT`.

### Error envelope

Error responses carry JSON-RPC `result.isError: true` and an envelope with `status: "error"` and `error` fields `code`, `message`, and `retryable`. The code values are `INVALID_INPUT`, `PATH_TRAVERSAL_DENIED`, `NOT_FOUND`, `INVALID_STATE_TRANSITION`, `STORAGE_FAILURE`, `EXECUTION_FAILURE`, `EXECUTION_TIMEOUT`, `AUDITOR_UNAVAILABLE`, `ENVELOPE_OVERFLOW`, and `INTERNAL_ERROR`. For example, `wait_secs: 61` returns `INVALID_INPUT` before any work starts.

## Evidence

Capture the raw stdout stream, the stderr stream, and parsed snapshots under `$EVIDENCE_DIR`. A run is proof only when all of these checks pass:

- **Pure stdout.** Every non-empty line written to stdout parses as a JSON object with `"jsonrpc": "2.0"`. The captured stdout contains zero stray bytes, banners, or log lines. Server diagnostics belong on stderr, including startup orphan recovery notices.
- **Bounded envelopes.** For each `tools/call` response, parse `result.content[0].text` as JSON with `envelope_version: 1`. The UTF-8 byte length of that text string is at most 4096. When `truncated` is true, `truncation_meta` reports `total_bytes`, `omitted_items`, and optional `next_cursor` or `artifact_ref`.
- **Persisted SQLite rows.** In `.siftrun/state.sqlite3`, query `experiments` for the returned `exp_id` and confirm the final `status` and `exit_code`. Confirm related rows in `experiment_events`, `log_chunks`, `metrics`, and `audit_records` as the feature requires. `schema_migrations` and `PRAGMA user_version` confirm schema version 1. Keep the server stopped or wait for terminal status before reading for stable proof.
- **Raw artifact.** Confirm `.siftrun/artifacts/<exp_id>.raw.log` exists for a command with output and contains the raw stdout and stderr bytes. `data.artifact_ref` in log responses and `data.summary.artifact_ref` in submit responses point to that relative path. The default raw artifact limit is 64 MiB. Truncation appends `[siftrun] raw artifact truncated at 67108864 bytes`. A command with no output may create no raw log file.
- **Release gate report.** Run `bash scripts/rsi_eval.sh --verify-gates --out "$EVIDENCE_DIR/rsi_eval_report.json"`. It writes JSON to stdout and to the `--out` path. Confirm `eval_report_version: 1`, `manifest_verified: true`, `details.tests.failed: 0`, `details.tests.ignored: 0`, `details.tests.stdout_clean: true`, `details.tests.mcp_smoke_passed: true`, `details.log_compaction.max_envelope_bytes` in `1..=4096`, and `gates.gates_passed: true`. Exit code 0 means all gates pass, 1 means a gate failed, and 2 means the eval manifest check failed.
- **Action and state together.** Keep the request frame, the response frame, and the post-run state for each feature. A final status alone does not prove filtering, cursor paging, cancellation, or persistence.

Save proof under `$EVIDENCE_DIR` outside the scratch workspace so workspace cleanup does not remove it.

## Cleanup

Close stdin to request a clean shutdown. Wait for the spawned server PID to exit. If it is still alive after a short wait, terminate only that PID.

```bash
# Close stdin by terminating the local client first, then:
kill -0 "$PID" 2>/dev/null && kill "$PID"
sleep 1
kill -0 "$PID" 2>/dev/null && kill -9 "$PID"
rm -rf "$WS"
```

On Windows PowerShell, stop only the spawned process ID:

```powershell
Stop-Process -Id $PID -Force -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $WS
```

Cleanup rules:

- Kill only the server PID started by this verification run. Never run `pkill siftrun-mcp`, `killall siftrun-mcp`, or `taskkill /IM siftrun-mcp.exe`.
- Remove the scratch workspace directory `$WS` after collecting SQLite and artifact checks you need. If you need persisted rows as later evidence, copy the database or query output to `$EVIDENCE_DIR` first.
- Keep `$EVIDENCE_DIR` and `$EVIDENCE_DIR/rsi_eval_report.json` intact.
- Do not delete `.siftrun` in a real user workspace. Only delete scratch workspaces created for this run.

## Helpers

These repository scripts are the shipped helpers. Run them from the repository root.

```bash
bash scripts/arch_lint.sh
bash scripts/arch_lint.sh --sr011-self-test
bash scripts/arch_lint.sh --sr012-self-test
bash scripts/arch_lint.sh --sr013-self-test
bash scripts/arch_lint.sh --sr014-self-test
bash scripts/rsi_eval.sh --verify-gates
```

- `scripts/arch_lint.sh` runs the architecture rules. It checks SR001 through SR014, prints `[PASS]` for each rule, and ends with `arch_lint passed: all 14 rules (SR001-SR014) 14/14 green`.
- `--sr011-self-test` checks the immutable eval and governance lock. It prints baseline and negative tamper case `[PASS]` lines and exits 0.
- `--sr012-self-test` checks the multi-stream `log_chunks` unique sequence invariant. It prints baseline and negative case `[PASS]` lines and exits 0.
- `--sr013-self-test` checks `InMemoryStore` parity and linear assertion scan invariants. It prints baseline and negative case `[PASS]` lines and exits 0.
- `--sr014-self-test` checks multiword metric prose lead and log level guards. It prints baseline and negative mutation `[PASS]` lines, ends with `sr014 self-test passed: baseline clean + all 6 negative mutation cases rejected`, and exits 0.
- `scripts/rsi_eval.sh --verify-gates --out "$EVIDENCE_DIR/rsi_eval_report.json"` builds the MCP binary, runs workspace tests and the MCP smoke transcript, runs the eval fixtures and recovery scenarios, and exits nonzero when any gate fails.

On Windows, call the same helpers through Git Bash with cargo on `PATH`:

```bash
"C:/Program Files/Git/bin/bash.exe" -c 'export PATH="$HOME/.cargo/bin:$PATH"; bash scripts/arch_lint.sh --sr014-self-test'
```
