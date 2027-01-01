# Workspace status and runtime env

`workspace_status` reports workspace health, frozen schema versions, experiment counts, auditor state, recent runs, and an optional cached Python and PyTorch environment snapshot.

## Sub-features

- `status-health` returns `status: "ok"`, `status: "degraded"`, or `status: "error"` with workspace identity and schema versions.
- `status-counts` reports counts for `queued`, `running`, `succeeded`, `failed`, `cancelled`, `orphaned`, and `timed_out`.
- `status-auditor` reports `auditor_id`, `available`, and `mode: "deterministic_static"`.
- `status-recent` returns recent runs with `recent_limit`, default 5, minimum 1, and maximum 20. Values above 20 are clamped to 20.
- `status-runtime-env` adds `runtime_env` when `include_runtime_env` is true. The server probes Python and PyTorch once per process with a 5 second timeout, caches the snapshot, and returns it on later calls.

## How to get to it (user POV)

- Call the MCP tool `workspace_status` with no arguments.
- Call `workspace_status` with `recent_limit` to change the recent run count.
- Call `workspace_status` with `include_runtime_env: true` to inspect the Python, PyTorch, CUDA, GPU, bf16, and Triton snapshot once.

## Driving it with siftrun-mcp stdio

Preconditions:

- The server is running on a fresh workspace `$WS` with `--workspace "$WS"`.
- The MCP session has completed `initialize` and `notifications/initialized`.
- The workspace has no prior experiments for the baseline call.

- **Baseline health.** Send this frame and parse `result.content[0].text` as JSON. The envelope has `envelope_version: 1`, `tool: "workspace_status"`, `status: "ok"`, `data.workspace_id: "default"`, `data.sqlite_schema_version: 1`, `data.config_version: 1`, `data.counts` with all seven counters at 0, `data.recent_experiments: []`, `data.auditor.auditor_id: "noop"`, `data.auditor.available: false`, and `data.auditor.mode: "deterministic_static"`. `data.runtime_env` is absent.

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_status","arguments":{}}}
```

- **Runtime env snapshot.** Send this frame. `data.runtime_env` is present and at most 4096 bytes with the full envelope. It holds `python_version`, optional `torch_version`, `cuda_available`, `gpu_name`, `gpu_vram_mb`, `bf16_supported`, `triton_available`, and optional `probe_error`. When Python is missing, expect `python_version` to be absent and `probe_error` to start with `spawn_python3_failed:` on Windows or `spawn_python_failed:` on platforms where `python` is tried last, or with `probe_timeout` when the probe exceeds 5 seconds. Call it a second time and confirm the returned `data.runtime_env` is byte-identical to the first, which proves the cache.

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"workspace_status","arguments":{"include_runtime_env":true}}}
```

- **Recent run limit.** Submit two short experiments, then call `workspace_status` with `recent_limit: 1`. `data.recent_experiments` has one item with `exp_id`, `name`, `status`, `exit_code`, and `updated_at_ms`. Send `recent_limit: 0` and confirm the envelope has `status: "error"`, `error.code: "INVALID_INPUT"`, and `result.isError: true`.

```json
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":1}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":0}}}
```

- **Degraded states.** With a ManuSift configuration and `require_audit = true`, launch with `--auditor-kind manusift --auditor-bin /nonexistent/manusift-python`. Call `workspace_status`. The envelope has `status: "degraded"`, `data.auditor.available: false`, and `data.auditor.auditor_id: "manusift"`. A workspace with `counts.orphaned > 0` also returns `status: "degraded"`.

- **Proof.** Save the raw stdout lines under `$EVIDENCE_DIR/status.stdout.jsonl`. Confirm every line parses as JSON-RPC 2.0, each envelope text is at most 4096 bytes, and the baseline response shows schema version 1.

## Gotchas

- The runtime env probe runs only on the first call with `include_runtime_env: true`. Editing the Python environment during the same server process does not refresh the cached snapshot. Restart the server to probe again.
- The probe tries `python` then `python3` on Windows and `python3` then `python` on other systems. A missing Python installation reports `spawn_python3_failed:` on Windows and `spawn_python_failed:` on other systems. It is a degraded field inside an `ok` status response, not a tool error.
- `include_runtime_env: true` can add up to 5 seconds to the first call because of the probe timeout. Later calls return the cache without probing.
- `workspace_status` returns `status: "degraded"` when `require_audit` is true and the configured auditor is unavailable, or when orphaned experiments exist. Do not treat every non-`ok` status as a broken server.
- `recent_limit: 0` is `INVALID_INPUT`. `recent_limit` above 20 is clamped to 20 instead of rejected.
- When the response would exceed 4096 bytes, the server drops recent experiments first and `runtime_env` second. Check `truncated: true` and `truncation_meta.omitted_items` before asserting that a list is complete.
