# ManuSift static audit

The ManuSift auditor runs a deterministic static repository audit before an experiment starts, returns a bounded `AuditSummary`, records every audit in SQLite, and degrades cleanly when the external auditor is unavailable.

## Sub-features

- `audit-select` accepts `--auditor-kind noop|manusift`, `--auditor-bin <path>`, and `--auditor-dir <dir>`, with env and `siftrun.toml` fallbacks.
- `audit-dir-resolve` uses `<dir>/.venv/Scripts/python.exe` on Windows or `<dir>/.venv/bin/python` on Unix when present, with prefix args `-m manusift_runtime.worker_entry`. Otherwise it uses `uv run --directory <dir> --no-sync python -m manusift_runtime.worker_entry`.
- `audit-protocol` writes a temp `request.json` with job `cmd: "repo-audit"`, `params.repo_path`, and `cas_root`, then runs the auditor with `--request <path> --response <path> --event-port 0` and reads the response file.
- `audit-verdict` returns `verdict` in `pass`, `warn`, `fail`, and `unavailable` with `schema_version: 1`, `auditor_id`, `auditor_version`, `findings_total`, `findings`, `degraded_reason`, and `duration_ms`.
- `audit-require` blocks execution with `status: "failed"` and reason `audit_failed` when `require_audit = true` and the verdict is `fail`. It returns `AUDITOR_UNAVAILABLE` when `require_audit = true` and the auditor is unavailable.
- `audit-dedup` omits `audit_summary` for repeated implicit audits with unchanged findings and adds `audit unchanged` to `next_hint`. Explicit `run_audit: true` always returns `audit_summary`. Every audit is still written to `audit_records`.
- `audit-status` reports `auditor_id`, `available`, and `mode: "deterministic_static"` in `workspace_status`.

## How to get to it (user POV)

- Start the server with `--auditor-kind manusift --auditor-dir "$MANUSIFT_DIR"` or with `--auditor-kind manusift --auditor-bin <path>`.
- Configure the same fields in `siftrun.toml` under `[auditor]` as `kind`, `executable`, `dir`, `prefix_args`, and `timeout_ms`, or through `SIFTRUN_AUDITOR_KIND`, `SIFTRUN_AUDITOR_BIN`, and `SIFTRUN_AUDITOR_DIR`.
- Call `exp_submit` with `run_audit: true` or leave `run_audit` omitted on a file command so the pre-run audit runs.
- Call `workspace_status` to inspect `data.auditor` and the envelope status before submitting.
- Set `require_audit = true` in `siftrun.toml` to block runs on `fail` or `unavailable` verdicts.

## Driving it with siftrun-mcp stdio

Preconditions:

- A ManuSift checkout exists at `$MANUSIFT_DIR` and exposes `manusift_runtime.worker_entry` through its `.venv` or through `uv`.
- The workspace `$WS` is fresh and contains at least one `.py` file, for example `train.py`.
- The server is launched with the real flags:

```bash
target/debug/siftrun-mcp --workspace "$WS" --auditor-kind manusift --auditor-dir "$MANUSIFT_DIR"
```

- On Windows use `target/debug/siftrun-mcp.exe`.
- The MCP session has completed `initialize` and `notifications/initialized`.

- **Auditor status.** Send `workspace_status`. Expect `data.auditor.auditor_id: "manusift"`, `data.auditor.available: true`, and `data.auditor.mode: "deterministic_static"`. When the configured executable is missing, expect `data.auditor.available: false`.

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_status","arguments":{"recent_limit":5}}}
```

- **Explicit audit on submit.** Write a clean `train.py` in `$WS`, then submit with `run_audit: true` and `wait_secs: 30`:

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_audit","command":["python","train.py"],"cwd_rel":".","target":{"kind":"local"},"timeout_secs":30,"run_audit":true,"wait_secs":30}}}
```

Expect `data.audit_summary` with `schema_version: 1`, `auditor_id: "manusift"`, `verdict` in `pass`, `warn`, or `fail`, `findings_total`, `findings` with `rule_id`, `severity`, optional `location`, and `summary`, and `duration_ms`. The envelope status is `ok` for `pass` and `warn`, and `degraded` for `fail` when `require_audit` is false. Confirm an `audit_records` row exists for `data.exp_id` with the same verdict and `findings_total`. ManuSift findings depend on the contents of `$WS`, so assert the summary shape and verdict consistency rather than a fixed finding count on arbitrary files.

- **Implicit audit with unchanged findings.** Write a second file command and submit it without `run_audit` and without editing source files between submits. On the second submit, `data.audit_summary` is absent and `data.next_hint` contains `audit unchanged` when findings match the previous emitted signature. The new `exp_id` still has an `audit_records` row and the auditor process may be called again after source edits. Edit `train.py` so the workspace source fingerprint changes and submit again. The changed audit emits a fresh `data.audit_summary` and `data.next_hint` does not contain `audit unchanged`.

- **Explicit audit bypasses omission.** Submit with `run_audit: true` even when findings match the previous audit. The response includes `data.audit_summary` and `data.next_hint` does not claim `audit unchanged`.

- **Findings signature and source edits.** Source fingerprints cover `.py`, `.ipynb`, `requirements*.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`, `environment.yml`, `environment.yaml`, `uv.lock`, `Cargo.toml`, and `package.json`, excluding directories such as `.git`, `.siftrun`, `.venv`, `target`, and `node_modules`. An edit that changes only whitespace can still rerun the auditor while findings stay identical, in which case the signature comparison omits the duplicate `audit_summary`.

- **Degraded missing binary path.** Launch a separate server on a fresh workspace with the missing binary flag:

```bash
target/debug/siftrun-mcp --workspace "$WS" --auditor-kind manusift --auditor-bin /nonexistent/manusift-python
```

Send `workspace_status` and expect `data.auditor.auditor_id: "manusift"` and `data.auditor.available: false`. Submit with `run_audit: true` and `wait_secs: 0`. With `require_audit` false, expect envelope `status: "degraded"` and `data.audit_summary.verdict: "unavailable"` with `degraded_reason: "binary_not_found"`. With `require_audit = true` in `siftrun.toml`, expect `result.isError: true` and envelope `status: "error"` with `error.code: "AUDITOR_UNAVAILABLE"`.

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"exp_submit","arguments":{"name":"verify_missing_auditor","command":["python","train.py"],"target":{"kind":"local"},"run_audit":true,"wait_secs":0}}}
```

- **Config file form.** Write `siftrun.toml` in `$WS` with `config_version = 1`, `workspace_id = "audit_lab"`, `require_audit = false`, and an `[auditor]` table holding `kind = "manusift"`, `dir` set to the absolute path of `$MANUSIFT_DIR`, and `timeout_ms = 12000`. Start the server with `--workspace "$WS" --config siftrun.toml`. Confirm `workspace_status` reports `data.auditor.auditor_id: "manusift"`.

- **Proof.** Save the workspace status and submit response frames under `$EVIDENCE_DIR`. Query `audit_records` for each `exp_id` and confirm `auditor_id`, `verdict`, `findings_total`, and `summary_json`. Confirm the second unchanged submit has no `audit_summary` in its response frame and has `audit unchanged` in `next_hint`.

## Gotchas

- There is no bundled ManuSift auditor. The default workspace uses the `noop` auditor with `available: false` and returns `verdict: "unavailable"` and `degraded_reason: "no_external_auditor_configured"`.
- The real adapter runs `manusift_runtime.worker_entry` with a JSON request file and the `repo-audit` job. It does not spawn a command line from an environment variable string. Configure `executable`, `dir`, or `prefix_args` through CLI flags, env vars, or `[auditor]` in `siftrun.toml`.
- Precedence for auditor settings is CLI flags, then env vars, then `siftrun.toml`, then the default. Setting only `--auditor-dir` or `--auditor-bin` without `--auditor-kind` infers `manusift`. Set `--auditor-kind noop` to force the noop auditor even when a directory is present.
- `auditor.timeout_ms` must be greater than zero. The default audit timeout is 10000 ms. A timeout returns `verdict: "unavailable"` with `degraded_reason: "audit_timeout"`.
- Inline probe commands such as `python -c`, `node -e`, `bash -c`, `pwsh -Command`, and `cmd /C` skip the default audit when `run_audit` is omitted and `require_audit` is false. Pass `"run_audit": true` to force an audit.
- `--auditor-dir` uses `.venv` Python when present, otherwise `uv run --directory <dir> --no-sync python -m manusift_runtime.worker_entry`. Both choices must be on `PATH` and able to import `manusift_runtime.worker_entry`.
- When `require_audit = true`, a `fail` verdict records the experiment as `failed` with reason `audit_failed` and returns envelope `status: "degraded"`. An `unavailable` verdict returns `AUDITOR_UNAVAILABLE` and creates no runnable experiment.
- `run_audit: true` always returns `audit_summary` even when findings match the previous audit. Only implicit `run_audit` calls omit the duplicate summary.
- `workspace_status` returns `status: "degraded"` when `require_audit = true` and `auditor.available` is false, even before any experiment runs.
