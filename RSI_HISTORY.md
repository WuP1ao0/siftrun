# siftrun RSI History & Engineering Ledger

## 1. Day 1 Overview & Frozen Baseline (`2026-12-30`)

- **Baseline Commit SHA**: `1c92c3546c9f93bc60b57f3b81d404f7d1d132a5`
- **Baseline Snapshot**: `evals/baseline_day1.json` (`eval_report_version = 1`, `timestamp_utc = 2026-12-30T18:41:59Z`)
- **Manifest Verification**: `manifest_verified = true` | **All Gates**: `gates_passed = true`

### Day 1 KPI Table

| Metric / Indicator | Measured Value | Gate Threshold | Status |
| :--- | :--- | :--- | :---: |
| `test_pass_rate` | `1.0` (`83 / 83`, `0` failed, `0` ignored; `73` cargo all-features + `10` MCP smoke) | `== 1.0` | PASS |
| `mcp_smoke_passed` / `stdout_clean` | `true` / `true` (`0` non-JSON-RPC bytes on `stdout`) | `true` / `true` | PASS |
| `log_compression_ratio` | `0.998848` (`2,983,862` B -> `3,436` B; factor `868.41x`) | `>= 0.70` | PASS |
| `traceback_recall` | `1.0` | `== 1.0` | PASS |
| `max_envelope_bytes` | `3070` B | `<= 4096` B | PASS |
| `metric_extraction_accuracy` (F1) | `1.0` (`33 / 33` TP; precision `1.0`, recall `1.0`) | `>= 0.95` | PASS |
| `anomaly_recovery_rate` | `1.0` (`6 / 6` scenarios `R01`–`R06`; `0` failed) | `>= 0.95` | PASS |

### Cryptographic Governance Lock Digests (SHA-256)

| Artifact | SHA-256 |
| :--- | :--- |
| `.siftrun-eval.sha256` (14 locked files) | `773d16661eeb2c7ad29fd1c1ae284294abff3bfc6159d58599f50c5f6ac34fec` |
| `evals/MANIFEST.sha256` (9 immutable fixtures + `baseline_day1.json`) | `ab97f09d97a755cc6a90be05fa29836e97d791403c6f6e9a1d3cd7edb6781b69` |
| `evals/baseline_day1.json` | `b921c486ad66c8e52208ef0f46b4242dfa5571e41a424c39e8f89755863606f3` |
| `scripts/rsi_eval.sh` | `fabdd6c5a80a4bd3a32fcc24c6de9df6081fadd59d17cac092d2c1f4ec072f4e` |
| `scripts/arch_lint.sh` | `0087e0865a3db47e14b431d2f3151f59e6ad41998969f6eef718915d890ede91` |
| `.github/workflows/ci.yml` | `7f04890c7a5a29902143eeac76af200310b42236154ef40143a9c739c0ba9623` |

## 2. Day 1 Merged Modules & Commit Ledger

| Stage / Task | Commit | Scope | Tests |
| :--- | :--- | :--- | :--- |
| Bootstrap | `61407fb` | `.gitignore`, `.gitattributes`, `AGENTS.md` | — |
| `T0-foundation` | `c341872` | Workspace `Cargo.toml`/`Cargo.lock`, `siftrun-core`, `scripts/arch_lint.sh` (`SR001`–`SR010`), `.github/workflows/ci.yml` | 10 (`9` unit + `1` integration) |
| `T1-store` | `2fffc51` | `crates/siftrun-store`: SQLite WAL + FTS5 + versioned migrations (`v0 -> v1`) | 10 integration |
| `T2-exec` | `30eb7f6` | `crates/siftrun-exec`: `LocalExecutor` + optional `ssh` feature `SshExecutor` | 7 default / 8 `--all-features` |
| `T3-log` | `f66e3b9` | `crates/siftrun-log`: deterministic ANSI/progress compaction + JSON/KV/table metric extraction | 12 (`9` unit + `3` integration) |
| `T4-worker` | `802d03f` | `crates/siftrun-worker`: `WorkerRuntime`, `NoopPaperAuditor`, and 4 deterministic auditor test doubles | 13 unit |
| `T5a-mcp` | `89afe9b` | `crates/siftrun-mcp`: L2 composition root, hand-written `rmcp::ServerHandler`, stdio transport, `R01`–`R06` recovery & eval harness | 20 (`7` unit + `13` integration) |
| `T5b-eval` | `1c92c35` | `evals/**`, `evals/MANIFEST.sha256`, `scripts/rsi_eval.sh`, tightened CI `rsi-eval` job | 83 total checks (incl. 10 MCP smoke) |

## 3. Rejection Review & Lint Ratchet (`Error-to-Lint`)

- **Day 1 branches audited**: `7` (`T0-foundation`, `T1-store`, `T2-exec`, `T3-log`, `T4-worker`, `T5a-mcp`, `T5b-eval`).
- **Rejections**: `0`.
- **Repeat rejection patterns (`>= 2`)**: `0` — no reactive error-driven rule additions were needed during Day 1.
- **Constitutional gates established in Day 1**:
  - `scripts/arch_lint.sh` (`SR001`–`SR010`, including Rust lexical FSM zero-comment enforcement and unidirectional workspace DAG validation).
  - Strict `[workspace.lints]` (`forbid(unsafe_code)`, `deny` on `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `print_stdout`, `dbg_macro`, `exit`).
  - Dual-OS 5-job GitHub Actions CI (`.github/workflows/ci.yml`: `arch-lint`, `fmt-and-lock`, `clippy-and-test`, `msrv`, unconditional `rsi-eval`).
  - Root `.siftrun-eval.sha256` locking all 14 evaluation, lint, and CI governance artifacts.

## 4. Dead Ends, Edge Cases & Operational Friction Observed

- **`evals/` unlisted-file tamper guard**: `scripts/rsi_eval.sh` `verify_manifest()` scans every regular file under `evals/` excluding only `evals/MANIFEST.sha256` and exits `2` on any unlisted file. To preserve strict tamper detection without weakening `verify_manifest()`, `evals/baseline_day1.json` was cryptographically locked into both `evals/MANIFEST.sha256` (preserving all 9 original fixture SHA-256 digests bit-for-bit) and `.siftrun-eval.sha256`. Day 2+ baselines should either follow the same manifest-lock policy or live in an owner-approved directory outside `evals/`.
- **Stage 0 vs Stage 2 lock sequencing**: Stage 0 followed `TASKS_DAY1.md` sequencing (deferring `evals/` to `T5b-eval`), so `.siftrun-eval.sha256` was generated upon `T5b-eval` landing rather than emitting an empty placeholder lockfile in Stage 0.
- **Windows environment nuances**: Non-login Windows shells require prepending `C:/Users/22509/.cargo/bin` to `PATH`; `scripts/arch_lint.sh` and `scripts/rsi_eval.sh` require Windows Git Bash (`C:/Program Files/Git/bin/bash.exe`) for native worktree path resolution; the symlink-escape sub-test in `crates/siftrun-exec/tests/exec_tests.rs` gracefully skips on Windows hosts lacking symlink privileges while running unconditionally on Ubuntu CI.

## 5. Day 2 Candidate Backlog (Pending Human Decision Gate)

- **P0 — `siftrun-worker`: Optional `ManuSiftAdapter`**: Implement subprocess invocation `manusift screen --no-llm` and JSON artifact parsing behind `siftrun_core::PaperAuditor` with bounded timeout and graceful degradation when `manusift` is absent (maintaining zero `manusift` references in `siftrun-core`).
- **P1 — Lint Ratchet `SR011` + CI Lock Verification**: Add `SR011` to `scripts/arch_lint.sh` verifying `.siftrun-eval.sha256` checksums on every PR across Ubuntu and Windows CI.
- **P1 — `siftrun-ingest` (L1 Crate)**: Implement paper/artifact ingestion depending solely on `siftrun-core`.
- **P2 — Loopback SSH Integration Harness (`--features ssh`)**: End-to-end `SshExecutor` tests covering `known_hosts` verification, streaming output, cancellation, and timeout against an ephemeral local SSH server.
- **P2 — Multi-Experiment Concurrency & WAL Stress Evals**: Expand owner-approved Day 2 eval scenarios for concurrent experiment scheduling, high-throughput chunk ingestion, and crash-recovery stress.

---

## 6. Day 2 Overview & Calibrated Baseline (`2026-12-30`)

- **Baseline Commit SHA**: `ba0cf94efa806a65ce2715fe6c1b87c9828c83c9`
- **Baseline Snapshot**: `evals/baseline_day2.json` (`eval_report_version = 1`, `timestamp_utc = 2026-12-30T19:25:52Z`)
- **Manifest Verification**: `manifest_verified = true` | **All Gates**: `gates_passed = true`
- **Live MCP `stdio` Verification**: Full session (`initialize` -> `tools/list` -> `workspace_status` -> `exp_submit` -> `exp_control(status)` -> `log_and_metrics(summary)` -> EOF) exited `0` with `7` JSON-RPC responses, `0` stray stdout bytes, max envelope `709` B (`<= 4096` B); bonus read-only `--auditor-kind manusift --auditor-dir D:/ManuSift` verified `auditor_id = "manusift"`, `available = true`, `0` stray stdout bytes, exit `0`.

### Day 2 KPI Table & Delta vs Day 1

| Metric / Indicator | Day 1 (`1c92c35`) | Day 2 (`ba0cf94`) | Delta | Gate Threshold | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `test_pass_rate` | `1.0` (`83 / 83`) | `1.0` (`112 / 112`; `102` cargo all-features + `10` MCP smoke) | `+29` checks (`+7` SSH loopback, `+12` `ManuSiftAdapter` v0.4 `worker_entry`, `+10` MCP auditor config/CLI/E2E) | `== 1.0` | PASS |
| `mcp_smoke_passed` / `stdout_clean` | `true` / `true` | `true` / `true` (`0` non-JSON-RPC bytes on `stdout`) | `0` regression | `true` / `true` | PASS |
| `log_compression_ratio` | `0.998848` (`868.41x`) | `0.998848` (`2,983,862` B -> `3,436` B; `868.41x`) | `0` regression | `>= 0.70` | PASS |
| `traceback_recall` | `1.0` | `1.0` | `0` regression | `== 1.0` | PASS |
| `max_envelope_bytes` | `3070` B | `3070` B | `0` regression | `<= 4096` B | PASS |
| `metric_extraction_accuracy` (F1) | `1.0` (`33 / 33` TP) | `1.0` (`33 / 33` TP; precision `1.0`, recall `1.0`) | `0` regression | `>= 0.95` | PASS |
| `anomaly_recovery_rate` | `1.0` (`6 / 6` `R01`–`R06`) | `1.0` (`6 / 6` `R01`–`R06`; `0` failed) | `0` regression | `>= 0.95` | PASS |

### Day 2 Cryptographic Governance Lock Digests (SHA-256, Append-Only)

| Artifact | SHA-256 |
| :--- | :--- |
| `.siftrun-eval.sha256` (15 locked files, incremented `14 -> 15`) | `96e6d88f94edeecea802c3ae96847f06284d83477c2ad6b96f40a9cc61ae2ea7` |
| `evals/MANIFEST.sha256` (11 locked files: 9 immutable fixtures + `baseline_day1.json` + `baseline_day2.json`) | `d8bcb2252e61a9691e8e8d74593995b09861d24b275053e2d682731cee172b95` |
| `evals/baseline_day2.json` | `2fb01192cdd52385b3802b44ef26dca6f722319dbab9db4ca2627dbec39c62a1` |
| `scripts/arch_lint.sh` (`SR001`–`SR011` + `--sr011-self-test`) | `c7944199042f3cdb8580fada6e19744825883c90178015ba925ef4b6213c216a` |
| `.github/workflows/ci.yml` (3-step dual-OS `arch-lint`) | `d372e898d81fe2124ac1b2af5f9e28f885c7b4ef9ae6211b64d68208ec46bf10` |
| `scripts/rsi_eval.sh` (unchanged from Day 1) | `fabdd6c5a80a4bd3a32fcc24c6de9df6081fadd59d17cac092d2c1f4ec072f4e` |

## 7. Day 2 Merged Modules & Commit Ledger

| Stage / Task | Commit | Scope | Tests Added |
| :--- | :--- | :--- | :--- |
| `D2-T2-arch-lint-sr011` | `b03a3d2` | `SR011` eval-lock gate, 4-case `--sr011-self-test`, 3-step dual-OS CI `arch-lint`, root `.gitattributes` LF lock (`*.sha256`, `*.json`) | `SR011` + 4 negative self-tests |
| `D2-T3-ssh-loopback` | `b6b9a7e` | `crates/siftrun-exec`: 7 `russh::server` loopback integration tests + `ssh.rs` `inactivity_timeout` `+5s` hardening | `+7` integration (`--features ssh`) |
| `D2-T1-manusift-adapter` | `7b7dde7` | `crates/siftrun-worker`: optional `ManuSiftAdapter` aligned to `WuP1ao0/ManuSift` v0.4 `worker_entry` `repo-audit` (squashed clean with zero legacy `screen --no-llm` history) | `+12` (`5` unit + `7` worker integration) |
| `D2-T4-mcp-auditor-wiring` | `ba0cf94` | `crates/siftrun-mcp`: optional `[auditor]` TOML config, `--auditor-kind`/`--auditor-bin`/`--auditor-dir` & `SIFTRUN_AUDITOR_*` overrides, runtime wiring, 5 live MCP `stdio` E2E tests | `+10` (`5` unit + `5` live E2E) |
| Day 2 Closeout Calibration | *(this commit)* | `evals/baseline_day2.json`, append-only `evals/MANIFEST.sha256` (`10 -> 11`), `.siftrun-eval.sha256` (`14 -> 15`), `RSI_HISTORY.md` | `112 / 112` total checks |

## 8. Day 2 Rejection Review & Lint Ratchet

- **Day 2 branches audited**: `4` (`D2-T2-arch-lint-sr011`, `D2-T3-ssh-loopback`, `D2-T1-manusift-adapter`, `D2-T4-mcp-auditor-wiring`).
- **Rejections**: `0` (cumulative Day 1 + Day 2: `11` branches audited, `0` rejections, `0` repeat error patterns `>= 2`).
- **Proactive ratchet landed**:
  - `SR011` + `--sr011-self-test` + `sha256sum -c --status .siftrun-eval.sha256` wired into dual-OS CI (`ubuntu-latest`, `windows-latest`).
  - `.siftrun-eval.sha256` incremented `14 -> 15` (append-only; all 10 Day 1 locked `evals/` entries and `scripts/rsi_eval.sh` preserved bit-for-bit).

## 9. Dead Ends & Operational Lessons Learned in Day 2

- **Real `ManuSift` v0.4 protocol alignment**: Upstream `https://github.com/WuP1ao0/ManuSift` v0.4.0 (`2db4e27bf1`) replaced legacy `manusift screen --no-llm` with deterministic `python -m manusift_runtime.worker_entry` (`cmd: "repo-audit"` requiring a non-empty `cas_root`). `D2-T1` was halted via a protocol Decision Gate, refactored cleanly to `worker_entry`, and squashed on merge so zero legacy `screen --no-llm` commit entered `main`.
- **SSH `inactivity_timeout` race uncovered by real loopback tests**: Real `russh::server` loopback testing caught a race where `russh`'s internal `inactivity_timeout == request.timeout_secs` could disconnect ahead of `total_deadline`, misclassifying `TimedOut` as `Completed`; resolved with a 1-line `+5s` buffer (`request.timeout_secs.saturating_add(5)`) in `crates/siftrun-exec/src/ssh.rs`.
- **Cross-platform CRLF hash drift prevention**: Windows `core.autocrlf=true` converted `.siftrun-eval.sha256` to CRLF prior to `D2-T2` adding `*.sha256 text eol=lf` and `*.json text eol=lf` to `.gitattributes`, preventing Windows vs Ubuntu SHA-256 drift.
- **Tracked Day 3 doc-refresh item**: `AGENTS.md` §2 still carries the legacy `manusift screen --no-llm` phrase (intentionally left untouched in Day 2; tracked for owner-approved Day 3 constitution/docs refresh).

## 10. Day 3 Candidate Backlog (Pending Human Decision Gate)

- **P0 — `siftrun-ingest` (L1 Crate)**: Structured paper & artifact ingestion depending strictly on `siftrun-core`.
- **P1 — Multi-Experiment Concurrency, WAL & Gated Live `ManuSift` v0.4 Stress Suite**: Concurrent job scheduling, high-volume SQLite WAL stress tests, and optional live `ManuSift` v0.4 `repo-audit` smoke integration.
- **P1 — Constitution/Docs Refresh & First Release Readiness**: Update `AGENTS.md` §2 wording (`manusift_runtime.worker_entry`), add operator `README.md` + sample `siftrun.toml`, and verify dual-OS GitHub Actions CI upon owner-approved remote push.

---

## 11. 24-Hour Real-Time RSI Cycles 1-32 (`2026-12-30` to `2026-12-31`)

- **Commit range**: `8b55c7b48750` to `e33d149eecc1`. The run landed 95 commits, kept 32 of 32 cycles, and reverted 0 cycles.
- **Official eval tests**: Increased from `112 / 112` to `474 / 474`.
- **Lint rules `SR012` and `SR013`**: `SR012` added in Cycle 17 for `UNIQUE(exp_id, stream, seq)` and multi-stream paging invariants. `SR013` added in Cycle 21 for `InMemoryStore` `(seq, chunk_id)` sort parity and linear assertion scanning. Both rules include self-tests and CI checks.
- **Shadow benchmarks**: Passed `30 / 30` (`v1` through `v30`).
- **Other verified results**: 10 MB log ingest throughput rose from `3.54 MB/s` to about `39 MB/s`. 10 MB search p99 latency fell from `22.36 ms` to `1.09 ms`. Terminal WAL size fell from `4,039.6 KB` to `0.0 KB`. The L2 differential parity lock reached `26 / 26` tests.

## 12. Stage 3 P0-1 through P0-4 (`2027-01-01`)

- **Commit range**: `e33d149eecc1` to `67e8afc2bb4a`. Official eval tests increased from `474 / 474` to `492 / 492`.
- **P0-1 safe RPC wait**: `SAFE_RPC_WAIT_SECS = 45` caps effective `exp_submit` and `exp_control` waits after subtracting elapsed audit time.
- **P0-2 audit dedup and probe skip**: Inline `python -c` probes skip the audit by default when `run_audit` is unset and `require_audit` is false. A workspace source fingerprint cache skips repeat audits when source files do not change. Unchanged audit findings are omitted from `exp_submit` responses.
- **P0-3 cached runtime env**: `workspace_status(include_runtime_env=true)` runs one bounded Python probe and caches `python_version`, `torch_version`, `cuda_available`, `gpu_name`, `gpu_vram_mb`, `bf16_supported`, and `triton_available` on the `WorkerRuntime`.
- **P0-4 metric parser fixes**: `siftrun-log` parses space-separated multi-word pipe metrics such as `Iter 0020 | Total Loss 0.621753` for `torchdiffeq`. `IGNORED_KEYS` drops bogus `nanoGPT` `prepare.py` metrics such as `characters`, `size`, and `vocab_size`.
- **External paper reproduction benchmark**: Five public GitHub paper repositories with `pi` v1.12.0, model `vercel-ai-gateway/deepseek/deepseek-v4.1-flash-1214`, NVIDIA RTX 2080 Ti 22 GB, and PyTorch `2.14.1+cu126`. Arm C passed `5 / 5` versus `4 / 5` for vanilla `bash` Arm A, with `-35.89%` tokens, `-19.30%` turns, `-6.08%` wall time, and `-39.77%` exec result bytes. Pure MCP Arm B2 passed `4 / 5` and hit the 300 second trial timeout on R3 and R5.

## 13. v0.1 Release

- **Base commit**: `67e8afc2bb4a`.
- **Official eval tests**: `500 / 500`, with `470` default and `490` `--all-features` workspace tests after the `SR014` and P1 test additions.
- **P1 audit and poll cleanup**: Findings-signature audit dedup omits `audit_summary` when a source edit triggers a fresh audit with identical findings and when concurrent `exp_submit` calls produce the same findings. In-progress `exp_control(action=status)` long-polls omit `audit_summary`. Terminal status and `wait_secs=0` keep `audit_summary`.
- **SR014 metrics lead guard**: `scripts/arch_lint.sh` enforces `SR014` on `crates/siftrun-log/src/metrics.rs` and adds `--sr014-self-test` with negative mutation checks. CI runs the self-test.
- **Verification skill**: `.agents/skills/verify-siftrun/SKILL.md` documents live stdio verification with launch, doctor, drive, evidence, and cleanup steps.
- **Repository docs**: Root `README.md`, MIT `LICENSE`, and updated `RSI_HISTORY.md`.
