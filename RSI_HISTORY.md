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
