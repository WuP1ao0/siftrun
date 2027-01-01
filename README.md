# siftrun

## What siftrun does

![Side-by-side benchmark comparing ML paper reproduction without siftrun versus with siftrun](assets/benchmark-comparison.gif)

Recorded single-run-per-arm benchmark with `pi` and `vercel-ai-gateway/deepseek/deepseek-v4.1-flash-1214` on an NVIDIA RTX 2080 Ti (22 GB) at commit `67e8afc2`: 5/5 vs 4/5 pass rate, -35.89% tokens, -19.30% turns, -6.08% wall time, -2.35% USD cost, and 0 vs 4 orphan leaks for Arm C with siftrun against Arm A bash. Each arm ran one trial per repository with a 300 second timeout, so the deltas are point estimates from single runs.

`siftrun` is a deterministic MCP server written in Rust. It runs local experiments, with optional SSH support through the `ssh` feature, terminates the full child process tree on cancel or timeout, compacts noisy logs, extracts metrics and fatal diagnostics, and caps every tool response at 4,096 bytes. It can also run an optional `ManuSift` static audit before an experiment starts and omit audit payloads when findings do not change.

## Quickstart

### One-line install

The installers download the latest release binary, verify it against `SHA256SUMS.txt`, and register MCP clients. Run this command in PowerShell on Windows:

```powershell
irm https://raw.githubusercontent.com/WuP1ao0/siftrun/main/scripts/install.ps1 | iex
```

Run this command on Linux x86_64 or macOS arm64:

```sh
curl -fsSL https://raw.githubusercontent.com/WuP1ao0/siftrun/main/scripts/install.sh | sh
```

The POSIX script accepts `--version <tag>`, `--dry-run`, `--no-rules`, `--only <clients>`, `--auditor-dir <path>`, and `--install-dir <dir>`. The PowerShell script accepts `-Version`, `-DryRun`, `-NoRules`, `-Only`, `-AuditorDir`, and `-InstallDir`. Both scripts read `SIFTRUN_VERSION`, `SIFTRUN_DRY_RUN`, `SIFTRUN_NO_RULES`, `SIFTRUN_ONLY`, `SIFTRUN_AUDITOR_DIR`, and `SIFTRUN_INSTALL_DIR`.

### Prebuilt binary install

Download the binary for your platform from [GitHub Releases](https://github.com/WuP1ao0/siftrun/releases). Each release publishes these files:

- `siftrun-mcp-linux-x86_64`
- `siftrun-mcp-macos-arm64`
- `siftrun-mcp-windows-x86_64.exe`
- `SHA256SUMS.txt`
- `THIRD_PARTY_LICENSES.txt`

Verify the download against `SHA256SUMS.txt` before you run it:

```sh
curl -fsSLO https://github.com/WuP1ao0/siftrun/releases/download/<tag>/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

On macOS use `shasum -a 256 -c SHA256SUMS.txt`. On Windows use `(Get-FileHash .\siftrun-mcp-windows-x86_64.exe -Algorithm SHA256).Hash`.

Preview client configuration changes with zero disk writes:

```sh
siftrun-mcp install --dry-run
```

Install the binary and register clients with the rule block:

```sh
siftrun-mcp install --with-rules \
  --only pi,claude-code \
  --workspace /abs/path/to/workspace
```

To enable the optional `ManuSift` audit in the registered server, add `--auditor-kind manusift` and `--auditor-dir`:

```sh
siftrun-mcp install --with-rules \
  --only pi,claude-code \
  --workspace /abs/path/to/workspace \
  --auditor-kind manusift \
  --auditor-dir /abs/path/to/ManuSift
```

`siftrun-mcp install` copies the binary to `%LOCALAPPDATA%\siftrun` on Windows and `$HOME/.local/bin` on Linux and macOS. Pass `--install-dir <PATH>` to choose the target directory, or pass `--no-copy` to register the current executable path in place. `--with-rules` writes the managed siftrun rule block into supported client rule files. `--only <id1,id2,...>` selects the listed client IDs. Without `--only`, `install` configures detected clients.

Supported client IDs are `pi`, `claude-code`, `claude-desktop`, `cursor`, `codex`, `antigravity`, `opencode`, and `windsurf`.

When `install` changes an existing client config, it writes a `.siftrun.bak` backup next to that config and preserves the original contents. The `--auditor-kind <noop|manusift>` and `--auditor-dir <PATH>` flags configure the optional ManuSift pre-run audit for the registered server. Check the installation and local runtime with:

```sh
siftrun-mcp doctor
```

`doctor` prints a read-only report to stderr and writes nothing to the workspace. It reports the binary path, workspace checks, SQLite WAL probe, client status, optional ManuSift readiness, and the Python probe. Remove the client entries and managed rule blocks with:

```sh
siftrun-mcp uninstall --dry-run
siftrun-mcp uninstall
```

`uninstall` accepts `--only <id1,id2,...>`, `--install-dir <PATH>`, `--dry-run`, and `--remove-binary`. It preserves unrelated client configuration and writes `.siftrun.bak` backups before changing existing config files. Pass `--remove-binary` to delete the installed binary.

### Build from source

Build the server binary. Rust 1.89 or newer is required.

```bash
cargo build --release --locked -p siftrun-mcp
```

Register the binary as a stdio MCP server in `pi` for the current project. Pass an absolute workspace path so the server does not depend on the client working directory.

```bash
pi mcp add siftrun -l -- "$(pwd)/target/release/siftrun-mcp" \
  --workspace /abs/path/to/workspace
```

To enable the optional `ManuSift` pre-run audit, add `--auditor-kind manusift` and `--auditor-dir`. The server also accepts `--auditor-bin <PATH>` to override the ManuSift executable path.

```bash
pi mcp add siftrun -l -- "$(pwd)/target/release/siftrun-mcp" \
  --workspace /abs/path/to/workspace \
  --auditor-kind manusift \
  --auditor-dir /abs/path/to/ManuSift
```

Other MCP clients use the same executable and arguments in an `mcpServers` entry. `--config <PATH>` loads a versioned `siftrun.toml` instead of the workspace default.

```json
{
  "mcpServers": {
    "siftrun": {
      "command": "/abs/path/to/siftrun-mcp",
      "args": ["--workspace", "/abs/path/to/workspace"]
    }
  }
}
```

Run the repository checks to verify a checkout.

```bash
bash scripts/arch_lint.sh
bash scripts/rsi_eval.sh --verify-gates
```

For a live stdio check that drives all four tools and verifies response size and stdout purity, follow `.agents/skills/verify-siftrun/SKILL.md`.

## MCP tool reference

All four tools return JSON responses bounded by `MAX_ENVELOPE_BYTES = 4096` bytes. `tools/list` is capped at 3,800 bytes in `crates/siftrun-mcp/src/schema.rs`.

| Tool | Required inputs | Optional inputs | Behavior |
| :--- | :--- | :--- | :--- |
| `workspace_status` | none | `recent_limit` (default 5, 1 to 20), `include_runtime_env` (default false) | Read-only workspace health, schema versions, run counts, auditor status, and recent runs. `include_runtime_env=true` runs one cached Python, PyTorch, and CUDA probe and returns the snapshot. |
| `exp_submit` | `name`, `command` (argv array, no shell) | `cwd_rel`, `env`, `target`, `timeout_secs` (default 1800, 1 to 86400), `run_audit` (default true), `idempotency_key`, `wait_secs` (0 to 60, safe cap at 45) | Starts a local experiment, or an SSH experiment when the binary is built with the `ssh` feature. Inline probes such as `python -c` skip the audit by default. A submission with unchanged audit findings omits `audit_summary` and adds `audit unchanged` to `next_hint`. |
| `exp_control` | `action` (`status`, `cancel`, `retry`, `recover_orphans`) | `exp_id` (required except `recover_orphans`), `reason`, `wait_secs` (0 to 60, safe cap at 45) | Checks, cancels, retries, or recovers experiments. Effective wait time is capped at 45 seconds minus elapsed audit time. In-progress `status` long-polls omit `audit_summary`. |
| `log_and_metrics` | `exp_id`, `mode` (`summary`, `metrics`, `search`, `tail`) | `query`, `stream` (`stdout`, `stderr`), `metric_names`, `cursor`, `limit` (default 20, max 100) | Returns distilled tracebacks and latest metrics with `summary` first. Supports metric lookup, full-text search, and cursor-based tail pages. |

`wait_secs` accepts values up to `MAX_WAIT_SECS = 60`. The server caps the effective RPC wait at `SAFE_RPC_WAIT_SECS = 45` and subtracts elapsed audit time, which keeps a call under the common 60 second MCP client timeout.

## Architecture

| Crate | Role | Workspace dependencies |
| :--- | :--- | :--- |
| `siftrun-core` | Domain types, `PaperAuditor` and store and executor traits, frozen constants, and error types. No network, SQLite, SSH, subprocess, or external tool names. | none |
| `siftrun-store` | SQLite WAL and FTS5 persistence with schema version 1 migrations. | `siftrun-core` |
| `siftrun-exec` | Local process execution and process-tree cleanup, plus optional SSH through the `ssh` feature. | `siftrun-core` |
| `siftrun-log` | Deterministic ANSI and progress compaction, metric extraction, and fatal and traceback diagnostics. | `siftrun-core` |
| `siftrun-worker` | `WorkerRuntime` orchestration, bounded waits, audit cache, and optional `ManuSiftAdapter`. | `siftrun-core` |
| `siftrun-mcp` | Composition root, CLI and config loading, `rmcp` stdio server, tool schemas, and the four tools. | all five crates |

`AGENTS.md` defines the repository rules. `scripts/arch_lint.sh` enforces `SR001` through `SR014` and runs self-tests for the lint rules. `Cargo.toml` declares 9 direct external crates: `serde`, `serde_json`, `thiserror`, `rusqlite`, `tokio`, `russh`, `rmcp`, `schemars`, and `toml`. The workspace uses Rust edition 2024 and MSRV 1.89. It sets `unsafe_code = "forbid"`, denies `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `print_stdout`, `dbg_macro`, and `exit`, and keeps Rust source files free of comments.

## Measured benchmarks

The numbers in this section come from the Stage 3 5-repository evaluation run at `67e8afc2` and from `bash scripts/rsi_eval.sh --verify-gates`. The external benchmark ran one trial per repository per arm with a 300 second timeout per trial. It did not repeat trials, so the percentage deltas are point estimates from single runs and include run-to-run variance.

The benchmark used five public GitHub paper repositories: `tkipf/pygcn`, `karpathy/nanoGPT`, `tanelp/tiny-diffusion`, `gordicaleksa/pytorch-GAT`, and `rtqichen/torchdiffeq`. The coding agent ran `pi` v1.12.0 with model `vercel-ai-gateway/deepseek/deepseek-v4.1-flash-1214` on local Windows with an NVIDIA RTX 2080 Ti (22 GB), Python 3.12.10, and PyTorch `2.14.1+cu126` (`CUDA=True`). Arm A was the Stage 2 vanilla `bash` baseline (`--no-mcp`). Arm C was the Stage 3 post-P0 hybrid at `67e8afc2`. It used `bash` three times in total for quick read-only `ls` checks and used `siftrun` for every Python job. Arm B2 was the Stage 3 post-P0 pure MCP configuration (`-bash`).

### Arm C vs Arm A

| Metric | Arm C (hybrid) | Arm A (bash) | Delta (C vs A) |
| :--- | ---: | ---: | ---: |
| Pass rate | 5/5 (100%) | 4/5 (80%) | +1 repository |
| Total tokens | 488,041 | 761,243 | -35.89% |
| Turns | 46 | 57 | -19.30% |
| Wall time | 640.84 s | 682.36 s | -6.08% |
| Exec result bytes | 42,053 B | 69,821 B | -39.77% |
| USD cost | $0.043620 | $0.044670 | -2.35% |
| Orphan processes | 0 | 4 | -4 |

Arm A leaked 4 orphan processes on the R5 timeout in the Stage 2 baseline run. The Stage 3 post-run process check found 0 orphan Python training or evaluation jobs and 0 benchmark MCP processes.

### Pure MCP Arm B2 caveats

Arm B2 passed 4/5 and used 825.80 s wall time, 55 turns, 771,782 tokens, $0.066925, and 40,829 exec result bytes. Both R3 and R5 hit the 300 second trial timeout. R3 reached 300.16 s and passed post-run grading after restoring the first run artifacts. R5 reached 300.22 s and failed its loss threshold with `0.333852 > 0.25`, although pytest passed. Compared with Arm A, Arm B2 used +21.02% wall time, +1.38% tokens, and +49.82% USD cost. The report attributes the regression on heavy repositories to redundant full training runs and missing shell checks, not to 60 second MCP timeouts.

### Stage 3 P0 fixes measured in the re-benchmark

Stage 3 recorded 0 MCP 60 second timeouts and 0 tool errors across all 10 trials. The longest MCP tool call took 45,019 ms. Every wait requested 45 seconds except one 30 second status wait.

Duplicate `audit_summary` bytes fell from 11,153 B in Stage 2 Arm B to 2,853 B in Arm B2 (-74.42%) and 1,550 B in Arm C (-86.10%). Inline `python -c` probes fell from 8 to 5 to 1, and all 6 Stage 3 probes skipped the audit.

All 10 Stage 3 trials called `workspace_status(include_runtime_env=true)` once in Turn 1. Each call returned a 590 B cached snapshot. Environment and dependency probes fell from 5 to 0.

`torchdiffeq` `total_loss` metric extraction went from 0 metrics to 13 in Arm B2 and 40 in Arm C. `nanoGPT` `prepare.py` bogus metrics went from 2 to 0, which removed `characters` and `size`.

### Offline eval gates

Run the official offline gates with the following command. The script exits nonzero when any gate fails.

```bash
bash scripts/rsi_eval.sh --verify-gates
```

At v0.1, the gate reports `523 / 523` eval tests, with `493` default and `513` `--all-features` workspace tests. The gate sets `gates_passed = true` and `manifest_verified = true`, with a log compression ratio of `0.998848` (`868.41x`), traceback recall `1.0`, metric extraction F1 `1.0`, anomaly recovery `6 / 6`, and a maximum envelope size of `2,498` B.

## License

MIT. See `LICENSE`.
