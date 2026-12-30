#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v cargo >/dev/null 2>&1; then
  if [ -n "${HOME:-}" ] && { [ -x "${HOME}/.cargo/bin/cargo" ] || [ -x "${HOME}/.cargo/bin/cargo.exe" ]; }; then
    export PATH="${HOME}/.cargo/bin:${PATH}"
  fi
fi

PYTHON_BIN=""
for cand in python3 python; do
  if command -v "${cand}" >/dev/null 2>&1; then
    if "${cand}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >/dev/null 2>&1; then
      PYTHON_BIN="${cand}"
      break
    fi
  fi
done

if [ -z "${PYTHON_BIN}" ]; then
  echo "[FAIL] rsi_eval: Python 3.9+ (python3 or python) is required" >&2
  exit 1
fi

export SIFTRUN_REPO_ROOT="${REPO_ROOT}"

exec "${PYTHON_BIN}" - "$@" <<'PY'
import datetime
import hashlib
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

REPO_ROOT = pathlib.Path(os.environ["SIFTRUN_REPO_ROOT"]).resolve()
EVALS_DIR = REPO_ROOT / "evals"
MANIFEST_PATH = EVALS_DIR / "MANIFEST.sha256"
GROUND_TRUTH_PATH = EVALS_DIR / "metrics_ground_truth.json"
RECOVERY_SCENARIOS_PATH = EVALS_DIR / "recovery_scenarios.json"
SMOKE_TRANSCRIPT_PATH = EVALS_DIR / "mcp_smoke_transcript.jsonl"

MIN_TEST_PASS_RATE = 1.0
MIN_LOG_COMPRESSION_RATIO = 0.70
MIN_TRACEBACK_RECALL = 1.0
MAX_ENVELOPE_BYTES_GATE = 4096
MIN_METRIC_EXTRACTION_ACCURACY = 0.95
MIN_ANOMALY_RECOVERY_RATE = 0.95


def parse_args(argv: list[str]) -> tuple[pathlib.Path | None, bool]:
    out_path: pathlib.Path | None = None
    verify_gates = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--verify-gates":
            verify_gates = True
            i += 1
        elif arg == "--out":
            if i + 1 >= len(argv) or not argv[i + 1]:
                print("[FAIL] rsi_eval: --out requires a non-empty file path", file=sys.stderr)
                sys.exit(1)
            out_path = pathlib.Path(argv[i + 1])
            i += 2
        elif arg.startswith("--out="):
            val = arg[len("--out=") :]
            if not val:
                print("[FAIL] rsi_eval: --out= requires a non-empty file path", file=sys.stderr)
                sys.exit(1)
            out_path = pathlib.Path(val)
            i += 1
        else:
            print(f"[FAIL] rsi_eval: unrecognized argument '{arg}'", file=sys.stderr)
            sys.exit(1)
    return out_path, verify_gates


def get_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=16", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def resolve_cargo() -> str:
    cargo_bin = shutil.which("cargo")
    if cargo_bin:
        return cargo_bin
    candidate = pathlib.Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    if candidate.is_file():
        return str(candidate)
    print("[FAIL] rsi_eval: cargo executable not found on PATH or ~/.cargo/bin", file=sys.stderr)
    sys.exit(1)


def verify_manifest() -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not MANIFEST_PATH.is_file():
        return False, ["evals/MANIFEST.sha256 is missing"]

    raw_text = MANIFEST_PATH.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return False, ["evals/MANIFEST.sha256 is empty"]

    entry_re = re.compile(r"^([0-9a-f]{64})  (.+)$")
    manifest_entries: dict[str, str] = {}

    for lineno, line in enumerate(lines, start=1):
        match = entry_re.match(line)
        if not match:
            errors.append(f"MANIFEST.sha256:{lineno}: invalid sha256sum line format")
            continue
        expected_hex, rel_path = match.group(1), match.group(2)
        if rel_path in manifest_entries:
            errors.append(f"MANIFEST.sha256:{lineno}: duplicate entry '{rel_path}'")
            continue
        norm = pathlib.PurePosixPath(rel_path)
        if norm.is_absolute() or ".." in norm.parts or not norm.parts or norm.parts[0] != "evals":
            errors.append(f"MANIFEST.sha256:{lineno}: illegal path '{rel_path}'")
            continue
        manifest_entries[rel_path] = expected_hex

    for rel_path, expected_hex in sorted(manifest_entries.items()):
        target = REPO_ROOT / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        if not target.is_file():
            errors.append(f"missing fixture file: {rel_path}")
            continue
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            errors.append(f"sha256 mismatch for {rel_path}: expected {expected_hex}, got {actual_hex}")

    actual_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in EVALS_DIR.rglob("*")
        if p.is_file() and p != MANIFEST_PATH
    )
    for rel_path in actual_files:
        if rel_path not in manifest_entries:
            errors.append(f"unlisted file under evals/: {rel_path}")

    sha256sum_bin = shutil.which("sha256sum")
    if sha256sum_bin and not errors:
        proc = subprocess.run(
            [sha256sum_bin, "-c", "--status", "evals/MANIFEST.sha256"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            errors.append("sha256sum -c evals/MANIFEST.sha256 failed")

    return (len(errors) == 0), errors


def run_workspace_tests(cargo_bin: str) -> tuple[int, int, int, bool]:
    proc = subprocess.run(
        [cargo_bin, "test", "--workspace", "--all-features", "--locked"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    summary_re = re.compile(
        r"test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
    )
    passed = 0
    failed = 0
    ignored = 0
    for match in summary_re.finditer(combined):
        passed += int(match.group(1))
        failed += int(match.group(2))
        ignored += int(match.group(3))

    if proc.returncode != 0:
        if failed == 0:
            failed = 1
        print("[FAIL] rsi_eval: cargo test --workspace --all-features --locked failed", file=sys.stderr)
        print(combined[-4000:], file=sys.stderr)

    return passed, failed, ignored, proc.returncode == 0


def locate_mcp_binary(cargo_bin: str) -> pathlib.Path:
    build_proc = subprocess.run(
        [cargo_bin, "build", "-p", "siftrun-mcp", "--bin", "siftrun-mcp", "--locked"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if build_proc.returncode != 0:
        print("[FAIL] rsi_eval: failed to build siftrun-mcp binary", file=sys.stderr)
        print((build_proc.stderr or "")[-4000:], file=sys.stderr)
        sys.exit(1)

    target_dir_env = os.environ.get("CARGO_TARGET_DIR")
    target_dir = pathlib.Path(target_dir_env) if target_dir_env else (REPO_ROOT / "target")
    if not target_dir.is_absolute():
        target_dir = (REPO_ROOT / target_dir).resolve()
    bin_name = "siftrun-mcp.exe" if os.name == "nt" else "siftrun-mcp"
    bin_path = target_dir / "debug" / bin_name
    if not bin_path.is_file():
        print(f"[FAIL] rsi_eval: siftrun-mcp binary not found at {bin_path}", file=sys.stderr)
        sys.exit(1)
    return bin_path


def substitute_tokens(obj, replacements: dict[str, str]):
    if isinstance(obj, str):
        for token, val in replacements.items():
            if token in obj:
                obj = obj.replace(token, val)
        return obj
    if isinstance(obj, list):
        return [substitute_tokens(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {k: substitute_tokens(v, replacements) for k, v in obj.items()}
    return obj


def run_mcp_smoke(bin_path: pathlib.Path) -> tuple[int, int, bool, bool, int]:
    transcript_lines = [
        ln.strip()
        for ln in SMOKE_TRANSCRIPT_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    frames = [json.loads(ln) for ln in transcript_lines]

    smoke_passed = 0
    smoke_failed = 0
    stdout_clean = True
    max_envelope_bytes = 0
    captured_exp_id: str | None = None
    next_poll_id = 1000

    with tempfile.TemporaryDirectory(prefix="siftrun_rsi_smoke_") as tmp_ws:
        proc = subprocess.Popen(
            [str(bin_path), "--workspace", tmp_ws],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        stdout_q: queue.Queue[bytes | None] = queue.Queue()
        stderr_chunks: list[bytes] = []

        def read_stdout() -> None:
            try:
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    stdout_q.put(line)
            finally:
                stdout_q.put(None)

        def read_stderr() -> None:
            data = proc.stderr.read()
            if data:
                stderr_chunks.append(data)

        t_out = threading.Thread(target=read_stdout, daemon=True)
        t_err = threading.Thread(target=read_stderr, daemon=True)
        t_out.start()
        t_err.start()

        eof_seen = False

        def send_frame(payload: dict) -> None:
            encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            proc.stdin.write(encoded)
            proc.stdin.flush()

        def recv_jsonrpc(timeout_s: float = 15.0) -> dict:
            nonlocal stdout_clean, eof_seen
            try:
                raw_line = stdout_q.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise RuntimeError("timed out waiting for MCP stdout response") from exc
            if raw_line is None:
                eof_seen = True
                raise RuntimeError("unexpected EOF on MCP stdout")
            try:
                text = raw_line.decode("utf-8")
                parsed = json.loads(text)
            except Exception as exc:
                stdout_clean = False
                raise RuntimeError(f"non-JSON-RPC line on MCP stdout: {raw_line!r}") from exc
            if not isinstance(parsed, dict) or parsed.get("jsonrpc") != "2.0":
                stdout_clean = False
                raise RuntimeError(f"invalid JSON-RPC 2.0 frame on stdout: {parsed!r}")
            return parsed

        def extract_tool_envelope(resp: dict, expected_tool: str) -> tuple[dict, bool]:
            nonlocal max_envelope_bytes
            result = resp.get("result")
            if not isinstance(result, dict):
                raise RuntimeError(f"missing result object in tools/call response: {resp}")
            is_err = bool(result.get("isError", False))
            content = result.get("content")
            if not isinstance(content, list) or not content or not isinstance(content[0], dict):
                raise RuntimeError(f"missing content[0] in tools/call result: {result}")
            text = content[0].get("text")
            if not isinstance(text, str):
                raise RuntimeError(f"missing text in tools/call content[0]: {result}")
            raw_len = len(text.encode("utf-8"))
            max_envelope_bytes = max(max_envelope_bytes, raw_len)
            if raw_len > MAX_ENVELOPE_BYTES_GATE:
                raise RuntimeError(f"envelope exceeded {MAX_ENVELOPE_BYTES_GATE} bytes: {raw_len}")
            envelope = json.loads(text)
            if envelope.get("envelope_version") != 1:
                raise RuntimeError(f"unexpected envelope_version: {envelope.get('envelope_version')}")
            if envelope.get("tool") != expected_tool:
                raise RuntimeError(f"unexpected tool name in envelope: {envelope.get('tool')}")
            return envelope, is_err

        try:
            for frame in frames:
                replacements = {"__PYTHON__": sys.executable}
                if captured_exp_id is not None:
                    replacements["__EXP_ID__"] = captured_exp_id
                concrete = substitute_tokens(frame, replacements)
                method = concrete.get("method")
                rpc_id = concrete.get("id")

                try:
                    send_frame(concrete)
                    if rpc_id is None:
                        smoke_passed += 1
                        continue

                    resp = recv_jsonrpc()
                    if resp.get("id") != rpc_id:
                        raise RuntimeError(f"mismatched rpc id: expected {rpc_id}, got {resp.get('id')}")

                    if method == "initialize":
                        res = resp.get("result", {})
                        if res.get("serverInfo", {}).get("name") != "siftrun-mcp":
                            raise RuntimeError(f"unexpected serverInfo: {res.get('serverInfo')}")
                        if not isinstance(res.get("capabilities", {}).get("tools"), dict):
                            raise RuntimeError("initialize missing tools capability")
                        smoke_passed += 1
                    elif method == "tools/list":
                        tools = resp.get("result", {}).get("tools", [])
                        names = [t.get("name") for t in tools if isinstance(t, dict)]
                        expected_names = [
                            "workspace_status",
                            "exp_submit",
                            "exp_control",
                            "log_and_metrics",
                        ]
                        if names != expected_names:
                            raise RuntimeError(f"unexpected tools/list names: {names}")
                        for tool in tools:
                            if tool.get("inputSchema", {}).get("type") != "object":
                                raise RuntimeError(f"invalid tool inputSchema: {tool.get('name')}")
                        smoke_passed += 1
                    elif method == "tools/call":
                        tool_name = concrete["params"]["name"]
                        tool_args = concrete["params"].get("arguments", {})
                        envelope, is_err = extract_tool_envelope(resp, tool_name)

                        if tool_name == "workspace_status":
                            if is_err or envelope.get("status") != "ok":
                                raise RuntimeError(f"workspace_status failed: {envelope}")
                            smoke_passed += 1
                        elif tool_name == "exp_submit":
                            if is_err or envelope.get("status") not in ("ok", "degraded"):
                                raise RuntimeError(f"exp_submit failed: {envelope}")
                            exp_id = envelope.get("data", {}).get("exp_id")
                            if not isinstance(exp_id, str) or not exp_id:
                                raise RuntimeError(f"exp_submit missing exp_id: {envelope}")
                            captured_exp_id = exp_id
                            smoke_passed += 1
                        elif tool_name == "exp_control" and tool_args.get("action") == "status":
                            if is_err:
                                raise RuntimeError(f"exp_control(status) failed: {envelope}")
                            cur = envelope.get("data", {}).get("current_status")
                            deadline = time.monotonic() + 15.0
                            while cur in ("queued", "running"):
                                if time.monotonic() >= deadline:
                                    raise RuntimeError(f"timed out waiting for smoke experiment {captured_exp_id}")
                                time.sleep(0.05)
                                poll_id = next_poll_id
                                next_poll_id += 1
                                send_frame(
                                    {
                                        "jsonrpc": "2.0",
                                        "id": poll_id,
                                        "method": "tools/call",
                                        "params": {
                                            "name": "exp_control",
                                            "arguments": {"action": "status", "exp_id": captured_exp_id},
                                        },
                                    }
                                )
                                poll_resp = recv_jsonrpc()
                                if poll_resp.get("id") != poll_id:
                                    raise RuntimeError("mismatched poll rpc id")
                                envelope, is_err = extract_tool_envelope(poll_resp, "exp_control")
                                if is_err:
                                    raise RuntimeError(f"poll exp_control failed: {envelope}")
                                cur = envelope.get("data", {}).get("current_status")
                            if cur != "succeeded" or envelope.get("data", {}).get("exit_code") != 0:
                                raise RuntimeError(f"smoke experiment did not succeed: {envelope}")
                            smoke_passed += 1
                        elif tool_name == "log_and_metrics":
                            mode = tool_args.get("mode")
                            if is_err or envelope.get("status") != "ok":
                                raise RuntimeError(f"log_and_metrics({mode}) failed: {envelope}")
                            data = envelope.get("data", {})
                            if mode == "summary":
                                if data.get("compression", {}).get("raw_bytes", 0) <= 0:
                                    raise RuntimeError(f"summary raw_bytes <= 0: {envelope}")
                                if not isinstance(data.get("artifact_ref"), str) or not data.get("artifact_ref"):
                                    raise RuntimeError(f"summary missing artifact_ref: {envelope}")
                            elif mode == "search":
                                lines = data.get("log_lines", [])
                                if not any("SMOKE_FTS_MARKER" in str(ln.get("text", "")) for ln in lines):
                                    raise RuntimeError(f"FTS5 search missed SMOKE_FTS_MARKER: {envelope}")
                            elif mode == "metrics":
                                metrics = data.get("metrics", [])
                                loss_vals = [m.get("value_f64") for m in metrics if m.get("name") == "loss"]
                                acc_vals = [m.get("value_f64") for m in metrics if m.get("name") == "acc"]
                                if not any(isinstance(v, (int, float)) and abs(v - 0.412) <= 1e-6 for v in loss_vals):
                                    raise RuntimeError(f"smoke metrics missing loss=0.412: {metrics}")
                                if not any(isinstance(v, (int, float)) and abs(v - 89.5) <= 1e-6 for v in acc_vals):
                                    raise RuntimeError(f"smoke metrics missing acc=89.5: {metrics}")
                            smoke_passed += 1
                        else:
                            smoke_passed += 1
                    else:
                        smoke_passed += 1
                except Exception as exc:
                    smoke_failed += 1
                    print(f"[FAIL] rsi_eval smoke step (method={method}, id={rpc_id}): {exc}", file=sys.stderr)
                    break

            try:
                proc.stdin.close()
            except Exception:
                pass

            drain_deadline = time.monotonic() + 5.0
            while not eof_seen and time.monotonic() < drain_deadline:
                remaining = max(0.05, drain_deadline - time.monotonic())
                try:
                    raw_line = stdout_q.get(timeout=remaining)
                except queue.Empty:
                    break
                if raw_line is None:
                    eof_seen = True
                    break
                try:
                    parsed = json.loads(raw_line.decode("utf-8"))
                    if not isinstance(parsed, dict) or parsed.get("jsonrpc") != "2.0":
                        stdout_clean = False
                except Exception:
                    stdout_clean = False

            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=5)
                smoke_failed += 1
                print("[FAIL] rsi_eval: siftrun-mcp did not exit cleanly on stdin EOF", file=sys.stderr)

            t_out.join(timeout=2)
            t_err.join(timeout=2)

            if rc == 0 and stdout_clean:
                smoke_passed += 1
            else:
                smoke_failed += 1
                print(
                    f"[FAIL] rsi_eval smoke exit/stdout check: returncode={rc}, stdout_clean={stdout_clean}",
                    file=sys.stderr,
                )
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass

    mcp_smoke_passed = smoke_failed == 0 and stdout_clean and smoke_passed > 0
    return smoke_passed, smoke_failed, mcp_smoke_passed, stdout_clean, max_envelope_bytes


def run_eval_harness(cargo_bin: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="siftrun_rsi_harness_") as tmp_dir:
        report_out = pathlib.Path(tmp_dir) / "eval_harness_report.json"
        env = os.environ.copy()
        env["SIFTRUN_EVAL_GROUND_TRUTH"] = str(GROUND_TRUTH_PATH)
        env["SIFTRUN_EVAL_REPORT_OUT"] = str(report_out)
        proc = subprocess.run(
            [
                cargo_bin,
                "test",
                "-p",
                "siftrun-mcp",
                "--test",
                "eval_runner",
                "--locked",
                "--",
                "--exact",
                "eval_logs_and_metrics_harness",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not report_out.is_file():
            print("[FAIL] rsi_eval: eval_runner harness failed", file=sys.stderr)
            print(((proc.stdout or "") + "\n" + (proc.stderr or ""))[-4000:], file=sys.stderr)
            return {
                "raw_bytes_total": 0,
                "compacted_bytes_total": 0,
                "log_compression_ratio": 0.0,
                "raw_to_compacted_factor": 0.0,
                "traceback_recall": 0.0,
                "max_envelope_bytes": 0,
                "true_positives": 0,
                "predicted_total": 0,
                "ground_truth_total": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
        return json.loads(report_out.read_text(encoding="utf-8"))


def run_recovery_scenarios(cargo_bin: str) -> tuple[int, int, list[str], float]:
    spec = json.loads(RECOVERY_SCENARIOS_PATH.read_text(encoding="utf-8"))
    if spec.get("eval_schema_version") != 1:
        raise RuntimeError(f"unsupported recovery_scenarios.json version: {spec.get('eval_schema_version')}")
    scenarios = spec.get("scenarios", [])
    if not scenarios:
        raise RuntimeError("recovery_scenarios.json contains no scenarios")

    proc = subprocess.run(
        [
            cargo_bin,
            "test",
            "-p",
            "siftrun-mcp",
            "--test",
            "recovery_scenarios",
            "--locked",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    test_line_re = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)\b", re.MULTILINE)
    outcomes: dict[str, str] = {}
    for match in test_line_re.finditer(combined):
        outcomes[match.group(1)] = match.group(2)

    passed = 0
    failed_scenarios: list[str] = []
    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        test_name = scenario["test_name"]
        if proc.returncode == 0 and outcomes.get(test_name) == "ok":
            passed += 1
        else:
            failed_scenarios.append(scenario_id)

    total = len(scenarios)
    rate = (passed / total) if total > 0 else 0.0
    if failed_scenarios:
        print(f"[FAIL] rsi_eval: failed recovery scenarios: {failed_scenarios}", file=sys.stderr)
        print(combined[-4000:], file=sys.stderr)
    return passed, total, failed_scenarios, rate


def emit_report(report: dict, out_path: pathlib.Path | None) -> None:
    rendered = json.dumps(report, indent=2) + "\n"
    if out_path is not None:
        if out_path.parent and str(out_path.parent) != ".":
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(rendered.encode("utf-8"))
    sys.stdout.write(rendered)
    sys.stdout.flush()


def main(argv: list[str]) -> int:
    out_path, verify_gates = parse_args(argv)
    timestamp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit = get_git_commit()

    manifest_ok, manifest_errors = verify_manifest()
    if not manifest_ok:
        for err in manifest_errors:
            print(f"[FAIL] rsi_eval manifest: {err}", file=sys.stderr)
        fail_report = {
            "eval_report_version": 1,
            "timestamp_utc": timestamp_utc,
            "git_commit": git_commit,
            "manifest_verified": False,
            "metrics": {
                "test_pass_rate": 0.0,
                "log_compression_ratio": 0.0,
                "metric_extraction_accuracy": 0.0,
                "anomaly_recovery_rate": 0.0,
            },
            "details": {
                "tests": {
                    "passed": 0,
                    "failed": 0,
                    "ignored": 0,
                    "total": 0,
                    "mcp_smoke_passed": False,
                    "stdout_clean": False,
                },
                "log_compaction": {
                    "raw_bytes_total": 0,
                    "compacted_bytes_total": 0,
                    "raw_to_compacted_factor": 0.0,
                    "traceback_recall": 0.0,
                    "max_envelope_bytes": 0,
                },
                "metric_extraction": {
                    "true_positives": 0,
                    "predicted_total": 0,
                    "ground_truth_total": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                },
                "anomaly_recovery": {
                    "passed": 0,
                    "total": 0,
                    "failed_scenarios": [],
                },
            },
            "gates": {
                "min_test_pass_rate": MIN_TEST_PASS_RATE,
                "min_log_compression_ratio": MIN_LOG_COMPRESSION_RATIO,
                "min_traceback_recall": MIN_TRACEBACK_RECALL,
                "max_envelope_bytes": MAX_ENVELOPE_BYTES_GATE,
                "min_metric_extraction_accuracy": MIN_METRIC_EXTRACTION_ACCURACY,
                "min_anomaly_recovery_rate": MIN_ANOMALY_RECOVERY_RATE,
                "gates_passed": False,
            },
        }
        emit_report(fail_report, out_path)
        return 2

    cargo_bin = resolve_cargo()

    cargo_passed, cargo_failed, cargo_ignored, cargo_ok = run_workspace_tests(cargo_bin)
    mcp_bin = locate_mcp_binary(cargo_bin)
    smoke_passed, smoke_failed, mcp_smoke_passed, stdout_clean, smoke_max_env = run_mcp_smoke(mcp_bin)

    tests_passed = cargo_passed + smoke_passed
    tests_failed = cargo_failed + smoke_failed
    tests_ignored = cargo_ignored
    tests_total = tests_passed + tests_failed + tests_ignored
    test_pass_rate = (tests_passed / tests_total) if tests_total > 0 else 0.0
    if not cargo_ok:
        test_pass_rate = min(test_pass_rate, 0.0 if tests_total == 0 else (tests_passed / max(tests_total, 1)))

    harness = run_eval_harness(cargo_bin)
    raw_bytes_total = int(harness["raw_bytes_total"])
    compacted_bytes_total = int(harness["compacted_bytes_total"])
    log_compression_ratio = float(harness["log_compression_ratio"])
    raw_to_compacted_factor = float(harness["raw_to_compacted_factor"])
    traceback_recall = float(harness["traceback_recall"])
    max_envelope_bytes = max(int(harness["max_envelope_bytes"]), smoke_max_env)
    true_positives = int(harness["true_positives"])
    predicted_total = int(harness["predicted_total"])
    ground_truth_total = int(harness["ground_truth_total"])
    precision = float(harness["precision"])
    recall = float(harness["recall"])
    metric_extraction_accuracy = float(harness["f1"])

    rec_passed, rec_total, failed_scenarios, anomaly_recovery_rate = run_recovery_scenarios(cargo_bin)

    gates_passed = (
        manifest_ok
        and cargo_ok
        and tests_total > 0
        and tests_failed == 0
        and tests_ignored == 0
        and mcp_smoke_passed
        and stdout_clean
        and test_pass_rate == MIN_TEST_PASS_RATE
        and log_compression_ratio >= MIN_LOG_COMPRESSION_RATIO
        and traceback_recall == MIN_TRACEBACK_RECALL
        and 0 < max_envelope_bytes <= MAX_ENVELOPE_BYTES_GATE
        and metric_extraction_accuracy >= MIN_METRIC_EXTRACTION_ACCURACY
        and anomaly_recovery_rate >= MIN_ANOMALY_RECOVERY_RATE
        and len(failed_scenarios) == 0
    )

    report = {
        "eval_report_version": 1,
        "timestamp_utc": timestamp_utc,
        "git_commit": git_commit,
        "manifest_verified": True,
        "metrics": {
            "test_pass_rate": round(test_pass_rate, 6),
            "log_compression_ratio": round(log_compression_ratio, 6),
            "metric_extraction_accuracy": round(metric_extraction_accuracy, 6),
            "anomaly_recovery_rate": round(anomaly_recovery_rate, 6),
        },
        "details": {
            "tests": {
                "passed": tests_passed,
                "failed": tests_failed,
                "ignored": tests_ignored,
                "total": tests_total,
                "mcp_smoke_passed": mcp_smoke_passed,
                "stdout_clean": stdout_clean,
            },
            "log_compaction": {
                "raw_bytes_total": raw_bytes_total,
                "compacted_bytes_total": compacted_bytes_total,
                "raw_to_compacted_factor": round(raw_to_compacted_factor, 2),
                "traceback_recall": round(traceback_recall, 6),
                "max_envelope_bytes": max_envelope_bytes,
            },
            "metric_extraction": {
                "true_positives": true_positives,
                "predicted_total": predicted_total,
                "ground_truth_total": ground_truth_total,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(metric_extraction_accuracy, 6),
            },
            "anomaly_recovery": {
                "passed": rec_passed,
                "total": rec_total,
                "failed_scenarios": failed_scenarios,
            },
        },
        "gates": {
            "min_test_pass_rate": MIN_TEST_PASS_RATE,
            "min_log_compression_ratio": MIN_LOG_COMPRESSION_RATIO,
            "min_traceback_recall": MIN_TRACEBACK_RECALL,
            "max_envelope_bytes": MAX_ENVELOPE_BYTES_GATE,
            "min_metric_extraction_accuracy": MIN_METRIC_EXTRACTION_ACCURACY,
            "min_anomaly_recovery_rate": MIN_ANOMALY_RECOVERY_RATE,
            "gates_passed": gates_passed,
        },
    }

    emit_report(report, out_path)
    if verify_gates and not gates_passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
PY
