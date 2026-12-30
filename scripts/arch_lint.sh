#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN=""
for cand in python3 python; do
  if command -v "${cand}" >/dev/null 2>&1; then
    if "${cand}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
      PYTHON_BIN="${cand}"
      break
    fi
  fi
done

if [ -z "${PYTHON_BIN}" ]; then
  echo "[FAIL] SR000: Python 3.11+ (python3 or python) is required to run scripts/arch_lint.sh" >&2
  exit 1
fi

export SIFTRUN_REPO_ROOT="${REPO_ROOT}"

exec "${PYTHON_BIN}" - "$@" <<'PY'
import hashlib
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib

REPO_ROOT = pathlib.Path(os.environ["SIFTRUN_REPO_ROOT"]).resolve()

FORBIDDEN_CRATES = {
    "anyhow",
    "async-trait",
    "lazy_static",
    "once_cell",
    "reqwest",
    "hyper",
    "chrono",
    "regex",
    "clap",
    "tracing-subscriber",
}

CORE_FORBIDDEN_DEPS = {
    "tokio",
    "rusqlite",
    "russh",
    "rmcp",
    "reqwest",
    "hyper",
    "sqlx",
}

L1_CRATES = {
    "siftrun-store",
    "siftrun-exec",
    "siftrun-log",
    "siftrun-worker",
    "siftrun-ingest",
}

DEFAULT_FEATURES_FALSE_REQUIRED = {
    "rmcp",
    "tokio",
    "rusqlite",
    "russh",
}

FORBIDDEN_ALLOW_LINTS = (
    "clippy::unwrap_used",
    "clippy::expect_used",
    "clippy::panic",
    "clippy::print_stdout",
    "clippy::dbg_macro",
    "clippy::todo",
    "clippy::unimplemented",
    "clippy::all",
    "warnings",
    "unsafe_code",
    "unused_must_use",
)

SR011_MIN_ENTRIES = 14

SR011_REQUIRED_GOVERNANCE_FILES = (
    ".github/workflows/ci.yml",
    "evals/.gitattributes",
    "evals/MANIFEST.sha256",
    "scripts/arch_lint.sh",
    "scripts/rsi_eval.sh",
)

SR011_REQUIRED_DAY1_EVAL_FILES = (
    "evals/.gitattributes",
    "evals/baseline_day1.json",
    "evals/logs/01_pytorch_tqdm_noisy.log",
    "evals/logs/02_hf_trainer_json_metrics.log",
    "evals/logs/03_cuda_oom_traceback.log",
    "evals/logs/04_nan_divergence_table.log",
    "evals/logs/05_stress_2mb_repetitive.log",
    "evals/mcp_smoke_transcript.jsonl",
    "evals/metrics_ground_truth.json",
    "evals/recovery_scenarios.json",
)

SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def scan_rust_comments(source: str, label: str) -> list[str]:
    violations: list[str] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def advance_one() -> str:
        nonlocal i, line, col
        ch = source[i]
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        return ch

    while i < n:
        ch = source[i]
        prev_is_ident = i > 0 and is_ident_char(source[i - 1])

        if not prev_is_ident and ch in ("r", "b", "c"):
            j = i
            if source[j : j + 2] in ("br", "cr"):
                j += 2
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    while i <= j:
                        advance_one()
                    end_delim = '"' + ("#" * hashes)
                    while i < n:
                        if source.startswith(end_delim, i):
                            for _ in range(len(end_delim)):
                                advance_one()
                            break
                        advance_one()
                    continue
            elif ch == "r":
                j += 1
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    while i <= j:
                        advance_one()
                    end_delim = '"' + ("#" * hashes)
                    while i < n:
                        if source.startswith(end_delim, i):
                            for _ in range(len(end_delim)):
                                advance_one()
                            break
                        advance_one()
                    continue
            elif source[j : j + 2] in ('b"', 'c"'):
                advance_one()
                advance_one()
                while i < n:
                    c2 = advance_one()
                    if c2 == "\\" and i < n:
                        advance_one()
                    elif c2 == '"':
                        break
                continue
            elif source[j : j + 2] == "b'":
                advance_one()
                advance_one()
                if i < n and source[i] == "\\":
                    advance_one()
                    while i < n and source[i] != "'" and source[i] != "\n":
                        advance_one()
                    if i < n and source[i] == "'":
                        advance_one()
                elif i + 1 < n and source[i + 1] == "'":
                    advance_one()
                    advance_one()
                continue

        if ch == '"':
            advance_one()
            while i < n:
                c2 = advance_one()
                if c2 == "\\" and i < n:
                    advance_one()
                elif c2 == '"':
                    break
            continue

        if ch == "'":
            if i + 1 < n and source[i + 1] == "\\":
                j = i + 2
                while j < n and source[j] not in ("'", "\n") and (j - i) <= 12:
                    j += 1
                if j < n and source[j] == "'":
                    while i <= j:
                        advance_one()
                    continue
            elif i + 2 < n and source[i + 1] not in ("'", "\n") and source[i + 2] == "'":
                advance_one()
                advance_one()
                advance_one()
                continue
            advance_one()
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            violations.append(f"[FAIL] SR001 {label}:{line}:{col}: line comment '//' is forbidden")
            while i < n and source[i] != "\n":
                advance_one()
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            violations.append(f"[FAIL] SR001 {label}:{line}:{col}: block comment '/*' is forbidden")
            advance_one()
            advance_one()
            depth = 1
            while i < n and depth > 0:
                if source[i : i + 2] == "/*":
                    advance_one()
                    advance_one()
                    depth += 1
                elif source[i : i + 2] == "*/":
                    advance_one()
                    advance_one()
                    depth -= 1
                else:
                    advance_one()
            continue

        advance_one()

    return violations


def strip_rust_string_literals(source: str) -> str:
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        prev_is_ident = i > 0 and is_ident_char(source[i - 1])
        if not prev_is_ident and ch in ("r", "b", "c"):
            j = i
            prefix_len = 0
            if source[j : j + 2] in ("br", "cr"):
                prefix_len = 2
            elif ch == "r":
                prefix_len = 1
            if prefix_len > 0:
                j += prefix_len
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    out.append(" " * (j - i + 1))
                    i = j + 1
                    end_delim = '"' + ("#" * hashes)
                    while i < n:
                        if source.startswith(end_delim, i):
                            out.append(" " * len(end_delim))
                            i += len(end_delim)
                            break
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                    continue
            if source[i : i + 2] in ('b"', 'c"'):
                out.append("  ")
                i += 2
                while i < n:
                    c2 = source[i]
                    i += 1
                    if c2 == "\\" and i < n:
                        out.append(" ")
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                    elif c2 == '"':
                        out.append(" ")
                        break
                    else:
                        out.append("\n" if c2 == "\n" else " ")
                continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c2 = source[i]
                i += 1
                if c2 == "\\" and i < n:
                    out.append(" ")
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
                elif c2 == '"':
                    out.append(" ")
                    break
                else:
                    out.append("\n" if c2 == "\n" else " ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_cfg_test_blocks(source: str) -> str:
    pattern = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
    chars = list(source)
    n = len(source)
    pos = 0
    while True:
        match = pattern.search(source, pos)
        if not match:
            break
        idx = match.end()
        while idx < n and source[idx] not in "{;":
            idx += 1
        if idx >= n:
            break
        if source[idx] == ";":
            for k in range(match.start(), idx + 1):
                if chars[k] != "\n":
                    chars[k] = " "
            pos = idx + 1
            continue
        depth = 0
        end = idx
        while end < n:
            if source[end] == "{":
                depth += 1
            elif source[end] == "}":
                depth -= 1
                if depth == 0:
                    end += 1
                    break
            end += 1
        for k in range(match.start(), end):
            if chars[k] != "\n":
                chars[k] = " "
        pos = end
    return "".join(chars)


def find_rs_files(root: pathlib.Path) -> list[pathlib.Path]:
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return []
    return sorted(crates_dir.rglob("*.rs"))


def rel(path: pathlib.Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def check_sr001(rs_files: list[pathlib.Path]) -> list[str]:
    violations: list[str] = []
    for path in rs_files:
        text = path.read_text(encoding="utf-8")
        violations.extend(scan_rust_comments(text, rel(path)))
    return violations


def load_workspace_dag() -> dict[str, set[str]]:
    cargo_bin = shutil.which("cargo")
    if not cargo_bin:
        candidate = pathlib.Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        if candidate.is_file():
            cargo_bin = str(candidate)
    if cargo_bin:
        proc = subprocess.run(
            [cargo_bin, "metadata", "--no-deps", "--format-version", "1"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            meta = json.loads(proc.stdout)
            ws_names = {pkg["name"] for pkg in meta.get("packages", [])}
            dag: dict[str, set[str]] = {}
            for pkg in meta.get("packages", []):
                deps: set[str] = set()
                for dep in pkg.get("dependencies", []):
                    if dep.get("path") is not None or dep.get("name") in ws_names:
                        deps.add(dep["name"])
                dag[pkg["name"]] = deps
            return dag

    dag = {}
    crates_dir = REPO_ROOT / "crates"
    ws_names = set()
    manifests: list[tuple[str, dict]] = []
    if crates_dir.is_dir():
        for toml_path in sorted(crates_dir.glob("*/Cargo.toml")):
            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            name = data.get("package", {}).get("name")
            if name:
                ws_names.add(name)
                manifests.append((name, data))
    for name, data in manifests:
        deps: set[str] = set()
        for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
            for dep_name in data.get(sec, {}).keys():
                if dep_name in ws_names:
                    deps.add(dep_name)
        dag[name] = deps
    return dag


def check_sr002() -> list[str]:
    violations: list[str] = []
    dag = load_workspace_dag()
    if not dag:
        return ["[FAIL] SR002 Cargo.toml: no workspace packages discovered"]
    for pkg, deps in sorted(dag.items()):
        if pkg == "siftrun-core":
            if deps:
                violations.append(
                    f"[FAIL] SR002 crates/siftrun-core/Cargo.toml: siftrun-core must have zero workspace dependencies, found {sorted(deps)}"
                )
        elif pkg in L1_CRATES:
            illegal = deps - {"siftrun-core"}
            if illegal:
                violations.append(
                    f"[FAIL] SR002 crates/{pkg}/Cargo.toml: L1 crate may only depend on siftrun-core, found illegal deps {sorted(illegal)}"
                )
        elif pkg == "siftrun-mcp":
            illegal = deps - ({"siftrun-core"} | L1_CRATES)
            if illegal:
                violations.append(
                    f"[FAIL] SR002 crates/siftrun-mcp/Cargo.toml: unexpected workspace deps {sorted(illegal)}"
                )
        else:
            violations.append(
                f"[FAIL] SR002 Cargo.toml: unclassified workspace crate '{pkg}' violates DAG whitelist"
            )
    return violations


def check_sr003() -> list[str]:
    violations: list[str] = []
    core_dir = REPO_ROOT / "crates" / "siftrun-core"
    core_toml = core_dir / "Cargo.toml"
    if not core_toml.is_file():
        return ["[FAIL] SR003 crates/siftrun-core/Cargo.toml: missing manifest"]
    raw_toml = core_toml.read_text(encoding="utf-8")
    if "manusift" in raw_toml.lower():
        violations.append("[FAIL] SR003 crates/siftrun-core/Cargo.toml: mentions forbidden external tool name")
    parsed = tomllib.loads(raw_toml)
    for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
        for dep_name in parsed.get(sec, {}).keys():
            if dep_name in CORE_FORBIDDEN_DEPS:
                violations.append(
                    f"[FAIL] SR003 crates/siftrun-core/Cargo.toml: forbidden heavy dependency '{dep_name}' in [{sec}]"
                )
    src_dir = core_dir / "src"
    forbidden_patterns = [
        (re.compile(r"\b(tokio|rusqlite|russh|rmcp|reqwest|hyper|sqlx)\b"), "heavy crate reference"),
        (re.compile(r"\bstd::process\b"), "std::process"),
        (re.compile(r"\bstd::net\b"), "std::net"),
        (re.compile(r"\bstd::fs\b"), "std::fs"),
    ]
    if src_dir.is_dir():
        for rs in sorted(src_dir.rglob("*.rs")):
            text = rs.read_text(encoding="utf-8")
            no_strings = strip_rust_string_literals(text)
            for lineno, line_text in enumerate(no_strings.splitlines(), start=1):
                for pat, label in forbidden_patterns:
                    if pat.search(line_text):
                        violations.append(
                            f"[FAIL] SR003 {rel(rs)}:{lineno}: forbidden {label} in siftrun-core"
                        )
    for rs in sorted(core_dir.rglob("*.rs")):
        text = rs.read_text(encoding="utf-8")
        if "manusift" in text.lower():
            violations.append(f"[FAIL] SR003 {rel(rs)}:1: mentions forbidden external tool name")
    return violations


def iter_production_src_files(rs_files: list[pathlib.Path]) -> list[pathlib.Path]:
    result: list[pathlib.Path] = []
    for path in rs_files:
        parts = path.relative_to(REPO_ROOT).parts
        if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
            result.append(path)
    return result


def check_sr004(rs_files: list[pathlib.Path]) -> list[str]:
    violations: list[str] = []
    patterns = [
        (re.compile(r"\bprint!\s*\("), "print!"),
        (re.compile(r"\bprintln!\s*\("), "println!"),
        (re.compile(r"\bdbg!\s*\("), "dbg!"),
        (re.compile(r"\bstd::io::stdout\b"), "std::io::stdout"),
        (re.compile(r"\btokio::io::stdout\b"), "tokio::io::stdout"),
    ]
    for rs in iter_production_src_files(rs_files):
        text = rs.read_text(encoding="utf-8")
        prod = strip_rust_string_literals(strip_cfg_test_blocks(text))
        for lineno, line_text in enumerate(prod.splitlines(), start=1):
            for pat, label in patterns:
                if pat.search(line_text):
                    violations.append(f"[FAIL] SR004 {rel(rs)}:{lineno}: forbidden {label} in production code")
    return violations


def check_sr005(rs_files: list[pathlib.Path]) -> list[str]:
    violations: list[str] = []
    line_patterns = [
        (re.compile(r"\bstatic\s+mut\b"), "static mut"),
        (re.compile(r"\.unwrap\s*\("), ".unwrap("),
        (re.compile(r"\.expect\s*\("), ".expect("),
        (re.compile(r"\bpanic!\s*\("), "panic!("),
        (re.compile(r"\btodo!\s*\("), "todo!("),
        (re.compile(r"\bunimplemented!\s*\("), "unimplemented!("),
    ]
    static_stmt_re = re.compile(r"\bstatic\s+[A-Z0-9_]+\s*:[^;]+;", re.DOTALL)
    cell_re = re.compile(r"\b(Mutex|RwLock|RefCell|Atomic[A-Za-z0-9_]*)\b")
    lazy_re = re.compile(r"\b(OnceLock|LazyLock)\b")

    for rs in iter_production_src_files(rs_files):
        text = rs.read_text(encoding="utf-8")
        prod = strip_rust_string_literals(strip_cfg_test_blocks(text))
        for lineno, line_text in enumerate(prod.splitlines(), start=1):
            for pat, label in line_patterns:
                if pat.search(line_text):
                    violations.append(f"[FAIL] SR005 {rel(rs)}:{lineno}: forbidden {label} in production code")
        for match in static_stmt_re.finditer(prod):
            stmt = match.group(0)
            if lazy_re.search(stmt) and cell_re.search(stmt):
                lineno = prod.count("\n", 0, match.start()) + 1
                violations.append(
                    f"[FAIL] SR005 {rel(rs)}:{lineno}: forbidden global mutable singleton static"
                )
    return violations


def check_sr006() -> list[str]:
    violations: list[str] = []
    gitignore = REPO_ROOT / ".gitignore"
    if not gitignore.is_file():
        violations.append("[FAIL] SR006 .gitignore: missing root .gitignore")
    else:
        lines = [ln.strip() for ln in gitignore.read_text(encoding="utf-8").splitlines()]
        if "/docs/" not in lines and "docs/" not in lines:
            violations.append("[FAIL] SR006 .gitignore: must contain '/docs/' or 'docs/'")
    proc = subprocess.run(
        ["git", "ls-files", "docs/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        violations.append(f"[FAIL] SR006 git: failed to run 'git ls-files docs/': {proc.stderr.strip()}")
    elif proc.stdout.strip():
        violations.append(
            f"[FAIL] SR006 docs/: tracked files found under docs/: {proc.stdout.strip().splitlines()}"
        )
    return violations


def check_dep_table(file_label: str, table: dict, section: str) -> list[str]:
    violations: list[str] = []
    for dep_name, spec in table.items():
        if dep_name in FORBIDDEN_CRATES:
            violations.append(f"[FAIL] SR007 {file_label}: forbidden crate '{dep_name}' in [{section}]")
        if not isinstance(spec, dict):
            if dep_name in DEFAULT_FEATURES_FALSE_REQUIRED:
                violations.append(
                    f"[FAIL] SR007 {file_label}: '{dep_name}' in [{section}] must set default-features = false"
                )
            continue
        features = set(spec.get("features", []))
        if dep_name == "tokio" and ({"full", "macros"} & features):
            violations.append(
                f"[FAIL] SR007 {file_label}: tokio in [{section}] forbids features full/macros"
            )
        if dep_name == "rmcp" and "macros" in features:
            violations.append(f"[FAIL] SR007 {file_label}: rmcp in [{section}] forbids feature macros")
        if dep_name in DEFAULT_FEATURES_FALSE_REQUIRED:
            if spec.get("workspace") is True:
                if spec.get("default-features") is True:
                    violations.append(
                        f"[FAIL] SR007 {file_label}: '{dep_name}' in [{section}] must not re-enable default-features"
                    )
            else:
                if spec.get("default-features") is not False:
                    violations.append(
                        f"[FAIL] SR007 {file_label}: '{dep_name}' in [{section}] must explicitly set default-features = false"
                    )
    return violations


def check_sr007() -> list[str]:
    violations: list[str] = []
    root_toml = REPO_ROOT / "Cargo.toml"
    if not root_toml.is_file():
        return ["[FAIL] SR007 Cargo.toml: missing root Cargo.toml"]
    root_data = tomllib.loads(root_toml.read_text(encoding="utf-8"))
    ws_pkg = root_data.get("workspace", {}).get("package", {})
    if ws_pkg.get("rust-version") != "1.89":
        violations.append(
            f"[FAIL] SR007 Cargo.toml: workspace.package.rust-version must be '1.89', got {ws_pkg.get('rust-version')!r}"
        )
    if ws_pkg.get("edition") != "2024":
        violations.append(
            f"[FAIL] SR007 Cargo.toml: workspace.package.edition must be '2024', got {ws_pkg.get('edition')!r}"
        )
    ws_deps = root_data.get("workspace", {}).get("dependencies", {})
    violations.extend(check_dep_table("Cargo.toml", ws_deps, "workspace.dependencies"))
    for crate_toml in sorted((REPO_ROOT / "crates").glob("*/Cargo.toml")):
        cdata = tomllib.loads(crate_toml.read_text(encoding="utf-8"))
        for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
            if sec in cdata:
                violations.extend(check_dep_table(rel(crate_toml), cdata[sec], sec))
    return violations


def check_sr008() -> list[str]:
    violations: list[str] = []
    core_src = REPO_ROOT / "crates" / "siftrun-core" / "src"
    if not core_src.is_dir():
        return ["[FAIL] SR008 crates/siftrun-core/src: missing directory"]
    combined = "\n".join(p.read_text(encoding="utf-8") for p in sorted(core_src.rglob("*.rs")))
    required_consts = [
        ("ENVELOPE_VERSION", r"pub\s+const\s+ENVELOPE_VERSION\s*:\s*u32\s*=\s*\d+\s*;"),
        ("SQLITE_SCHEMA_VERSION", r"pub\s+const\s+SQLITE_SCHEMA_VERSION\s*:\s*u32\s*=\s*\d+\s*;"),
        ("AUDIT_SUMMARY_SCHEMA_VERSION", r"pub\s+const\s+AUDIT_SUMMARY_SCHEMA_VERSION\s*:\s*u32\s*=\s*\d+\s*;"),
        ("CONFIG_SCHEMA_VERSION", r"pub\s+const\s+CONFIG_SCHEMA_VERSION\s*:\s*u32\s*=\s*\d+\s*;"),
        ("MAX_ENVELOPE_BYTES", r"pub\s+const\s+MAX_ENVELOPE_BYTES\s*:\s*usize\s*=\s*4096\s*;"),
    ]
    for name, pat in required_consts:
        if not re.search(pat, combined):
            violations.append(
                f"[FAIL] SR008 crates/siftrun-core/src: missing or modified frozen constant {name}"
            )
    return violations


def lint_level(val) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("level")
    return None


def check_sr009(rs_files: list[pathlib.Path]) -> list[str]:
    violations: list[str] = []
    inner_allow_re = re.compile(r"#!\s*\[\s*allow\s*\(")
    attr_allow_re = re.compile(r"#\s*\[\s*allow\s*\(([^)]*)\)")
    for rs in rs_files:
        text = strip_rust_string_literals(rs.read_text(encoding="utf-8"))
        for lineno, line_text in enumerate(text.splitlines(), start=1):
            if inner_allow_re.search(line_text):
                violations.append(f"[FAIL] SR009 {rel(rs)}:{lineno}: '#![allow(...)]' is forbidden")
            for match in attr_allow_re.finditer(line_text):
                body = match.group(1)
                for lint in FORBIDDEN_ALLOW_LINTS:
                    if lint in body:
                        violations.append(
                            f"[FAIL] SR009 {rel(rs)}:{lineno}: '#[allow({lint})]' is forbidden"
                        )
    root_toml = REPO_ROOT / "Cargo.toml"
    if root_toml.is_file():
        data = tomllib.loads(root_toml.read_text(encoding="utf-8"))
        lints = data.get("workspace", {}).get("lints", {})
        rust_lints = lints.get("rust", {})
        clippy_lints = lints.get("clippy", {})
        if lint_level(rust_lints.get("unsafe_code")) != "forbid":
            violations.append("[FAIL] SR009 Cargo.toml: workspace.lints.rust.unsafe_code must be 'forbid'")
        if lint_level(rust_lints.get("unused_must_use")) not in ("deny", "forbid"):
            violations.append("[FAIL] SR009 Cargo.toml: workspace.lints.rust.unused_must_use must be 'deny'")
        required_clippy = (
            "all",
            "unwrap_used",
            "expect_used",
            "panic",
            "todo",
            "unimplemented",
            "print_stdout",
            "dbg_macro",
            "exit",
        )
        for key in required_clippy:
            if lint_level(clippy_lints.get(key)) not in ("deny", "forbid"):
                violations.append(
                    f"[FAIL] SR009 Cargo.toml: workspace.lints.clippy.{key} must be 'deny' or 'forbid'"
                )
    return violations


def check_sr010() -> list[str]:
    violations: list[str] = []
    lock_path = REPO_ROOT / "Cargo.lock"
    if not lock_path.is_file():
        violations.append("[FAIL] SR010 Cargo.lock: file does not exist at repository root")
        return violations
    ign = subprocess.run(
        ["git", "check-ignore", "-q", "Cargo.lock"],
        cwd=str(REPO_ROOT),
        capture_output=True,
    )
    if ign.returncode == 0:
        violations.append("[FAIL] SR010 Cargo.lock: ignored by .gitignore")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "Cargo.lock"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if tracked.returncode != 0:
        violations.append("[FAIL] SR010 Cargo.lock: not tracked by git")
    return violations


def parse_sha256_file(
    file_path: pathlib.Path,
    fail_prefix_file: str,
    fail_prefix_line: str,
    require_evals_prefix: bool,
) -> tuple[dict[str, str], list[str]]:
    violations: list[str] = []
    raw_bytes = file_path.read_bytes()
    if b"\r" in raw_bytes:
        violations.append(f"{fail_prefix_file}: must use LF line endings (found CR byte)")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        violations.append(f"{fail_prefix_file}: invalid UTF-8 encoding")
        return {}, violations

    entries: dict[str, str] = {}
    prev_path: str | None = None
    for lineno, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.rstrip("\r")
        if line == "":
            continue
        match = SHA256_LINE_RE.match(line)
        if not match:
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: invalid format, expected '<64-lowercase-hex>  <posix-rel-path>'"
            )
            continue
        digest, rel_path = match.group(1), match.group(2)
        if "\\" in rel_path:
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: path must use POSIX forward slashes: '{rel_path}'"
            )
            continue
        if rel_path.startswith("/") or rel_path.endswith("/") or rel_path != rel_path.strip():
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: illegal path '{rel_path}'"
            )
            continue
        norm = pathlib.PurePosixPath(rel_path)
        if (
            norm.is_absolute()
            or ".." in norm.parts
            or not norm.parts
            or norm.as_posix() != rel_path
            or rel_path == "."
        ):
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: illegal or non-canonical relative path '{rel_path}'"
            )
            continue
        if require_evals_prefix and (
            norm.parts[0] != "evals" or rel_path == "evals/MANIFEST.sha256"
        ):
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: illegal manifest path '{rel_path}'"
            )
            continue
        if rel_path in entries:
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: duplicate path '{rel_path}'"
            )
            continue
        if prev_path is not None and rel_path < prev_path:
            violations.append(
                f"{fail_prefix_line.format(lineno=lineno)}: paths must be sorted in ascending lexicographical order ('{rel_path}' after '{prev_path}')"
            )
        prev_path = rel_path
        entries[rel_path] = digest

    if not entries:
        violations.append(f"{fail_prefix_file}: file contains no valid sha256 entries")
    return entries, violations


def check_sr011_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    lock_path = root / ".siftrun-eval.sha256"
    if not lock_path.is_file():
        violations.append(
            "[FAIL] SR011 .siftrun-eval.sha256: file does not exist at repository root"
        )
        return violations

    ign = subprocess.run(
        ["git", "check-ignore", "-q", ".siftrun-eval.sha256"],
        cwd=str(root),
        capture_output=True,
    )
    if ign.returncode == 0:
        violations.append("[FAIL] SR011 .siftrun-eval.sha256: ignored by .gitignore")

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".siftrun-eval.sha256"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if tracked.returncode != 0:
        violations.append("[FAIL] SR011 .siftrun-eval.sha256: not tracked by git")

    lock_entries, lock_errs = parse_sha256_file(
        lock_path,
        "[FAIL] SR011 .siftrun-eval.sha256",
        "[FAIL] SR011 .siftrun-eval.sha256:{lineno}",
        require_evals_prefix=False,
    )
    violations.extend(lock_errs)

    if len(lock_entries) < SR011_MIN_ENTRIES:
        violations.append(
            f"[FAIL] SR011 coverage: .siftrun-eval.sha256 has {len(lock_entries)} entries, ratchet requires >= {SR011_MIN_ENTRIES}"
        )

    for req in SR011_REQUIRED_GOVERNANCE_FILES:
        if req not in lock_entries:
            violations.append(
                f"[FAIL] SR011 coverage: missing required governance entry '{req}' in .siftrun-eval.sha256"
            )

    evals_dir = root / "evals"
    if not evals_dir.is_dir():
        violations.append("[FAIL] SR011 coverage: missing evals/ directory")
    else:
        actual_eval_files = sorted(
            p.relative_to(root).as_posix()
            for p in evals_dir.rglob("*")
            if p.is_file()
        )
        for rel_path in actual_eval_files:
            if rel_path not in lock_entries:
                violations.append(
                    f"[FAIL] SR011 coverage: unregistered file under evals/: '{rel_path}'"
                )

    for rel_path, expected_hex in sorted(lock_entries.items()):
        target = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        if not target.is_file():
            violations.append(f"[FAIL] SR011 checksum mismatch: {rel_path} file is missing")
            continue
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            violations.append(
                f"[FAIL] SR011 checksum mismatch: {rel_path} expected {expected_hex}, got {actual_hex}"
            )

    manifest_path = root / "evals" / "MANIFEST.sha256"
    if not manifest_path.is_file():
        violations.append("[FAIL] SR011 manifest sync: evals/MANIFEST.sha256 is missing")
    else:
        manifest_entries, manifest_errs = parse_sha256_file(
            manifest_path,
            "[FAIL] SR011 manifest sync: evals/MANIFEST.sha256",
            "[FAIL] SR011 manifest sync: evals/MANIFEST.sha256:{lineno}",
            require_evals_prefix=True,
        )
        violations.extend(manifest_errs)
        for req in SR011_REQUIRED_DAY1_EVAL_FILES:
            if req not in manifest_entries:
                violations.append(
                    f"[FAIL] SR011 manifest sync: missing required Day 1 fixture '{req}' in evals/MANIFEST.sha256"
                )
            if req not in lock_entries:
                violations.append(
                    f"[FAIL] SR011 manifest sync: missing required Day 1 fixture '{req}' in .siftrun-eval.sha256"
                )
        for rel_path, manifest_hex in sorted(manifest_entries.items()):
            if rel_path not in lock_entries:
                violations.append(
                    f"[FAIL] SR011 manifest sync: '{rel_path}' in evals/MANIFEST.sha256 is missing from .siftrun-eval.sha256"
                )
            elif lock_entries[rel_path] != manifest_hex:
                violations.append(
                    f"[FAIL] SR011 manifest sync: digest mismatch for '{rel_path}' (MANIFEST={manifest_hex}, lock={lock_entries[rel_path]})"
                )
        lock_eval_paths = sorted(
            p for p in lock_entries if p.startswith("evals/") and p != "evals/MANIFEST.sha256"
        )
        for rel_path in lock_eval_paths:
            if rel_path not in manifest_entries:
                violations.append(
                    f"[FAIL] SR011 manifest sync: '{rel_path}' in .siftrun-eval.sha256 is missing from evals/MANIFEST.sha256"
                )

    return violations


def check_sr011() -> list[str]:
    return check_sr011_in_root(REPO_ROOT)


def rmtree_force(path: pathlib.Path) -> None:
    def handle_remove_readonly(func, target, _exc_info):
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(target)

    if path.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=handle_remove_readonly)
        else:
            shutil.rmtree(path, onerror=handle_remove_readonly)


def write_sha256_manifest(target: pathlib.Path, entries: dict[str, str]) -> None:
    lines = [f"{entries[k]}  {k}" for k in sorted(entries.keys())]
    target.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def build_synthetic_sr011_repo(root: pathlib.Path) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    seed_files: dict[str, bytes] = {
        ".github/workflows/ci.yml": b"name: synthetic-ci\n",
        "scripts/arch_lint.sh": b"#!/usr/bin/env bash\nexit 0\n",
        "scripts/rsi_eval.sh": b"#!/usr/bin/env bash\nexit 0\n",
    }
    for rel_path in SR011_REQUIRED_DAY1_EVAL_FILES:
        seed_files[rel_path] = f"synthetic fixture payload for {rel_path}\n".encode("utf-8")

    for rel_path, content in seed_files.items():
        dest = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    manifest_entries: dict[str, str] = {}
    for rel_path in SR011_REQUIRED_DAY1_EVAL_FILES:
        digest = hashlib.sha256(seed_files[rel_path]).hexdigest()
        manifest_entries[rel_path] = digest
    manifest_path = root / "evals" / "MANIFEST.sha256"
    write_sha256_manifest(manifest_path, manifest_entries)

    lock_entries: dict[str, str] = dict(manifest_entries)
    lock_entries["evals/MANIFEST.sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for rel_path in (".github/workflows/ci.yml", "scripts/arch_lint.sh", "scripts/rsi_eval.sh"):
        lock_entries[rel_path] = hashlib.sha256(seed_files[rel_path]).hexdigest()
    lock_path = root / ".siftrun-eval.sha256"
    write_sha256_manifest(lock_path, lock_entries)

    init_proc = subprocess.run(
        ["git", "init", "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if init_proc.returncode != 0:
        raise RuntimeError(f"git init failed in self-test sandbox: {init_proc.stderr.strip()}")
    add_proc = subprocess.run(
        ["git", "add", ".siftrun-eval.sha256"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if add_proc.returncode != 0:
        raise RuntimeError(f"git add failed in self-test sandbox: {add_proc.stderr.strip()}")
    return lock_entries


def run_sr011_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr011_selftest_"))
    failures = 0
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr011_repo(base_dir)
        base_errs = check_sr011_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR011 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR011 self-test baseline: clean synthetic repo passes")

        case1_dir = sandbox_root / "case1_tamper_byte"
        build_synthetic_sr011_repo(case1_dir)
        target1 = case1_dir / "evals" / "logs" / "01_pytorch_tqdm_noisy.log"
        orig1 = bytearray(target1.read_bytes())
        orig1[0] ^= 0x01
        target1.write_bytes(bytes(orig1))
        errs1 = check_sr011_in_root(case1_dir)
        if any("SR011 checksum mismatch:" in e and "01_pytorch_tqdm_noisy.log" in e for e in errs1):
            print("[PASS] SR011 self-test 1/4: single-byte fixture tamper rejected (checksum mismatch)")
        else:
            failures += 1
            print(f"[FAIL] SR011 self-test 1/4: expected checksum mismatch, got {errs1}")

        case2_dir = sandbox_root / "case2_unregistered_eval"
        build_synthetic_sr011_repo(case2_dir)
        (case2_dir / "evals" / "unregistered_probe.txt").write_bytes(b"rogue\n")
        errs2 = check_sr011_in_root(case2_dir)
        if any("SR011 coverage:" in e and "unregistered_probe.txt" in e for e in errs2):
            print("[PASS] SR011 self-test 2/4: unregistered file under evals/ rejected (coverage)")
        else:
            failures += 1
            print(f"[FAIL] SR011 self-test 2/4: expected coverage violation, got {errs2}")

        case3_dir = sandbox_root / "case3_ratchet_delete"
        lock3 = build_synthetic_sr011_repo(case3_dir)
        del lock3["scripts/rsi_eval.sh"]
        write_sha256_manifest(case3_dir / ".siftrun-eval.sha256", lock3)
        errs3 = check_sr011_in_root(case3_dir)
        has_ratchet = any("SR011 coverage:" in e and "ratchet" in e for e in errs3)
        has_gov = any("SR011 coverage:" in e and "scripts/rsi_eval.sh" in e for e in errs3)
        if has_ratchet and has_gov:
            print("[PASS] SR011 self-test 3/4: deleted governance entry and <14 ratchet rejected (coverage)")
        else:
            failures += 1
            print(f"[FAIL] SR011 self-test 3/4: expected coverage+ratchet violation, got {errs3}")

        case4_dir = sandbox_root / "case4_manifest_desync"
        lock4 = build_synthetic_sr011_repo(case4_dir)
        manifest4_path = case4_dir / "evals" / "MANIFEST.sha256"
        manifest4_lines = manifest4_path.read_text(encoding="utf-8").splitlines()
        mutated_lines: list[str] = []
        for ln in manifest4_lines:
            if ln.endswith("  evals/baseline_day1.json"):
                flipped = ("0" if ln[0] != "0" else "1") + ln[1:]
                mutated_lines.append(flipped)
            else:
                mutated_lines.append(ln)
        manifest4_path.write_bytes(("\n".join(mutated_lines) + "\n").encode("utf-8"))
        lock4["evals/MANIFEST.sha256"] = hashlib.sha256(manifest4_path.read_bytes()).hexdigest()
        write_sha256_manifest(case4_dir / ".siftrun-eval.sha256", lock4)
        errs4 = check_sr011_in_root(case4_dir)
        has_sync = any("SR011 manifest sync:" in e and "evals/baseline_day1.json" in e for e in errs4)
        has_checksum = any("SR011 checksum mismatch:" in e for e in errs4)
        if has_sync and not has_checksum:
            print("[PASS] SR011 self-test 4/4: MANIFEST.sha256 digest desync rejected (manifest sync)")
        else:
            failures += 1
            print(f"[FAIL] SR011 self-test 4/4: expected isolated manifest sync violation, got {errs4}")
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr011 self-test failed with {failures} failure(s)")
        return 1
    print("sr011 self-test passed: baseline clean + all 4 negative tamper cases rejected")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "--sr001-file":
        target = pathlib.Path(argv[2])
        if not target.is_absolute():
            target = REPO_ROOT / target
        errs = scan_rust_comments(target.read_text(encoding="utf-8"), str(argv[2]))
        for err in errs:
            print(err)
        return 0 if not errs else 1

    if len(argv) == 2 and argv[1] == "--sr011-self-test":
        return run_sr011_self_test()

    if len(argv) > 1:
        print(f"[FAIL] SR000: unrecognized arguments: {argv[1:]}", file=sys.stderr)
        return 1

    rs_files = find_rs_files(REPO_ROOT)
    checks = [
        ("SR001", "Zero comments in .rs files", lambda: check_sr001(rs_files)),
        ("SR002", "Workspace acyclic DAG", check_sr002),
        ("SR003", "siftrun-core purity", check_sr003),
        ("SR004", "MCP stdio stdout purity", lambda: check_sr004(rs_files)),
        ("SR005", "Zero global mutable state and production panics", lambda: check_sr005(rs_files)),
        ("SR006", "docs/ never tracked in git", check_sr006),
        ("SR007", "Minimal dependencies and feature discipline", check_sr007),
        ("SR008", "Frozen version and envelope constants", check_sr008),
        ("SR009", "Ratchet anti-regression", lambda: check_sr009(rs_files)),
        ("SR010", "Cargo.lock tracked and clean", check_sr010),
        ("SR011", "Immutable eval and governance lock", check_sr011),
    ]

    total_failures = 0
    for rule_id, desc, fn in checks:
        errs = fn()
        if errs:
            total_failures += len(errs)
            for err in errs:
                print(err)
        else:
            print(f"[PASS] {rule_id} {desc}")

    if total_failures > 0:
        print(f"arch_lint failed with {total_failures} violation(s)")
        return 1
    print("arch_lint passed: all 11 rules (SR001-SR011) green")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
