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

SR011_MIN_ENTRIES = 15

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
    synthetic_eval_files = SR011_REQUIRED_DAY1_EVAL_FILES + ("evals/baseline_day2.json",)
    seed_files: dict[str, bytes] = {
        ".github/workflows/ci.yml": b"name: synthetic-ci\n",
        "scripts/arch_lint.sh": b"#!/usr/bin/env bash\nexit 0\n",
        "scripts/rsi_eval.sh": b"#!/usr/bin/env bash\nexit 0\n",
    }
    for rel_path in synthetic_eval_files:
        seed_files[rel_path] = f"synthetic fixture payload for {rel_path}\n".encode("utf-8")

    for rel_path, content in seed_files.items():
        dest = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    manifest_entries: dict[str, str] = {}
    for rel_path in synthetic_eval_files:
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
            print(
                f"[PASS] SR011 self-test 3/4: deleted governance entry and <{SR011_MIN_ENTRIES} ratchet rejected (coverage)"
            )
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


def extract_balanced_block(
    text: str, open_pos: int, open_ch: str, close_ch: str
) -> tuple[str, int] | None:
    if open_pos < 0 or open_pos >= len(text) or text[open_pos] != open_ch:
        return None
    depth = 0
    idx = open_pos
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_pos : idx + 1], idx + 1
        idx += 1
    return None


def split_call_args(arg_str: str) -> list[str]:
    args: list[str] = []
    paren = 0
    bracket = 0
    brace = 0
    start = 0
    for idx, ch in enumerate(arg_str):
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "," and paren == 0 and bracket == 0 and brace == 0:
            args.append(arg_str[start:idx].strip())
            start = idx + 1
    tail = arg_str[start:].strip()
    if tail:
        args.append(tail)
    return args


def find_loop_body_open(prod: str, kw: str, kw_end: int) -> int | None:
    n = len(prod)
    idx = kw_end
    if kw == "loop":
        while idx < n and prod[idx].isspace():
            idx += 1
        return idx if idx < n and prod[idx] == "{" else None

    while idx < n and prod[idx].isspace():
        idx += 1
    is_while_let = bool(re.match(r"let\b", prod[idx:]))
    passed_eq = not is_while_let
    paren = 0
    bracket = 0
    brace = 0
    while idx < n:
        ch = prod[idx]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{" and paren == 0 and bracket == 0:
            if passed_eq and brace == 0:
                return idx
            brace += 1
        elif ch == "}" and paren == 0 and bracket == 0:
            brace = max(0, brace - 1)
        elif ch == ";" and paren == 0 and bracket == 0 and brace == 0:
            return None
        elif ch == "=" and not passed_eq and paren == 0 and bracket == 0 and brace == 0:
            prev_ch = prod[idx - 1] if idx > 0 else ""
            next_ch = prod[idx + 1] if idx + 1 < n else ""
            if prev_ch not in ("=", "!", "<", ">") and next_ch not in ("=", ">"):
                passed_eq = True
        idx += 1
    return None


def find_loop_blocks(prod: str) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    for match in re.finditer(r"\b(loop|while)\b", prod):
        open_pos = find_loop_body_open(prod, match.group(1), match.end())
        if open_pos is None:
            continue
        extracted = extract_balanced_block(prod, open_pos, "{", "}")
        if extracted is not None:
            blocks.append((open_pos, extracted[0]))
    return blocks


def find_loop_blocks_with_kw(prod: str) -> list[tuple[int, int, str]]:
    blocks: list[tuple[int, int, str]] = []
    for match in re.finditer(r"\b(loop|while)\b", prod):
        open_pos = find_loop_body_open(prod, match.group(1), match.end())
        if open_pos is None:
            continue
        extracted = extract_balanced_block(prod, open_pos, "{", "}")
        if extracted is not None:
            blocks.append((match.start(), open_pos, extracted[0]))
    return blocks


def strip_rust_comments(source: str) -> str:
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
                    out.append(source[i : j + 1])
                    i = j + 1
                    end_delim = '"' + ("#" * hashes)
                    while i < n:
                        if source.startswith(end_delim, i):
                            out.append(end_delim)
                            i += len(end_delim)
                            break
                        out.append(source[i])
                        i += 1
                    continue
            if source[i : i + 2] in ('b"', 'c"'):
                out.append(source[i : i + 2])
                i += 2
                while i < n:
                    c2 = source[i]
                    out.append(c2)
                    i += 1
                    if c2 == "\\" and i < n:
                        out.append(source[i])
                        i += 1
                    elif c2 == '"':
                        break
                continue
            if source[i : i + 2] == "b'":
                out.append(source[i : i + 2])
                i += 2
                if i < n and source[i] == "\\":
                    out.append(source[i])
                    i += 1
                    while i < n and source[i] not in ("'", "\n"):
                        out.append(source[i])
                        i += 1
                    if i < n and source[i] == "'":
                        out.append(source[i])
                        i += 1
                elif i + 1 < n and source[i + 1] == "'":
                    out.append(source[i : i + 2])
                    i += 2
                continue

        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c2 = source[i]
                out.append(c2)
                i += 1
                if c2 == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                elif c2 == '"':
                    break
            continue

        if ch == "'":
            if i + 1 < n and source[i + 1] == "\\":
                j = i + 2
                while j < n and source[j] not in ("'", "\n") and (j - i) <= 12:
                    j += 1
                if j < n and source[j] == "'":
                    out.append(source[i : j + 1])
                    i = j + 1
                    continue
            elif i + 2 < n and source[i + 1] not in ("'", "\n") and source[i + 2] == "'":
                out.append(source[i : i + 3])
                i += 3
                continue
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                if source[i : i + 2] == "/*":
                    out.append("  ")
                    i += 2
                    depth += 1
                elif source[i : i + 2] == "*/":
                    out.append("  ")
                    i += 2
                    depth -= 1
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def extract_impl_block(clean: str, trait_name: str, type_name: str) -> tuple[int, str] | None:
    pat = re.compile(
        rf"\bimpl\s+(?:[A-Za-z0-9_]+::)*{re.escape(trait_name)}\s+for\s+{re.escape(type_name)}\b[^{{;]*\{{"
    )
    match = pat.search(clean)
    if not match:
        return None
    open_pos = match.end() - 1
    block = extract_balanced_block(clean, open_pos, "{", "}")
    if block is None:
        return None
    return open_pos, block[0]


def find_composite_seq_chunk_id_sort(fn_body: str) -> tuple[int | None, bool]:
    saw_seq_only = False
    sort_re = re.compile(r"\.(sort_by_key|sort_by|sort_unstable_by_key|sort_unstable_by)\s*\(")
    for match in sort_re.finditer(fn_body):
        args_block = extract_balanced_block(fn_body, match.end() - 1, "(", ")")
        if args_block is None:
            continue
        args_text = args_block[0]
        seq_m = re.search(r"\.\s*seq\b", args_text)
        cid_m = re.search(r"\.\s*chunk_id\b", args_text)
        if seq_m is not None and cid_m is not None and seq_m.start() < cid_m.start():
            return match.start(), saw_seq_only
        if seq_m is not None:
            saw_seq_only = True
    return None, saw_seq_only


def extract_fn_body(prod: str, fn_name: str) -> tuple[int, str] | None:
    pat = re.compile(rf"\bfn\s+{re.escape(fn_name)}\s*(?:<[^>]*>)?\s*\(")
    for match in pat.finditer(prod):
        paren_pos = match.end() - 1
        params_block = extract_balanced_block(prod, paren_pos, "(", ")")
        if params_block is None:
            continue
        idx = params_block[1]
        n = len(prod)
        paren = 0
        bracket = 0
        while idx < n:
            ch = prod[idx]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == ";" and paren == 0 and bracket == 0:
                break
            elif ch == "{" and paren == 0 and bracket == 0:
                body_block = extract_balanced_block(prod, idx, "{", "}")
                if body_block is not None:
                    return idx, body_block[0]
                break
            idx += 1
    return None


def iter_sr012_production_src_files(root: pathlib.Path) -> list[pathlib.Path]:
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return []
    result: list[pathlib.Path] = []
    for path in sorted(crates_dir.rglob("*.rs")):
        parts = path.relative_to(root).parts
        if len(parts) < 4 or parts[0] != "crates" or parts[2] != "src":
            continue
        if path.name in ("tests.rs", "test_doubles.rs") or path.name.endswith("_tests.rs"):
            continue
        result.append(path)
    return result


def extract_test_functions(source: str) -> list[tuple[str, str]]:
    clean = strip_rust_string_literals(source)
    pat = re.compile(r"#\s*\[\s*(?:tokio::)?test[^\]]*\]\s*(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\(")
    funcs: list[tuple[str, str]] = []
    n = len(clean)
    for match in pat.finditer(clean):
        fn_name = match.group(1)
        paren_pos = match.end() - 1
        params_block = extract_balanced_block(clean, paren_pos, "(", ")")
        if params_block is None:
            continue
        idx = params_block[1]
        while idx < n and clean[idx] not in "{;":
            idx += 1
        if idx < n and clean[idx] == "{":
            body_block = extract_balanced_block(clean, idx, "{", "}")
            if body_block is not None:
                funcs.append((fn_name, body_block[0]))
    return funcs


def test_fn_has_dual_stream_shared_seq(body: str) -> bool:
    if "LogStream::Stdout" not in body or "LogStream::Stderr" not in body:
        return False
    stdout_seqs: set[int] = set()
    stderr_seqs: set[int] = set()

    def record(stream: str, seq_val: int) -> None:
        if stream == "Stdout":
            stdout_seqs.add(seq_val)
        else:
            stderr_seqs.add(seq_val)

    for stream, seq_str in re.findall(
        r"\bstream\s*:\s*LogStream::(Stdout|Stderr)\s*,\s*seq\s*:\s*(\d+)(?:u64)?\b", body
    ):
        record(stream, int(seq_str))
    for seq_str, stream in re.findall(
        r"\bseq\s*:\s*(\d+)(?:u64)?\s*,\s*stream\s*:\s*LogStream::(Stdout|Stderr)\b", body
    ):
        record(stream, int(seq_str))
    for stream, seq_str in re.findall(
        r"\(\s*LogStream::(Stdout|Stderr)\s*,\s*(\d+)(?:u64)?\s*\)", body
    ):
        record(stream, int(seq_str))
    for seq_str, stream in re.findall(
        r"\(\s*(\d+)(?:u64)?\s*,\s*LogStream::(Stdout|Stderr)\s*\)", body
    ):
        record(stream, int(seq_str))

    for match in re.finditer(
        r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(\d+)\.\.(=?)(\d+)(?:u64)?\s*\{", body
    ):
        var_name = match.group(1)
        lo = int(match.group(2))
        hi = int(match.group(4)) + (1 if match.group(3) == "=" else 0)
        loop_block = extract_balanced_block(body, match.end() - 1, "{", "}")
        if loop_block is None:
            continue
        loop_body = loop_block[0]
        uses_var_as_seq = bool(
            re.search(rf"\bseq\s*:\s*{re.escape(var_name)}\b", loop_body)
            or (var_name == "seq" and re.search(r",\s*seq\s*,", loop_body))
        )
        if not uses_var_as_seq:
            continue
        capped_hi = min(hi, lo + 1000)
        if re.search(r"\bstream\s*:\s*LogStream::Stdout\b", loop_body):
            stdout_seqs.update(range(lo, capped_hi))
        if re.search(r"\bstream\s*:\s*LogStream::Stderr\b", loop_body):
            stderr_seqs.update(range(lo, capped_hi))

    return bool(stdout_seqs & stderr_seqs)


def check_sr012_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []

    migration_path = root / "crates" / "siftrun-store" / "src" / "migration.rs"
    if not migration_path.is_file():
        violations.append(
            "[FAIL] SR012.1 crates/siftrun-store/src/migration.rs: missing migration schema file"
        )
    else:
        mig_text = migration_path.read_text(encoding="utf-8")
        table_match = re.search(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?log_chunks\s*\(",
            mig_text,
            re.IGNORECASE,
        )
        if not table_match:
            violations.append(
                "[FAIL] SR012.1 crates/siftrun-store/src/migration.rs: missing CREATE TABLE log_chunks DDL"
            )
        else:
            ddl_block = extract_balanced_block(mig_text, table_match.end() - 1, "(", ")")
            if ddl_block is None:
                violations.append(
                    "[FAIL] SR012.1 crates/siftrun-store/src/migration.rs: unterminated log_chunks DDL"
                )
            else:
                ddl_sql = ddl_block[0]
                if not re.search(
                    r"UNIQUE\s*\(\s*exp_id\s*,\s*stream\s*,\s*seq\s*\)",
                    ddl_sql,
                    re.IGNORECASE,
                ):
                    violations.append(
                        "[FAIL] SR012.1 crates/siftrun-store/src/migration.rs: log_chunks must declare UNIQUE(exp_id, stream, seq)"
                    )
                if re.search(
                    r"UNIQUE\s*\(\s*exp_id\s*,\s*seq\s*\)",
                    ddl_sql,
                    re.IGNORECASE,
                ):
                    violations.append(
                        "[FAIL] SR012.1 crates/siftrun-store/src/migration.rs: log_chunks must not declare UNIQUE(exp_id, seq)"
                    )

    narrowed_stream_re = re.compile(r"^(?:Option::)?Some\s*\(")
    call_re = re.compile(r"\.(list_log_chunks|search_logs_fts)\s*\(")
    for rs in iter_sr012_production_src_files(root):
        rel_path = rs.relative_to(root).as_posix()
        text = rs.read_text(encoding="utf-8")
        prod = strip_rust_string_literals(strip_cfg_test_blocks(text))
        reported_offsets: set[int] = set()
        for body_start, loop_body in find_loop_blocks(prod):
            loop_has_some = bool(re.search(r"\bSome\s*\(", loop_body))
            for call_match in call_re.finditer(loop_body):
                method_name = call_match.group(1)
                abs_offset = body_start + call_match.start()
                if abs_offset in reported_offsets:
                    continue
                args_block = extract_balanced_block(loop_body, call_match.end() - 1, "(", ")")
                if args_block is None:
                    continue
                args = split_call_args(args_block[0][1:-1])
                if method_name == "list_log_chunks":
                    if len(args) < 3:
                        continue
                    stream_arg = args[1]
                    after_seq_arg = args[2]
                else:
                    if len(args) < 4:
                        continue
                    stream_arg = args[2]
                    after_seq_arg = args[3]

                if after_seq_arg in ("None", "Option::None"):
                    continue
                is_cursor_arg = bool(
                    re.search(r"\bSome\s*\(", after_seq_arg)
                    or loop_has_some
                    or re.search(rf"\b{re.escape(after_seq_arg)}\s*=", loop_body)
                    or ".replace(" in loop_body
                )
                if not is_cursor_arg:
                    continue
                if not narrowed_stream_re.match(stream_arg):
                    reported_offsets.add(abs_offset)
                    lineno = prod.count("\n", 0, abs_offset) + 1
                    violations.append(
                        f"[FAIL] SR012.2 {rel_path}:{lineno}: paging loop invokes .{method_name}() with unnarrowed stream '{stream_arg}' and cursor after_seq '{after_seq_arg}'; must narrow stream to Some(...)"
                    )

    store_path = root / "crates" / "siftrun-store" / "src" / "store.rs"
    if not store_path.is_file():
        violations.append("[FAIL] SR012.3 crates/siftrun-store/src/store.rs: missing store.rs")
    else:
        store_prod = strip_rust_string_literals(
            strip_cfg_test_blocks(store_path.read_text(encoding="utf-8"))
        )
        for bad_helper in re.finditer(r"\bcan_skip_fallback\b", store_prod):
            lineno = store_prod.count("\n", 0, bad_helper.start()) + 1
            violations.append(
                f"[FAIL] SR012.3 crates/siftrun-store/src/store.rs:{lineno}: forbidden can_skip_fallback helper/call"
            )
        fts_fn = extract_fn_body(store_prod, "search_logs_fts")
        if fts_fn is None:
            violations.append(
                "[FAIL] SR012.3 crates/siftrun-store/src/store.rs: missing production fn search_logs_fts"
            )
        else:
            fts_start, fts_body = fts_fn
            fallback_match = re.search(r"\bsearch_logs_substring_fallback\s*\(", fts_body)
            if fallback_match is None:
                violations.append(
                    "[FAIL] SR012.3 crates/siftrun-store/src/store.rs: fn search_logs_fts must invoke search_logs_substring_fallback("
                )
            else:
                before_fallback = fts_body[: fallback_match.start()]
                for early_ret in re.finditer(r"\breturn\s+Ok\s*\(\s*chunks\s*\)", before_fallback):
                    lineno = store_prod.count("\n", 0, fts_start + early_ret.start()) + 1
                    violations.append(
                        f"[FAIL] SR012.3 crates/siftrun-store/src/store.rs:{lineno}: forbidden early return Ok(chunks) before search_logs_substring_fallback("
                    )
                for if_match in re.finditer(
                    r"\bif\b[^{;]*\bchunks\s*\.\s*len\s*\(\s*\)\s*(?:>=|==)\s*limit(?:_usize)?\b[^{;]*\{",
                    before_fallback,
                ):
                    if_block = extract_balanced_block(before_fallback, if_match.end() - 1, "{", "}")
                    if if_block is not None and re.search(r"\breturn\s+Ok\s*\(", if_block[0]):
                        lineno = store_prod.count("\n", 0, fts_start + if_match.start()) + 1
                        violations.append(
                            f"[FAIL] SR012.3 crates/siftrun-store/src/store.rs:{lineno}: forbidden chunks.len() >= limit early return before search_logs_substring_fallback("
                        )

    summary_path = root / "crates" / "siftrun-worker" / "src" / "summary.rs"
    if not summary_path.is_file():
        violations.append("[FAIL] SR012.3 crates/siftrun-worker/src/summary.rs: missing summary.rs")
    else:
        summary_prod = strip_rust_string_literals(
            strip_cfg_test_blocks(summary_path.read_text(encoding="utf-8"))
        )
        merge_fn = extract_fn_body(summary_prod, "merge_summary_chunks")
        if merge_fn is None:
            violations.append(
                "[FAIL] SR012.3 crates/siftrun-worker/src/summary.rs: missing production fn merge_summary_chunks"
            )
        else:
            merge_start, merge_body = merge_fn
            if re.search(r"\b(?:HashSet|BTreeSet)\s*<\s*u64\s*>", merge_body):
                lineno = summary_prod.count("\n", 0, merge_start) + 1
                violations.append(
                    f"[FAIL] SR012.3 crates/siftrun-worker/src/summary.rs:{lineno}: merge_summary_chunks must not deduplicate chunks with seq-only HashSet<u64>"
                )
            if re.search(r"\.\s*insert\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*\.\s*seq\s*\)", merge_body):
                lineno = summary_prod.count("\n", 0, merge_start) + 1
                violations.append(
                    f"[FAIL] SR012.3 crates/siftrun-worker/src/summary.rs:{lineno}: merge_summary_chunks must not deduplicate by chunk.seq alone"
                )
            has_safe_dedup_key = False
            for ins_match in re.finditer(r"\.\s*insert\s*\(", merge_body):
                ins_block = extract_balanced_block(merge_body, ins_match.end() - 1, "(", ")")
                if ins_block is not None and re.search(
                    r"\b(?:chunk_id|stream)\b", ins_block[0]
                ):
                    has_safe_dedup_key = True
                    break
            if not has_safe_dedup_key:
                lineno = summary_prod.count("\n", 0, merge_start) + 1
                violations.append(
                    f"[FAIL] SR012.3 crates/siftrun-worker/src/summary.rs:{lineno}: merge_summary_chunks dedup key must include chunk_id or stream"
                )

    store_test_paths = [
        root / "crates" / "siftrun-store" / "src" / "store.rs",
        root / "crates" / "siftrun-store" / "tests" / "store_integration.rs",
    ]
    store_test_funcs: list[tuple[str, str]] = []
    for st_path in store_test_paths:
        if st_path.is_file():
            store_test_funcs.extend(extract_test_functions(st_path.read_text(encoding="utf-8")))
    store_has_dual_shared = any(
        test_fn_has_dual_stream_shared_seq(body) for _, body in store_test_funcs
    )
    store_has_seq_zero = any(
        bool(re.search(r"\bseq\s*:\s*0\b", body))
        and ("LogStream::Stdout" in body or "LogStream::Stderr" in body)
        for _, body in store_test_funcs
    )
    if not store_has_dual_shared:
        violations.append(
            "[FAIL] SR012.4 crates/siftrun-store/: missing dual-stream shared-seq regression test referencing both LogStream::Stdout and LogStream::Stderr"
        )
    if not store_has_seq_zero:
        violations.append(
            "[FAIL] SR012.4 crates/siftrun-store/: missing seq: 0 log_chunks regression test"
        )

    worker_tests_path = root / "crates" / "siftrun-worker" / "src" / "tests.rs"
    if not worker_tests_path.is_file():
        violations.append(
            "[FAIL] SR012.4 crates/siftrun-worker/src/tests.rs: missing worker tests.rs"
        )
    else:
        worker_test_funcs = extract_test_functions(worker_tests_path.read_text(encoding="utf-8"))
        worker_has_dual_shared = any(
            test_fn_has_dual_stream_shared_seq(body) for _, body in worker_test_funcs
        )
        if not worker_has_dual_shared:
            violations.append(
                "[FAIL] SR012.4 crates/siftrun-worker/src/tests.rs: missing dual-stream shared-seq regression test referencing both LogStream::Stdout and LogStream::Stderr"
            )

    return violations


def check_sr012() -> list[str]:
    return check_sr012_in_root(REPO_ROOT)


def build_synthetic_sr012_repo(root: pathlib.Path) -> None:
    files = {
        "crates/siftrun-store/src/migration.rs": """
const DDL_V1: &str = r#"
CREATE TABLE IF NOT EXISTS log_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL,
    stream TEXT NOT NULL CHECK (stream IN ('stdout', 'stderr')),
    seq INTEGER NOT NULL,
    content_text TEXT NOT NULL,
    UNIQUE(exp_id, stream, seq)
);
"#;
""",
        "crates/siftrun-store/src/store.rs": """
impl ExperimentStore for SqliteExperimentStore {
    fn search_logs_fts(
        &self,
        exp_id: &ExperimentId,
        query: &str,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let mut chunks = Vec::new();
        let max_seq = if chunks.len() >= limit_usize {
            chunks.last().map(|c| c.seq)
        } else {
            None
        };
        let fallback_hits = search_logs_substring_fallback(&conn, &fallback_params)?;
        chunks.extend(fallback_hits);
        Ok(chunks)
    }
}
""",
        "crates/siftrun-store/tests/store_integration.rs": """
#[test]
fn unrelated_single_stream_test() {
    let a = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 10,
    };
    let b = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 20,
    };
}

#[test]
fn dual_stream_shared_seq_regression() {
    let a = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 1,
    };
    for seq in 1..=5u64 {
        let b = NewLogChunk {
            stream: LogStream::Stdout,
            seq,
        };
    }
}

#[test]
fn zero_seq_regression() {
    let a = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 0,
    };
    let b = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 1,
    };
}
""",
        "crates/siftrun-worker/src/runtime.rs": """
impl WorkerRuntime {
    fn recover_stream_fatal_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: LogStream,
        after_seq: Option<u64>,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let mut page_after_seq = after_seq;
        while scanned < 100 {
            let page = self.store.list_log_chunks(
                exp_id,
                Some(stream),
                page_after_seq,
                50,
                false,
            )?;
            page_after_seq = Some(next_after);
        }
        Ok(Vec::new())
    }
}
""",
        "crates/siftrun-worker/src/summary.rs": """
pub(crate) fn merge_summary_chunks(
    tail_chunks: Vec<LogChunkRecord>,
    stderr_chunks: Vec<LogChunkRecord>,
) -> Vec<LogChunkRecord> {
    let mut seen: HashSet<(i64, u64)> = HashSet::new();
    let mut merged = Vec::new();
    for chunk in tail_chunks.into_iter().chain(stderr_chunks) {
        if seen.insert((chunk.chunk_id, chunk.seq)) {
            merged.push(chunk);
        }
    }
    merged
}
""",
        "crates/siftrun-worker/src/tests.rs": """
#[test]
fn unrelated_worker_streams() {
    let a = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 10,
    };
    let b = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 20,
    };
}

#[test]
fn worker_dual_stream_shared_seq_regression() {
    let a = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 21,
    };
    let b = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 21,
    };
}
""",
    }
    for rel_path, content in files.items():
        dest = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content.lstrip("\n").encode("utf-8"))


def run_sr012_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr012_selftest_"))
    failures = 0
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr012_repo(base_dir)
        base_errs = check_sr012_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR012 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR012 self-test baseline: clean synthetic repo passes")

        schema_dir = sandbox_root / "case0_schema_unique"
        build_synthetic_sr012_repo(schema_dir)
        mig_file = schema_dir / "crates" / "siftrun-store" / "src" / "migration.rs"
        mig_file.write_bytes(
            mig_file.read_text(encoding="utf-8")
            .replace("UNIQUE(exp_id, stream, seq)", "UNIQUE(exp_id, seq)")
            .encode("utf-8")
        )
        errs_schema = check_sr012_in_root(schema_dir)
        if any("SR012.1" in e for e in errs_schema):
            print("[PASS] SR012 self-test schema: weakened UNIQUE(exp_id, seq) rejected")
        else:
            failures += 1
            print(f"[FAIL] SR012 self-test schema: expected SR012.1 violation, got {errs_schema}")

        case1a_dir = sandbox_root / "case1a_can_skip_fallback"
        build_synthetic_sr012_repo(case1a_dir)
        store1a = case1a_dir / "crates" / "siftrun-store" / "src" / "store.rs"
        store1a.write_bytes(
            store1a.read_text(encoding="utf-8")
            .replace(
                "let fallback_hits = search_logs_substring_fallback",
                "if can_skip_fallback(&chunks, limit_usize) { return Ok(chunks); }\n        let fallback_hits = search_logs_substring_fallback",
            )
            .encode("utf-8")
        )
        errs1a = check_sr012_in_root(case1a_dir)

        case1b_dir = sandbox_root / "case1b_early_return_limit"
        build_synthetic_sr012_repo(case1b_dir)
        store1b = case1b_dir / "crates" / "siftrun-store" / "src" / "store.rs"
        store1b.write_bytes(
            store1b.read_text(encoding="utf-8")
            .replace(
                "let fallback_hits = search_logs_substring_fallback",
                "if chunks.len() >= limit_usize { return Ok(chunks); }\n        let fallback_hits = search_logs_substring_fallback",
            )
            .encode("utf-8")
        )
        errs1b = check_sr012_in_root(case1b_dir)
        if any("SR012.3" in e and "can_skip_fallback" in e for e in errs1a) and any(
            "SR012.3" in e and "early return" in e for e in errs1b
        ):
            print(
                "[PASS] SR012 self-test 1/4: search_logs_fts fallback skip (can_skip_fallback + early return) rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR012 self-test 1/4: expected SR012.3 violations, got 1a={errs1a} 1b={errs1b}"
            )

        case2a_dir = sandbox_root / "case2a_loop_none"
        build_synthetic_sr012_repo(case2a_dir)
        rt2a = case2a_dir / "crates" / "siftrun-worker" / "src" / "runtime.rs"
        rt2a.write_bytes(
            rt2a.read_text(encoding="utf-8")
            .replace("while scanned < 100 {", "loop {")
            .replace("Some(stream),", "None,")
            .encode("utf-8")
        )
        errs2a = check_sr012_in_root(case2a_dir)

        case2b_dir = sandbox_root / "case2b_loop_input_stream"
        build_synthetic_sr012_repo(case2b_dir)
        rt2b = case2b_dir / "crates" / "siftrun-worker" / "src" / "runtime.rs"
        rt2b.write_bytes(
            rt2b.read_text(encoding="utf-8")
            .replace("while scanned < 100 {", "loop {")
            .replace("Some(stream),", "input.stream,")
            .encode("utf-8")
        )
        errs2b = check_sr012_in_root(case2b_dir)

        case2c_dir = sandbox_root / "case2c_loop_fts_none"
        build_synthetic_sr012_repo(case2c_dir)
        rt2c = case2c_dir / "crates" / "siftrun-worker" / "src" / "runtime.rs"
        rt2c.write_bytes(
            rt2c.read_text(encoding="utf-8")
            .replace(
                "self.store.list_log_chunks(\n                exp_id,\n                Some(stream),\n                page_after_seq,\n                50,\n                false,\n            )",
                "self.store.search_logs_fts(\n                exp_id,\n                query,\n                None,\n                page_after_seq,\n                50,\n            )",
            )
            .encode("utf-8")
        )
        errs2c = check_sr012_in_root(case2c_dir)
        if (
            any("SR012.2" in e and "'None'" in e and "list_log_chunks" in e for e in errs2a)
            and any("SR012.2" in e and "'input.stream'" in e and "list_log_chunks" in e for e in errs2b)
            and any("SR012.2" in e and "'None'" in e and "search_logs_fts" in e for e in errs2c)
        ):
            print(
                "[PASS] SR012 self-test 2/4: unnarrowed multi-stream paging loops (None + input.stream + search_logs_fts) rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR012 self-test 2/4: expected SR012.2 violations, got 2a={errs2a} 2b={errs2b} 2c={errs2c}"
            )

        case3_dir = sandbox_root / "case3_seq_only_dedup"
        build_synthetic_sr012_repo(case3_dir)
        sum3 = case3_dir / "crates" / "siftrun-worker" / "src" / "summary.rs"
        sum3.write_bytes(
            sum3.read_text(encoding="utf-8")
            .replace("HashSet<(i64, u64)>", "HashSet<u64>")
            .replace("seen.insert((chunk.chunk_id, chunk.seq))", "seen.insert(chunk.seq)")
            .encode("utf-8")
        )
        errs3 = check_sr012_in_root(case3_dir)
        if any("SR012.3" in e and "HashSet<u64>" in e for e in errs3) and any(
            "SR012.3" in e and "chunk.seq" in e for e in errs3
        ):
            print(
                "[PASS] SR012 self-test 3/4: merge_summary_chunks seq-only dedup (HashSet<u64> + seen.insert(chunk.seq)) rejected"
            )
        else:
            failures += 1
            print(f"[FAIL] SR012 self-test 3/4: expected SR012.3 dedup violations, got {errs3}")

        case4a_dir = sandbox_root / "case4a_delete_store_dual"
        build_synthetic_sr012_repo(case4a_dir)
        st4a = case4a_dir / "crates" / "siftrun-store" / "tests" / "store_integration.rs"
        st4a.write_bytes(
            """
#[test]
fn unrelated_single_stream_test() {
    let a = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 10,
    };
    let b = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 20,
    };
}

#[test]
fn zero_seq_regression() {
    let a = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 0,
    };
}
""".lstrip("\n").encode("utf-8")
        )
        errs4a = check_sr012_in_root(case4a_dir)

        case4b_dir = sandbox_root / "case4b_delete_store_seq0"
        build_synthetic_sr012_repo(case4b_dir)
        st4b = case4b_dir / "crates" / "siftrun-store" / "tests" / "store_integration.rs"
        st4b.write_bytes(
            """
#[test]
fn dual_stream_shared_seq_regression() {
    let a = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 1,
    };
    let b = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 1,
    };
}
""".lstrip("\n").encode("utf-8")
        )
        errs4b = check_sr012_in_root(case4b_dir)

        case4c_dir = sandbox_root / "case4c_delete_worker_dual"
        build_synthetic_sr012_repo(case4c_dir)
        wk4c = case4c_dir / "crates" / "siftrun-worker" / "src" / "tests.rs"
        wk4c.write_bytes(
            """
#[test]
fn unrelated_worker_streams() {
    let a = NewLogChunk {
        stream: LogStream::Stdout,
        seq: 10,
    };
    let b = NewLogChunk {
        stream: LogStream::Stderr,
        seq: 20,
    };
}
""".lstrip("\n").encode("utf-8")
        )
        errs4c = check_sr012_in_root(case4c_dir)

        if (
            any("SR012.4" in e and "dual-stream shared-seq" in e for e in errs4a)
            and any("SR012.4" in e and "seq: 0" in e for e in errs4b)
            and any("SR012.4" in e and "dual-stream shared-seq" in e for e in errs4c)
        ):
            print(
                "[PASS] SR012 self-test 4/4: deleted dual-stream shared-seq / seq:0 regression tests (store + worker) rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR012 self-test 4/4: expected SR012.4 violations, got 4a={errs4a} 4b={errs4b} 4c={errs4c}"
            )
    finally:
        rmtree_force(sandbox_root)

    sr0125_rc = run_sr0125_self_test()
    if failures > 0 or sr0125_rc != 0:
        print(f"sr012 self-test failed with {failures} failure(s) (sr0125_rc={sr0125_rc})")
        return 1
    print(
        "sr012 self-test passed: baseline clean + all 4 negative regression cases rejected + SR012.5 self-test passed"
    )
    return 0


SR0125_AUX_FTS_TABLES = (
    "run_artifacts_fts",
    "paper_chunks_fts",
)

SR0125_REQUIRED_FTS_TABLES = (
    "run_artifacts_fts",
)

SR0125_SUBSTRING_FALLBACK_RE = re.compile(r"\binstr\s*\(\s*lower\s*\(", re.IGNORECASE)
SR0125_ESCAPE_FTS5_RE = re.compile(r"\bescape_fts5_query\s*\(")
SR0125_EXTRACT_TERMS_RE = re.compile(r"\bextract_search_terms\s*\(")
SR0125_FORMAT_FTS5_RE = re.compile(r"\bformat_fts5_query\s*\(")
SR0125_LOCAL_CALL_RE = re.compile(
    r"(?:\bself\s*\.\s*|\bSelf\s*::\s*|\bSqliteExperimentStore\s*::\s*|(?<![.\w:]))([A-Za-z_][A-Za-z0-9_]*)(?:\s*::\s*<[^;{}()]*>)?\s*\("
)


def find_cfg_test_spans(code: str) -> list[tuple[int, int]]:
    pattern = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
    spans: list[tuple[int, int]] = []
    n = len(code)
    pos = 0
    while True:
        match = pattern.search(code, pos)
        if not match:
            break
        idx = match.end()
        while idx < n and code[idx] not in "{;":
            idx += 1
        if idx >= n:
            break
        if code[idx] == ";":
            spans.append((match.start(), idx + 1))
            pos = idx + 1
            continue
        depth = 0
        end = idx
        while end < n:
            if code[end] == "{":
                depth += 1
            elif code[end] == "}":
                depth -= 1
                if depth == 0:
                    end += 1
                    break
            end += 1
        spans.append((match.start(), end))
        pos = end
    return spans


def strip_cfg_test_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    n = len(chars)
    for start, end in spans:
        for k in range(start, min(end, n)):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def decode_rust_quoted_string(source: str, quote_pos: int) -> tuple[str, int]:
    n = len(source)
    k = quote_pos + 1
    out: list[str] = []
    while k < n:
        ch = source[k]
        if ch == "\\":
            if k + 1 >= n:
                break
            nxt = source[k + 1]
            if nxt in ("\n", "\r"):
                k += 2
                if nxt == "\r" and k < n and source[k] == "\n":
                    k += 1
                while k < n and source[k] in (" ", "\t"):
                    k += 1
                continue
            if nxt == "n":
                out.append("\n")
            elif nxt == "r":
                out.append("\r")
            elif nxt == "t":
                out.append("\t")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append("\\")
                out.append(nxt)
            k += 2
            continue
        if ch == '"':
            return "".join(out), k + 1
        out.append(ch)
        k += 1
    return "".join(out), n


def extract_rust_string_literals(source: str) -> list[str]:
    literals: list[str] = []
    n = len(source)
    i = 0

    def find_char_end(quote_pos: int) -> int | None:
        k = quote_pos + 1
        if k >= n:
            return None
        if source[k] == "\\":
            k += 1
            if k >= n:
                return None
            esc = source[k]
            k += 1
            if esc == "u" and k < n and source[k] == "{":
                close = source.find("}", k)
                if close < 0:
                    return None
                k = close + 1
            elif esc == "x":
                k += 2
        else:
            if source[k] in ("'", "\n", "\r"):
                return None
            k += 1
        if k < n and source[k] == "'":
            return k + 1
        return None

    def try_raw_string(start: int, prefix_len: int) -> int | None:
        j = start + prefix_len
        hashes = 0
        while j < n and source[j] == "#":
            hashes += 1
            j += 1
        if j >= n or source[j] != '"':
            return None
        end_delim = '"' + ("#" * hashes)
        close = source.find(end_delim, j + 1)
        if close < 0:
            literals.append(source[j + 1 :])
            return n
        literals.append(source[j + 1 : close])
        return close + len(end_delim)

    while i < n:
        ch = source[i]
        prev_is_ident = i > 0 and is_ident_char(source[i - 1])
        if not prev_is_ident and ch in ("r", "b", "c"):
            if ch in ("b", "c") and source.startswith(ch + "r", i):
                end = try_raw_string(i, 2)
                if end is not None:
                    i = end
                    continue
            if ch == "r":
                end = try_raw_string(i, 1)
                if end is not None:
                    i = end
                    continue
            if source.startswith(('b"', 'c"'), i):
                decoded, end = decode_rust_quoted_string(source, i + 1)
                literals.append(decoded)
                i = end
                continue
            if source.startswith("b'", i):
                end = find_char_end(i + 1)
                if end is not None:
                    i = end
                    continue
        if ch == '"':
            decoded, end = decode_rust_quoted_string(source, i)
            literals.append(decoded)
            i = end
            continue
        if ch == "'":
            end = find_char_end(i)
            if end is not None:
                i = end
                continue
        i += 1
    return literals


def extract_impl_spans(prod_code: str) -> list[tuple[int, int, bool]]:
    spans: list[tuple[int, int, bool]] = []
    n = len(prod_code)
    for match in re.finditer(r"\bimpl\b", prod_code):
        prev_idx = match.start() - 1
        while prev_idx >= 0 and prod_code[prev_idx].isspace():
            prev_idx -= 1
        if prev_idx >= 0 and prod_code[prev_idx] not in ";{}]":
            continue
        idx = match.end()
        angle = 0
        paren = 0
        bracket = 0
        saw_top_level_for = False
        while idx < n:
            ch = prod_code[idx]
            if ch == "<":
                if idx + 1 < n and prod_code[idx + 1] == "=":
                    idx += 2
                    continue
                angle += 1
            elif ch == ">":
                if idx > 0 and prod_code[idx - 1] == "-":
                    idx += 1
                    continue
                angle = max(0, angle - 1)
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == ";" and angle == 0 and paren == 0 and bracket == 0:
                break
            elif ch == "{" and angle == 0 and paren == 0 and bracket == 0:
                block = extract_balanced_block(prod_code, idx, "{", "}")
                if block is not None:
                    spans.append((idx, block[1], saw_top_level_for))
                break
            elif (
                angle == 0
                and paren == 0
                and bracket == 0
                and prod_code.startswith("for", idx)
                and (idx == 0 or not is_ident_char(prod_code[idx - 1]))
                and (idx + 3 >= n or not is_ident_char(prod_code[idx + 3]))
            ):
                saw_top_level_for = True
            idx += 1
    return spans


def extract_module_str_consts(
    prod_code: str, prod_no_comments: str
) -> dict[str, list[str]]:
    consts: dict[str, list[str]] = {}
    pat = re.compile(
        r"\bconst\s+([A-Z_][A-Z0-9_]*)\s*:\s*&\s*(?:'static\s+)?str\s*="
    )
    n = len(prod_code)
    for match in pat.finditer(prod_code):
        name = match.group(1)
        rhs_start = match.end()
        idx = rhs_start
        paren = 0
        bracket = 0
        brace = 0
        while idx < n:
            ch = prod_code[idx]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == ";" and paren == 0 and bracket == 0 and brace == 0:
                lits = extract_rust_string_literals(
                    prod_no_comments[rhs_start:idx]
                )
                if lits:
                    consts[name] = lits
                break
            idx += 1
    return consts


def extract_store_production_functions(
    prod_code: str, prod_no_comments: str
) -> list[dict]:
    impl_spans = extract_impl_spans(prod_code)
    str_consts = extract_module_str_consts(prod_code, prod_no_comments)
    funcs: list[dict] = []
    occupied_spans: list[tuple[int, int]] = []
    n = len(prod_code)
    pat = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*")

    for match in pat.finditer(prod_code):
        fn_start = match.start()
        if any(start < fn_start < end for start, end in occupied_spans):
            continue
        fn_name = match.group(1)
        idx = match.end()
        while idx < n and prod_code[idx].isspace():
            idx += 1
        if idx < n and prod_code[idx] == "<":
            angle_end = find_matching_close_angle_forward(prod_code, idx)
            if angle_end is None:
                continue
            idx = angle_end
        while idx < n and prod_code[idx].isspace():
            idx += 1
        if idx >= n or prod_code[idx] != "(":
            continue
        params = extract_balanced_block(prod_code, idx, "(", ")")
        if params is None:
            continue
        j = params[1]
        paren = 0
        bracket = 0
        while j < n:
            ch = prod_code[j]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "{" and paren == 0 and bracket == 0:
                body = extract_balanced_block(prod_code, j, "{", "}")
                if body is not None:
                    body_text, body_end = body
                    occupied_spans.append((j, body_end))
                    prefix_start = fn_start - 1
                    while prefix_start >= 0 and prod_code[prefix_start] not in ";{}]":
                        prefix_start -= 1
                    prefix_text = prod_code[prefix_start + 1 : fn_start]
                    is_pub = bool(re.search(r"\bpub\b", prefix_text))
                    is_trait_impl = any(
                        is_trait and imp_start < fn_start < imp_end
                        for imp_start, imp_end, is_trait in impl_spans
                    )
                    literals = extract_rust_string_literals(
                        prod_no_comments[j:body_end]
                    )
                    if str_consts:
                        for const_name, const_lits in str_consts.items():
                            if re.search(rf"\b{re.escape(const_name)}\b", body_text):
                                literals.extend(const_lits)
                    funcs.append(
                        {
                            "idx": len(funcs),
                            "name": fn_name,
                            "fn_start": fn_start,
                            "body_start": j,
                            "body_end": body_end,
                            "body_code": body_text,
                            "literals": literals,
                            "is_externally_callable": is_pub or is_trait_impl,
                        }
                    )
                break
            elif ch == ";" and paren == 0 and bracket == 0:
                break
            j += 1
    return funcs


def sql_queries_fts_table(literals: list[str], table: str) -> bool:
    if not literals:
        return False
    joined = "\n".join(literals)
    if re.search(rf"\b{re.escape(table)}\s+MATCH\b", joined, re.IGNORECASE):
        return True
    if re.search(
        rf"\bSELECT\b[^;]*\b(?:FROM|JOIN)\s+{re.escape(table)}\b",
        joined,
        re.IGNORECASE,
    ):
        return True
    return False


def has_inline_non_fts_substring_fallback(literals: list[str], table: str) -> bool:
    if not literals:
        return False
    joined = "\n".join(literals)
    if not SR0125_SUBSTRING_FALLBACK_RE.search(joined):
        return False
    segments = re.split(r"(?i)(?=\bSELECT\b)", joined)
    for seg in segments:
        if not re.match(r"(?i)\s*SELECT\b", seg):
            continue
        if not SR0125_SUBSTRING_FALLBACK_RE.search(seg):
            continue
        if re.search(rf"\b{re.escape(table)}\b", seg, re.IGNORECASE):
            continue
        if re.search(r"\bMATCH\b", seg, re.IGNORECASE):
            continue
        return True
    return False


def sr0125_reachable_has_escaping(funcs: list[dict], reachable: set[int]) -> bool:
    has_escape = False
    has_extract = False
    has_format = False
    for idx in reachable:
        body_code = funcs[idx]["body_code"]
        if SR0125_ESCAPE_FTS5_RE.search(body_code):
            has_escape = True
        if SR0125_EXTRACT_TERMS_RE.search(body_code):
            has_extract = True
        if SR0125_FORMAT_FTS5_RE.search(body_code):
            has_format = True
    return has_escape or (has_extract and has_format)


def sr0125_reachable_has_substring_fallback(
    funcs: list[dict], reachable: set[int], table: str
) -> bool:
    for idx in reachable:
        literals = funcs[idx]["literals"]
        if not literals:
            continue
        if sql_queries_fts_table(literals, table):
            if has_inline_non_fts_substring_fallback(literals, table):
                return True
        else:
            joined = "\n".join(literals)
            if SR0125_SUBSTRING_FALLBACK_RE.search(joined) and not re.search(
                r"\bMATCH\b", joined, re.IGNORECASE
            ):
                return True
    return False


def check_sr0125_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    store_path = root / "crates" / "siftrun-store" / "src" / "store.rs"
    if not store_path.is_file():
        return ["[FAIL] SR012.5 crates/siftrun-store/src/store.rs: missing store.rs"]

    raw = store_path.read_text(encoding="utf-8")
    no_comments_literals = strip_rust_comments_literals(raw)
    cfg_spans = find_cfg_test_spans(no_comments_literals)
    prod_code = strip_cfg_test_spans(no_comments_literals, cfg_spans)
    prod_no_comments = strip_cfg_test_spans(strip_rust_comments(raw), cfg_spans)

    funcs = extract_store_production_functions(prod_code, prod_no_comments)
    name_to_indices: dict[str, list[int]] = {}
    for fn in funcs:
        name_to_indices.setdefault(fn["name"], []).append(fn["idx"])

    callees: dict[int, set[int]] = {fn["idx"]: set() for fn in funcs}
    callers: dict[int, set[int]] = {fn["idx"]: set() for fn in funcs}
    for fn in funcs:
        src_idx = fn["idx"]
        for call_match in SR0125_LOCAL_CALL_RE.finditer(fn["body_code"]):
            callee_name = call_match.group(1)
            for dst_idx in name_to_indices.get(callee_name, ()):
                if dst_idx != src_idx:
                    callees[src_idx].add(dst_idx)
                    callers[dst_idx].add(src_idx)

    def forward_reachable(start_idx: int) -> set[int]:
        visited: set[int] = {start_idx}
        stack = [start_idx]
        while stack:
            cur = stack.pop()
            for nxt in callees[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return visited

    def reverse_reachable(seed_indices: set[int]) -> set[int]:
        visited = set(seed_indices)
        stack = list(seed_indices)
        while stack:
            cur = stack.pop()
            for prev in callers[cur]:
                if prev not in visited:
                    visited.add(prev)
                    stack.append(prev)
        return visited

    for table in SR0125_AUX_FTS_TABLES:
        direct_indices = {
            fn["idx"] for fn in funcs if sql_queries_fts_table(fn["literals"], table)
        }
        if not direct_indices:
            if table in SR0125_REQUIRED_FTS_TABLES:
                violations.append(
                    f"[FAIL] SR012.5 crates/siftrun-store/src/store.rs: missing production query for required auxiliary FTS5 table {table}"
                )
            continue

        reaching = reverse_reachable(direct_indices)
        entry_indices: set[int] = {
            idx
            for idx in reaching
            if funcs[idx]["is_externally_callable"] or not callers[idx]
        }
        covered_direct: set[int] = set()
        for entry_idx in entry_indices:
            covered_direct.update(forward_reachable(entry_idx) & direct_indices)
        for uncovered_idx in direct_indices - covered_direct:
            entry_indices.add(uncovered_idx)

        for entry_idx in sorted(entry_indices, key=lambda idx: funcs[idx]["fn_start"]):
            entry_fn = funcs[entry_idx]
            reachable = forward_reachable(entry_idx)
            lineno = prod_code.count("\n", 0, entry_fn["fn_start"]) + 1
            if not sr0125_reachable_has_escaping(funcs, reachable):
                violations.append(
                    f"[FAIL] SR012.5 crates/siftrun-store/src/store.rs:{lineno}: fn {entry_fn['name']} queries {table} without invoking FTS5 escaping (escape_fts5_query or extract_search_terms + format_fts5_query)"
                )
            if not sr0125_reachable_has_substring_fallback(funcs, reachable, table):
                violations.append(
                    f"[FAIL] SR012.5 crates/siftrun-store/src/store.rs:{lineno}: fn {entry_fn['name']} queries {table} without an explicit non-FTS substring fallback (instr(lower(...)))"
                )

    return violations


def check_sr0125() -> list[str]:
    return check_sr0125_in_root(REPO_ROOT)


def build_synthetic_sr0125_repo(root: pathlib.Path, extra_methods: str = "", extra_helpers: str = "") -> None:
    store_source = """impl ExperimentStore for SqliteExperimentStore {
    fn search_logs_fts(&self, exp_id: &ExperimentId, query: &str) -> Result<Vec<LogChunkRecord>, CoreError> {
        let terms = extract_search_terms(query);
        let Some(_escaped) = format_fts5_query(&terms) else {
            return Ok(Vec::new());
        };
        let _ = build_fallback_sql_plan(exp_id, &terms);
        Ok(Vec::new())
    }

    fn search_run_artifacts_fts(
        &self,
        workspace_id: &WorkspaceId,
        query: &str,
        limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let terms = extract_search_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let Some(escaped_query) = format_fts5_query(&terms) else {
            return Ok(Vec::new());
        };
        let conn = self.lock_conn()?;
        let mut rows = query_run_artifacts_fts(&conn, workspace_id, &escaped_query, &terms, limit as usize)?;
        let fallback_rows = query_run_artifacts_fallback(&conn, workspace_id, &terms, limit as usize)?;
        rows.extend(fallback_rows);
        Ok(rows)
    }
__EXTRA_METHODS__
}

fn query_run_artifacts_fts(
    conn: &Connection,
    workspace_id: &WorkspaceId,
    escaped_query: &str,
    _terms: &[String],
    _limit: usize,
) -> Result<Vec<ArtifactEntry>, CoreError> {
    let sql = "SELECT a.artifact_id \
               FROM run_artifacts_fts \
               INNER JOIN run_artifacts a ON a.artifact_id = run_artifacts_fts.rowid \
               WHERE run_artifacts_fts MATCH ?1 AND a.workspace_id = ?2;";
    let _ = (conn, workspace_id, escaped_query, sql);
    Ok(Vec::new())
}

fn query_run_artifacts_fallback(
    conn: &Connection,
    workspace_id: &WorkspaceId,
    terms: &[String],
    _limit: usize,
) -> Result<Vec<ArtifactEntry>, CoreError> {
    let mut sql = String::from("SELECT a.artifact_id FROM run_artifacts a WHERE a.workspace_id = ?1");
    for _term in terms {
        sql.push_str(" AND (instr(lower(COALESCE(a.text_excerpt, '')), lower(?2)) > 0 OR instr(lower(a.path_rel), lower(?2)) > 0)");
    }
    let _ = (conn, workspace_id, sql);
    Ok(Vec::new())
}

fn build_fallback_sql_plan(_exp_id: &ExperimentId, _terms: &[String]) -> String {
    String::from("SELECT chunk_id FROM log_chunks WHERE exp_id = ?1 AND instr(lower(content_text), ?2) > 0")
}
__EXTRA_HELPERS__
"""
    rendered = store_source.replace("__EXTRA_METHODS__", extra_methods).replace(
        "__EXTRA_HELPERS__", extra_helpers
    )
    dest = root / "crates" / "siftrun-store" / "src" / "store.rs"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(rendered.encode("utf-8"))


def run_sr0125_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr0125_selftest_"))
    failures = 0
    store_rel = pathlib.Path("crates") / "siftrun-store" / "src" / "store.rs"
    try:
        real_errs = check_sr0125_in_root(REPO_ROOT)
        if real_errs:
            failures += 1
            print(f"[FAIL] SR012.5 self-test 1a (intact repo): expected 0 violations, got {real_errs}")
        else:
            print("[PASS] SR012.5 self-test 1a: intact repository crates/siftrun-store/src/store.rs passes SR012.5")

        base_dir = sandbox_root / "baseline"
        build_synthetic_sr0125_repo(base_dir)
        base_errs = check_sr0125_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR012.5 self-test 1b (synthetic baseline): expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR012.5 self-test 1b: clean synthetic store.rs baseline passes SR012.5")

        def run_case(
            name: str,
            expected_fragments: tuple[str, ...] | None,
            transform=None,
            extra_methods: str = "",
            extra_helpers: str = "",
        ) -> None:
            nonlocal failures
            case_dir = sandbox_root / name
            build_synthetic_sr0125_repo(
                case_dir, extra_methods=extra_methods, extra_helpers=extra_helpers
            )
            if transform is not None:
                target = case_dir / store_rel
                original = target.read_text(encoding="utf-8")
                target.write_bytes(transform(original).encode("utf-8"))
            errs = check_sr0125_in_root(case_dir)
            if expected_fragments is None:
                if errs:
                    failures += 1
                    print(f"[FAIL] SR012.5 self-test {name}: expected clean pass, got {errs}")
                else:
                    print(f"[PASS] SR012.5 self-test {name}: valid case passes SR012.5")
            else:
                matched = any(
                    all(frag in err for frag in expected_fragments) for err in errs
                )
                if matched:
                    print(f"[PASS] SR012.5 self-test {name}: rejected with SR012.5")
                else:
                    failures += 1
                    print(
                        f"[FAIL] SR012.5 self-test {name}: expected SR012.5 containing {expected_fragments}, got {errs}"
                    )

        run_case(
            "2a_remove_instr_lower_from_artifact_fallback",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "instr(lower"),
            transform=lambda src: src.replace(
                '        sql.push_str(" AND (instr(lower(COALESCE(a.text_excerpt, \'\')), lower(?2)) > 0 OR instr(lower(a.path_rel), lower(?2)) > 0)");\n',
                '        sql.push_str(" AND a.path_rel = ?2");\n',
            ),
        )
        run_case(
            "2b_remove_fallback_call_from_search_run_artifacts_fts",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "instr(lower"),
            transform=lambda src: src.replace(
                "        let fallback_rows = query_run_artifacts_fallback(&conn, workspace_id, &terms, limit as usize)?;\n        rows.extend(fallback_rows);\n",
                "",
            ),
        )
        run_case(
            "3a_remove_escaping_and_terms_from_search_run_artifacts_fts",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "escaping"),
            transform=lambda src: src.replace(
                "        let terms = extract_search_terms(query);\n"
                "        if terms.is_empty() {\n"
                "            return Ok(Vec::new());\n"
                "        }\n"
                "        let Some(escaped_query) = format_fts5_query(&terms) else {\n"
                "            return Ok(Vec::new());\n"
                "        };\n",
                "        let terms = vec![query.to_owned()];\n"
                "        let escaped_query = query.to_owned();\n",
            ),
        )
        run_case(
            "3b_remove_only_format_fts5_query_from_search_run_artifacts_fts",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "escaping"),
            transform=lambda src: src.replace(
                "        let Some(escaped_query) = format_fts5_query(&terms) else {\n"
                "            return Ok(Vec::new());\n"
                "        };\n",
                "        let escaped_query = query.to_owned();\n",
            ),
        )
        run_case(
            "4a_broken_paper_chunks_fts_without_fallback",
            ("SR012.5", "search_paper_chunks_fts", "paper_chunks_fts", "instr(lower"),
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let Some(escaped) = escape_fts5_query(query) else {
            return Ok(Vec::new());
        };
        let fts_sql = "SELECT chunk_id FROM paper_chunks_fts WHERE paper_chunks_fts MATCH ?1;";
        let _ = (escaped, fts_sql);
        Ok(Vec::new())
    }""",
        )
        run_case(
            "4b_broken_paper_chunks_fts_without_escaping",
            ("SR012.5", "search_paper_chunks_fts", "paper_chunks_fts", "escaping"),
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let fts_sql = "SELECT chunk_id FROM paper_chunks_fts WHERE paper_chunks_fts MATCH ?1;";
        let fallback_sql = "SELECT chunk_id FROM paper_chunks WHERE instr(lower(content), lower(?1)) > 0;";
        let _ = (query, fts_sql, fallback_sql);
        Ok(Vec::new())
    }""",
        )
        run_case(
            "4c_broken_paper_chunks_fts_inline_postfilter_only",
            ("SR012.5", "search_paper_chunks_fts", "paper_chunks_fts", "instr(lower"),
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let Some(escaped) = escape_fts5_query(query) else {
            return Ok(Vec::new());
        };
        let mut fts_sql = String::from("SELECT chunk_id FROM paper_chunks_fts WHERE paper_chunks_fts MATCH ?1");
        fts_sql.push_str(" AND instr(lower(content), lower(?2)) > 0");
        let _ = (escaped, fts_sql);
        Ok(Vec::new())
    }""",
        )
        run_case(
            "5a_valid_inline_paper_chunks_fts",
            None,
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let Some(escaped) = escape_fts5_query(query) else {
            return Ok(Vec::new());
        };
        let fts_sql = "SELECT chunk_id FROM paper_chunks_fts WHERE paper_chunks_fts MATCH ?1;";
        let fallback_sql = "SELECT chunk_id FROM paper_chunks WHERE instr(lower(content), lower(?1)) > 0;";
        let _ = (escaped, fts_sql, fallback_sql);
        Ok(Vec::new())
    }""",
        )
        run_case(
            "5b_valid_split_helper_paper_chunks_fts",
            None,
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let terms = extract_search_terms(query);
        let Some(escaped) = format_fts5_query(&terms) else {
            return Ok(Vec::new());
        };
        let mut rows = query_paper_chunks_fts(&escaped)?;
        if rows.is_empty() {
            rows = query_paper_chunks_fallback(&terms)?;
        }
        Ok(rows)
    }""",
            extra_helpers="""
fn query_paper_chunks_fts(escaped: &str) -> Result<Vec<String>, CoreError> {
    let sql = "SELECT p.chunk_id FROM paper_chunks_fts INNER JOIN paper_chunks p ON p.id = paper_chunks_fts.rowid WHERE paper_chunks_fts MATCH ?1;";
    let _ = (escaped, sql);
    Ok(Vec::new())
}

fn query_paper_chunks_fallback(terms: &[String]) -> Result<Vec<String>, CoreError> {
    let mut sql = String::from("SELECT p.chunk_id FROM paper_chunks p WHERE 1 = 1");
    for _term in terms {
        sql.push_str(" AND instr(lower(p.content), lower(?1)) > 0");
    }
    let _ = sql;
    Ok(Vec::new())
}""",
        )
        run_case(
            "6a_comment_only_instr_lower_decoy_on_artifacts",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "instr(lower"),
            transform=lambda src: src.replace(
                '        sql.push_str(" AND (instr(lower(COALESCE(a.text_excerpt, \'\')), lower(?2)) > 0 OR instr(lower(a.path_rel), lower(?2)) > 0)");\n',
                '        // instr(lower(COALESCE(a.text_excerpt, \'\')), lower(?2)) > 0\n'
                '        /* "SELECT a.artifact_id FROM run_artifacts a WHERE instr(lower(a.path_rel), lower(?2)) > 0" */\n'
                '        sql.push_str(" AND a.path_rel = ?2");\n',
            ),
        )
        run_case(
            "6b_comment_and_string_escape_decoy_on_artifacts",
            ("SR012.5", "search_run_artifacts_fts", "run_artifacts_fts", "escaping"),
            transform=lambda src: src.replace(
                "        let terms = extract_search_terms(query);\n"
                "        if terms.is_empty() {\n"
                "            return Ok(Vec::new());\n"
                "        }\n"
                "        let Some(escaped_query) = format_fts5_query(&terms) else {\n"
                "            return Ok(Vec::new());\n"
                "        };\n",
                "        // escape_fts5_query(query)\n"
                '        let _decoy = "escape_fts5_query(query) extract_search_terms(query) format_fts5_query(&terms)";\n'
                "        let terms = vec![query.to_owned()];\n"
                "        let escaped_query = query.to_owned();\n",
            ),
        )
        run_case(
            "6c_comment_only_instr_lower_decoy_on_paper_chunks",
            ("SR012.5", "search_paper_chunks_fts", "paper_chunks_fts", "instr(lower"),
            extra_methods="""
    fn search_paper_chunks_fts(&self, query: &str) -> Result<Vec<String>, CoreError> {
        let Some(escaped) = escape_fts5_query(query) else {
            return Ok(Vec::new());
        };
        let fts_sql = "SELECT chunk_id FROM paper_chunks_fts WHERE paper_chunks_fts MATCH ?1;";
        // let fallback_sql = "SELECT chunk_id FROM paper_chunks WHERE instr(lower(content), lower(?1)) > 0;";
        let _ = (escaped, fts_sql);
        Ok(Vec::new())
    }""",
        )
        run_case(
            "6d_cfg_test_raw_paper_chunks_fts_ignored",
            None,
            extra_helpers="""
#[cfg(test)]
mod tests {
    fn raw_fts_integrity_test(conn: &Connection) {
        let _brace_a = '}';
        let _brace_b = "{";
        let _sql = "SELECT COUNT(*) FROM paper_chunks_fts WHERE paper_chunks_fts MATCH '\\"foo\\"'";
        let _ = conn;
    }
}""",
        )
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr0125 self-test failed with {failures} failure(s)")
        return 1
    print(
        "sr0125 self-test passed: intact store.rs + synthetic baseline clean + all SR012.5 positive and negative cases verified"
    )
    return 0


SR013_PHASE_A_STORE_METHODS = (
    "record_run_artifacts",
    "list_run_artifacts",
    "search_run_artifacts_fts",
    "upsert_repro_bookmark",
    "list_repro_bookmarks",
)

SR013_PHASE_B_STORE_METHODS = (
    "record_run_lineage",
    "get_run_lineage",
    "list_queued_experiments",
    "set_experiment_gpu_policy",
    "get_experiment_gpu_policy",
    "set_experiment_guard",
    "get_experiment_guard",
)

SR013_PHASE_C_STORE_METHODS = (
    "upsert_asset_cache",
    "get_asset_cache",
    "replace_paper_doc_and_contents",
    "get_paper_doc",
    "list_paper_docs",
    "list_paper_chunks",
    "search_paper_chunks_fts",
    "list_paper_claims",
    "update_paper_claim_status",
)


def check_sr013_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []

    td_path = root / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
    if not td_path.is_file():
        violations.append(
            "[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs: missing test_doubles.rs"
        )
    else:
        td_no_comments = strip_rust_comments(td_path.read_text(encoding="utf-8"))
        td_clean = strip_rust_string_literals(td_no_comments)
        impl_res = extract_impl_block(td_clean, "ExperimentStore", "InMemoryStore")
        if impl_res is None:
            violations.append(
                "[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs: missing impl ExperimentStore for InMemoryStore"
            )
        else:
            impl_start, impl_body = impl_res
            limit_re = re.compile(r"\.(truncate|split_off|take)\s*\(")
            for method_name in ("list_log_chunks", "search_logs_fts"):
                fn_res = extract_fn_body(impl_body, method_name)
                if fn_res is None:
                    violations.append(
                        f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs: missing fn {method_name} in impl ExperimentStore for InMemoryStore"
                    )
                    continue
                fn_rel_start, fn_body = fn_res
                fn_abs_start = impl_start + fn_rel_start
                fn_lineno = td_clean.count("\n", 0, fn_abs_start) + 1
                composite_sort_pos, saw_seq_only = find_composite_seq_chunk_id_sort(fn_body)
                if composite_sort_pos is None:
                    if saw_seq_only:
                        violations.append(
                            f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs:{fn_lineno}: InMemoryStore::{method_name} uses seq-only sort; must perform composite (seq, chunk_id) sort for SQLite parity"
                        )
                    else:
                        violations.append(
                            f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs:{fn_lineno}: InMemoryStore::{method_name} must perform composite (seq, chunk_id) sort for SQLite parity"
                        )
                else:
                    for lim_match in limit_re.finditer(fn_body):
                        if lim_match.start() < composite_sort_pos:
                            lim_lineno = (
                                td_clean.count("\n", 0, fn_abs_start + lim_match.start()) + 1
                            )
                            violations.append(
                                f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs:{lim_lineno}: InMemoryStore::{method_name} applies .{lim_match.group(1)}() before composite (seq, chunk_id) sort"
                            )
            for phase_label, method_names in (
                ("Phase A", SR013_PHASE_A_STORE_METHODS),
                ("Phase B", SR013_PHASE_B_STORE_METHODS),
                ("Phase C", SR013_PHASE_C_STORE_METHODS),
            ):
                for method_name in method_names:
                    fn_res = extract_fn_body(impl_body, method_name)
                    if fn_res is None:
                        violations.append(
                            f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs: missing {phase_label} fn {method_name} in impl ExperimentStore for InMemoryStore"
                        )
                        continue
                    fn_rel_start, fn_body = fn_res
                    fn_abs_start = impl_start + fn_rel_start
                    fn_raw = td_no_comments[fn_abs_start : fn_abs_start + len(fn_body)]
                    fn_lineno = td_clean.count("\n", 0, fn_abs_start) + 1
                    if (
                        re.search(
                            r'(?:CoreError\s*::\s*)?StorageFailure\s*\([^)]*(?:r#*)?"(?i:unsupported)',
                            fn_raw,
                        )
                        or re.search(r"\b(?:unimplemented|todo)\s*!\s*[\(\[\{]", fn_body)
                        or re.search(
                            rf"\bExperimentStore\b\s*>?\s*::\s*{re.escape(method_name)}\s*\(",
                            fn_body,
                        )
                    ):
                        violations.append(
                            f"[FAIL] SR013.1 crates/siftrun-worker/src/test_doubles.rs:{fn_lineno}: InMemoryStore::{method_name} must implement {phase_label} parity instead of returning unsupported fallback"
                        )

    summary_path = root / "crates" / "siftrun-worker" / "src" / "summary.rs"
    if not summary_path.is_file():
        violations.append(
            "[FAIL] SR013.2 crates/siftrun-worker/src/summary.rs: missing summary.rs"
        )
    else:
        summary_no_cfg = strip_cfg_test_blocks(
            strip_rust_comments(summary_path.read_text(encoding="utf-8"))
        )
        summary_clean = strip_rust_string_literals(summary_no_cfg)
        haf_res = extract_fn_body(summary_clean, "has_assertion_failed")
        if haf_res is None:
            violations.append(
                "[FAIL] SR013.2 crates/siftrun-worker/src/summary.rs: missing production fn has_assertion_failed"
            )
        else:
            haf_start, haf_body_clean = haf_res
            haf_body_raw = summary_no_cfg[haf_start : haf_start + len(haf_body_clean)]
            haf_lineno = summary_clean.count("\n", 0, haf_start) + 1
            loops = find_loop_blocks_with_kw(haf_body_clean)
            matched_inner = False
            has_early_return_false = False
            for outer_kw, outer_open, outer_block in loops:
                outer_end = outer_open + len(outer_block)
                for inner_kw, inner_open, inner_block in loops:
                    inner_end = inner_open + len(inner_block)
                    if not (outer_open < inner_kw and inner_end < outer_end):
                        continue
                    header_raw = haf_body_raw[inner_kw:inner_open]
                    if '" failed"' not in header_raw:
                        continue
                    matched_inner = True
                    after_inner = haf_body_clean[inner_end : outer_end - 1]
                    if re.match(r"\s*return\s+false\s*;", after_inner):
                        has_early_return_false = True
                        break
                if has_early_return_false:
                    break
            if not matched_inner:
                violations.append(
                    f"[FAIL] SR013.2 crates/siftrun-worker/src/summary.rs:{haf_lineno}: fn has_assertion_failed missing inner \" failed\" search loop with single-pass early return false"
                )
            elif not has_early_return_false:
                violations.append(
                    f"[FAIL] SR013.2 crates/siftrun-worker/src/summary.rs:{haf_lineno}: fn has_assertion_failed must execute early 'return false;' immediately after the inner \" failed\" search loop"
                )

    diag_path = root / "crates" / "siftrun-log" / "src" / "diagnostic.rs"
    if not diag_path.is_file():
        violations.append(
            "[FAIL] SR013.2 crates/siftrun-log/src/diagnostic.rs: missing diagnostic.rs"
        )
    else:
        diag_clean = strip_rust_string_literals(
            strip_cfg_test_blocks(
                strip_rust_comments(diag_path.read_text(encoding="utf-8"))
            )
        )
        cls_res = extract_fn_body(diag_clean, "classify_non_traceback_line")
        if cls_res is None:
            violations.append(
                "[FAIL] SR013.2 crates/siftrun-log/src/diagnostic.rs: missing production fn classify_non_traceback_line"
            )
        else:
            cls_start, cls_body = cls_res
            cls_lineno = diag_clean.count("\n", 0, cls_start) + 1
            has_init = bool(
                re.search(r"\blet\s+mut\s+checked_assertion_failed\s*=\s*false\s*;", cls_body)
            )
            has_guard = bool(re.search(r"!\s*checked_assertion_failed\b", cls_body))
            has_set = bool(re.search(r"\bchecked_assertion_failed\s*=\s*true\s*;", cls_body))
            if not (has_init and has_guard and has_set):
                violations.append(
                    f"[FAIL] SR013.2 crates/siftrun-log/src/diagnostic.rs:{cls_lineno}: fn classify_non_traceback_line must preserve single-pass checked_assertion_failed guard (init false, check !checked_assertion_failed, set true)"
                )

    worker_tests_path = root / "crates" / "siftrun-worker" / "src" / "tests.rs"
    if not worker_tests_path.is_file():
        violations.append(
            "[FAIL] SR013.3 crates/siftrun-worker/src/tests.rs: missing worker tests.rs"
        )
    else:
        test_funcs: list[tuple[str, str]] = []
        for candidate_path in (worker_tests_path, td_path):
            if candidate_path.is_file():
                test_funcs.extend(
                    extract_test_functions(
                        strip_rust_comments(candidate_path.read_text(encoding="utf-8"))
                    )
                )
        has_inmemory_order_test = any(
            ("InMemoryStore" in body or "in_memory_store" in fn_name)
            and bool(re.search(r"\.(?:list_log_chunks|search_logs_fts)\s*\(", body))
            and bool(re.search(r"\.\s*seq\b", body))
            and bool(re.search(r"\.\s*chunk_id\b", body))
            for fn_name, body in test_funcs
        )
        if not has_inmemory_order_test:
            violations.append(
                "[FAIL] SR013.3 crates/siftrun-worker/src/tests.rs: missing permanent InMemoryStore (seq, chunk_id) ordering regression test for list_log_chunks/search_logs_fts"
            )
        has_linear_assertion_test = any(
            bool(re.search(r"\bhas_assertion_failed\s*\(", body))
            and (bool(re.search(r"\.repeat\s*\(", body)) or "linear" in fn_name)
            for fn_name, body in test_funcs
        )
        if not has_linear_assertion_test:
            violations.append(
                "[FAIL] SR013.3 crates/siftrun-worker/src/tests.rs: missing permanent linear-time has_assertion_failed regression test on repeated assertion prefix"
            )

    return violations


def check_sr013() -> list[str]:
    return check_sr013_in_root(REPO_ROOT)


def build_synthetic_sr013_repo(root: pathlib.Path) -> None:
    files = {
        "crates/siftrun-worker/src/test_doubles.rs": """
impl ExperimentStore for InMemoryStore {
    fn search_logs_fts(
        &self,
        exp_id: &ExperimentId,
        query: &str,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut matches: Vec<LogChunkRecord> = Vec::new();
        matches.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
        matches.truncate(max_items);
        Ok(matches)
    }

    fn list_log_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
        tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut items: Vec<LogChunkRecord> = Vec::new();
        items.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
        if tail && items.len() > max_items {
            let start = items.len().saturating_sub(max_items);
            items = items.split_off(start);
        } else {
            items.truncate(max_items);
        }
        Ok(items)
    }

    fn record_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _entries: &[ArtifactEntry],
        _now_ms: i64,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn list_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        Ok(Vec::new())
    }

    fn search_run_artifacts_fts(
        &self,
        _workspace_id: &WorkspaceId,
        _query: &str,
        _limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        Ok(Vec::new())
    }

    fn upsert_repro_bookmark(&self, _bookmark: &ReproBookmark) -> Result<i64, CoreError> {
        Ok(1)
    }

    fn list_repro_bookmarks(
        &self,
        _workspace_id: &WorkspaceId,
        _limit: u32,
    ) -> Result<Vec<ReproBookmark>, CoreError> {
        Ok(Vec::new())
    }

    fn record_run_lineage(&self, _lineage: &RunLineage) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_run_lineage(&self, _exp_id: &ExperimentId) -> Result<Option<RunLineage>, CoreError> {
        Ok(None)
    }

    fn list_queued_experiments(
        &self,
        _workspace_id: &WorkspaceId,
        _limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        Ok(Vec::new())
    }

    fn set_experiment_gpu_policy(
        &self,
        _exp_id: &ExperimentId,
        _policy: Option<&GpuPolicy>,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_experiment_gpu_policy(
        &self,
        _exp_id: &ExperimentId,
    ) -> Result<Option<GpuPolicy>, CoreError> {
        Ok(None)
    }

    fn set_experiment_guard(
        &self,
        _exp_id: &ExperimentId,
        _guard: Option<&EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_experiment_guard(
        &self,
        _exp_id: &ExperimentId,
    ) -> Result<Option<EarlyStopGuard>, CoreError> {
        Ok(None)
    }

    fn upsert_asset_cache(&self, _record: &AssetCacheRecord) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_asset_cache(&self, _asset_id: &str) -> Result<Option<AssetCacheRecord>, CoreError> {
        Ok(None)
    }

    fn replace_paper_doc_and_contents(
        &self,
        _doc: &PaperDocRecord,
        _chunks: &[PaperChunkRecord],
        _claims: &[PaperClaimRecord],
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_paper_doc(
        &self,
        _workspace_id: &WorkspaceId,
        _doc_id: &str,
    ) -> Result<Option<PaperDocRecord>, CoreError> {
        Ok(None)
    }

    fn list_paper_docs(
        &self,
        _workspace_id: &WorkspaceId,
    ) -> Result<Vec<PaperDocRecord>, CoreError> {
        Ok(Vec::new())
    }

    fn list_paper_chunks(
        &self,
        _doc_id: &str,
        _kind: Option<PaperChunkKind>,
        _limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        Ok(Vec::new())
    }

    fn search_paper_chunks_fts(
        &self,
        _doc_id: &str,
        _query: &str,
        _limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        Ok(Vec::new())
    }

    fn list_paper_claims(
        &self,
        _doc_id: &str,
        _limit: usize,
    ) -> Result<Vec<PaperClaimRecord>, CoreError> {
        Ok(Vec::new())
    }

    fn update_paper_claim_status(
        &self,
        _claim_id: &str,
        _status: PaperClaimStatus,
    ) -> Result<(), CoreError> {
        Ok(())
    }
}
""",
        "crates/siftrun-worker/src/summary.rs": """
pub(crate) fn has_assertion_failed(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("assertion ") {
        let pos = search_from + rel;
        let left_ok = pos == 0 || !is_word_byte(bytes[pos - 1]);
        if left_ok {
            let tail = &lower[pos + "assertion".len()..];
            let tail_bytes = tail.as_bytes();
            let mut f_pos = 0usize;
            while let Some(f_rel) = tail[f_pos..].find(" failed") {
                let idx = f_pos + f_rel;
                let end_idx = idx + " failed".len();
                let right_ok = match tail_bytes.get(end_idx) {
                    None => true,
                    Some(&b) => matches!(b, b'.' | b':' | b',') || b.is_ascii_whitespace(),
                };
                if right_ok {
                    return true;
                }
                f_pos = end_idx;
            }
            return false;
        }
        search_from = pos + "assertion ".len();
    }
    false
}
""",
        "crates/siftrun-log/src/diagnostic.rs": """
fn classify_non_traceback_line(line: &str) -> LineDiagnosticKind {
    let mut checked_assertion_failed = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !checked_assertion_failed && bytes[i] == b'a' {
            if has_failed_after_assertion(&bytes[i..]) {
                return LineDiagnosticKind::Fatal;
            }
            checked_assertion_failed = true;
        }
        i += 1;
    }
    LineDiagnosticKind::Normal
}
""",
        "crates/siftrun-worker/src/tests.rs": """
#[test]
fn has_assertion_failed_is_linear_on_repeated_assertion_prefix() {
    let repeated = "assertion ".repeat(4096);
    assert!(!has_assertion_failed(&repeated));
}

#[test]
fn in_memory_store_search_logs_fts_sorts_by_seq_and_chunk_id_before_limit() {
    let store = InMemoryStore::new();
    let top_two = store.search_logs_fts(&exp_id, "C++", None, None, 2).unwrap();
    assert_eq!(top_two[0].seq, 0);
    assert!(top_two[0].chunk_id < top_two[1].chunk_id);
}
""",
    }
    for rel_path, content in files.items():
        dest = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content.lstrip("\n").encode("utf-8"))


def run_sr013_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr013_selftest_"))
    failures = 0
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr013_repo(base_dir)
        base_errs = check_sr013_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR013 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR013 self-test baseline: clean synthetic repo passes")

        case1_dir = sandbox_root / "case1_remove_list_sort"
        build_synthetic_sr013_repo(case1_dir)
        td1 = case1_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
        td1.write_bytes(
            td1.read_text(encoding="utf-8")
            .replace("        items.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));\n", "")
            .encode("utf-8")
        )
        errs1 = check_sr013_in_root(case1_dir)
        if any("SR013.1" in e and "list_log_chunks" in e for e in errs1):
            print(
                "[PASS] SR013 self-test 1/4: removing (seq, chunk_id) sort from InMemoryStore::list_log_chunks rejected"
            )
        else:
            failures += 1
            print(f"[FAIL] SR013 self-test 1/4: expected SR013.1 violation on list_log_chunks, got {errs1}")

        case2_dir = sandbox_root / "case2_truncate_before_sort"
        build_synthetic_sr013_repo(case2_dir)
        td2 = case2_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
        td2.write_bytes(
            td2.read_text(encoding="utf-8")
            .replace(
                "        matches.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));\n        matches.truncate(max_items);",
                "        matches.truncate(max_items);\n        matches.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));",
            )
            .encode("utf-8")
        )
        errs2 = check_sr013_in_root(case2_dir)
        if any("SR013.1" in e and "search_logs_fts" in e and "before" in e for e in errs2):
            print(
                "[PASS] SR013 self-test 2/4: placing .truncate(...) before sort_by_key in InMemoryStore::search_logs_fts rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test 2/4: expected SR013.1 truncation-before-sort violation on search_logs_fts, got {errs2}"
            )

        case3_dir = sandbox_root / "case3_seq_only_sort"
        build_synthetic_sr013_repo(case3_dir)
        td3 = case3_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
        td3.write_bytes(
            td3.read_text(encoding="utf-8")
            .replace(
                "matches.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));",
                "matches.sort_by_key(|chunk| chunk.seq);",
            )
            .encode("utf-8")
        )
        errs3 = check_sr013_in_root(case3_dir)
        if any("SR013.1" in e and "search_logs_fts" in e and "seq-only" in e for e in errs3):
            print(
                "[PASS] SR013 self-test 3/4: weakening InMemoryStore::search_logs_fts sort to seq-only rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test 3/4: expected SR013.1 seq-only sort violation on search_logs_fts, got {errs3}"
            )

        case4_dir = sandbox_root / "case4_remove_early_return_false"
        build_synthetic_sr013_repo(case4_dir)
        sum4 = case4_dir / "crates" / "siftrun-worker" / "src" / "summary.rs"
        sum4.write_bytes(
            sum4.read_text(encoding="utf-8")
            .replace("            return false;\n", "")
            .encode("utf-8")
        )
        errs4 = check_sr013_in_root(case4_dir)
        if any("SR013.2" in e and "has_assertion_failed" in e for e in errs4):
            print(
                "[PASS] SR013 self-test 4/4: removing early return false after inner \" failed\" loop in summary.rs has_assertion_failed rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test 4/4: expected SR013.2 early return false violation on has_assertion_failed, got {errs4}"
            )

        diag_dir = sandbox_root / "case5_remove_diagnostic_guard"
        build_synthetic_sr013_repo(diag_dir)
        diag5 = diag_dir / "crates" / "siftrun-log" / "src" / "diagnostic.rs"
        diag5.write_bytes(
            diag5.read_text(encoding="utf-8")
            .replace("checked_assertion_failed = true;\n", "")
            .encode("utf-8")
        )
        errs5 = check_sr013_in_root(diag_dir)
        if any("SR013.2" in e and "checked_assertion_failed" in e for e in errs5):
            print(
                "[PASS] SR013 self-test diagnostic: removing checked_assertion_failed guard in diagnostic.rs rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test diagnostic: expected SR013.2 checked_assertion_failed violation, got {errs5}"
            )

        tests_dir = sandbox_root / "case6_remove_regression_tests"
        build_synthetic_sr013_repo(tests_dir)
        tests6 = tests_dir / "crates" / "siftrun-worker" / "src" / "tests.rs"
        tests6.write_bytes(b"#[test]\nfn unrelated_test() {\n    assert_eq!(1, 1);\n}\n")
        errs6 = check_sr013_in_root(tests_dir)
        has_order_err = any("SR013.3" in e and "(seq, chunk_id)" in e for e in errs6)
        has_linear_err = any("SR013.3" in e and "has_assertion_failed" in e for e in errs6)
        if has_order_err and has_linear_err:
            print(
                "[PASS] SR013 self-test tests: deleting InMemoryStore ordering and linear-time assertion tests rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test tests: expected both SR013.3 violations, got {errs6}"
            )

        for method_name in SR013_PHASE_A_STORE_METHODS:
            phase_a_dir = sandbox_root / f"case_phase_a_missing_{method_name}"
            build_synthetic_sr013_repo(phase_a_dir)
            td_pa = phase_a_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
            src_pa = td_pa.read_text(encoding="utf-8")
            fn_match = re.search(rf"\bfn\s+{re.escape(method_name)}\s*\(", src_pa)
            fn_res = extract_fn_body(src_pa, method_name)
            if fn_match is None or fn_res is None:
                failures += 1
                print(
                    f"[FAIL] SR013 self-test phase_a {method_name}: synthetic repo missing method"
                )
                continue
            body_start, body_text = fn_res
            mutated = src_pa[: fn_match.start()] + src_pa[body_start + len(body_text) :]
            td_pa.write_bytes(mutated.encode("utf-8"))
            errs_pa = check_sr013_in_root(phase_a_dir)
            if any("SR013.1" in e and method_name in e for e in errs_pa):
                print(
                    f"[PASS] SR013 self-test phase_a: removing InMemoryStore::{method_name} rejected"
                )
            else:
                failures += 1
                print(
                    f"[FAIL] SR013 self-test phase_a: expected SR013.1 missing Phase A method violation for {method_name}, got {errs_pa}"
                )

        stub_dir = sandbox_root / "case_phase_a_unsupported_stub"
        build_synthetic_sr013_repo(stub_dir)
        td_stub = stub_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
        td_stub.write_bytes(
            td_stub.read_text(encoding="utf-8")
            .replace(
                "    fn search_run_artifacts_fts(\n"
                "        &self,\n"
                "        _workspace_id: &WorkspaceId,\n"
                "        _query: &str,\n"
                "        _limit: u32,\n"
                "    ) -> Result<Vec<ArtifactEntry>, CoreError> {\n"
                "        Ok(Vec::new())\n"
                "    }",
                "    fn search_run_artifacts_fts(\n"
                "        &self,\n"
                "        _workspace_id: &WorkspaceId,\n"
                "        _query: &str,\n"
                "        _limit: u32,\n"
                "    ) -> Result<Vec<ArtifactEntry>, CoreError> {\n"
                '        Err(CoreError::StorageFailure("unsupported".to_owned()))\n'
                "    }",
            )
            .encode("utf-8")
        )
        errs_stub = check_sr013_in_root(stub_dir)
        if any(
            "SR013.1" in e
            and "search_run_artifacts_fts" in e
            and "unsupported" in e
            for e in errs_stub
        ):
            print(
                "[PASS] SR013 self-test phase_a stub: returning unsupported fallback in InMemoryStore::search_run_artifacts_fts rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR013 self-test phase_a stub: expected SR013.1 unsupported fallback violation, got {errs_stub}"
            )

        real_sr013_errs = check_sr013_in_root(REPO_ROOT)
        if real_sr013_errs:
            failures += 1
            print(
                f"[FAIL] SR013 self-test intact repo: expected 0 violations, got {real_sr013_errs}"
            )
        else:
            print("[PASS] SR013 self-test intact repo: repository passes SR013")

        for phase_key, phase_label, method_names in (
            ("phase_b", "Phase B", SR013_PHASE_B_STORE_METHODS),
            ("phase_c", "Phase C", SR013_PHASE_C_STORE_METHODS),
        ):
            for method_name in method_names:
                phase_dir = sandbox_root / f"case_{phase_key}_missing_{method_name}"
                build_synthetic_sr013_repo(phase_dir)
                td_p = phase_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
                src_p = td_p.read_text(encoding="utf-8")
                fn_match = re.search(rf"\bfn\s+{re.escape(method_name)}\s*\(", src_p)
                fn_res = extract_fn_body(src_p, method_name)
                if fn_match is None or fn_res is None:
                    failures += 1
                    print(
                        f"[FAIL] SR013 self-test {phase_key} {method_name}: synthetic repo missing method"
                    )
                    continue
                body_start, body_text = fn_res
                mutated = src_p[: fn_match.start()] + src_p[body_start + len(body_text) :]
                td_p.write_bytes(mutated.encode("utf-8"))
                errs_p = check_sr013_in_root(phase_dir)
                if (
                    len(errs_p) == 1
                    and "SR013.1" in errs_p[0]
                    and phase_label in errs_p[0]
                    and method_name in errs_p[0]
                ):
                    print(
                        f"[PASS] SR013 self-test {phase_key}: removing InMemoryStore::{method_name} rejected"
                    )
                else:
                    failures += 1
                    print(
                        f"[FAIL] SR013 self-test {phase_key}: expected single SR013.1 missing {phase_label} method violation for {method_name}, got {errs_p}"
                    )

                for stub_label, stub_body in (
                    (
                        "unsupported",
                        '{\n        Err(CoreError::StorageFailure("unsupported".to_owned()))\n    }',
                    ),
                    ("todo", "{\n        todo!()\n    }"),
                    ("unimplemented", "{\n        unimplemented!()\n    }"),
                ):
                    phase_stub_dir = (
                        sandbox_root / f"case_{phase_key}_{stub_label}_{method_name}"
                    )
                    build_synthetic_sr013_repo(phase_stub_dir)
                    td_p_stub = (
                        phase_stub_dir
                        / "crates"
                        / "siftrun-worker"
                        / "src"
                        / "test_doubles.rs"
                    )
                    mutated_stub = (
                        src_p[:body_start]
                        + stub_body
                        + src_p[body_start + len(body_text) :]
                    )
                    td_p_stub.write_bytes(mutated_stub.encode("utf-8"))
                    errs_p_stub = check_sr013_in_root(phase_stub_dir)
                    if (
                        len(errs_p_stub) == 1
                        and "SR013.1" in errs_p_stub[0]
                        and phase_label in errs_p_stub[0]
                        and method_name in errs_p_stub[0]
                        and "unsupported" in errs_p_stub[0]
                    ):
                        print(
                            f"[PASS] SR013 self-test {phase_key} {stub_label}: {stub_label} fallback in InMemoryStore::{method_name} rejected"
                        )
                    else:
                        failures += 1
                        print(
                            f"[FAIL] SR013 self-test {phase_key} {stub_label}: expected single SR013.1 violation for {method_name}, got {errs_p_stub}"
                        )

        hardened_phase_c_cases = (
            (
                "unqualified_storage_failure",
                "upsert_asset_cache",
                '{\n        Err(StorageFailure("unsupported".into()))\n    }',
            ),
            (
                "todo_brackets",
                "get_asset_cache",
                "{\n        todo![]\n    }",
            ),
            (
                "unimplemented_braces",
                "search_paper_chunks_fts",
                "{\n        unimplemented!{}\n    }",
            ),
            (
                "trait_self_delegation",
                "get_paper_doc",
                "{\n        ExperimentStore::get_paper_doc(self, _workspace_id, _doc_id)\n    }",
            ),
            (
                "ufcs_trait_delegation",
                "list_paper_docs",
                "{\n        <Self as ExperimentStore>::list_paper_docs(self, _workspace_id)\n    }",
            ),
        )
        for case_label, method_name, stub_body in hardened_phase_c_cases:
            hc_dir = sandbox_root / f"case_phase_c_{case_label}"
            build_synthetic_sr013_repo(hc_dir)
            td_hc = hc_dir / "crates" / "siftrun-worker" / "src" / "test_doubles.rs"
            src_hc = td_hc.read_text(encoding="utf-8")
            fn_res = extract_fn_body(src_hc, method_name)
            if fn_res is None:
                failures += 1
                print(
                    f"[FAIL] SR013 self-test phase_c {case_label}: synthetic repo missing {method_name}"
                )
                continue
            body_start, body_text = fn_res
            mutated_hc = (
                src_hc[:body_start] + stub_body + src_hc[body_start + len(body_text) :]
            )
            td_hc.write_bytes(mutated_hc.encode("utf-8"))
            errs_hc = check_sr013_in_root(hc_dir)
            if (
                len(errs_hc) == 1
                and "SR013.1" in errs_hc[0]
                and "Phase C" in errs_hc[0]
                and method_name in errs_hc[0]
                and "unsupported" in errs_hc[0]
            ):
                print(
                    f"[PASS] SR013 self-test phase_c {case_label}: {case_label} stub in InMemoryStore::{method_name} rejected"
                )
            else:
                failures += 1
                print(
                    f"[FAIL] SR013 self-test phase_c {case_label}: expected single SR013.1 violation for {method_name}, got {errs_hc}"
                )
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr013 self-test failed with {failures} failure(s)")
        return 1
    print(
        "sr013 self-test passed: baseline clean + all negative regression cases rejected"
    )
    return 0


def extract_test_functions_preserving_literals(source: str) -> list[tuple[str, str]]:
    clean = strip_rust_comments(source)
    pat = re.compile(
        r"#\s*\[\s*(?:tokio::)?test[^\]]*\]\s*(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\("
    )
    funcs: list[tuple[str, str]] = []
    n = len(clean)
    for match in pat.finditer(clean):
        fn_name = match.group(1)
        paren_pos = match.end() - 1
        params_block = extract_balanced_block(clean, paren_pos, "(", ")")
        if params_block is None:
            continue
        idx = params_block[1]
        while idx < n and clean[idx] not in "{;":
            idx += 1
        if idx < n and clean[idx] == "{":
            body_block = extract_balanced_block(clean, idx, "{", "}")
            if body_block is not None:
                funcs.append((fn_name, body_block[0]))
    return funcs


def check_sr014_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []

    metrics_path = root / "crates" / "siftrun-log" / "src" / "metrics.rs"
    if not metrics_path.is_file():
        violations.append(
            "[FAIL] SR014 crates/siftrun-log/src/metrics.rs: missing metrics.rs"
        )
    else:
        metrics_raw = metrics_path.read_text(encoding="utf-8")
        metrics_clean = strip_rust_comments(metrics_raw)
        multiword_fn = extract_fn_body(metrics_clean, "try_extract_multiword_metric_line")
        if multiword_fn is None:
            violations.append(
                "[FAIL] SR014.1 crates/siftrun-log/src/metrics.rs: missing production fn try_extract_multiword_metric_line"
            )
        else:
            mw_start, mw_body_raw = multiword_fn
            mw_body = strip_rust_string_literals(mw_body_raw)
            mw_lineno = metrics_clean.count("\n", 0, mw_start) + 1
            if not re.search(r"\bis_labeled_unit_forbidden_lead\s*\(", mw_body):
                violations.append(
                    f"[FAIL] SR014.1 crates/siftrun-log/src/metrics.rs:{mw_lineno}: fn try_extract_multiword_metric_line must call is_labeled_unit_forbidden_lead("
                )
            if not re.search(r"\bis_multiword_forbidden_prose_lead\s*\(", mw_body):
                violations.append(
                    f"[FAIL] SR014.1 crates/siftrun-log/src/metrics.rs:{mw_lineno}: fn try_extract_multiword_metric_line must call is_multiword_forbidden_prose_lead("
                )
        space_fn = extract_fn_body(metrics_clean, "parse_pipe_space_multiword_metric")
        if space_fn is None:
            violations.append(
                "[FAIL] SR014.2 crates/siftrun-log/src/metrics.rs: missing production fn parse_pipe_space_multiword_metric"
            )
        else:
            sp_start, sp_body_raw = space_fn
            sp_body = strip_rust_string_literals(sp_body_raw)
            sp_lineno = metrics_clean.count("\n", 0, sp_start) + 1
            if not re.search(r"\bis_space_multiword_ml_qualifier_lead\s*\(", sp_body):
                violations.append(
                    f"[FAIL] SR014.2 crates/siftrun-log/src/metrics.rs:{sp_lineno}: fn parse_pipe_space_multiword_metric must call is_space_multiword_ml_qualifier_lead("
                )

        ignored_src = metrics_clean
        ignored_match = re.search(
            r"\bconst\s+IGNORED_KEYS\s*:[^=]*=\s*&\[", ignored_src
        )
        if ignored_match is None:
            violations.append(
                "[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: missing const IGNORED_KEYS declaration"
            )
        else:
            ignored_block = extract_balanced_block(
                ignored_src, ignored_match.end() - 1, "[", "]"
            )
            if ignored_block is None:
                violations.append(
                    "[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: unterminated const IGNORED_KEYS array"
                )
            else:
                ignored_keys = re.findall(r'"([^"\\]*)"', ignored_block[0])
                if not ignored_keys:
                    violations.append(
                        "[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: const IGNORED_KEYS has no string entries"
                    )
                else:
                    for idx in range(1, len(ignored_keys)):
                        prev_key = ignored_keys[idx - 1]
                        curr_key = ignored_keys[idx]
                        if prev_key == curr_key:
                            violations.append(
                                f"[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: const IGNORED_KEYS duplicate entry '{curr_key}'"
                            )
                        elif prev_key.encode("utf-8") > curr_key.encode("utf-8"):
                            violations.append(
                                f"[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: const IGNORED_KEYS out of LC_ALL=C ascending order: '{prev_key}' before '{curr_key}'"
                            )
                    for required_key in (
                        "characters",
                        "size",
                        "vocab_size",
                        "batch_size",
                        "num_steps",
                    ):
                        if required_key not in ignored_keys:
                            violations.append(
                                f"[FAIL] SR014.3 crates/siftrun-log/src/metrics.rs: const IGNORED_KEYS missing required entry '{required_key}'"
                            )

    tests_path = (
        root
        / "crates"
        / "siftrun-log"
        / "tests"
        / "torchdiffeq_and_nanogpt_metrics.rs"
    )
    if not tests_path.is_file():
        violations.append(
            "[FAIL] SR014.4 crates/siftrun-log/tests/torchdiffeq_and_nanogpt_metrics.rs: missing anti-FP regression test file"
        )
    else:
        test_source = tests_path.read_text(encoding="utf-8")
        test_funcs = extract_test_functions_preserving_literals(test_source)
        prose_ok = any(
            "checking loss" in body
            and "the loss" in body
            and "extract_metrics" in body
            and bool(re.search(r"\bassert(?:_eq)?!\s*\(", body))
            for _, body in test_funcs
        )
        if not prose_ok:
            violations.append(
                "[FAIL] SR014.4 crates/siftrun-log/tests/torchdiffeq_and_nanogpt_metrics.rs: missing anti-FP regression test with prose-lead markers ('checking loss' / 'the loss') asserting extract_metrics rejects them"
            )
        nanogpt_ok = any(
            "length of dataset in characters" in body
            and "vocab size" in body
            and "extract_metrics" in body
            and bool(re.search(r"\bassert(?:_eq)?!\s*\(", body))
            for _, body in test_funcs
        )
        if not nanogpt_ok:
            violations.append(
                "[FAIL] SR014.4 crates/siftrun-log/tests/torchdiffeq_and_nanogpt_metrics.rs: missing nanoGPT prepare.py zero-metric hygiene test markers ('length of dataset in characters' / 'vocab size')"
            )

    return violations


def check_sr014() -> list[str]:
    return check_sr014_in_root(REPO_ROOT)


def build_synthetic_sr014_repo(root: pathlib.Path) -> None:
    files = {
        "crates/siftrun-log/src/metrics.rs": """
fn is_labeled_unit_forbidden_lead(first_word: &str) -> bool {
    matches!(first_word, "warning" | "error" | "info")
}

fn is_multiword_forbidden_prose_lead(first_lower: &str) -> bool {
    matches!(first_lower, "checking" | "the")
}

fn is_space_multiword_ml_qualifier_lead(word: &str) -> bool {
    matches!(word, "train" | "val" | "total")
}

fn try_extract_multiword_metric_line(
    line: &str,
    banner_epoch: Option<i64>,
    has_lparen: bool,
) -> Option<Vec<ExtractedMetric>> {
    let words: Vec<&str> = line.split_ascii_whitespace().collect();
    let first_lower = words[0].to_ascii_lowercase();
    if is_labeled_unit_forbidden_lead(words[0]) {
        return None;
    }
    if is_multiword_forbidden_prose_lead(&first_lower) {
        return None;
    }
    None
}

fn parse_pipe_space_multiword_metric(seg: &str) -> Option<(String, ParsedValue)> {
    let first_lower = seg.to_ascii_lowercase();
    if !is_space_multiword_ml_qualifier_lead(&first_lower) {
        return None;
    }
    None
}

const IGNORED_KEYS: &[&str] = &[
    "batch_size",
    "characters",
    "num_steps",
    "size",
    "vocab_size",
];
""",
        "crates/siftrun-log/tests/torchdiffeq_and_nanogpt_metrics.rs": """
#[test]
fn rejects_prose_leads() -> Result<(), Box<dyn Error>> {
    let lines: Vec<String> = vec![
        "step 10: checking loss 0.5".to_owned(),
        "step 10: the loss 0.5".to_owned(),
    ];
    let metrics = extract_metrics(&lines);
    assert!(metrics.is_empty(), "unexpected prose metrics: {metrics:?}");
    Ok(())
}

#[test]
fn ignores_nanogpt_prepare_stdout() -> Result<(), Box<dyn Error>> {
    let lines: Vec<String> = vec![
        "length of dataset in characters: 1,115,394".to_owned(),
        "vocab size: 65".to_owned(),
    ];
    let metrics = extract_metrics(&lines);
    assert!(metrics.is_empty(), "unexpected prepare metrics: {metrics:?}");
    Ok(())
}
""",
    }
    for rel_path, content in files.items():
        dest = root / pathlib.Path(*pathlib.PurePosixPath(rel_path).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content.lstrip("\n").encode("utf-8"))


def run_sr014_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr014_selftest_"))
    failures = 0
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr014_repo(base_dir)
        base_errs = check_sr014_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR014 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR014 self-test baseline: clean synthetic repo passes")

        case1_dir = sandbox_root / "case1_drop_labeled_unit_lead"
        build_synthetic_sr014_repo(case1_dir)
        metrics1 = case1_dir / "crates" / "siftrun-log" / "src" / "metrics.rs"
        metrics1.write_bytes(
            metrics1.read_text(encoding="utf-8")
            .replace(
                "    if is_labeled_unit_forbidden_lead(words[0]) {\n        return None;\n    }\n",
                "",
            )
            .encode("utf-8")
        )
        errs1 = check_sr014_in_root(case1_dir)
        if any("SR014.1" in e and "is_labeled_unit_forbidden_lead" in e for e in errs1):
            print(
                "[PASS] SR014 self-test 1/6: dropping is_labeled_unit_forbidden_lead from try_extract_multiword_metric_line rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 1/6: expected SR014.1 labeled-unit lead violation, got {errs1}"
            )

        case2_dir = sandbox_root / "case2_drop_space_qualifier"
        build_synthetic_sr014_repo(case2_dir)
        metrics2 = case2_dir / "crates" / "siftrun-log" / "src" / "metrics.rs"
        metrics2.write_bytes(
            metrics2.read_text(encoding="utf-8")
            .replace(
                "    if !is_space_multiword_ml_qualifier_lead(&first_lower) {\n        return None;\n    }\n",
                "",
            )
            .encode("utf-8")
        )
        errs2 = check_sr014_in_root(case2_dir)
        if any("SR014.2" in e and "is_space_multiword_ml_qualifier_lead" in e for e in errs2):
            print(
                "[PASS] SR014 self-test 2/6: dropping is_space_multiword_ml_qualifier_lead from parse_pipe_space_multiword_metric rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 2/6: expected SR014.2 space-qualifier violation, got {errs2}"
            )

        case3_dir = sandbox_root / "case3_unsort_ignored_keys"
        build_synthetic_sr014_repo(case3_dir)
        metrics3 = case3_dir / "crates" / "siftrun-log" / "src" / "metrics.rs"
        metrics3.write_bytes(
            metrics3.read_text(encoding="utf-8")
            .replace(
                '    "size",\n    "vocab_size",\n',
                '    "vocab_size",\n    "size",\n',
            )
            .encode("utf-8")
        )
        errs3 = check_sr014_in_root(case3_dir)
        if any("SR014.3" in e and "ascending order" in e for e in errs3):
            print(
                "[PASS] SR014 self-test 3/6: unsorting IGNORED_KEYS rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 3/6: expected SR014.3 ascending-order violation, got {errs3}"
            )

        case4_dir = sandbox_root / "case4_duplicate_ignored_keys"
        build_synthetic_sr014_repo(case4_dir)
        metrics4 = case4_dir / "crates" / "siftrun-log" / "src" / "metrics.rs"
        metrics4.write_bytes(
            metrics4.read_text(encoding="utf-8")
            .replace(
                '    "size",\n',
                '    "size",\n    "size",\n',
            )
            .encode("utf-8")
        )
        errs4 = check_sr014_in_root(case4_dir)
        if any("SR014.3" in e and "duplicate" in e for e in errs4):
            print(
                "[PASS] SR014 self-test 4/6: duplicating an IGNORED_KEYS entry rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 4/6: expected SR014.3 duplicate violation, got {errs4}"
            )

        case5_dir = sandbox_root / "case5_drop_prose_markers"
        build_synthetic_sr014_repo(case5_dir)
        tests5 = (
            case5_dir
            / "crates"
            / "siftrun-log"
            / "tests"
            / "torchdiffeq_and_nanogpt_metrics.rs"
        )
        tests5.write_bytes(
            tests5.read_text(encoding="utf-8")
            .replace('"step 10: checking loss 0.5"', '"step 10: checking foo 0.5"')
            .replace('"step 10: the loss 0.5"', '"step 10: the foo 0.5"')
            .encode("utf-8")
        )
        errs5 = check_sr014_in_root(case5_dir)
        if any("SR014.4" in e and "prose-lead" in e for e in errs5):
            print(
                "[PASS] SR014 self-test 5/6: deleting prose-lead anti-FP test markers rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 5/6: expected SR014.4 prose-lead violation, got {errs5}"
            )

        case6_dir = sandbox_root / "case6_drop_nanogpt_markers"
        build_synthetic_sr014_repo(case6_dir)
        tests6 = (
            case6_dir
            / "crates"
            / "siftrun-log"
            / "tests"
            / "torchdiffeq_and_nanogpt_metrics.rs"
        )
        tests6.write_bytes(
            tests6.read_text(encoding="utf-8")
            .replace(
                '"length of dataset in characters: 1,115,394"',
                '"length of dataset in foo: 1,115,394"',
            )
            .replace('"vocab size: 65"', '"vocab foo: 65"')
            .encode("utf-8")
        )
        errs6 = check_sr014_in_root(case6_dir)
        if any("SR014.4" in e and "nanoGPT" in e for e in errs6):
            print(
                "[PASS] SR014 self-test 6/6: deleting nanoGPT prepare.py zero-metric hygiene test markers rejected"
            )
        else:
            failures += 1
            print(
                f"[FAIL] SR014 self-test 6/6: expected SR014.4 nanoGPT violation, got {errs6}"
            )
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr014 self-test failed with {failures} failure(s)")
        return 1
    print("sr014 self-test passed: baseline clean + all 6 negative mutation cases rejected")
    return 0


def strip_rust_comments_literals(source: str) -> str:
    out: list[str] = []
    n = len(source)
    i = 0

    def append_stripped(start: int, end: int) -> None:
        for idx in range(start, end):
            out.append("\n" if source[idx] == "\n" else " ")

    def find_quoted_end(quote_pos: int) -> int:
        k = quote_pos + 1
        while k < n:
            c = source[k]
            if c == "\\":
                k += 2
                continue
            if c == '"':
                return k + 1
            k += 1
        return n

    def find_char_end(quote_pos: int) -> int | None:
        k = quote_pos + 1
        if k >= n:
            return None
        if source[k] == "\\":
            k += 1
            if k >= n:
                return None
            esc = source[k]
            k += 1
            if esc == "u" and k < n and source[k] == "{":
                close = source.find("}", k)
                if close < 0:
                    return None
                k = close + 1
            elif esc == "x":
                k += 2
        else:
            if source[k] in ("'", "\n", "\r"):
                return None
            k += 1
        if k < n and source[k] == "'":
            return k + 1
        return None

    def strip_raw_string(start: int, prefix_len: int) -> int | None:
        j = start + prefix_len
        hashes = 0
        while j < n and source[j] == "#":
            hashes += 1
            j += 1
        if j >= n or source[j] != '"':
            return None
        end_delim = '"' + ("#" * hashes)
        k = j + 1
        end = n
        while k < n:
            if source.startswith(end_delim, k):
                end = k + len(end_delim)
                break
            k += 1
        append_stripped(start, end)
        return end

    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            start = i
            while i < n and source[i] != "\n":
                i += 1
            append_stripped(start, i)
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            append_stripped(start, i)
            continue

        prev_is_ident = i > 0 and is_ident_char(source[i - 1])
        if not prev_is_ident and ch in ("r", "b", "c"):
            if ch in ("b", "c"):
                prefix = "b" if ch == "b" else "c"
                raw_prefix = prefix + "r"
                if source.startswith(raw_prefix, i):
                    end = strip_raw_string(i, len(raw_prefix))
                    if end is not None:
                        i = end
                        continue
            if ch == "r":
                end = strip_raw_string(i, 1)
                if end is not None:
                    i = end
                    continue
            if source.startswith(('b"', 'c"'), i):
                start = i
                end = find_quoted_end(i + 1)
                append_stripped(start, end)
                i = end
                continue
            if source.startswith("b'", i):
                end = find_char_end(i + 1)
                if end is not None:
                    append_stripped(i, end)
                    i = end
                    continue
        if ch == '"':
            start = i
            end = find_quoted_end(i)
            append_stripped(start, end)
            i = end
            continue
        if ch == "'":
            end = find_char_end(i)
            if end is not None:
                append_stripped(i, end)
                i = end
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def rust_production_source(raw: str) -> str:
    return strip_cfg_test_blocks(strip_rust_comments_literals(raw))


def match_brace_pairs(code: str) -> dict[int, int]:
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for idx, ch in enumerate(code):
        if ch == "{":
            stack.append(idx)
        elif ch == "}" and stack:
            open_idx = stack.pop()
            pairs[open_idx] = idx
    return pairs


def brace_header_before(code: str, open_pos: int) -> str:
    idx = open_pos - 1
    while idx >= 0 and code[idx] not in ";{}":
        idx -= 1
    return code[idx + 1 : open_pos]


def enclosing_block_headers(
    code: str, pos: int, pairs: dict[int, int] | None = None
) -> list[str]:
    if pairs is None:
        pairs = match_brace_pairs(code)
    opens = sorted(o for o, c in pairs.items() if o < pos < c)
    return [brace_header_before(code, o) for o in opens]


def condition_binds_some_fingerprint(cond: str) -> bool:
    for match in re.finditer(r"\bSome\s*\(", cond):
        paren_pos = cond.find("(", match.start())
        block = extract_balanced_block(cond, paren_pos, "(", ")")
        if block is None:
            continue
        idx = block[1]
        while idx < len(cond) and cond[idx].isspace():
            idx += 1
        if idx >= len(cond) or cond[idx] != "=":
            continue
        if idx + 1 < len(cond) and cond[idx + 1] == "=":
            continue
        rest = cond[idx + 1 :].lstrip()
        if rest.startswith("&"):
            rest = rest[1:].lstrip()
        if re.match(r"fingerprint\b", rest):
            return True
    return False


def condition_excludes_unavailable(cond: str) -> bool:
    if re.search(r"!=\s*AuditVerdict\s*::\s*Unavailable\b", cond):
        return True
    if re.search(r"AuditVerdict\s*::\s*Unavailable\s*!=", cond):
        return True
    for match in re.finditer(r"!\s*matches!\s*\(", cond):
        paren_pos = cond.find("(", match.start())
        block = extract_balanced_block(cond, paren_pos, "(", ")")
        if block is not None and re.search(r"AuditVerdict\s*::\s*Unavailable", block[0]):
            return True
    return False


def strip_outer_parens(text: str) -> str:
    stripped = text.strip()
    while stripped.startswith("(") and stripped.endswith(")"):
        block = extract_balanced_block(stripped, 0, "(", ")")
        if block is None or block[1] != len(stripped):
            break
        stripped = block[0][1:-1].strip()
    return stripped


def split_top_level_bool(expr: str, op: str) -> list[str]:
    parts: list[str] = []
    start = 0
    paren = 0
    bracket = 0
    brace = 0
    idx = 0
    n = len(expr)
    while idx < n:
        ch = expr[idx]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif (
            paren == 0
            and bracket == 0
            and brace == 0
            and expr.startswith(op, idx)
        ):
            parts.append(expr[start:idx])
            idx += len(op)
            start = idx
            continue
        idx += 1
    parts.append(expr[start:])
    return parts


def flatten_conjunction(expr: str) -> list[str] | None:
    stripped = strip_outer_parens(expr)
    if not stripped:
        return []
    if "||" in stripped:
        return None
    parts = split_top_level_bool(stripped, "&&")
    if len(parts) > 1:
        leaves: list[str] = []
        for part in parts:
            sub = flatten_conjunction(part)
            if sub is None:
                return None
            leaves.extend(sub)
        return leaves
    return [stripped]


def condition_text_from_header(header: str) -> str:
    matches = list(re.finditer(r"\bif\b", header))
    if matches:
        return header[matches[-1].end() :].strip()
    return header.strip()


def cache_hit_condition_is_conjunctive(cond: str) -> tuple[bool, bool, bool]:
    leaves = flatten_conjunction(cond)
    if leaves is None:
        return False, False, False
    dir_re = re.compile(
        r"\bcached\s*\.\s*audit_dir\s*==\s*audit_dir\b|\baudit_dir\s*==\s*cached\s*\.\s*audit_dir\b"
    )
    fp_re = re.compile(
        r"\bcached\s*\.\s*fingerprint\s*==\s*fp_hash\b|\bfp_hash\s*==\s*cached\s*\.\s*fingerprint\b"
    )
    has_dir = False
    has_fp = False
    for leaf in leaves:
        plain = strip_outer_parens(leaf)
        if re.match(r"^!\s*", plain):
            continue
        if dir_re.search(plain):
            has_dir = True
        if fp_re.search(plain):
            has_fp = True
    return leaves is not None, has_dir, has_fp


def audit_cache_write_positions(body: str) -> list[int]:
    guard_vars: set[str] = set()
    for match in re.finditer(
        r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?=\s*lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\)",
        body,
    ):
        guard_vars.add(match.group(1))
    for match in re.finditer(
        r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?=\s*self\s*\.\s*audit_cache\s*\.\s*lock\s*\(",
        body,
    ):
        guard_vars.add(match.group(1))
    for match in re.finditer(
        r"\b(?:if\s+let|while\s+let|let)\s+Ok\s*\(\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=\s*(?:self\s*\.\s*audit_cache\s*\.\s*lock\s*\(|lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\))",
        body,
    ):
        guard_vars.add(match.group(1))
    for match in re.finditer(
        r"\bmatch\s+(?:self\s*\.\s*audit_cache\s*\.\s*lock\s*\([^)]*\)|lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\))\s*\{",
        body,
    ):
        block = extract_balanced_block(body, match.end() - 1, "{", "}")
        if block is not None:
            for arm in re.finditer(
                r"\bOk\s*\(\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=>",
                block[0],
            ):
                guard_vars.add(arm.group(1))
    positions: list[int] = []
    mutation_methods = r"(?:replace|insert|get_or_insert|get_or_insert_with|get_or_insert_default|entry|get_mut)"
    for var in sorted(guard_vars):
        for match in re.finditer(rf"\*\s*{re.escape(var)}\s*=", body):
            positions.append(match.start())
        for match in re.finditer(
            rf"\b{re.escape(var)}\s*\.\s*{mutation_methods}\s*\(", body
        ):
            positions.append(match.start())
    for match in re.finditer(r"self\s*\.\s*audit_cache\s*=", body):
        positions.append(match.start())
    for match in re.finditer(
        rf"self\s*\.\s*audit_cache\s*\.\s*{mutation_methods}\s*\(", body
    ):
        positions.append(match.start())
    receiver = r"(?:lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\)|self\s*\.\s*audit_cache(?:\s*\.\s*lock\s*\([^)]*\)(?:\s*\.\s*(?:unwrap|expect)\s*\([^)]*\))?)?)"
    for match in re.finditer(
        rf"{receiver}\s*\.\s*{mutation_methods}\s*\(", body
    ):
        positions.append(match.start())
    for match in re.finditer(
        r"\*\s*(?:lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\)|self\s*\.\s*audit_cache\s*\.\s*lock\s*\([^)]*\)(?:\s*\.\s*(?:unwrap|expect)\s*\([^)]*\))?)\s*=",
        body,
    ):
        positions.append(match.start())
    for match in re.finditer(
        r"lock_unpoisoned\s*\(\s*&self\s*\.\s*audit_cache\s*\)\s*=", body
    ):
        positions.append(match.start())
    return sorted(set(positions))


def check_sr015_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    runtime_path = root / "crates" / "siftrun-worker" / "src" / "runtime.rs"
    if not runtime_path.is_file():
        return [
            "[FAIL] SR015 crates/siftrun-worker/src/runtime.rs: missing runtime.rs"
        ]
    prod = rust_production_source(runtime_path.read_text(encoding="utf-8"))
    fn_res = extract_fn_body(prod, "evaluate_pre_exec_audit_cached")
    if fn_res is None:
        return [
            "[FAIL] SR015 crates/siftrun-worker/src/runtime.rs: missing production fn evaluate_pre_exec_audit_cached"
        ]
    fn_start, fn_body = fn_res

    if not re.search(r"\bcompute_workspace_source_fingerprint\s*\(", fn_body):
        violations.append(
            f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, fn_start) + 1}: evaluate_pre_exec_audit_cached must call compute_workspace_source_fingerprint("
        )
    body_pairs = match_brace_pairs(fn_body)
    cache_returns = [
        match.start()
        for match in re.finditer(
            r"\breturn\s+Ok\s*\(\s*AuditEvaluation\b", fn_body
        )
    ]
    if not cache_returns:
        violations.append(
            f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, fn_start) + 1}: evaluate_pre_exec_audit_cached must return cached AuditEvaluation on cache hit"
        )
    for ret_pos in cache_returns:
        headers = sorted(
            (
                (open_pos, brace_header_before(fn_body, open_pos))
                for open_pos, close_pos in body_pairs.items()
                if open_pos < ret_pos < close_pos
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        cache_condition = None
        for _, header in headers:
            cond = condition_text_from_header(header)
            if ".audit_dir" in cond or ".fingerprint" in cond or "cached" in cond:
                cache_condition = cond
                break
        ret_lineno = prod.count(chr(10), 0, fn_start + ret_pos) + 1
        if cache_condition is None:
            violations.append(
                f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{ret_lineno}: evaluate_pre_exec_audit_cached cache hit is missing its guarding audit_dir and fingerprint condition"
            )
            continue
        conj_ok, has_dir_match, has_fp_match = cache_hit_condition_is_conjunctive(
            cache_condition
        )
        if not conj_ok:
            violations.append(
                f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{ret_lineno}: evaluate_pre_exec_audit_cached cache-hit condition must combine audit_dir and fingerprint comparisons with && conjuncts and no || disjunction"
            )
            continue
        if not has_dir_match:
            violations.append(
                f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{ret_lineno}: evaluate_pre_exec_audit_cached cache-hit condition must compare cached.audit_dir == audit_dir"
            )
        if not has_fp_match:
            violations.append(
                f"[FAIL] SR015.1 crates/siftrun-worker/src/runtime.rs:{ret_lineno}: evaluate_pre_exec_audit_cached cache-hit condition must compare cached.fingerprint == fp_hash"
            )

    writes = audit_cache_write_positions(fn_body)
    if not writes:
        violations.append(
            f"[FAIL] SR015.2 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, fn_start) + 1}: evaluate_pre_exec_audit_cached must write self.audit_cache under fingerprint and verdict guards"
        )
    else:
        body_pairs = match_brace_pairs(fn_body)
        for write_pos in writes:
            headers = enclosing_block_headers(fn_body, write_pos, body_pairs)
            has_some_guard = any(
                condition_binds_some_fingerprint(header) for header in headers
            )
            has_unavailable_guard = any(
                condition_excludes_unavailable(header) for header in headers
            )
            lineno = prod.count(chr(10), 0, fn_start + write_pos) + 1
            if not has_some_guard:
                violations.append(
                    f"[FAIL] SR015.2 crates/siftrun-worker/src/runtime.rs:{lineno}: self.audit_cache write is not guarded by Some(...) fingerprint binding"
                )
            if not has_unavailable_guard:
                violations.append(
                    f"[FAIL] SR015.2 crates/siftrun-worker/src/runtime.rs:{lineno}: self.audit_cache write is not guarded against AuditVerdict::Unavailable"
                )

    clear_positions = [
        match.start()
        for match in re.finditer(
            r"\bclear_last_emitted_audit_sig_for_dir\s*\(", fn_body
        )
    ]
    body_pairs = match_brace_pairs(fn_body)
    has_guarded_clear = False
    for clear_pos in clear_positions:
        headers = enclosing_block_headers(fn_body, clear_pos, body_pairs)
        if any(
            re.search(r"CoreError\s*::\s*AuditorUnavailable", header)
            for header in headers
        ):
            has_guarded_clear = True
            break
    if not has_guarded_clear:
        violations.append(
            f"[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, fn_start) + 1}: evaluate_pre_exec_audit_cached must call clear_last_emitted_audit_sig_for_dir on CoreError::AuditorUnavailable"
        )

    signature_re = re.compile(r"==\s*Some\s*\(\s*signature\s*\)|Some\s*\(\s*signature\s*\)\s*==")
    call_re = re.compile(r"\baudit_findings_signature\s*\(")
    sync_fn = extract_fn_body(prod, "synchronize_emitted_audit_signature")
    if sync_fn is None:
        violations.append(
            "[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs: missing production fn synchronize_emitted_audit_signature"
        )
    else:
        sync_start, sync_body = sync_fn
        if not (call_re.search(sync_body) and signature_re.search(sync_body)):
            violations.append(
                f"[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, sync_start) + 1}: synchronize_emitted_audit_signature must compare findings signatures to suppress redundant audit payloads"
            )
    status_fn = extract_fn_body(prod, "should_suppress_status_audit_summary")
    if status_fn is None:
        violations.append(
            "[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs: missing production fn should_suppress_status_audit_summary"
        )
    else:
        status_start, status_body = status_fn
        if not (
            call_re.search(status_body)
            and signature_re.search(status_body)
            and re.search(r"\breturn\s+true\s*;", status_body)
        ):
            violations.append(
                f"[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, status_start) + 1}: should_suppress_status_audit_summary must suppress delivered findings signatures on exp_control status"
            )
    control_fn = extract_fn_body(prod, "control_experiment_inner")
    if control_fn is None:
        violations.append(
            "[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs: missing production fn control_experiment_inner"
        )
    else:
        control_start, control_body = control_fn
        if not re.search(r"\bshould_suppress_status_audit_summary\s*\(", control_body):
            violations.append(
                f"[FAIL] SR015.3 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, control_start) + 1}: exp_control status path must invoke should_suppress_status_audit_summary"
            )

    lock_pattern = re.compile(
        r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?=\s*self\s*\.\s*audit_inflight\s*\.\s*lock\s*\(\s*\)\s*\.\s*await\b"
    )
    lock_match = lock_pattern.search(fn_body)
    if lock_match is None:
        violations.append(
            f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{prod.count(chr(10), 0, fn_start) + 1}: evaluate_pre_exec_audit_cached must bind a named self.audit_inflight.lock().await single-flight guard"
        )
    else:
        guard_name = lock_match.group(1)
        lock_pos = lock_match.start()
        lock_lineno = prod.count(chr(10), 0, fn_start + lock_pos) + 1
        if guard_name == "_":
            violations.append(
                f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{lock_lineno}: audit_inflight guard binding must be named, not bare _"
            )
        cache_uses = [
            match.start()
            for match in re.finditer(r"self\s*\.\s*audit_cache\b", fn_body)
        ]
        eval_calls = [
            match.start()
            for match in re.finditer(
                r"self\s*\.\s*evaluate_pre_exec_audit\s*\(", fn_body
            )
        ]
        critical_positions = cache_uses + eval_calls + writes
        if any(pos < lock_pos for pos in critical_positions):
            violations.append(
                f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{lock_lineno}: audit_inflight single-flight lock must be acquired before cache check, audit evaluation, and cache write"
            )
        containing_blocks = sorted(
            (open_pos, close_pos)
            for open_pos, close_pos in body_pairs.items()
            if open_pos < lock_pos < close_pos
        )
        if not containing_blocks:
            violations.append(
                f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{lock_lineno}: audit_inflight guard has no enclosing block"
            )
        else:
            guard_block_open, guard_block_close = containing_blocks[-1]
            if any(
                not (guard_block_open < pos < guard_block_close)
                for pos in critical_positions
            ):
                violations.append(
                    f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{lock_lineno}: audit_inflight guard enclosing block must strictly contain cache lookup, audit evaluation, and cache write"
                )
        if guard_name != "_":
            drop_pattern = re.compile(
                rf"\bdrop\s*\(\s*(?:&\s*(?:mut\s+)?)?{re.escape(guard_name)}\s*\)"
            )
            drop_positions = [m.start() for m in drop_pattern.finditer(fn_body)]
            if any(
                drop_pos < crit_pos
                for drop_pos in drop_positions
                for crit_pos in critical_positions
            ):
                violations.append(
                    f"[FAIL] SR015.4 crates/siftrun-worker/src/runtime.rs:{lock_lineno}: audit_inflight guard {guard_name} must not be dropped before the critical section completes"
                )

    return violations


def check_sr015() -> list[str]:
    return check_sr015_in_root(REPO_ROOT)


def build_synthetic_sr015_repo(root: pathlib.Path) -> None:
    runtime_source = """impl WorkerRuntime {
    fn synchronize_emitted_audit_signature(
        &self,
        audit_dir: &Path,
        outcome: &PreExecAuditOutcome,
        has_workspace_fingerprint: bool,
        allow_omit_when_same: bool,
    ) -> (bool, Option<(PathBuf, u64)>) {
        let signature = audit_findings_signature(&outcome.summary);
        let eligible_verdict = matches!(
            outcome.summary.verdict,
            AuditVerdict::Pass | AuditVerdict::Warn
        ) && !outcome.blocked_by_audit_fail;
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        if eligible_verdict {
            let expected = (audit_dir.to_path_buf(), signature);
            let already_emitted = guard.get(audit_dir).copied() == Some(signature);
            if has_workspace_fingerprint && allow_omit_when_same && already_emitted {
                return (true, Some(expected));
            }
            guard.insert(audit_dir.to_path_buf(), signature);
            return (false, Some(expected));
        }
        guard.remove(audit_dir);
        (false, None)
    }

    fn clear_last_emitted_audit_sig_for_dir(&self, audit_dir: &Path) {
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        guard.remove(audit_dir);
    }

    fn should_suppress_status_audit_summary(
        &self,
        audit_dir: &Path,
        summary: &AuditSummary,
    ) -> bool {
        let eligible_verdict = matches!(summary.verdict, AuditVerdict::Pass | AuditVerdict::Warn);
        let signature = audit_findings_signature(summary);
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        if eligible_verdict {
            if guard.get(audit_dir).copied() == Some(signature) {
                return true;
            }
            guard.insert(audit_dir.to_path_buf(), signature);
            return false;
        }
        guard.remove(audit_dir);
        false
    }

    async fn evaluate_pre_exec_audit_cached(
        &self,
        cwd_rel: &str,
    ) -> Result<AuditEvaluation, CoreError> {
        let _inflight = self.audit_inflight.lock().await;
        let audit_dir = self.audit_target_dir(cwd_rel);
        let fingerprint = compute_workspace_source_fingerprint(&audit_dir);
        let has_workspace_fingerprint = fingerprint.is_some();
        if let Some((fp_hash, _)) = fingerprint {
            let guard = lock_unpoisoned(&self.audit_cache);
            if let Some(cached) = guard.as_ref()
                && cached.audit_dir == audit_dir
                && cached.fingerprint == fp_hash
            {
                return Ok(AuditEvaluation {
                    outcome: cached.outcome.clone(),
                    has_workspace_fingerprint,
                });
            }
        }
        let outcome = match self.evaluate_pre_exec_audit(cwd_rel).await {
            Ok(outcome) => outcome,
            Err(err) => {
                if matches!(err, CoreError::AuditorUnavailable(_)) {
                    self.clear_last_emitted_audit_sig_for_dir(&audit_dir);
                }
                return Err(err);
            }
        };
        if let Some((fp_hash, _)) = fingerprint
            && outcome.summary.verdict != AuditVerdict::Unavailable
        {
            let mut guard = lock_unpoisoned(&self.audit_cache);
            *guard = Some(CachedWorkspaceAudit {
                audit_dir,
                fingerprint: fp_hash,
                outcome: outcome.clone(),
            });
        }
        Ok(AuditEvaluation {
            outcome,
            has_workspace_fingerprint,
        })
    }

    async fn control_experiment_inner(
        &self,
        input: ExpControlInput,
    ) -> Result<(ExpControlData, bool), CoreError> {
        match input.action {
            ControlAction::Status => {
                match self.store.get_latest_audit(&exp_id)? {
                    Some(summary) => {
                        let audit_dir = self.audit_target_dir(&record.cwd_rel);
                        if self.should_suppress_status_audit_summary(&audit_dir, &summary) {
                            None
                        } else {
                            Some(summary)
                        }
                    }
                    None => None,
                };
                Ok((outer, false))
            }
            ControlAction::Cancel => Ok((outer, false)),
        }
    }
}
"""
    dest = root / "crates" / "siftrun-worker" / "src" / "runtime.rs"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(runtime_source.encode("utf-8"))


def run_sr015_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr015_selftest_"))
    failures = 0
    runtime_rel = pathlib.Path("crates") / "siftrun-worker" / "src" / "runtime.rs"
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr015_repo(base_dir)
        base_errs = check_sr015_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR015 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR015 self-test baseline: clean synthetic repo passes")

        def run_case(name: str, expected_rule: str | None, transform) -> None:
            nonlocal failures
            case_dir = sandbox_root / name
            build_synthetic_sr015_repo(case_dir)
            target = case_dir / runtime_rel
            original = target.read_text(encoding="utf-8")
            target.write_bytes(transform(original).encode("utf-8"))
            errs = check_sr015_in_root(case_dir)
            if expected_rule is None:
                if errs:
                    failures += 1
                    print(
                        f"[FAIL] SR015 self-test {name}: expected clean pass, got {errs}"
                    )
                else:
                    print(f"[PASS] SR015 self-test {name}: clean positive case passes")
            elif any(expected_rule in e for e in errs):
                print(f"[PASS] SR015 self-test {name}: rejected with {expected_rule}")
            else:
                failures += 1
                print(
                    f"[FAIL] SR015 self-test {name}: expected {expected_rule}, got {errs}"
                )

        tricky_cfg = (
            "#[cfg(test)]\n"
            "mod tricky_tests {\n"
            "    fn probe() {\n"
            "        let a = '}';\n"
            "        let b = '{';\n"
            "        let c = b'}';\n"
            "        let d = b'{';\n"
            "        let e = \"{\";\n"
            "        let f = r#\"{\"#;\n"
            "        let g = '\\x7d';\n"
            "        let h = '\\u{7d}';\n"
            "        let i = '\\'';\n"
            "    }\n"
            "}\n"
        )
        run_case(
            "cfg_test_char_byte_string_literals_positive",
            None,
            lambda src: src + "\n" + tricky_cfg,
        )
        run_case(
            "production_string_cfg_attr_positive",
            None,
            lambda src: 'const MARKER: &str = "#[cfg(test)] {";\n' + src,
        )

        def leak_cfg_test_source(src: str) -> str:
            start = src.index("    async fn evaluate_pre_exec_audit_cached(")
            end = src.index("    async fn control_experiment_inner(", start)
            valid_eval = src[start:end]
            broken_eval = valid_eval.replace(
                "                && cached.audit_dir == audit_dir\n", ""
            )
            broken = src[:start] + broken_eval + src[end:]
            decoy = (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    fn probe() {\n"
                "        let a = '}';\n"
                "        let b = b'}';\n"
                "        let c = '{';\n"
                "        let d = \"{\";\n"
                "    }\n"
                + valid_eval
                + "}\n"
            )
            return decoy + broken

        run_case(
            "cfg_test_char_literal_leak_negative",
            "SR015.1",
            leak_cfg_test_source,
        )
        run_case(
            "sr015_1_drop_audit_dir_match",
            "SR015.1",
            lambda src: src.replace(
                "                && cached.audit_dir == audit_dir\n", ""
            ),
        )
        run_case(
            "sr015_1_drop_fingerprint_match",
            "SR015.1",
            lambda src: src.replace(
                "                && cached.fingerprint == fp_hash\n", ""
            ),
        )
        run_case(
            "sr015_1_disjunction_bypass",
            "SR015.1",
            lambda src: src.replace(
                "                && cached.audit_dir == audit_dir\n                && cached.fingerprint == fp_hash\n",
                "                && cached.audit_dir == audit_dir\n                || cached.fingerprint == fp_hash\n",
            ),
        )
        run_case(
            "sr015_2_unguarded_guard_var_write",
            "SR015.2",
            lambda src: src.replace(
                "        if let Some((fp_hash, _)) = fingerprint\n            && outcome.summary.verdict != AuditVerdict::Unavailable\n        {",
                "        let mut unguarded_guard = lock_unpoisoned(&self.audit_cache);\n        *unguarded_guard = Some(CachedWorkspaceAudit {\n            audit_dir: audit_dir.clone(),\n            fingerprint: 0,\n            outcome: outcome.clone(),\n        });\n        if let Some((fp_hash, _)) = fingerprint\n            && outcome.summary.verdict != AuditVerdict::Unavailable\n        {",
            ),
        )
        run_case(
            "sr015_2_missing_unavailable_exclusion",
            "SR015.2",
            lambda src: src.replace(
                "            && outcome.summary.verdict != AuditVerdict::Unavailable\n",
                "",
            ),
        )
        run_case(
            "sr015_2_chained_replace_write",
            "SR015.2",
            lambda src: src.replace(
                "        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
                "        lock_unpoisoned(&self.audit_cache).replace(CachedWorkspaceAudit {\n            audit_dir: audit_dir.clone(),\n            fingerprint: 0,\n            outcome: outcome.clone(),\n        });\n        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
            ),
        )
        run_case(
            "sr015_2_direct_lock_deref_write",
            "SR015.2",
            lambda src: src.replace(
                "        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
                "        *self.audit_cache.lock().unwrap() = Some(CachedWorkspaceAudit {\n            audit_dir: audit_dir.clone(),\n            fingerprint: 0,\n            outcome: outcome.clone(),\n        });\n        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
            ),
        )
        run_case(
            "sr015_2_if_let_ok_lock_write",
            "SR015.2",
            lambda src: src.replace(
                "        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
                "        if let Ok(mut g) = self.audit_cache.lock() {\n            *g = Some(CachedWorkspaceAudit {\n                audit_dir: audit_dir.clone(),\n                fingerprint: 0,\n                outcome: outcome.clone(),\n            });\n        }\n        Ok(AuditEvaluation {\n            outcome,\n            has_workspace_fingerprint,\n        })",
            ),
        )
        run_case(
            "sr015_3_drop_clear_signature",
            "SR015.3",
            lambda src: src.replace(
                "                    self.clear_last_emitted_audit_sig_for_dir(&audit_dir);\n",
                "",
            ),
        )
        run_case(
            "sr015_3_drop_status_signature_suppression",
            "SR015.3",
            lambda src: src.replace(
                "        let signature = audit_findings_signature(summary);\n",
                "        let signature = 0u64;\n",
            ),
        )
        run_case(
            "sr015_3_drop_sync_signature_suppression",
            "SR015.3",
            lambda src: src.replace(
                "        let signature = audit_findings_signature(&outcome.summary);\n",
                "        let signature = 0u64;\n",
            ),
        )
        run_case(
            "sr015_4_remove_lock_line",
            "SR015.4",
            lambda src: src.replace(
                "        let _inflight = self.audit_inflight.lock().await;\n", ""
            ),
        )
        run_case(
            "sr015_4_immediate_drop",
            "SR015.4",
            lambda src: src.replace(
                "        let _inflight = self.audit_inflight.lock().await;\n",
                "        let _ = self.audit_inflight.lock().await;\n",
            ),
        )
        run_case(
            "sr015_4_inner_block_drop",
            "SR015.4",
            lambda src: src.replace(
                "        let _inflight = self.audit_inflight.lock().await;\n",
                "        { let _inflight = self.audit_inflight.lock().await; }\n",
            ),
        )
        run_case(
            "sr015_4_explicit_drop_before_eval",
            "SR015.4",
            lambda src: src.replace(
                "        let outcome = match self.evaluate_pre_exec_audit(cwd_rel).await {",
                "        drop(_inflight);\n        let outcome = match self.evaluate_pre_exec_audit(cwd_rel).await {",
            ),
        )

        def reorder_lock(src: str) -> str:
            out = src.replace(
                "        let _inflight = self.audit_inflight.lock().await;\n", ""
            )
            return out.replace(
                "        if let Some((fp_hash, _)) = fingerprint\n            && outcome.summary.verdict != AuditVerdict::Unavailable\n",
                "        let _inflight = self.audit_inflight.lock().await;\n        if let Some((fp_hash, _)) = fingerprint\n            && outcome.summary.verdict != AuditVerdict::Unavailable\n",
            )

        run_case("sr015_4_lock_reordered", "SR015.4", reorder_lock)
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr015 self-test failed with {failures} failure(s)")
        return 1
    print(
        "sr015 self-test passed: baseline clean + all SR015 positive and negative cases rejected"
    )
    return 0


def iter_sr016_production_src_files(root: pathlib.Path) -> list[pathlib.Path]:
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return []
    result: list[pathlib.Path] = []
    for path in sorted(crates_dir.rglob("*.rs")):
        rel_parts = path.relative_to(root).parts
        if any(part == "tests" for part in rel_parts[:-1]):
            continue
        name = path.name
        if name in ("test_doubles.rs", "tests.rs") or name.endswith("_tests.rs"):
            continue
        result.append(path)
    return result


def find_matching_open_paren(code: str, close_pos: int) -> int:
    depth = 0
    idx = close_pos
    while idx >= 0:
        ch = code[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return idx
        idx -= 1
    return -1


def find_matching_open_bracket(code: str, close_pos: int) -> int:
    depth = 0
    idx = close_pos
    while idx >= 0:
        ch = code[idx]
        if ch == "]":
            depth += 1
        elif ch == "[":
            depth -= 1
            if depth == 0:
                return idx
        idx -= 1
    return -1


def find_matching_open_angle(code: str, close_pos: int) -> int:
    depth = 0
    idx = close_pos
    while idx >= 0:
        ch = code[idx]
        if ch == ">":
            if idx > 0 and code[idx - 1] == "-":
                idx -= 1
                continue
            depth += 1
        elif ch == "<":
            if idx + 1 < len(code) and code[idx + 1] == "=":
                idx -= 1
                continue
            depth -= 1
            if depth == 0:
                return idx
        idx -= 1
    return -1


def find_matching_close_angle_forward(code: str, open_pos: int) -> int | None:
    depth = 0
    idx = open_pos
    n = len(code)
    while idx < n:
        ch = code[idx]
        if ch == "<":
            if idx + 1 < n and code[idx + 1] == "=":
                idx += 1
                continue
            depth += 1
        elif ch == ">":
            if idx > 0 and code[idx - 1] == "-":
                idx += 1
                continue
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return None


def extract_receiver_chain(code: str, dot_pos: int) -> str:
    idx = dot_pos - 1
    while idx >= 0:
        while idx >= 0 and code[idx].isspace():
            idx -= 1
        if idx < 0:
            break
        ch = code[idx]
        if ch == ")":
            open_pos = find_matching_open_paren(code, idx)
            if open_pos < 0:
                break
            idx = open_pos - 1
            continue
        if ch == "]":
            open_pos = find_matching_open_bracket(code, idx)
            if open_pos < 0:
                break
            idx = open_pos - 1
            continue
        if ch == ">":
            open_pos = find_matching_open_angle(code, idx)
            if open_pos < 0:
                break
            idx = open_pos - 1
            continue
        if ch == "?":
            idx -= 1
            continue
        if is_ident_char(ch):
            while idx >= 0 and is_ident_char(code[idx]):
                idx -= 1
            continue
        if ch in (".", "&", "*", ":", "!"):
            idx -= 1
            continue
        break
    return code[idx + 1 : dot_pos]


def expr_has_one_arg_take(expr: str) -> bool:
    for match in re.finditer(r"\.\s*take\s*\(", expr):
        paren_pos = expr.find("(", match.start())
        block = extract_balanced_block(expr, paren_pos, "(", ")")
        if block is None:
            continue
        args = split_call_args(block[0][1:-1])
        if len(args) == 1 and args[0] != "":
            return True
    return False


def extract_rhs_to_semicolon(code: str, start: int) -> str:
    idx = start
    paren = 0
    bracket = 0
    brace = 0
    n = len(code)
    while idx < n:
        ch = code[idx]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == ";" and paren == 0 and bracket == 0 and brace == 0:
            return code[start:idx]
        idx += 1
    return code[start:]


def extract_rhs_until_block(code: str, start: int) -> str:
    idx = start
    paren = 0
    bracket = 0
    n = len(code)
    while idx < n:
        ch = code[idx]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif paren == 0 and bracket == 0:
            if ch in (";", "{"):
                return code[start:idx]
            if code.startswith("else", idx) and (
                idx == 0 or not is_ident_char(code[idx - 1])
            ) and (idx + 4 >= n or not is_ident_char(code[idx + 4])):
                return code[start:idx]
        idx += 1
    return code[start:]


PIPE_FIELD_ACCESS_RE = re.compile(r"\.\s*(?:stdout|stderr)\b(?!\s*\(\s*[^)\s])")

SR016_NON_BINDING_KEYWORDS = frozenset(
    {
        "let",
        "mut",
        "ref",
        "as",
        "in",
        "if",
        "else",
        "match",
        "Some",
        "None",
        "Ok",
        "Err",
        "true",
        "false",
        "move",
        "async",
        "await",
        "return",
        "break",
        "continue",
        "loop",
        "while",
        "for",
    }
)


def find_last_pipe_field_access(expr: str) -> re.Match[str] | None:
    last_match: re.Match[str] | None = None
    for match in PIPE_FIELD_ACCESS_RE.finditer(expr):
        last_match = match
    return last_match


def strip_dot_member_accesses(expr: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(expr)
    while idx < n:
        if expr[idx] == ".":
            if idx + 1 < n and expr[idx + 1] == ".":
                out.append("..")
                idx += 2
                continue
            j = idx + 1
            while j < n and expr[j].isspace():
                j += 1
            if j < n and (expr[j].isalpha() or expr[j] == "_"):
                while j < n and is_ident_char(expr[j]):
                    j += 1
                k = j
                while k < n and expr[k].isspace():
                    k += 1
                if k + 1 < n and expr[k : k + 2] == "::":
                    m = k + 2
                    while m < n and expr[m].isspace():
                        m += 1
                    if m < n and expr[m] == "<":
                        angle_end = find_matching_close_angle_forward(expr, m)
                        if angle_end is not None:
                            k = angle_end
                            while k < n and expr[k].isspace():
                                k += 1
                if k < n and expr[k] == "(":
                    block = extract_balanced_block(expr, k, "(", ")")
                    if block is not None:
                        out.append(" ")
                        idx = block[1]
                        continue
                out.append(" ")
                idx = j
                continue
        out.append(expr[idx])
        idx += 1
    return "".join(out)


def receiver_value_identifiers(expr: str) -> list[str]:
    stripped = strip_dot_member_accesses(expr)
    idents: list[str] = []
    n = len(stripped)
    for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", stripped):
        start, end = match.span()
        prev_idx = start - 1
        while prev_idx >= 0 and stripped[prev_idx].isspace():
            prev_idx -= 1
        if prev_idx >= 1 and stripped[prev_idx - 1 : prev_idx + 1] == "::":
            continue
        next_idx = end
        while next_idx < n and stripped[next_idx].isspace():
            next_idx += 1
        if next_idx + 1 < n and stripped[next_idx : next_idx + 2] == "::":
            continue
        ident = match.group(0)
        if ident in SR016_NON_BINDING_KEYWORDS:
            continue
        idents.append(ident)
    return idents


def ident_is_pipe_binding(
    ident: str, env: dict[str, tuple[bool, bool, bool]]
) -> bool:
    if ident in env:
        return env[ident][0]
    if ident in ("stdout", "stderr", "pipe"):
        return True
    lowered = ident.lower()
    return (
        lowered.endswith("_stdout")
        or lowered.endswith("_stderr")
        or lowered.endswith("_pipe")
    )


def pipe_state_for_expr(
    expr: str, env: dict[str, tuple[bool, bool, bool]]
) -> tuple[bool, bool]:
    pipe_access = find_last_pipe_field_access(expr)
    if pipe_access is not None:
        suffix = expr[pipe_access.end() :]
        return True, expr_has_one_arg_take(suffix)

    idents = receiver_value_identifiers(expr)
    pipe_idents = [ident for ident in idents if ident_is_pipe_binding(ident, env)]
    if not pipe_idents:
        return False, False
    bounded = expr_has_one_arg_take(expr) or all(
        ident in env and env[ident][1] for ident in pipe_idents
    )
    return True, bounded


def binding_state_for_rhs(
    rhs: str, env: dict[str, tuple[bool, bool, bool]]
) -> tuple[bool, bool, bool]:
    pipe, bounded = pipe_state_for_expr(rhs, env)
    command = bool(re.search(r"\bCommand\s*::\s*new\s*\(", rhs))
    return pipe, bounded, command


def extract_all_function_bodies(code: str) -> list[tuple[int, str]]:
    bodies: list[tuple[int, str]] = []
    n = len(code)
    pat = re.compile(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*")
    for match in pat.finditer(code):
        idx = match.end()
        while idx < n and code[idx].isspace():
            idx += 1
        if idx < n and code[idx] == "<":
            angle_end = find_matching_close_angle_forward(code, idx)
            if angle_end is None:
                continue
            idx = angle_end
        while idx < n and code[idx].isspace():
            idx += 1
        if idx >= n or code[idx] != "(":
            continue
        params = extract_balanced_block(code, idx, "(", ")")
        if params is None:
            continue
        j = params[1]
        paren = 0
        bracket = 0
        while j < n:
            ch = code[j]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "{" and paren == 0 and bracket == 0:
                body = extract_balanced_block(code, j, "{", "}")
                if body is not None:
                    bodies.append((j, body[0]))
                break
            elif ch == ";" and paren == 0 and bracket == 0:
                break
            j += 1
    return bodies


def brace_depths(text: str) -> list[int]:
    depths: list[int] = []
    depth = 0
    for ch in text:
        depths.append(depth)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
    return depths


def collect_sr016_events(body: str) -> list[tuple[int, int, str, tuple]]:
    events: list[tuple[int, int, str, tuple]] = []
    n = len(body)
    is_wrapped_block = n >= 2 and body[0] == "{" and body[-1] == "}"
    for idx, ch in enumerate(body):
        if is_wrapped_block and (idx == 0 or idx == n - 1):
            continue
        if ch == "{":
            events.append((idx, -1, "scope_enter", ()))
        elif ch == "}":
            events.append((idx, 2, "scope_exit", ()))
    binding_prefix = r"(?:(?:ref\s+)?mut\s+|ref\s+)?"
    some_pat = re.compile(
        rf"\b(let|if\s+let|while\s+let)\s+(?:Some|Ok)\s*\(\s*{binding_prefix}([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=\s*"
    )
    for match in some_pat.finditer(body):
        keyword = match.group(1)
        var_name = match.group(2)
        rhs = extract_rhs_until_block(body, match.end())
        bind_pos = match.start()
        if keyword != "let":
            rhs_end = match.end() + len(rhs)
            if rhs_end < n and body[rhs_end] == "{":
                bind_pos = rhs_end
        events.append((bind_pos, 0, "bind", (var_name, rhs)))
    let_pat = re.compile(
        rf"\blet\s+{binding_prefix}([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?=\s*"
    )
    for match in let_pat.finditer(body):
        var_name = match.group(1)
        if var_name in ("Some", "Ok", "Err", "None"):
            continue
        rhs = extract_rhs_to_semicolon(body, match.end())
        events.append((match.start(), 0, "bind", (var_name, rhs)))
    for match in re.finditer(r"\bmatch\b", body):
        j = match.end()
        paren = 0
        bracket = 0
        while j < n:
            ch = body[j]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "{" and paren == 0 and bracket == 0:
                break
            j += 1
        if j >= n or body[j] != "{":
            continue
        block = extract_balanced_block(body, j, "{", "}")
        if block is None:
            continue
        scrutinee = body[match.end() : j].strip()
        block_text = block[0]
        depths = brace_depths(block_text)
        arm_pat = re.compile(
            rf"\b(?:Some|Ok)\s*\(\s*{binding_prefix}([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=>"
        )
        for arm in arm_pat.finditer(block_text):
            if arm.start() < len(depths) and depths[arm.start()] == 1:
                bind_pos = j + arm.start()
                after_arrow = j + arm.end()
                while after_arrow < n and body[after_arrow].isspace():
                    after_arrow += 1
                if after_arrow < n and body[after_arrow] == "{":
                    bind_pos = after_arrow
                events.append((bind_pos, 0, "bind", (arm.group(1), scrutinee)))
    map_pat = re.compile(
        rf"\.\s*(?:stdout|stderr)\s*(?:\.\s*take\s*\(\s*\))?\s*\.\s*(?:map|and_then|inspect)\s*\(\s*\|\s*{binding_prefix}([A-Za-z_][A-Za-z0-9_]*)\s*\|"
    )
    for match in map_pat.finditer(body):
        bind_pos = match.start()
        after_bar = match.end()
        while after_bar < n and body[after_bar].isspace():
            after_bar += 1
        if after_bar < n and body[after_bar] == "{":
            bind_pos = after_bar
        events.append((bind_pos, 0, "bind", (match.group(1), match.group(0))))
    for match in re.finditer(r"\.\s*(read_to_string|read_to_end)\s*\(", body):
        dot_pos = match.start()
        chain = extract_receiver_chain(body, dot_pos)
        events.append((dot_pos, 1, "read", (match.group(1), chain)))
    for match in re.finditer(r"\.\s*output\s*\(", body):
        dot_pos = match.start()
        chain = extract_receiver_chain(body, dot_pos)
        events.append((dot_pos, 1, "output", (chain,)))
    return events


def check_sr016_in_root(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    seen_violations: set[str] = set()

    def record(message: str) -> None:
        if message not in seen_violations:
            seen_violations.add(message)
            violations.append(message)

    for path in iter_sr016_production_src_files(root):
        rel_path = path.relative_to(root).as_posix()
        clean = rust_production_source(path.read_text(encoding="utf-8"))
        for match in re.finditer(r"\.\s*wait_with_output\s*\(", clean):
            lineno = clean.count("\n", 0, match.start()) + 1
            record(
                f"[FAIL] SR016.1 {rel_path}:{lineno}: .wait_with_output() is forbidden in production code; bound child pipes with one-argument .take(limit)"
            )
        function_bodies = extract_all_function_bodies(clean)
        if not function_bodies:
            function_bodies = [(0, clean)]
        for fn_body_start, body in function_bodies:
            env: dict[str, tuple[bool, bool, bool]] = {}
            env_stack: list[dict[str, tuple[bool, bool, bool]]] = []
            for pos, _order, kind, data in sorted(
                collect_sr016_events(body), key=lambda item: (item[0], item[1])
            ):
                if kind == "scope_enter":
                    env_stack.append(env)
                    env = dict(env)
                elif kind == "scope_exit":
                    if env_stack:
                        env = env_stack.pop()
                elif kind == "bind":
                    var_name, rhs = data
                    if var_name == "_":
                        continue
                    env[var_name] = binding_state_for_rhs(rhs, env)
                elif kind == "output":
                    chain = data[0]
                    is_command = bool(
                        re.search(r"\bCommand\s*::\s*new\s*\(", chain)
                    ) or any(
                        ident in env and env[ident][2]
                        for ident in receiver_value_identifiers(chain)
                    )
                    if is_command:
                        lineno = clean.count("\n", 0, fn_body_start + pos) + 1
                        record(
                            f"[FAIL] SR016.1 {rel_path}:{lineno}: unbounded Command .output() is forbidden in production code; bound child pipes with one-argument .take(limit)"
                        )
                elif kind == "read":
                    method_name, chain = data
                    is_pipe, bounded = pipe_state_for_expr(chain, env)
                    if not is_pipe or bounded:
                        continue
                    lineno = clean.count("\n", 0, fn_body_start + pos) + 1
                    record(
                        f"[FAIL] SR016.2 {rel_path}:{lineno}: unbounded subprocess pipe .{method_name}() read; bound pipe with one-argument .take(limit) before reading"
                    )
    return violations


def check_sr016() -> list[str]:
    return check_sr016_in_root(REPO_ROOT)


def build_synthetic_sr016_repo(root: pathlib.Path, extra_source: str = "") -> None:
    source = """fn bounded_std_process(child: &mut Child, limit: u64) -> std::io::Result<Vec<u8>> {
    let Some(mut pipe) = child.stdout.take() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    pipe.take(limit).read_to_end(&mut out)?;
    Ok(out)
}

async fn bounded_tokio_process(child: &mut tokio::process::Child, limit: u64) -> std::io::Result<Vec<u8>> {
    let Some(mut stdout) = child.stdout.take() else {
        return Ok(Vec::new());
    };
    let mut buf = Vec::new();
    stdout.take(limit).read_to_end(&mut buf).await?;
    Ok(buf)
}

fn bounded_via_alias<R: Read>(mut pipe: R, limit: u64) -> Vec<u8> {
    let mut buffer = Vec::new();
    let mut bounded = pipe.by_ref().take(limit);
    let _ = bounded.read_to_end(&mut buffer);
    buffer
}

fn read_config(path: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(path)
}

#[cfg(test)]
mod tests {
    fn test_only_child_helper(child: &mut std::process::Child) {
        let _ = child.wait_with_output();
    }
}
"""
    if extra_source:
        source = source.replace("#[cfg(test)]", extra_source + "\n#[cfg(test)]")
    dest = root / "crates" / "siftrun-worker" / "src" / "runtime.rs"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(source.encode("utf-8"))


def run_sr016_self_test() -> int:
    sandbox_root = pathlib.Path(tempfile.mkdtemp(prefix="siftrun_sr016_selftest_"))
    failures = 0
    runtime_rel = pathlib.Path("crates") / "siftrun-worker" / "src" / "runtime.rs"
    try:
        base_dir = sandbox_root / "baseline"
        build_synthetic_sr016_repo(base_dir)
        base_errs = check_sr016_in_root(base_dir)
        if base_errs:
            failures += 1
            print(f"[FAIL] SR016 self-test baseline: expected 0 violations, got {base_errs}")
        else:
            print("[PASS] SR016 self-test baseline: clean synthetic repo passes")

        def run_extra_case(
            name: str, extra_source: str, expected_rule: str | None
        ) -> None:
            nonlocal failures
            case_dir = sandbox_root / name
            build_synthetic_sr016_repo(case_dir, extra_source)
            errs = check_sr016_in_root(case_dir)
            if expected_rule is None:
                if errs:
                    failures += 1
                    print(
                        f"[FAIL] SR016 self-test {name}: expected clean pass, got {errs}"
                    )
                else:
                    print(f"[PASS] SR016 self-test {name}: clean positive case passes")
            elif any(expected_rule in e for e in errs):
                print(f"[PASS] SR016 self-test {name}: rejected with {expected_rule}")
            else:
                failures += 1
                print(
                    f"[FAIL] SR016 self-test {name}: expected {expected_rule}, got {errs}"
                )

        def run_transform_case(
            name: str, transform, expected_rule: str | None
        ) -> None:
            nonlocal failures
            case_dir = sandbox_root / name
            build_synthetic_sr016_repo(case_dir)
            target = case_dir / runtime_rel
            original = target.read_text(encoding="utf-8")
            target.write_bytes(transform(original).encode("utf-8"))
            errs = check_sr016_in_root(case_dir)
            if expected_rule is None:
                if errs:
                    failures += 1
                    print(
                        f"[FAIL] SR016 self-test {name}: expected clean pass, got {errs}"
                    )
                else:
                    print(f"[PASS] SR016 self-test {name}: clean positive case passes")
            elif any(expected_rule in e for e in errs):
                print(f"[PASS] SR016 self-test {name}: rejected with {expected_rule}")
            else:
                failures += 1
                print(
                    f"[FAIL] SR016 self-test {name}: expected {expected_rule}, got {errs}"
                )

        tricky_cfg = (
            "#[cfg(test)]\n"
            "mod tricky_tests {\n"
            "    fn probe(child: &mut std::process::Child) {\n"
            "        let a = '}';\n"
            "        let b = '{';\n"
            "        let c = b'}';\n"
            "        let d = b'{';\n"
            "        let e = \"{\";\n"
            "        let f = r#\"{\"#;\n"
            "        let g = '\\x7d';\n"
            "        let h = '\\u{7d}';\n"
            "        let i = '\\'';\n"
            "        let _ = child.wait_with_output();\n"
            "    }\n"
            "}\n"
        )
        run_transform_case(
            "cfg_test_char_byte_string_wait_positive",
            lambda src: src + "\n" + tricky_cfg,
            None,
        )

        run_extra_case(
            "cfg_test_unbalanced_literal_hides_wait_negative",
            (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    fn probe() {\n"
                "        let a = \"{\";\n"
                "        let b = b'{';\n"
                "        let c = '}';\n"
                "    }\n"
                "}\n"
                "fn literal_hidden_wait(mut cmd: std::process::Command) -> std::io::Result<std::process::Output> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    child.wait_with_output()\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "production_string_cfg_attr_hides_wait_negative",
            (
                "const TEST_ATTR_LITERAL: &str = \"#[cfg(test)] {\";\n"
                "fn string_hidden_wait(mut cmd: std::process::Command) -> std::io::Result<std::process::Output> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    child.wait_with_output()\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "sr016_1_wait_with_output",
            (
                "fn unbounded_wait(mut cmd: std::process::Command) -> std::io::Result<std::process::Output> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    child.wait_with_output()\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "sr016_1_std_command_output",
            (
                "fn bad_output_std() -> std::io::Result<std::process::Output> {\n"
                "    std::process::Command::new(\"echo\").arg(\"hi\").output()\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "sr016_1_tokio_command_output",
            (
                "async fn bad_output_tokio() -> std::io::Result<std::process::Output> {\n"
                "    tokio::process::Command::new(\"echo\").arg(\"hi\").output().await\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "sr016_1_command_output_variable_binding",
            (
                "fn bad_output_var() -> std::io::Result<std::process::Output> {\n"
                "    let mut cmd = Command::new(\"echo\");\n"
                "    cmd.arg(\"hi\");\n"
                "    cmd.output()\n"
                "}\n"
            ),
            "SR016.1",
        )
        run_extra_case(
            "sr016_2_std_option_take_read_to_string",
            (
                "fn unbounded_std_stdout(mut cmd: std::process::Command) -> std::io::Result<String> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let Some(mut stdout) = child.stdout.take() else {\n"
                "        return Ok(String::new());\n"
                "    };\n"
                "    let mut out = String::new();\n"
                "    stdout.read_to_string(&mut out)?;\n"
                "    Ok(out)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_tokio_option_take_read_to_end",
            (
                "async fn unbounded_tokio_stdout(mut cmd: tokio::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let Some(mut stdout) = child.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut buf = Vec::new();\n"
                "    stdout.read_to_end(&mut buf).await?;\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_stderr_read_to_end",
            (
                "fn unbounded_stderr(mut cmd: std::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let Some(mut stderr) = child.stderr.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut buf = Vec::new();\n"
                "    stderr.read_to_end(&mut buf)?;\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_question_mark_chain",
            (
                "fn unbounded_question_chain(mut cmd: std::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let mut buf = Vec::new();\n"
                "    child.stdout.take().ok_or(\"no stdout\")?.read_to_end(&mut buf)?;\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_cross_function_bounded_leak",
            (
                "fn good_fn(child: &mut Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let mut stdout = child.stdout.take().ok_or(\"no stdout\")?;\n"
                "    let mut stdout = stdout.take(limit);\n"
                "    let mut buf = Vec::new();\n"
                "    stdout.read_to_end(&mut buf)?;\n"
                "    Ok(buf)\n"
                "}\n"
                "fn evil_fn(mut cmd: std::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let Some(mut stdout) = child.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut buf = Vec::new();\n"
                "    stdout.read_to_end(&mut buf)?;\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_match_some_mut_binding",
            (
                "fn unbounded_match_binding(mut cmd: std::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let mut buf = Vec::new();\n"
                "    match child.stdout.take() {\n"
                "        Some(mut s) => {\n"
                "            s.read_to_end(&mut buf)?;\n"
                "        }\n"
                "        None => {}\n"
                "    }\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_match_some_ref_mut_binding",
            (
                "fn unbounded_match_ref_binding(child: &mut std::process::Child) -> std::io::Result<Vec<u8>> {\n"
                "    let mut buf = Vec::new();\n"
                "    match child.stdout {\n"
                "        Some(ref mut s) => {\n"
                "            s.read_to_end(&mut buf)?;\n"
                "        }\n"
                "        None => {}\n"
                "    }\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_if_let_some_ref_mut_binding",
            (
                "fn unbounded_if_let_ref(mut cmd: std::process::Command) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = cmd.spawn()?;\n"
                "    let mut buf = Vec::new();\n"
                "    if let Some(ref mut s) = child.stdout {\n"
                "        s.read_to_end(&mut buf)?;\n"
                "    }\n"
                "    Ok(buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "file_open_reader_cross_function_positive",
            (
                "fn bounded_pipe_reader(child: &mut Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let Some(mut reader) = child.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut buf = Vec::new();\n"
                "    reader.take(limit).read_to_end(&mut buf)?;\n"
                "    Ok(buf)\n"
                "}\n"
                "fn normal_file_fn(path: &Path) -> std::io::Result<String> {\n"
                "    let mut reader = File::open(path)?;\n"
                "    let mut text = String::new();\n"
                "    reader.read_to_string(&mut text)?;\n"
                "    Ok(text)\n"
                "}\n"
            ),
            None,
        )
        run_extra_case(
            "sr016_2_shadowed_var_stdout_take_unbounded",
            (
                "fn shadowed_child_stdout_unbounded(first: &mut Child, second: Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let mut x = first.stdout.take().ok_or(\"no stdout\")?.take(limit);\n"
                "    let mut first_buf = Vec::new();\n"
                "    x.read_to_end(&mut first_buf)?;\n"
                "    let (mut x, _) = (second, 0usize);\n"
                "    let Some(mut s) = x.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut second_buf = Vec::new();\n"
                "    s.read_to_end(&mut second_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_shadowed_var_stderr_chained_unbounded",
            (
                "fn shadowed_child_stderr_chained_unbounded(first: &mut Child, second: Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let mut child = first.stdout.take().ok_or(\"no stdout\")?.take(limit);\n"
                "    let mut first_buf = Vec::new();\n"
                "    child.read_to_end(&mut first_buf)?;\n"
                "    let (mut child, _) = (second, 0usize);\n"
                "    let mut p = child.stderr;\n"
                "    let Some(mut s) = p.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut second_buf = Vec::new();\n"
                "    s.read_to_end(&mut second_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_shadowed_stdout_name_reuse_unbounded",
            (
                "fn shadowed_stdout_var_reuse_unbounded(first: &mut Child, second: &mut Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let Some(mut stdout) = first.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut stdout = stdout.take(limit);\n"
                "    let mut first_buf = Vec::new();\n"
                "    stdout.read_to_end(&mut first_buf)?;\n"
                "    let Some(mut s) = second.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut second_buf = Vec::new();\n"
                "    s.read_to_end(&mut second_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_shadowed_var_direct_chain_read_unbounded",
            (
                "fn shadowed_child_direct_chain_unbounded(first: &mut Child, second: Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let mut x = first.stdout.take().ok_or(\"no stdout\")?.take(limit);\n"
                "    let mut first_buf = Vec::new();\n"
                "    x.read_to_end(&mut first_buf)?;\n"
                "    let (mut x, _) = (second, 0usize);\n"
                "    let mut second_buf = Vec::new();\n"
                "    x.stdout.take().ok_or(\"no stdout\")?.read_to_end(&mut second_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_inner_block_bounded_shadow_leak_unbounded",
            (
                "fn inner_block_shadow_leak_unbounded(child: &mut Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let Some(mut pipe) = child.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    {\n"
                "        let mut pipe = pipe.by_ref().take(limit);\n"
                "        let mut first_buf = Vec::new();\n"
                "        pipe.read_to_end(&mut first_buf)?;\n"
                "    }\n"
                "    let mut second_buf = Vec::new();\n"
                "    pipe.read_to_end(&mut second_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            "SR016.2",
        )
        run_extra_case(
            "sr016_2_shadowed_var_stdout_stderr_bounded_positive",
            (
                "fn shadowed_child_pipes_bounded(first: &mut Child, second: Child, limit: u64) -> std::io::Result<Vec<u8>> {\n"
                "    let mut x = first.stdout.take().ok_or(\"no stdout\")?.take(limit);\n"
                "    let mut first_buf = Vec::new();\n"
                "    x.read_to_end(&mut first_buf)?;\n"
                "    let (mut x, _) = (second, 0usize);\n"
                "    let Some(mut s) = x.stdout.take() else {\n"
                "        return Ok(Vec::new());\n"
                "    };\n"
                "    let mut second_buf = Vec::new();\n"
                "    s.take(limit).read_to_end(&mut second_buf)?;\n"
                "    let mut p = x.stderr;\n"
                "    let Some(mut e) = p.take() else {\n"
                "        return Ok(second_buf);\n"
                "    };\n"
                "    let mut bounded_e = e.take(limit);\n"
                "    let mut err_buf = Vec::new();\n"
                "    bounded_e.read_to_end(&mut err_buf)?;\n"
                "    Ok(second_buf)\n"
                "}\n"
            ),
            None,
        )
        direct_env: dict[str, tuple[bool, bool, bool]] = {
            "x": (True, True, False),
            "child": (True, True, False),
            "stdout": (True, True, False),
            "stderr": (True, True, False),
        }
        direct_checks = [
            ("child.stdout.take()", (True, False, False)),
            ("x.stdout", (True, False, False)),
            ("x.stderr.take()", (True, False, False)),
            ("x.stdout.take().ok_or(\"no\")?.take(limit)", (True, True, False)),
            ("x.take(limit).stdout.take()", (True, False, False)),
            ("x.by_ref()", (True, True, False)),
        ]
        for rhs_expr, expected_state in direct_checks:
            actual_state = binding_state_for_rhs(rhs_expr, direct_env)
            if actual_state == expected_state:
                print(
                    f"[PASS] SR016 self-test binding_state_for_rhs({rhs_expr!r}): {actual_state}"
                )
            else:
                failures += 1
                print(
                    f"[FAIL] SR016 self-test binding_state_for_rhs({rhs_expr!r}): expected {expected_state}, got {actual_state}"
                )
    finally:
        rmtree_force(sandbox_root)

    if failures > 0:
        print(f"sr016 self-test failed with {failures} failure(s)")
        return 1
    print(
        "sr016 self-test passed: baseline clean + all SR016 positive and negative cases rejected"
    )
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

    if len(argv) == 2 and argv[1] == "--sr012-self-test":
        return run_sr012_self_test()

    if len(argv) == 2 and argv[1] == "--sr0125-self-test":
        return run_sr0125_self_test()

    if len(argv) == 2 and argv[1] == "--sr013-self-test":
        return run_sr013_self_test()

    if len(argv) == 2 and argv[1] == "--sr014-self-test":
        return run_sr014_self_test()

    if len(argv) == 2 and argv[1] == "--sr015-self-test":
        return run_sr015_self_test()

    if len(argv) == 2 and argv[1] == "--sr016-self-test":
        return run_sr016_self_test()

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
        ("SR012", "Multi-stream log_chunks UNIQUE(exp_id, stream, seq) invariant", check_sr012),
        ("SR012.5", "Auxiliary FTS5 escaping and explicit substring fallback invariant", check_sr0125),
        ("SR013", "InMemoryStore (seq, chunk_id) SQLite parity and linear-time assertion scan invariant", check_sr013),
        ("SR014", "Multiword metric prose-lead and log-level anti-FP invariant", check_sr014),
        ("SR015", "Audit cache, signature, and single-flight invariant", check_sr015),
        ("SR016", "Bounded subprocess stdout/stderr read invariant", check_sr016),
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
    print(
        f"arch_lint passed: all {len(checks)} checks (SR001-SR016 including SR012.5) {len(checks)}/{len(checks)} green"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
