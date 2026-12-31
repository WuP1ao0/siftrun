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

    if failures > 0:
        print(f"sr012 self-test failed with {failures} failure(s)")
        return 1
    print("sr012 self-test passed: baseline clean + all 4 negative regression cases rejected")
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
    print("arch_lint passed: all 12 rules (SR001-SR012) green")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
