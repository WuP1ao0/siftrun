#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "[FAIL] SR000: python3 or python is required to run scripts/arch_lint.sh" >&2
  exit 1
fi

export SIFTRUN_REPO_ROOT="${REPO_ROOT}"

exec "${PYTHON_BIN}" - "$@" <<'PY'
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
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


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "--sr001-file":
        target = pathlib.Path(argv[2])
        if not target.is_absolute():
            target = REPO_ROOT / target
        errs = scan_rust_comments(target.read_text(encoding="utf-8"), str(argv[2]))
        for err in errs:
            print(err)
        return 0 if not errs else 1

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
    print("arch_lint passed: all 10 rules (SR001-SR010) green")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
