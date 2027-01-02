use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::ansi;
use crate::diagnostic::{contains_ascii_ci, starts_with_ascii_ci};

pub const MAX_MISSING_MODULE_FINDINGS: usize = 64;

const MAX_PIP_PACKAGE_NAME_BYTES: usize = 64;
const MAX_RAW_MODULE_BYTES: usize = 256;
const MAX_PREFIX_STRIP_PASSES: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingModuleFinding {
    pub raw_module: String,
    pub root_module: String,
    pub pypi_package: Option<String>,
    pub is_stdlib: bool,
    pub safe_for_install: bool,
}

pub fn is_safe_pip_package_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_PIP_PACKAGE_NAME_BYTES {
        return false;
    }
    let (Some(&first), Some(&last)) = (bytes.first(), bytes.last()) else {
        return false;
    };
    if !first.is_ascii_alphanumeric() || !last.is_ascii_alphanumeric() {
        return false;
    }
    let mut prev = 0u8;
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')) {
            return false;
        }
        if prev == b'.' && b == b'.' {
            return false;
        }
        prev = b;
    }
    true
}

pub fn is_python_stdlib_module(root_module: &str) -> bool {
    matches!(
        root_module,
        "__future__"
            | "__main__"
            | "_abc"
            | "_aix_support"
            | "_ast"
            | "_asyncio"
            | "_bisect"
            | "_blake2"
            | "_bz2"
            | "_codecs"
            | "_codecs_cn"
            | "_codecs_hk"
            | "_codecs_iso2022"
            | "_codecs_jp"
            | "_codecs_kr"
            | "_codecs_tw"
            | "_collections"
            | "_collections_abc"
            | "_compat_pickle"
            | "_compression"
            | "_contextvars"
            | "_crypt"
            | "_csv"
            | "_ctypes"
            | "_curses"
            | "_curses_panel"
            | "_datetime"
            | "_dbm"
            | "_decimal"
            | "_elementtree"
            | "_frozen_importlib"
            | "_frozen_importlib_external"
            | "_functools"
            | "_gdbm"
            | "_hashlib"
            | "_heapq"
            | "_imp"
            | "_io"
            | "_json"
            | "_locale"
            | "_lsprof"
            | "_lzma"
            | "_markupbase"
            | "_md5"
            | "_msi"
            | "_multibytecodec"
            | "_multiprocessing"
            | "_opcode"
            | "_operator"
            | "_osx_support"
            | "_overlapped"
            | "_pickle"
            | "_posixshmem"
            | "_posixsubprocess"
            | "_py_abc"
            | "_pydatetime"
            | "_pydecimal"
            | "_pyio"
            | "_pylong"
            | "_queue"
            | "_random"
            | "_scproxy"
            | "_sha1"
            | "_sha2"
            | "_sha256"
            | "_sha3"
            | "_sha512"
            | "_signal"
            | "_sitebuiltins"
            | "_socket"
            | "_sqlite3"
            | "_sre"
            | "_ssl"
            | "_stat"
            | "_statistics"
            | "_string"
            | "_strptime"
            | "_struct"
            | "_symtable"
            | "_thread"
            | "_threading_local"
            | "_tkinter"
            | "_tokenize"
            | "_tracemalloc"
            | "_typing"
            | "_uuid"
            | "_warnings"
            | "_weakref"
            | "_weakrefset"
            | "_winapi"
            | "_wmi"
            | "_zoneinfo"
            | "abc"
            | "aifc"
            | "antigravity"
            | "argparse"
            | "array"
            | "ast"
            | "asynchat"
            | "asyncio"
            | "asyncore"
            | "atexit"
            | "audioop"
            | "base64"
            | "bdb"
            | "binascii"
            | "binhex"
            | "bisect"
            | "builtins"
            | "bz2"
            | "cProfile"
            | "calendar"
            | "cgi"
            | "cgitb"
            | "chunk"
            | "cmath"
            | "cmd"
            | "code"
            | "codecs"
            | "codeop"
            | "collections"
            | "colorsys"
            | "compileall"
            | "concurrent"
            | "configparser"
            | "contextlib"
            | "contextvars"
            | "copy"
            | "copyreg"
            | "crypt"
            | "csv"
            | "ctypes"
            | "curses"
            | "dataclasses"
            | "datetime"
            | "dbm"
            | "decimal"
            | "difflib"
            | "dis"
            | "distutils"
            | "doctest"
            | "email"
            | "encodings"
            | "ensurepip"
            | "enum"
            | "errno"
            | "faulthandler"
            | "fcntl"
            | "filecmp"
            | "fileinput"
            | "fnmatch"
            | "formatter"
            | "fractions"
            | "ftplib"
            | "functools"
            | "gc"
            | "genericpath"
            | "getopt"
            | "getpass"
            | "gettext"
            | "glob"
            | "graphlib"
            | "grp"
            | "gzip"
            | "hashlib"
            | "heapq"
            | "hmac"
            | "html"
            | "http"
            | "idlelib"
            | "imaplib"
            | "imghdr"
            | "imp"
            | "importlib"
            | "inspect"
            | "io"
            | "ipaddress"
            | "itertools"
            | "json"
            | "keyword"
            | "lib2to3"
            | "linecache"
            | "locale"
            | "logging"
            | "lzma"
            | "macpath"
            | "mailbox"
            | "mailcap"
            | "marshal"
            | "math"
            | "mimetypes"
            | "mmap"
            | "modulefinder"
            | "msilib"
            | "msvcrt"
            | "multiprocessing"
            | "netrc"
            | "nis"
            | "nntplib"
            | "nt"
            | "ntpath"
            | "nturl2path"
            | "numbers"
            | "opcode"
            | "operator"
            | "optparse"
            | "os"
            | "ossaudiodev"
            | "parser"
            | "pathlib"
            | "pdb"
            | "pickle"
            | "pickletools"
            | "pip"
            | "pipes"
            | "pkgutil"
            | "platform"
            | "plistlib"
            | "poplib"
            | "posix"
            | "posixpath"
            | "pprint"
            | "profile"
            | "pstats"
            | "pty"
            | "pwd"
            | "py_compile"
            | "pyclbr"
            | "pydoc"
            | "pydoc_data"
            | "pyexpat"
            | "queue"
            | "quopri"
            | "random"
            | "re"
            | "readline"
            | "reprlib"
            | "resource"
            | "rlcompleter"
            | "runpy"
            | "sched"
            | "secrets"
            | "select"
            | "selectors"
            | "shelve"
            | "shlex"
            | "shutil"
            | "signal"
            | "site"
            | "smtpd"
            | "smtplib"
            | "sndhdr"
            | "socket"
            | "socketserver"
            | "spwd"
            | "sqlite3"
            | "sre_compile"
            | "sre_constants"
            | "sre_parse"
            | "ssl"
            | "stat"
            | "statistics"
            | "string"
            | "stringprep"
            | "struct"
            | "subprocess"
            | "sunau"
            | "symbol"
            | "symtable"
            | "sys"
            | "sysconfig"
            | "syslog"
            | "tabnanny"
            | "tarfile"
            | "telnetlib"
            | "tempfile"
            | "termios"
            | "textwrap"
            | "this"
            | "threading"
            | "time"
            | "timeit"
            | "tkinter"
            | "token"
            | "tokenize"
            | "tomllib"
            | "trace"
            | "traceback"
            | "tracemalloc"
            | "tty"
            | "turtle"
            | "turtledemo"
            | "types"
            | "typing"
            | "unicodedata"
            | "unittest"
            | "urllib"
            | "uu"
            | "uuid"
            | "venv"
            | "warnings"
            | "wave"
            | "weakref"
            | "webbrowser"
            | "winreg"
            | "winsound"
            | "wsgiref"
            | "xdrlib"
            | "xml"
            | "xmlrpc"
            | "zipapp"
            | "zipfile"
            | "zipimport"
            | "zlib"
            | "zoneinfo"
    )
}

pub fn map_python_module_to_pypi(root_module: &str) -> Option<String> {
    if is_python_stdlib_module(root_module) {
        return None;
    }
    let mapped = match root_module {
        "Bio" => Some("biopython"),
        "Crypto" => Some("pycryptodome"),
        "OpenSSL" => Some("pyopenssl"),
        "PIL" => Some("pillow"),
        "absl" => Some("absl-py"),
        "attr" => Some("attrs"),
        "bs4" => Some("beautifulsoup4"),
        "cv2" => Some("opencv-python"),
        "dateutil" => Some("python-dateutil"),
        "docx" => Some("python-docx"),
        "dotenv" => Some("python-dotenv"),
        "faiss" => Some("faiss-cpu"),
        "fitz" => Some("pymupdf"),
        "git" => Some("gitpython"),
        "hydra" => Some("hydra-core"),
        "igraph" => Some("python-igraph"),
        "jwt" => Some("pyjwt"),
        "ml_collections" => Some("ml-collections"),
        "mpl_toolkits" => Some("matplotlib"),
        "pptx" => Some("python-pptx"),
        "pytorch_lightning" => Some("pytorch-lightning"),
        "rouge_score" => Some("rouge-score"),
        "serial" => Some("pyserial"),
        "skimage" => Some("scikit-image"),
        "sklearn" => Some("scikit-learn"),
        "torch_geometric" => Some("torch-geometric"),
        "umap" => Some("umap-learn"),
        "yaml" => Some("pyyaml"),
        "zmq" => Some("pyzmq"),
        "accelerate" | "aiohttp" | "bitsandbytes" | "click" | "datasets" | "deepspeed" | "dgl"
        | "diffusers" | "einops" | "evaluate" | "fastapi" | "flax" | "h5py" | "httpx" | "jax"
        | "lightning" | "lxml" | "matplotlib" | "mlflow" | "networkx" | "nltk" | "numpy"
        | "omegaconf" | "optax" | "optuna" | "pandas" | "peft" | "protobuf" | "psutil"
        | "pydantic" | "pytest" | "ray" | "requests" | "rich" | "sacrebleu" | "safetensors"
        | "scipy" | "seaborn" | "sentencepiece" | "sympy" | "tensorboard" | "tensorboardX"
        | "tiktoken" | "timm" | "tokenizers" | "torch" | "torchaudio" | "torchdiffeq"
        | "torchvision" | "tqdm" | "transformers" | "trl" | "typer" | "vllm" | "wandb" => {
            Some(root_module)
        }
        _ => None,
    };
    if let Some(pkg) = mapped {
        return Some(pkg.to_owned());
    }
    if is_safe_pip_package_name(root_module) {
        Some(root_module.to_owned())
    } else {
        None
    }
}

pub fn extract_missing_modules(text: &str) -> Vec<MissingModuleFinding> {
    if text.is_empty() {
        return Vec::new();
    }
    let lines = ansi::split_and_normalize_lines(text);
    let mut findings: Vec<MissingModuleFinding> = Vec::new();
    let mut seen_index: HashMap<String, usize> = HashMap::new();

    for line in &lines {
        let Some(extracted) = parse_missing_module_line(line.as_ref()) else {
            continue;
        };
        let Some(finding) = build_finding(extracted) else {
            continue;
        };
        if let Some(&idx) = seen_index.get(&finding.root_module) {
            if finding.safe_for_install
                && let Some(existing) = findings.get_mut(idx)
                && !existing.safe_for_install
            {
                *existing = finding;
            }
            continue;
        }
        if findings.len() >= MAX_MISSING_MODULE_FINDINGS {
            continue;
        }
        let idx = findings.len();
        seen_index.insert(finding.root_module.clone(), idx);
        findings.push(finding);
    }

    findings
}

struct ExtractedRaw {
    raw: String,
    had_control_or_truncated: bool,
    is_cannot_import: bool,
}

fn build_finding(extracted: ExtractedRaw) -> Option<MissingModuleFinding> {
    let raw_module = extracted.raw;
    if raw_module.is_empty() || raw_module.starts_with('.') {
        return None;
    }
    let root_module = raw_module.split('.').next().unwrap_or_default().to_owned();
    if root_module.is_empty() {
        return None;
    }
    let is_valid = !extracted.had_control_or_truncated && is_valid_dotted_module_path(&raw_module);
    let is_stdlib = is_valid && is_python_stdlib_module(&root_module);
    if extracted.is_cannot_import && is_stdlib {
        return None;
    }
    let pypi_package = if is_valid {
        map_python_module_to_pypi(&root_module)
    } else {
        None
    };
    let safe_for_install = !extracted.is_cannot_import
        && is_valid
        && !is_stdlib
        && pypi_package
            .as_deref()
            .is_some_and(is_safe_pip_package_name);

    Some(MissingModuleFinding {
        raw_module,
        root_module,
        pypi_package,
        is_stdlib,
        safe_for_install,
    })
}

fn parse_missing_module_line(line: &str) -> Option<ExtractedRaw> {
    let cleaned = strip_line_prefixes(line);
    let cleaned = cleaned.strip_prefix("builtins.").unwrap_or(cleaned);
    if let Some(msg) = cleaned.strip_prefix("ModuleNotFoundError:") {
        return parse_no_module_named(msg.trim_start());
    }
    if let Some(msg) = cleaned.strip_prefix("ImportError:") {
        let body = msg.trim_start();
        return parse_no_module_named(body).or_else(|| parse_cannot_import_from(body));
    }
    None
}

fn parse_no_module_named(body: &str) -> Option<ExtractedRaw> {
    let after_phrase = body.strip_prefix("No module named")?;
    if !after_phrase.starts_with([' ', '\t']) {
        return None;
    }
    let rest = after_phrase.trim_start_matches([' ', '\t']);
    let raw_slice = if let Some(after_quote) = rest.strip_prefix('\'') {
        let close = after_quote.find('\'')?;
        &after_quote[..close]
    } else if let Some(after_quote) = rest.strip_prefix('"') {
        let close = after_quote.find('"')?;
        &after_quote[..close]
    } else {
        extract_unquoted_module_token(rest)
    };
    finish_extracted_raw(raw_slice, false)
}

fn extract_unquoted_module_token(rest: &str) -> &str {
    let ws_end = rest.find([' ', '\t']).unwrap_or(rest.len());
    let candidate = &rest[..ws_end];
    if let Some(semi_idx) = candidate.find(';')
        && is_not_a_package_suffix(&rest[semi_idx..])
    {
        return &candidate[..semi_idx];
    }
    candidate
}

fn is_not_a_package_suffix(suffix: &str) -> bool {
    let Some(after_semi) = suffix.strip_prefix("; ") else {
        return false;
    };
    let (quote, rest) = if let Some(r) = after_semi.strip_prefix('\'') {
        ('\'', r)
    } else if let Some(r) = after_semi.strip_prefix('"') {
        ('"', r)
    } else {
        return false;
    };
    let Some(close) = rest.find(quote) else {
        return false;
    };
    let pkg = &rest[..close];
    if !is_valid_dotted_module_path(pkg) {
        return false;
    }
    rest[close + 1..].trim_end() == " is not a package"
}

fn parse_cannot_import_from(body: &str) -> Option<ExtractedRaw> {
    let after_phrase = body.strip_prefix("cannot import name")?;
    if !after_phrase.starts_with([' ', '\t']) {
        return None;
    }
    let rest = after_phrase.trim_start_matches([' ', '\t']);
    let after_sym = if let Some(after_q) = rest.strip_prefix('\'') {
        let close = after_q.find('\'')?;
        if close == 0 {
            return None;
        }
        &after_q[close + 1..]
    } else if let Some(after_q) = rest.strip_prefix('"') {
        let close = after_q.find('"')?;
        if close == 0 {
            return None;
        }
        &after_q[close + 1..]
    } else {
        let ws = rest.find([' ', '\t'])?;
        if ws == 0 {
            return None;
        }
        &rest[ws..]
    };

    if !after_sym.starts_with([' ', '\t']) {
        return None;
    }
    let after_ws = after_sym.trim_start_matches([' ', '\t']);
    let after_from = after_ws.strip_prefix("from")?;
    if !after_from.starts_with([' ', '\t']) {
        return None;
    }
    let mod_part = after_from.trim_start_matches([' ', '\t']);
    if starts_with_ascii_ci(mod_part.as_bytes(), b"partially initialized module ") {
        return None;
    }

    let (raw_slice, trailing) = if let Some(after_q) = mod_part.strip_prefix('\'') {
        let close = after_q.find('\'')?;
        (&after_q[..close], &after_q[close + 1..])
    } else if let Some(after_q) = mod_part.strip_prefix('"') {
        let close = after_q.find('"')?;
        (&after_q[..close], &after_q[close + 1..])
    } else {
        let end = mod_part.find([' ', '\t', '(']).unwrap_or(mod_part.len());
        (&mod_part[..end], &mod_part[end..])
    };

    if is_local_or_ambiguous_import_location(trailing) {
        return None;
    }
    finish_extracted_raw(raw_slice, true)
}

fn is_local_or_ambiguous_import_location(trailing: &str) -> bool {
    let trimmed = trailing.trim();
    if trimmed.is_empty() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    if contains_ascii_ci(bytes, b"(unknown location)")
        || contains_ascii_ci(bytes, b"circular import")
    {
        return true;
    }
    if let Some(open) = trimmed.find('(')
        && let Some(rel_close) = trimmed[open + 1..].find(')')
    {
        let inner = trimmed[open + 1..open + 1 + rel_close].trim();
        let inner_bytes = inner.as_bytes();
        let has_python_file_ext = ends_with_ascii_ci(inner_bytes, b".py")
            || ends_with_ascii_ci(inner_bytes, b".pyc")
            || ends_with_ascii_ci(inner_bytes, b".pyo")
            || ends_with_ascii_ci(inner_bytes, b".so")
            || ends_with_ascii_ci(inner_bytes, b".pyd");
        if has_python_file_ext
            && !contains_ascii_ci(inner_bytes, b"site-packages")
            && !contains_ascii_ci(inner_bytes, b"dist-packages")
        {
            return true;
        }
    }
    false
}

fn ends_with_ascii_ci(haystack: &[u8], suffix_lower: &[u8]) -> bool {
    haystack.len() >= suffix_lower.len()
        && haystack[haystack.len() - suffix_lower.len()..].eq_ignore_ascii_case(suffix_lower)
}

fn finish_extracted_raw(raw_slice: &str, is_cannot_import: bool) -> Option<ExtractedRaw> {
    if raw_slice.starts_with('.') {
        return None;
    }
    let (raw, had_control_or_truncated) = sanitize_module_text(raw_slice);
    if raw.trim().is_empty() || raw.starts_with('.') {
        return None;
    }
    Some(ExtractedRaw {
        raw,
        had_control_or_truncated,
        is_cannot_import,
    })
}

fn sanitize_module_text(raw: &str) -> (String, bool) {
    let mut had_control_or_truncated = false;
    let mut out = String::with_capacity(raw.len().min(MAX_RAW_MODULE_BYTES));
    for ch in raw.chars() {
        if ch.is_control() {
            had_control_or_truncated = true;
            continue;
        }
        if out.len() + ch.len_utf8() > MAX_RAW_MODULE_BYTES {
            had_control_or_truncated = true;
            break;
        }
        out.push(ch);
    }
    (out, had_control_or_truncated)
}

fn is_valid_dotted_module_path(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_RAW_MODULE_BYTES {
        return false;
    }
    if bytes.first() == Some(&b'.') || bytes.last() == Some(&b'.') {
        return false;
    }
    let mut prev_dot = false;
    for &b in bytes {
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-') {
            prev_dot = false;
        } else {
            return false;
        }
    }
    true
}

fn strip_line_prefixes(mut line: &str) -> &str {
    let mut stripped_any = false;
    for _ in 0..MAX_PREFIX_STRIP_PASSES {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            return trimmed;
        }
        let Some(rest) = strip_single_prefix(trimmed, stripped_any) else {
            return trimmed;
        };
        if rest.len() >= trimmed.len() {
            return trimmed;
        }
        line = rest;
        stripped_any = true;
    }
    line.trim_start()
}

fn strip_single_prefix(s: &str, stripped_any: bool) -> Option<&str> {
    let bytes = s.as_bytes();
    let &first = bytes.first()?;

    if stripped_any
        && matches!(first, b'|' | b'-')
        && bytes.get(1).is_some_and(|&b| matches!(b, b' ' | b'\t'))
    {
        return Some(&s[1..]);
    }

    if first == b'['
        && let Some(rest) = strip_bracket_prefix(s)
    {
        return Some(rest);
    }

    if first == b'('
        && let Some(rest) = strip_ray_actor_prefix(s)
    {
        return Some(rest);
    }

    if matches!(first, b'r' | b'R')
        && let Some(rest) = strip_rank_word_prefix(s)
    {
        return Some(rest);
    }

    if first.is_ascii_digit() {
        if let Some(rest) = strip_timestamp_prefix(s) {
            return Some(rest);
        }
        if let Some(rest) = strip_numeric_rank_colon_prefix(s) {
            return Some(rest);
        }
    }

    if let Some(rest) = s.strip_prefix("E   ").or_else(|| s.strip_prefix("E\t")) {
        return Some(rest);
    }

    strip_severity_prefix(s)
}

fn strip_bracket_prefix(s: &str) -> Option<&str> {
    let close = s.find(']')?;
    let inner = &s[1..close];
    let inner_bytes = inner.as_bytes();
    let after_bracket = &s[close + 1..];

    if inner_bytes.len() >= 5 && starts_with_ascii_ci(inner_bytes, b"rank") {
        let mut idx = 4;
        if inner_bytes.get(idx) == Some(&b' ') {
            idx += 1;
        }
        let end = consume_ascii_digits(inner_bytes, idx);
        if end > idx && end == inner_bytes.len() {
            return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
        }
    }

    if !inner_bytes.is_empty() && inner_bytes.iter().all(u8::is_ascii_digit) {
        return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
    }

    let first_end = consume_ascii_digits(inner_bytes, 0);
    if first_end > 0 && inner_bytes.get(first_end) == Some(&b',') {
        let second_end = consume_ascii_digits(inner_bytes, first_end + 1);
        if second_end > first_end + 1 && second_end == inner_bytes.len() {
            let after_bytes = after_bracket.as_bytes();
            if starts_with_ascii_ci(after_bytes, b"<stderr>:")
                || starts_with_ascii_ci(after_bytes, b"<stdout>:")
            {
                return Some(&after_bracket[9..]);
            }
            return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
        }
    }

    if starts_with_ascii_ci(inner_bytes, b"worker") && inner_bytes.len() >= 7 {
        let sep = inner_bytes[6];
        if matches!(sep, b'-' | b' ' | b'_') {
            let end = consume_ascii_digits(inner_bytes, 7);
            if end > 7 && end == inner_bytes.len() {
                return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
            }
        }
    }

    if inner_bytes.eq_ignore_ascii_case(b"error")
        || inner_bytes.eq_ignore_ascii_case(b"critical")
        || inner_bytes.eq_ignore_ascii_case(b"fatal")
        || inner_bytes.eq_ignore_ascii_case(b"stderr")
        || inner_bytes.eq_ignore_ascii_case(b"stdout")
    {
        return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
    }

    if strip_timestamp_prefix(inner).is_some_and(|rem| rem.trim().is_empty()) {
        return Some(after_bracket.strip_prefix(':').unwrap_or(after_bracket));
    }

    None
}

fn strip_ray_actor_prefix(s: &str) -> Option<&str> {
    let limit = s.len().min(96);
    let prefix_window = floor_char_boundary(s, limit);
    let close = prefix_window.find(')')?;
    let inner = &s[1..close];
    let pid_pos = inner.find("pid=")?;
    let digits_start = pid_pos + 4;
    let digits_end = consume_ascii_digits(inner.as_bytes(), digits_start);
    if digits_end == digits_start || digits_end != inner.len() {
        return None;
    }
    let after = &s[close + 1..];
    Some(after.strip_prefix(':').unwrap_or(after))
}

fn floor_char_boundary(s: &str, mut index: usize) -> &str {
    if index >= s.len() {
        return s;
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    &s[..index]
}

fn strip_rank_word_prefix(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.len() < 6 || !starts_with_ascii_ci(bytes, b"rank") {
        return None;
    }
    let mut idx = 4;
    if bytes.get(idx) == Some(&b' ') {
        idx += 1;
    }
    let digits_end = consume_ascii_digits(bytes, idx);
    if digits_end > idx && bytes.get(digits_end) == Some(&b':') {
        return Some(&s[digits_end + 1..]);
    }
    None
}

fn strip_numeric_rank_colon_prefix(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let digits_end = consume_ascii_digits(bytes, 0);
    if digits_end == 0 || digits_end > 6 || bytes.get(digits_end) != Some(&b':') {
        return None;
    }
    let next = bytes.get(digits_end + 1).copied()?;
    if matches!(next, b' ' | b'\t' | b'[' | b'(') || next.is_ascii_alphabetic() {
        return Some(&s[digits_end + 1..]);
    }
    None
}

fn strip_timestamp_prefix(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut idx = if is_date_prefix(bytes) {
        let mut pos = 10;
        if pos + 9 <= bytes.len()
            && matches!(bytes[pos], b'T' | b't' | b' ')
            && is_time_prefix(&bytes[pos + 1..])
        {
            pos += 9;
            pos = consume_fractional_and_tz(bytes, pos);
        }
        pos
    } else if is_time_prefix(bytes) {
        consume_fractional_and_tz(bytes, 8)
    } else {
        return None;
    };

    if bytes.get(idx) == Some(&b':') {
        idx += 1;
    }
    if idx < bytes.len() && !matches!(bytes[idx], b' ' | b'\t' | b'|' | b'-' | b']') {
        return None;
    }
    Some(&s[idx..])
}

fn is_date_prefix(bytes: &[u8]) -> bool {
    bytes.len() >= 10
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
        && bytes[3].is_ascii_digit()
        && bytes[4] == b'-'
        && bytes[5].is_ascii_digit()
        && bytes[6].is_ascii_digit()
        && bytes[7] == b'-'
        && bytes[8].is_ascii_digit()
        && bytes[9].is_ascii_digit()
}

fn is_time_prefix(bytes: &[u8]) -> bool {
    bytes.len() >= 8
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2] == b':'
        && bytes[3].is_ascii_digit()
        && bytes[4].is_ascii_digit()
        && bytes[5] == b':'
        && bytes[6].is_ascii_digit()
        && bytes[7].is_ascii_digit()
}

fn consume_fractional_and_tz(bytes: &[u8], mut idx: usize) -> usize {
    if idx + 1 < bytes.len() && matches!(bytes[idx], b'.' | b',') && bytes[idx + 1].is_ascii_digit()
    {
        idx = consume_ascii_digits(bytes, idx + 1);
    }
    if idx < bytes.len() && matches!(bytes[idx], b'Z' | b'z') {
        return idx + 1;
    }
    if idx + 5 <= bytes.len()
        && matches!(bytes[idx], b'+' | b'-')
        && bytes[idx + 1].is_ascii_digit()
        && bytes[idx + 2].is_ascii_digit()
    {
        if idx + 6 <= bytes.len()
            && bytes[idx + 3] == b':'
            && bytes[idx + 4].is_ascii_digit()
            && bytes[idx + 5].is_ascii_digit()
        {
            return idx + 6;
        }
        if bytes[idx + 3].is_ascii_digit() && bytes[idx + 4].is_ascii_digit() {
            return idx + 5;
        }
    }
    idx
}

fn strip_severity_prefix(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    for label in [
        b"error".as_slice(),
        b"critical".as_slice(),
        b"fatal".as_slice(),
        b"stderr".as_slice(),
        b"stdout".as_slice(),
    ] {
        if !starts_with_ascii_ci(bytes, label) {
            continue;
        }
        let after_label = &s[label.len()..];
        if let Some(after_colon) = after_label.strip_prefix(':') {
            if let Some(after_logger) = strip_python_logger_name(after_colon) {
                return Some(after_logger);
            }
            return Some(after_colon);
        }
        if after_label.starts_with([' ', '\t']) {
            return Some(after_label);
        }
    }
    None
}

fn strip_python_logger_name(after_colon: &str) -> Option<&str> {
    if after_colon.starts_with([' ', '\t']) {
        return None;
    }
    let next_colon = after_colon.find(':')?;
    let logger = &after_colon[..next_colon];
    if logger.is_empty()
        || logger.len() > 64
        || logger == "ModuleNotFoundError"
        || logger == "ImportError"
        || logger == "builtins.ModuleNotFoundError"
        || logger == "builtins.ImportError"
    {
        return None;
    }
    if !logger
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return None;
    }
    Some(&after_colon[next_colon + 1..])
}

fn consume_ascii_digits(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::fmt::Write as _;

    use super::*;

    #[test]
    fn extracts_single_and_nested_modules_with_pypi_mapping() -> Result<(), Box<dyn Error>> {
        let log = concat!(
            "Traceback (most recent call last):\n",
            "  File \"/workspace/train.py\", line 4, in <module>\n",
            "    from sklearn.metrics.pairwise import cosine_similarity\n",
            "ModuleNotFoundError: No module named 'sklearn.metrics.pairwise'\n",
            "ModuleNotFoundError: No module named 'torch'\n",
            "ModuleNotFoundError: No module named 'flash_attn.ops.triton'\n"
        );

        let findings = extract_missing_modules(log);
        assert_eq!(findings.len(), 3);

        assert_eq!(
            findings[0],
            MissingModuleFinding {
                raw_module: "sklearn.metrics.pairwise".to_owned(),
                root_module: "sklearn".to_owned(),
                pypi_package: Some("scikit-learn".to_owned()),
                is_stdlib: false,
                safe_for_install: true,
            }
        );
        assert_eq!(
            findings[1],
            MissingModuleFinding {
                raw_module: "torch".to_owned(),
                root_module: "torch".to_owned(),
                pypi_package: Some("torch".to_owned()),
                is_stdlib: false,
                safe_for_install: true,
            }
        );
        assert_eq!(
            findings[2],
            MissingModuleFinding {
                raw_module: "flash_attn.ops.triton".to_owned(),
                root_module: "flash_attn".to_owned(),
                pypi_package: Some("flash_attn".to_owned()),
                is_stdlib: false,
                safe_for_install: true,
            }
        );
        Ok(())
    }

    #[test]
    fn handles_not_a_package_suffix_and_quote_variants() {
        let log = concat!(
            "ModuleNotFoundError: No module named 'sklearn.metrics'; 'sklearn' is not a package\n",
            "ModuleNotFoundError: No module named \"cv2.dnn\"\n",
            "ImportError: No module named yaml.loader; 'yaml' is not a package\n",
            "ImportError: No module named einops\n",
            "ImportError: No module named 'PIL.Image'\n",
            "ImportError: No module named \"bs4\"\n",
            "builtins.ModuleNotFoundError: No module named 'timm.models'\n"
        );

        let findings = extract_missing_modules(log);
        let summary: Vec<(&str, &str, Option<&str>, bool)> = findings
            .iter()
            .map(|f| {
                (
                    f.raw_module.as_str(),
                    f.root_module.as_str(),
                    f.pypi_package.as_deref(),
                    f.safe_for_install,
                )
            })
            .collect();

        assert_eq!(
            summary,
            vec![
                ("sklearn.metrics", "sklearn", Some("scikit-learn"), true),
                ("cv2.dnn", "cv2", Some("opencv-python"), true),
                ("yaml.loader", "yaml", Some("pyyaml"), true),
                ("einops", "einops", Some("einops"), true),
                ("PIL.Image", "PIL", Some("pillow"), true),
                ("bs4", "bs4", Some("beautifulsoup4"), true),
                ("timm.models", "timm", Some("timm"), true),
            ]
        );
    }

    #[test]
    fn maps_top_60_plus_ml_and_scientific_packages_deterministically() {
        let remapped = [
            ("cv2", "opencv-python"),
            ("sklearn", "scikit-learn"),
            ("PIL", "pillow"),
            ("yaml", "pyyaml"),
            ("bs4", "beautifulsoup4"),
            ("skimage", "scikit-image"),
            ("attr", "attrs"),
            ("dateutil", "python-dateutil"),
            ("dotenv", "python-dotenv"),
            ("Crypto", "pycryptodome"),
            ("git", "gitpython"),
            ("igraph", "python-igraph"),
            ("fitz", "pymupdf"),
            ("OpenSSL", "pyopenssl"),
            ("faiss", "faiss-cpu"),
            ("torch_geometric", "torch-geometric"),
            ("rouge_score", "rouge-score"),
            ("pytorch_lightning", "pytorch-lightning"),
            ("hydra", "hydra-core"),
            ("Bio", "biopython"),
            ("absl", "absl-py"),
            ("docx", "python-docx"),
            ("jwt", "pyjwt"),
            ("ml_collections", "ml-collections"),
            ("mpl_toolkits", "matplotlib"),
            ("pptx", "python-pptx"),
            ("serial", "pyserial"),
            ("umap", "umap-learn"),
            ("zmq", "pyzmq"),
        ];

        for (module, expected_pkg) in remapped {
            assert!(!is_python_stdlib_module(module), "stdlib overlap: {module}");
            assert_eq!(
                map_python_module_to_pypi(module).as_deref(),
                Some(expected_pkg),
                "remapping mismatch for {module}"
            );
            assert!(
                is_safe_pip_package_name(expected_pkg),
                "mapped pkg unsafe: {expected_pkg}"
            );
        }

        let canonical = [
            "lightning",
            "tensorboardX",
            "torch",
            "torchvision",
            "torchaudio",
            "transformers",
            "datasets",
            "accelerate",
            "einops",
            "timm",
            "tensorboard",
            "wandb",
            "h5py",
            "networkx",
            "matplotlib",
            "seaborn",
            "tqdm",
            "pytest",
            "scipy",
            "pandas",
            "numpy",
            "tiktoken",
            "sympy",
            "nltk",
            "sacrebleu",
            "sentencepiece",
            "protobuf",
            "safetensors",
            "peft",
            "trl",
            "bitsandbytes",
            "optuna",
            "omegaconf",
            "jax",
            "flax",
            "optax",
            "diffusers",
            "tokenizers",
            "evaluate",
            "deepspeed",
            "vllm",
            "ray",
            "mlflow",
            "dgl",
            "torchdiffeq",
            "lxml",
            "requests",
            "httpx",
            "aiohttp",
            "fastapi",
            "pydantic",
            "rich",
            "typer",
            "click",
            "psutil",
        ];

        assert!(remapped.len() + canonical.len() >= 60);
        for pkg in canonical {
            assert!(!is_python_stdlib_module(pkg), "stdlib overlap: {pkg}");
            assert_eq!(
                map_python_module_to_pypi(pkg).as_deref(),
                Some(pkg),
                "canonical mismatch for {pkg}"
            );
            assert!(is_safe_pip_package_name(pkg), "canonical pkg unsafe: {pkg}");
        }
    }

    #[test]
    fn excludes_python_stdlib_modules_from_pypi_mapping_and_install() {
        let stdlib_modules = [
            "os",
            "sys",
            "re",
            "json",
            "math",
            "time",
            "typing",
            "pathlib",
            "collections",
            "itertools",
            "functools",
            "subprocess",
            "multiprocessing",
            "threading",
            "asyncio",
            "unittest",
            "sqlite3",
            "urllib",
            "http",
            "email",
            "io",
            "csv",
            "logging",
            "argparse",
            "dataclasses",
            "enum",
            "abc",
            "copy",
            "shutil",
            "tempfile",
            "glob",
            "hashlib",
            "hmac",
            "base64",
            "struct",
            "ctypes",
            "socket",
            "ssl",
            "pickle",
            "gzip",
            "tarfile",
            "zipfile",
            "venv",
            "pip",
            "ensurepip",
            "tkinter",
            "builtins",
            "importlib",
            "inspect",
            "traceback",
            "warnings",
            "contextlib",
            "concurrent",
            "queue",
            "heapq",
            "bisect",
            "decimal",
            "fractions",
            "random",
            "statistics",
            "datetime",
            "calendar",
            "zoneinfo",
            "distutils",
            "tomllib",
            "cProfile",
            "profile",
            "xmlrpc",
            "wsgiref",
            "faulthandler",
            "tracemalloc",
            "resource",
            "posix",
            "nt",
            "msvcrt",
            "winreg",
            "winsound",
            "_thread",
        ];

        for module in stdlib_modules {
            assert!(
                is_python_stdlib_module(module),
                "expected stdlib match for {module}"
            );
            assert_eq!(
                map_python_module_to_pypi(module),
                None,
                "stdlib module must not map to PyPI: {module}"
            );
        }

        let log = concat!(
            "ModuleNotFoundError: No module named 'os'\n",
            "ModuleNotFoundError: No module named 'typing.Protocol'\n",
            "ModuleNotFoundError: No module named 'sqlite3'\n",
            "ModuleNotFoundError: No module named 'asyncio'\n",
            "ModuleNotFoundError: No module named 'tkinter'\n",
            "ImportError: No module named 'json'\n"
        );
        let findings = extract_missing_modules(log);
        assert_eq!(findings.len(), 6);
        for finding in &findings {
            assert!(finding.is_stdlib);
            assert_eq!(finding.pypi_package, None);
            assert!(!finding.safe_for_install);
        }
        assert_eq!(findings[1].raw_module, "typing.Protocol");
        assert_eq!(findings[1].root_module, "typing");
    }

    #[test]
    fn strips_ansi_escape_sequences_and_distributed_rank_log_prefixes() {
        let log = concat!(
            "\x1b[36m[rank0]:\x1b[0m \x1b[1;31mModuleNotFoundError\x1b[0m: No module named '\x1b[33mcv2\x1b[0m'\n",
            "\x1b]8;;https://example.com\x1b\\[0] ModuleNotFoundError: No module named 'hydra.core'\x1b]8;;\x1b\\\n",
            "0: ImportError: No module named 'yaml'\n",
            "[1,0]<stderr>:ModuleNotFoundError: No module named 'deepspeed'\n",
            "2026-12-30 10:00:01,234 ERROR: ModuleNotFoundError: No module named 'dateutil.parser'\n",
            "[2026-12-30T10:00:02.500Z] [ERROR] ImportError: No module named 'dotenv'\n",
            "ERROR:root:ModuleNotFoundError: No module named 'fitz'\n",
            "E   ModuleNotFoundError: No module named 'rouge_score'\n",
            "(TrainWorker pid=4821) ModuleNotFoundError: No module named 'faiss'\n",
            "Loading:  50%|█████     |\rModuleNotFoundError: No module named 'wandb'\n"
        );

        let findings = extract_missing_modules(log);
        let pairs: Vec<(&str, Option<&str>, bool)> = findings
            .iter()
            .map(|f| {
                (
                    f.root_module.as_str(),
                    f.pypi_package.as_deref(),
                    f.safe_for_install,
                )
            })
            .collect();

        assert_eq!(
            pairs,
            vec![
                ("cv2", Some("opencv-python"), true),
                ("hydra", Some("hydra-core"), true),
                ("yaml", Some("pyyaml"), true),
                ("deepspeed", Some("deepspeed"), true),
                ("dateutil", Some("python-dateutil"), true),
                ("dotenv", Some("python-dotenv"), true),
                ("fitz", Some("pymupdf"), true),
                ("rouge_score", Some("rouge-score"), true),
                ("faiss", Some("faiss-cpu"), true),
                ("wandb", Some("wandb"), true),
            ]
        );
    }

    #[test]
    fn rejects_relative_imports_and_handles_cannot_import_name_safely() {
        let ignored_log = concat!(
            "ModuleNotFoundError: No module named '.local_mod'\n",
            "ModuleNotFoundError: No module named '..parent_mod'\n",
            "ImportError: No module named '.utils.helper'\n",
            "ImportError: cannot import name 'Mapping' from 'collections' (/usr/lib/python3.11/collections/__init__.py)\n",
            "ImportError: cannot import name 'Protocol' from 'typing'\n",
            "ImportError: cannot import name 'helper' from '.local_mod' (/workspace/app/local_mod.py)\n",
            "ImportError: cannot import name 'Foo' from 'mystery_pkg' (unknown location)\n",
            "ImportError: cannot import name 'MyModel' from 'models' (/workspace/src/models.py)\n",
            "ImportError: cannot import name 'Trainer' from partially initialized module 'trainer' (most likely due to a circular import)\n"
        );
        assert!(extract_missing_modules(ignored_log).is_empty());

        let valid_cannot_import = concat!(
            "ImportError: cannot import name 'AdamW' from 'transformers' (/opt/venv/lib/python3.11/site-packages/transformers/__init__.py)\n",
            "ImportError: cannot import name 'pairwise_distances' from 'sklearn.metrics'\n"
        );
        let findings = extract_missing_modules(valid_cannot_import);
        assert_eq!(
            findings,
            vec![
                MissingModuleFinding {
                    raw_module: "transformers".to_owned(),
                    root_module: "transformers".to_owned(),
                    pypi_package: Some("transformers".to_owned()),
                    is_stdlib: false,
                    safe_for_install: false,
                },
                MissingModuleFinding {
                    raw_module: "sklearn.metrics".to_owned(),
                    root_module: "sklearn".to_owned(),
                    pypi_package: Some("scikit-learn".to_owned()),
                    is_stdlib: false,
                    safe_for_install: false,
                },
            ]
        );

        let upgraded_log = concat!(
            "ImportError: cannot import name 'AdamW' from 'transformers'\n",
            "ModuleNotFoundError: No module named 'cv2'\n",
            "ModuleNotFoundError: No module named 'transformers'\n"
        );
        let upgraded = extract_missing_modules(upgraded_log);
        assert_eq!(upgraded.len(), 2);
        assert_eq!(upgraded[0].root_module, "transformers");
        assert!(upgraded[0].safe_for_install);
        assert_eq!(upgraded[1].root_module, "cv2");
        assert!(upgraded[1].safe_for_install);
    }

    #[test]
    fn deduplicates_preserving_first_seen_order_and_caps_at_64_findings() {
        let dup_log = concat!(
            "ModuleNotFoundError: No module named 'sklearn.metrics'\n",
            "ModuleNotFoundError: No module named 'cv2'\n",
            "ModuleNotFoundError: No module named 'sklearn.preprocessing'\n",
            "ModuleNotFoundError: No module named 'PIL.Image'\n",
            "ModuleNotFoundError: No module named 'cv2.cuda'\n"
        );
        let deduped = extract_missing_modules(dup_log);
        assert_eq!(deduped.len(), 3);
        assert_eq!(deduped[0].raw_module, "sklearn.metrics");
        assert_eq!(deduped[0].root_module, "sklearn");
        assert_eq!(deduped[1].raw_module, "cv2");
        assert_eq!(deduped[2].raw_module, "PIL.Image");

        let mut many_log = String::new();
        for idx in 0..80 {
            let _ = writeln!(
                many_log,
                "ModuleNotFoundError: No module named 'custom_pkg_{idx}.sub'"
            );
        }
        let capped = extract_missing_modules(&many_log);
        assert_eq!(capped.len(), MAX_MISSING_MODULE_FINDINGS);
        assert_eq!(capped[0].root_module, "custom_pkg_0");
        assert_eq!(capped[63].root_module, "custom_pkg_63");
    }

    #[test]
    fn rejects_adversarial_pip_argv_url_path_and_control_char_injections() {
        let overlong = "a".repeat(65);
        let exact_max = "a".repeat(64);
        assert!(is_safe_pip_package_name(&exact_max));
        assert!(is_safe_pip_package_name("a"));
        assert!(is_safe_pip_package_name("scikit-learn"));
        assert!(is_safe_pip_package_name("zope.interface"));
        assert!(is_safe_pip_package_name("torch_geometric"));

        let adversarial_names = [
            "",
            "-e",
            "--extra-index-url",
            "--extra-index-url=https://evil.test/simple",
            "-r",
            "foo;rm -rf /",
            "../evil",
            "foo..bar",
            "http://evil/pkg.whl",
            "https://evil/pkg.whl",
            "git+https://evil/repo.git",
            ".hidden",
            "trailing.",
            "trailing-",
            "_leading",
            "trailing_",
            "bad name",
            "foo\x01bar",
            "foo\x00bar",
            "foo\x07bar",
            "foo\x1fbar",
            "foo\x7fbar",
            "foo\tbar",
            "foo\nbar",
            "foo\rbar",
            "pkg@https://evil.test",
            "pkg[extra]",
            "模块",
            overlong.as_str(),
        ];

        for bad in adversarial_names {
            assert!(
                !is_safe_pip_package_name(bad),
                "expected unsafe pip name: {bad:?}"
            );
            assert_eq!(
                map_python_module_to_pypi(bad),
                None,
                "expected None PyPI mapping for adversarial name: {bad:?}"
            );
        }

        let adversarial_log = format!(
            concat!(
                "ModuleNotFoundError: No module named '--extra-index-url'\n",
                "ModuleNotFoundError: No module named '-e'\n",
                "ModuleNotFoundError: No module named 'foo;rm -rf /'\n",
                "ImportError: No module named foo;rm -rf /\n",
                "ImportError: No module named foo;rm -rf / is not a package\n",
                "ModuleNotFoundError: No module named '../evil'\n",
                "ModuleNotFoundError: No module named 'foo..bar'\n",
                "ModuleNotFoundError: No module named 'http://evil/pkg.whl'\n",
                "ModuleNotFoundError: No module named '.hidden'\n",
                "ModuleNotFoundError: No module named 'trailing.'\n",
                "ModuleNotFoundError: No module named 'bad name'\n",
                "ModuleNotFoundError: No module named 'ctrl\x01inject'\n",
                "ModuleNotFoundError: No module named 'del\x7finject'\n",
                "ModuleNotFoundError: No module named '{overlong}'\n",
                "ModuleNotFoundError: No module named '模块'\n"
            ),
            overlong = overlong
        );

        let findings = extract_missing_modules(&adversarial_log);
        for finding in &findings {
            assert!(
                !finding.safe_for_install,
                "adversarial finding marked safe_for_install: {finding:?}"
            );
            assert_eq!(
                finding.pypi_package, None,
                "adversarial finding produced pypi_package: {finding:?}"
            );
            assert!(
                !finding.raw_module.chars().any(char::is_control),
                "control char leaked into raw_module: {finding:?}"
            );
            assert!(
                !finding.root_module.chars().any(char::is_control),
                "control char leaked into root_module: {finding:?}"
            );
        }
        assert!(
            !findings
                .iter()
                .any(|f| f.raw_module.starts_with('.') || f.root_module.starts_with('.'))
        );
    }

    #[test]
    fn ignores_non_missing_module_lines_and_preserves_serde_roundtrip() -> Result<(), Box<dyn Error>>
    {
        assert!(extract_missing_modules("").is_empty());
        let noise = concat!(
            "INFO: training step 10 loss=0.412\n",
            "    raise ModuleNotFoundError(\"No module named 'fake_pkg'\")\n",
            "    assert \"ImportError: No module named 'fake_pkg'\" in err\n",
            "ImportError: DLL load failed while importing _ssl: The specified module could not be found.\n",
            "ImportError: libGL.so.1: cannot open shared object file: No such file or directory\n",
            "ModuleNotFoundError: No module named ''\n",
            "ModuleNotFoundError: No module named '   '\n"
        );
        assert!(extract_missing_modules(noise).is_empty());

        let finding = MissingModuleFinding {
            raw_module: "torch_geometric.nn".to_owned(),
            root_module: "torch_geometric".to_owned(),
            pypi_package: Some("torch-geometric".to_owned()),
            is_stdlib: false,
            safe_for_install: true,
        };
        let json = serde_json::to_string(&finding)?;
        let decoded: MissingModuleFinding = serde_json::from_str(&json)?;
        assert_eq!(decoded, finding);
        Ok(())
    }
}
