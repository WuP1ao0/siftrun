use std::collections::BTreeMap;

use crate::constants::{MAX_HYPERPARAM_VALUE_BYTES, MAX_HYPERPARAMS_COUNT};
use crate::envelope::truncate_utf8_bytes;

const ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

const CRC32C_POLY_REFLECTED: u32 = 0x82f6_3b78;
const CRC32C_MASK_DELTA: u32 = 0xa282_ead8;
const VOLATILE_ENV_KEYS: [&str; 5] = ["PWD", "SHLVL", "_", "COLUMNS", "LINES"];

const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let mut crc = idx as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REFLECTED;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[idx] = crc;
        idx += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = build_crc32c_table();

#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut offset = 0usize;
        if self.buffer_len > 0 {
            let available = 64 - self.buffer_len;
            let take = available.min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            offset += take;
            if self.buffer_len == 64 {
                let block = self.buffer;
                compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }
        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            compress(&mut self.state, &block);
            offset += 64;
        }
        if offset < data.len() {
            let remaining = data.len() - offset;
            self.buffer[..remaining].copy_from_slice(&data[offset..]);
            self.buffer_len = remaining;
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            for byte in &mut self.buffer[self.buffer_len..64] {
                *byte = 0;
            }
            let block = self.buffer;
            compress(&mut self.state, &block);
            self.buffer_len = 0;
        }
        for byte in &mut self.buffer[self.buffer_len..56] {
            *byte = 0;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        compress(&mut self.state, &block);
        let mut digest = [0u8; 32];
        for (index, word) in self.state.iter().enumerate() {
            digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut output = String::with_capacity(64);
        for byte in digest {
            output.push(HEX_DIGITS[(byte >> 4) as usize] as char);
            output.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
        }
        output
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

pub fn masked_crc32c(data: &[u8]) -> u32 {
    crc32c(data)
        .rotate_right(15)
        .wrapping_add(CRC32C_MASK_DELTA)
}

fn is_volatile_env_key(key: &str) -> bool {
    VOLATILE_ENV_KEYS.contains(&key)
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn update_canonical_env(hasher: &mut Sha256, env: &BTreeMap<String, String>) {
    let filtered_count = env
        .keys()
        .filter(|key| !is_volatile_env_key(key.as_str()))
        .count();
    hasher.update(&(filtered_count as u64).to_be_bytes());
    for (key, value) in env {
        if is_volatile_env_key(key.as_str()) {
            continue;
        }
        update_len_prefixed(hasher, key.as_bytes());
        update_len_prefixed(hasher, value.as_bytes());
    }
}

pub fn canonical_env_fingerprint(env: &BTreeMap<String, String>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"siftrun.env.v1\0");
    update_canonical_env(&mut hasher, env);
    hasher.finalize_hex()
}

pub fn canonical_command_fingerprint(
    command: &[String],
    cwd_rel: &str,
    env: &BTreeMap<String, String>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"siftrun.command.v1\0");
    update_len_prefixed(&mut hasher, cwd_rel.as_bytes());
    hasher.update(&(command.len() as u64).to_be_bytes());
    for arg in command {
        update_len_prefixed(&mut hasher, arg.as_bytes());
    }
    update_canonical_env(&mut hasher, env);
    hasher.finalize_hex()
}

fn looks_like_negative_number(token: &str) -> bool {
    let Some(rest) = token.strip_prefix('-') else {
        return false;
    };
    let bytes = rest.as_bytes();
    let starts_numeric = match bytes.first() {
        Some(byte) if byte.is_ascii_digit() => true,
        Some(b'.') => bytes.get(1).is_some_and(u8::is_ascii_digit),
        _ => false,
    };
    starts_numeric && token.parse::<f64>().is_ok_and(f64::is_finite)
}

fn is_flag_token(token: &str) -> bool {
    if !token.starts_with('-') || token == "-" {
        return false;
    }
    !looks_like_negative_number(token)
}

fn is_valid_long_key(key: &str) -> bool {
    !key.is_empty()
        && !key.starts_with('-')
        && !key
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace() || ch == '=')
}

fn is_valid_short_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_alphabetic()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'-')
}

fn record_hyperparam(out: &mut BTreeMap<String, String>, key: &str, raw_value: &str) {
    if raw_value.chars().any(char::is_control) {
        return;
    }
    if !out.contains_key(key) && out.len() >= MAX_HYPERPARAMS_COUNT {
        return;
    }
    let capped = truncate_utf8_bytes(raw_value, MAX_HYPERPARAM_VALUE_BYTES);
    out.insert(key.to_owned(), capped);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PythonInvocationKind {
    Interpreter,
    PyLauncher,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PythonShortOption {
    Valueless,
    OptionWithInlineValue,
    OptionNeedsNextToken,
    TerminatorWithInlineValue,
    TerminatorNeedsNextToken,
    Unrecognized,
}

fn executable_basename(token: &str) -> &str {
    token
        .rsplit_once(['/', '\\'])
        .map_or(token, |(_, basename)| basename)
}

fn strip_exe_suffix(name: &str) -> &str {
    if name.len() >= 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".exe") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

fn classify_python_executable(token: &str) -> Option<PythonInvocationKind> {
    let stem = strip_exe_suffix(executable_basename(token));
    if stem.eq_ignore_ascii_case("py") {
        return Some(PythonInvocationKind::PyLauncher);
    }
    if stem.len() >= 6 && stem.as_bytes()[..6].eq_ignore_ascii_case(b"python") {
        let version_suffix = &stem[6..];
        if version_suffix.is_empty()
            || version_suffix.split('.').all(|segment| {
                !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit())
            })
        {
            return Some(PythonInvocationKind::Interpreter);
        }
    }
    None
}

fn is_env_assignment(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    let bytes = key.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
}

fn skip_env_wrapper(command: &[String], start: usize) -> Option<usize> {
    let token = command.get(start)?;
    if !strip_exe_suffix(executable_basename(token.as_str())).eq_ignore_ascii_case("env") {
        return None;
    }
    let mut idx = start + 1;
    while let Some(arg) = command.get(idx).map(String::as_str) {
        if arg == "--" {
            idx += 1;
            break;
        }
        if matches!(arg, "-i" | "-0" | "--ignore-environment" | "--null")
            || arg.starts_with("--unset=")
            || arg.starts_with("--chdir=")
            || (arg.starts_with("-u") && arg.len() > 2)
            || (arg.starts_with("-C") && arg.len() > 2)
            || is_env_assignment(arg)
        {
            idx += 1;
        } else if matches!(arg, "-u" | "-C" | "--unset" | "--chdir") {
            idx = (idx + 2).min(command.len());
        } else {
            break;
        }
    }
    while command
        .get(idx)
        .is_some_and(|arg| is_env_assignment(arg.as_str()))
    {
        idx += 1;
    }
    Some(idx)
}

fn skip_uv_run_wrapper(command: &[String], start: usize) -> Option<usize> {
    let exe = command.get(start)?;
    if !strip_exe_suffix(executable_basename(exe.as_str())).eq_ignore_ascii_case("uv") {
        return None;
    }
    if command.get(start + 1).map(String::as_str) != Some("run") {
        return None;
    }
    let mut idx = start + 2;
    while let Some(arg) = command.get(idx).map(String::as_str) {
        if arg == "--" {
            idx += 1;
            break;
        }
        if matches!(
            arg,
            "--no-sync"
                | "--frozen"
                | "--locked"
                | "--isolated"
                | "--offline"
                | "--quiet"
                | "-q"
                | "--verbose"
                | "-v"
                | "--no-project"
                | "--active"
                | "--no-active"
        ) || arg.starts_with("--python=")
            || arg.starts_with("--with=")
            || arg.starts_with("--directory=")
            || arg.starts_with("--project=")
            || arg.starts_with("--extra=")
            || arg.starts_with("--group=")
            || arg.starts_with("--env-file=")
        {
            idx += 1;
        } else if matches!(
            arg,
            "--python"
                | "-p"
                | "--with"
                | "--directory"
                | "--project"
                | "--extra"
                | "--group"
                | "--env-file"
        ) {
            idx = (idx + 2).min(command.len());
        } else {
            break;
        }
    }
    Some(idx)
}

fn find_python_invocation(command: &[String]) -> Option<(usize, PythonInvocationKind)> {
    let mut idx = 0usize;
    while command
        .get(idx)
        .is_some_and(|arg| is_env_assignment(arg.as_str()))
    {
        idx += 1;
    }
    if let Some(after_env) = skip_env_wrapper(command, idx) {
        idx = after_env;
    }
    if let Some(after_uv) = skip_uv_run_wrapper(command, idx) {
        idx = after_uv;
    }
    let exe = command.get(idx)?;
    let kind = classify_python_executable(exe.as_str())?;
    Some((idx + 1, kind))
}

fn is_python_valueless_short_flag(byte: u8) -> bool {
    matches!(
        byte,
        b'b' | b'B'
            | b'd'
            | b'E'
            | b'h'
            | b'i'
            | b'I'
            | b'O'
            | b'P'
            | b'q'
            | b'R'
            | b's'
            | b'S'
            | b'u'
            | b'v'
            | b'V'
            | b'x'
            | b'?'
    )
}

fn is_py_launcher_flag(token: &str) -> bool {
    if matches!(token, "--list" | "--list-paths" | "-0p") {
        return true;
    }
    let Some(rest) = token.strip_prefix('-') else {
        return false;
    };
    if let Some(tag) = rest.strip_prefix("V:") {
        return !tag.is_empty();
    }
    let (version, arch) = match rest.split_once('-') {
        Some((version, arch)) => (version, Some(arch)),
        None => (rest, None),
    };
    let version_core = version.strip_suffix('t').unwrap_or(version);
    let version_ok = !version_core.is_empty()
        && version_core.split('.').all(|segment| {
            !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit())
        });
    let arch_ok = arch.is_none_or(|suffix| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_alphanumeric())
    });
    version_ok && arch_ok
}

fn classify_python_short_option(rest: &str) -> PythonShortOption {
    let bytes = rest.as_bytes();
    if bytes.is_empty() {
        return PythonShortOption::Unrecognized;
    }
    for (pos, &byte) in bytes.iter().enumerate() {
        if is_python_valueless_short_flag(byte) {
            continue;
        }
        if matches!(byte, b'W' | b'X') {
            return if pos + 1 < bytes.len() {
                PythonShortOption::OptionWithInlineValue
            } else {
                PythonShortOption::OptionNeedsNextToken
            };
        }
        if matches!(byte, b'm' | b'c') {
            return if pos + 1 < bytes.len() {
                PythonShortOption::TerminatorWithInlineValue
            } else {
                PythonShortOption::TerminatorNeedsNextToken
            };
        }
        return PythonShortOption::Unrecognized;
    }
    PythonShortOption::Valueless
}

fn skip_python_interpreter_prefix(
    command: &[String],
    start: usize,
    kind: PythonInvocationKind,
) -> usize {
    let mut idx = start;
    while let Some(token) = command.get(idx).map(String::as_str) {
        if token == "-" || token == "--" || !token.starts_with('-') {
            return idx + 1;
        }
        if kind == PythonInvocationKind::PyLauncher && is_py_launcher_flag(token) {
            idx += 1;
            continue;
        }
        if let Some(long_rest) = token.strip_prefix("--") {
            if long_rest == "check-hash-based-pycs" {
                idx = (idx + 2).min(command.len());
                continue;
            }
            if long_rest.starts_with("check-hash-based-pycs=")
                || matches!(
                    long_rest,
                    "help" | "help-env" | "help-xoptions" | "help-all" | "version"
                )
            {
                idx += 1;
                continue;
            }
            return idx;
        }
        let Some(short_rest) = token.strip_prefix('-') else {
            return idx;
        };
        match classify_python_short_option(short_rest) {
            PythonShortOption::Valueless | PythonShortOption::OptionWithInlineValue => {
                idx += 1;
            }
            PythonShortOption::OptionNeedsNextToken => {
                idx = (idx + 2).min(command.len());
            }
            PythonShortOption::TerminatorWithInlineValue => {
                return idx + 1;
            }
            PythonShortOption::TerminatorNeedsNextToken => {
                return (idx + 2).min(command.len());
            }
            PythonShortOption::Unrecognized => {
                return idx;
            }
        }
    }
    idx
}

pub fn extract_hyperparams(command: &[String]) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();
    let mut idx = find_python_invocation(command).map_or(0, |(after_exe, kind)| {
        skip_python_interpreter_prefix(command, after_exe, kind)
    });
    while idx < command.len() {
        let token = command[idx].as_str();
        if let Some(rest) = token.strip_prefix("--") {
            if let Some((key, value)) = rest.split_once('=') {
                if is_valid_long_key(key) {
                    record_hyperparam(&mut params, key, value);
                }
                idx += 1;
            } else if is_valid_long_key(rest) {
                if let Some(next) = command.get(idx + 1)
                    && !is_flag_token(next.as_str())
                {
                    record_hyperparam(&mut params, rest, next.as_str());
                    idx += 2;
                } else {
                    idx += 1;
                }
            } else {
                idx += 1;
            }
        } else if let Some(rest) = token.strip_prefix('-')
            && !rest.is_empty()
            && !looks_like_negative_number(token)
        {
            if let Some((key, value)) = rest.split_once('=') {
                if is_valid_short_key(key) {
                    record_hyperparam(&mut params, key, value);
                }
                idx += 1;
            } else if is_valid_short_key(rest) {
                if let Some(next) = command.get(idx + 1)
                    && !is_flag_token(next.as_str())
                {
                    record_hyperparam(&mut params, rest, next.as_str());
                    idx += 2;
                } else {
                    idx += 1;
                }
            } else {
                idx += 1;
            }
        } else {
            idx += 1;
        }
    }
    params
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut schedule = [0u32; 64];
    for (index, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        schedule[index] = u32::from_be_bytes(*chunk);
    }
    for index in 16..64 {
        let w15 = schedule[index - 15];
        let w2 = schedule[index - 2];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        schedule[index] = schedule[index - 16]
            .wrapping_add(s0)
            .wrapping_add(schedule[index - 7])
            .wrapping_add(s1);
    }
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];
    for (round, constant) in ROUND_CONSTANTS.iter().enumerate() {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(*constant)
            .wrapping_add(schedule[round]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        Sha256, canonical_command_fingerprint, canonical_env_fingerprint, crc32c,
        extract_hyperparams, masked_crc32c, sha256_hex,
    };
    use crate::constants::{MAX_HYPERPARAM_VALUE_BYTES, MAX_HYPERPARAMS_COUNT};

    fn streaming_hex(data: &[u8], chunk_size: usize) -> String {
        let mut hasher = Sha256::new();
        for chunk in data.chunks(chunk_size) {
            hasher.update(chunk);
        }
        hasher.finalize_hex()
    }

    #[test]
    fn nist_vectors_match_expected_digests() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn block_padding_boundaries_match_and_stream_equivalently() {
        let cases: [(usize, &str); 4] = [
            (
                55,
                "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
            ),
            (
                56,
                "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
            ),
            (
                63,
                "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
            ),
            (
                64,
                "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
            ),
        ];
        for (len, expected) in cases {
            let data = vec![b'a'; len];
            assert_eq!(sha256_hex(&data), expected);
            for chunk_size in [1, 2, 3, 7, 13, 31, 32, 63, 64, 65] {
                assert_eq!(streaming_hex(&data, chunk_size), expected);
            }
            assert_eq!(streaming_hex(&data, len.max(1)), expected);
        }
    }

    #[test]
    fn additional_padding_boundaries_match_reference_digests() {
        let cases: [(usize, &str); 6] = [
            (
                57,
                "f13b2d724659eb3bf47f2dd6af1accc87b81f09f59f2b75e5c0bed6589dfe8c6",
            ),
            (
                65,
                "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0",
            ),
            (
                119,
                "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
            ),
            (
                120,
                "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c",
            ),
            (
                127,
                "c57e9278af78fa3cab38667bef4ce29d783787a2f731d4e12200270f0c32320a",
            ),
            (
                128,
                "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e",
            ),
        ];
        for (len, expected) in cases {
            let data = vec![b'a'; len];
            assert_eq!(sha256_hex(&data), expected);
            for chunk_size in [1, 2, 3, 7, 13, 31, 32, 63, 64, 65] {
                assert_eq!(streaming_hex(&data, chunk_size), expected);
            }
            assert_eq!(streaming_hex(&data, len.max(1)), expected);
        }
    }

    #[test]
    fn arbitrary_multi_chunk_splits_match_single_shot() {
        let data: Vec<u8> = (0..1024u32).map(|value| (value % 251) as u8).collect();
        let expected = sha256_hex(&data);
        for chunk_size in [1, 5, 17, 64, 127, 128, 129, 512, 1024, 2048] {
            assert_eq!(streaming_hex(&data, chunk_size), expected);
        }
        let mut hasher = Sha256::new();
        hasher.update(&data[..0]);
        hasher.update(&data[..1]);
        hasher.update(&data[1..63]);
        hasher.update(&data[63..64]);
        hasher.update(&data[64..]);
        assert_eq!(hasher.finalize_hex(), expected);
        assert_eq!(Sha256::default().finalize_hex(), sha256_hex(b""));
    }

    #[test]
    fn million_a_streaming_vector_matches_nist_digest() {
        let expected = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
        let payload = vec![b'a'; 1_000_000];
        assert_eq!(sha256_hex(&payload), expected);
        assert_eq!(streaming_hex(&payload, 1), expected);
        assert_eq!(streaming_hex(&payload, 4096), expected);
        let mut hasher = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            hasher.update(&chunk);
        }
        assert_eq!(hasher.finalize_hex(), expected);
    }

    #[test]
    fn crc32c_and_masked_crc32c_match_rfc3720_and_tfrecord_vectors() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(&[0xffu8; 32]), 0x62a8_ab43);

        let ascending: Vec<u8> = (0u8..32u8).collect();
        assert_eq!(crc32c(&ascending), 0x46dd_794e);

        let descending: Vec<u8> = (0u8..32u8).rev().collect();
        assert_eq!(crc32c(&descending), 0x113f_db5c);

        assert_eq!(masked_crc32c(b""), 0xa282_ead8);
        assert_eq!(masked_crc32c(b"123456789"), 0xc78a_b0e5);
        assert_eq!(masked_crc32c(&[0u8; 32]), 0x0fd7_fffa);
        assert_eq!(masked_crc32c(&[0xffu8; 32]), 0xf909_b029);
        assert_eq!(masked_crc32c(&ascending), 0x951f_7892);
        assert_eq!(masked_crc32c(&0u64.to_le_bytes()), 0x0798_0329);
        assert_eq!(masked_crc32c(&12u64.to_le_bytes()), 0x0afe_c8f4);
        assert_eq!(masked_crc32c(b"hello world!"), 0x5171_7e6e);
    }

    #[test]
    fn canonical_fingerprints_prevent_boundary_collisions_and_exclude_volatile_env() {
        let empty_env = BTreeMap::new();
        let cmd_a = vec!["a".to_owned(), "b c".to_owned()];
        let cmd_b = vec!["a b".to_owned(), "c".to_owned()];
        let fp_a = canonical_command_fingerprint(&cmd_a, ".", &empty_env);
        let fp_b = canonical_command_fingerprint(&cmd_b, ".", &empty_env);
        assert_eq!(fp_a.len(), 64);
        assert_eq!(fp_b.len(), 64);
        assert_ne!(fp_a, fp_b);

        let cmd_c = vec!["a".to_owned(), String::new()];
        let cmd_d = vec!["a".to_owned()];
        assert_ne!(
            canonical_command_fingerprint(&cmd_c, ".", &empty_env),
            canonical_command_fingerprint(&cmd_d, ".", &empty_env)
        );
        assert_ne!(
            canonical_command_fingerprint(&cmd_a, "dir1", &empty_env),
            canonical_command_fingerprint(&cmd_a, "dir2", &empty_env)
        );

        let mut env_base = BTreeMap::new();
        env_base.insert("SEED".to_owned(), "42".to_owned());
        env_base.insert("LR".to_owned(), "1e-3".to_owned());

        let mut env_with_volatile = env_base.clone();
        env_with_volatile.insert("PWD".to_owned(), "/tmp/work".to_owned());
        env_with_volatile.insert("SHLVL".to_owned(), "3".to_owned());
        env_with_volatile.insert("_".to_owned(), "/usr/bin/env".to_owned());
        env_with_volatile.insert("COLUMNS".to_owned(), "120".to_owned());
        env_with_volatile.insert("LINES".to_owned(), "40".to_owned());

        assert_eq!(
            canonical_env_fingerprint(&env_base),
            canonical_env_fingerprint(&env_with_volatile)
        );
        assert_eq!(
            canonical_command_fingerprint(&cmd_a, "runs", &env_base),
            canonical_command_fingerprint(&cmd_a, "runs", &env_with_volatile)
        );

        let mut env_only_volatile = BTreeMap::new();
        env_only_volatile.insert("PWD".to_owned(), "/work".to_owned());
        env_only_volatile.insert("SHLVL".to_owned(), "1".to_owned());
        assert_eq!(
            canonical_env_fingerprint(&empty_env),
            canonical_env_fingerprint(&env_only_volatile)
        );

        let mut env_split_1 = BTreeMap::new();
        env_split_1.insert("A".to_owned(), "B=C".to_owned());
        let mut env_split_2 = BTreeMap::new();
        env_split_2.insert("A=B".to_owned(), "C".to_owned());
        assert_ne!(
            canonical_env_fingerprint(&env_split_1),
            canonical_env_fingerprint(&env_split_2)
        );
    }

    #[test]
    fn extract_hyperparams_parses_flags_negative_numbers_and_skips_booleans() {
        let cmd: Vec<String> = [
            "python",
            "train.py",
            "--lr=1e-3",
            "--batch-size",
            "64",
            "-e",
            "20",
            "--amp",
            "--wd",
            "-1e-3",
            "--offset",
            "-0.5",
            "--delta",
            "-.25",
            "-k",
            "-42",
            "--verbose",
            "--=ignored",
            "--",
            "-",
            "--trailing-bool",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let extracted = extract_hyperparams(&cmd);
        assert_eq!(extracted.get("lr").map(String::as_str), Some("1e-3"));
        assert_eq!(extracted.get("batch-size").map(String::as_str), Some("64"));
        assert_eq!(extracted.get("e").map(String::as_str), Some("20"));
        assert_eq!(extracted.get("wd").map(String::as_str), Some("-1e-3"));
        assert_eq!(extracted.get("offset").map(String::as_str), Some("-0.5"));
        assert_eq!(extracted.get("delta").map(String::as_str), Some("-.25"));
        assert_eq!(extracted.get("k").map(String::as_str), Some("-42"));
        assert!(!extracted.contains_key("amp"));
        assert!(!extracted.contains_key("verbose"));
        assert!(!extracted.contains_key("trailing-bool"));
        assert!(!extracted.contains_key(""));
        assert_eq!(extracted.len(), 7);
    }

    #[test]
    fn extract_hyperparams_enforces_entry_cap_and_utf8_value_boundary() {
        let mut cmd = vec!["python".to_owned(), "train.py".to_owned()];
        for idx in 0..45usize {
            cmd.push(format!("--p{idx:02}=val_{idx}"));
        }
        let capped = extract_hyperparams(&cmd);
        assert_eq!(capped.len(), MAX_HYPERPARAMS_COUNT);
        assert!(capped.contains_key("p00"));
        assert!(capped.contains_key("p31"));
        assert!(!capped.contains_key("p32"));

        let long_cjk = "\u{6c49}".repeat(30);
        let utf8_cmd = vec![
            "python".to_owned(),
            "train.py".to_owned(),
            format!("--tag={long_cjk}"),
            "--ctrl".to_owned(),
            "bad\nval".to_owned(),
        ];
        let utf8_params = extract_hyperparams(&utf8_cmd);
        let tag = utf8_params.get("tag");
        assert!(tag.is_some());
        if let Some(value) = tag {
            assert!(value.len() <= MAX_HYPERPARAM_VALUE_BYTES);
            assert_eq!(value.chars().count(), MAX_HYPERPARAM_VALUE_BYTES / 3);
            assert!(value.chars().all(|ch| ch == '\u{6c49}'));
        }
        assert!(!utf8_params.contains_key("ctrl"));
    }

    fn cmd_vec(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    #[test]
    fn extract_hyperparams_skips_python_valueless_and_bundled_interpreter_flags() {
        let gpu_seed = extract_hyperparams(&cmd_vec(&[
            "python3",
            "-u",
            "run_gpu_seed.py",
            "--seed",
            "1",
            "--loss",
            "0.18",
        ]));
        assert_eq!(gpu_seed.get("seed").map(String::as_str), Some("1"));
        assert_eq!(gpu_seed.get("loss").map(String::as_str), Some("0.18"));
        assert!(!gpu_seed.contains_key("u"));
        assert_eq!(gpu_seed.len(), 2);

        let win_bundled = extract_hyperparams(&cmd_vec(&[
            r"C:\venv\Scripts\python.exe",
            "-uB",
            "train.py",
            "--lr",
            "3e-4",
            "-b",
            "64",
        ]));
        assert_eq!(win_bundled.get("lr").map(String::as_str), Some("3e-4"));
        assert_eq!(win_bundled.get("b").map(String::as_str), Some("64"));
        assert!(!win_bundled.contains_key("u"));
        assert!(!win_bundled.contains_key("uB"));
        assert_eq!(win_bundled.len(), 2);

        let posix_versioned = extract_hyperparams(&cmd_vec(&[
            "/usr/bin/python3.12",
            "-OO",
            "-u",
            "-s",
            "train.py",
            "--epochs",
            "5",
        ]));
        assert_eq!(posix_versioned.get("epochs").map(String::as_str), Some("5"));
        assert_eq!(posix_versioned.len(), 1);

        let all_valueless = extract_hyperparams(&cmd_vec(&[
            ".venv/bin/python",
            "-u",
            "-B",
            "-E",
            "-s",
            "-S",
            "-O",
            "-I",
            "-q",
            "-v",
            "-b",
            "-d",
            "-i",
            "-P",
            "-R",
            "-uO",
            "-bb",
            "-vv",
            "-Esu",
            "train.py",
            "--lr",
            "1e-4",
            "-u",
            "99",
        ]));
        assert_eq!(all_valueless.get("lr").map(String::as_str), Some("1e-4"));
        assert_eq!(all_valueless.get("u").map(String::as_str), Some("99"));
        assert_eq!(all_valueless.len(), 2);

        let upper_exe = extract_hyperparams(&cmd_vec(&[
            r"C:\Python310\PYTHON3.10.EXE",
            "-uB",
            "train.py",
            "--seed",
            "11",
        ]));
        assert_eq!(upper_exe.get("seed").map(String::as_str), Some("11"));
        assert_eq!(upper_exe.len(), 1);
    }

    #[test]
    fn extract_hyperparams_skips_python_module_code_and_value_options() {
        let mod_run = extract_hyperparams(&cmd_vec(&[
            "python",
            "-u",
            "-m",
            "pkg.train",
            "--epochs",
            "10",
        ]));
        assert_eq!(mod_run.get("epochs").map(String::as_str), Some("10"));
        assert!(!mod_run.contains_key("u"));
        assert!(!mod_run.contains_key("m"));
        assert_eq!(mod_run.len(), 1);

        let dist_run = extract_hyperparams(&cmd_vec(&[
            "python",
            "-u",
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            "2",
            "train.py",
            "--lr",
            "1e-3",
        ]));
        assert_eq!(
            dist_run.get("nproc_per_node").map(String::as_str),
            Some("2")
        );
        assert_eq!(dist_run.get("lr").map(String::as_str), Some("1e-3"));
        assert!(!dist_run.contains_key("u"));
        assert!(!dist_run.contains_key("m"));
        assert_eq!(dist_run.len(), 2);

        let mod_attached_and_bundled =
            extract_hyperparams(&cmd_vec(&["python3", "-um", "pkg.train", "--epochs", "12"]));
        assert_eq!(
            mod_attached_and_bundled.get("epochs").map(String::as_str),
            Some("12")
        );
        assert_eq!(mod_attached_and_bundled.len(), 1);

        let mod_inline =
            extract_hyperparams(&cmd_vec(&["python3", "-umpkg.train", "--epochs", "14"]));
        assert_eq!(mod_inline.get("epochs").map(String::as_str), Some("14"));
        assert_eq!(mod_inline.len(), 1);

        let value_opts = extract_hyperparams(&cmd_vec(&[
            "python",
            "-W",
            "ignore",
            "-X",
            "utf8",
            "--check-hash-based-pycs",
            "default",
            "train.py",
            "--seed",
            "2",
        ]));
        assert_eq!(value_opts.get("seed").map(String::as_str), Some("2"));
        assert!(!value_opts.contains_key("W"));
        assert!(!value_opts.contains_key("X"));
        assert!(!value_opts.contains_key("check-hash-based-pycs"));
        assert_eq!(value_opts.len(), 1);

        let inline_and_bundled_value_opts = extract_hyperparams(&cmd_vec(&[
            "python3.exe",
            "-Wignore",
            "-Xutf8",
            "-uWdefault",
            "-uXdev",
            "-uW",
            "always",
            "-uX",
            "tracemalloc=5",
            "--check-hash-based-pycs=always",
            "train.py",
            "--seed",
            "3",
        ]));
        assert_eq!(
            inline_and_bundled_value_opts
                .get("seed")
                .map(String::as_str),
            Some("3")
        );
        assert_eq!(inline_and_bundled_value_opts.len(), 1);

        let code_exec = extract_hyperparams(&cmd_vec(&[
            "python",
            "-u",
            "-c",
            "import sys",
            "--seed",
            "7",
        ]));
        assert_eq!(code_exec.get("seed").map(String::as_str), Some("7"));
        assert!(!code_exec.contains_key("u"));
        assert!(!code_exec.contains_key("c"));
        assert_eq!(code_exec.len(), 1);

        let code_bundled_and_inline =
            extract_hyperparams(&cmd_vec(&["python", "-uc", "print(1)", "--seed", "8"]));
        assert_eq!(
            code_bundled_and_inline.get("seed").map(String::as_str),
            Some("8")
        );
        assert_eq!(code_bundled_and_inline.len(), 1);

        let code_inline = extract_hyperparams(&cmd_vec(&["python", "-cprint(1)", "--seed", "9"]));
        assert_eq!(code_inline.get("seed").map(String::as_str), Some("9"));
        assert_eq!(code_inline.len(), 1);

        let stdin_and_dashdash =
            extract_hyperparams(&cmd_vec(&["python3", "-u", "-", "--seed", "4"]));
        assert_eq!(
            stdin_and_dashdash.get("seed").map(String::as_str),
            Some("4")
        );
        assert_eq!(stdin_and_dashdash.len(), 1);

        let after_double_dash = extract_hyperparams(&cmd_vec(&[
            "python3", "-u", "--", "train.py", "--seed", "6",
        ]));
        assert_eq!(after_double_dash.get("seed").map(String::as_str), Some("6"));
        assert_eq!(after_double_dash.len(), 1);
    }

    #[test]
    fn extract_hyperparams_handles_py_launcher_wrappers_and_non_python_edge_cases() {
        let py_launcher =
            extract_hyperparams(&cmd_vec(&["py", "-3.11", "-u", "train.py", "--lr", "1e-3"]));
        assert_eq!(py_launcher.get("lr").map(String::as_str), Some("1e-3"));
        assert_eq!(py_launcher.len(), 1);

        let py_exe_arch = extract_hyperparams(&cmd_vec(&[
            r"C:\Windows\py.exe",
            "-3.12-64",
            "-uB",
            "-m",
            "pkg.train",
            "--epochs",
            "4",
        ]));
        assert_eq!(py_exe_arch.get("epochs").map(String::as_str), Some("4"));
        assert_eq!(py_exe_arch.len(), 1);

        let env_wrapped = extract_hyperparams(&cmd_vec(&[
            "/usr/bin/env",
            "-u",
            "PYTHONPATH",
            "CUDA_VISIBLE_DEVICES=0",
            "python3",
            "-u",
            "run_gpu_seed.py",
            "--seed",
            "1",
        ]));
        assert_eq!(env_wrapped.get("seed").map(String::as_str), Some("1"));
        assert_eq!(env_wrapped.len(), 1);

        let inline_env_and_uv = extract_hyperparams(&cmd_vec(&[
            "CUDA_VISIBLE_DEVICES=0",
            "uv",
            "run",
            "--no-sync",
            "--with",
            "torch",
            "python3",
            "-u",
            "train.py",
            "--lr",
            "2e-4",
        ]));
        assert_eq!(
            inline_env_and_uv.get("lr").map(String::as_str),
            Some("2e-4")
        );
        assert_eq!(inline_env_and_uv.len(), 1);

        let non_python = extract_hyperparams(&cmd_vec(&["mybin", "-u", "42", "--seed", "1"]));
        assert_eq!(non_python.get("u").map(String::as_str), Some("42"));
        assert_eq!(non_python.get("seed").map(String::as_str), Some("1"));
        assert_eq!(non_python.len(), 2);

        let pythonic = extract_hyperparams(&cmd_vec(&["pythonic", "-u", "42"]));
        assert_eq!(pythonic.get("u").map(String::as_str), Some("42"));
        assert_eq!(pythonic.len(), 1);

        let mypython = extract_hyperparams(&cmd_vec(&["mypython", "-u", "42"]));
        assert_eq!(mypython.get("u").map(String::as_str), Some("42"));
        assert_eq!(mypython.len(), 1);

        let python_config = extract_hyperparams(&cmd_vec(&["python3-config", "-u", "42"]));
        assert_eq!(python_config.get("u").map(String::as_str), Some("42"));
        assert_eq!(python_config.len(), 1);

        let python_trailing_dot = extract_hyperparams(&cmd_vec(&["python3.", "-u", "42"]));
        assert_eq!(python_trailing_dot.get("u").map(String::as_str), Some("42"));
        assert_eq!(python_trailing_dot.len(), 1);

        assert!(extract_hyperparams(&cmd_vec(&[])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "-u"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "-W"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "-X"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "-m"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "-c"])).is_empty());
        assert!(extract_hyperparams(&cmd_vec(&["python3", "--check-hash-based-pycs"])).is_empty());
    }
}
