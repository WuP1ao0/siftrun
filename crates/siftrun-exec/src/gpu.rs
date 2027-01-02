use std::ffi::OsString;
use std::io::{ErrorKind, Read};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use siftrun_core::{
    CoreError, GpuDevice, GpuInventory, GpuProbe, MAX_GPU_PROBE_BYTES, MAX_REASON_LEN,
    truncate_utf8_bytes,
};

pub const DEFAULT_GPU_PROBE_TIMEOUT_MS: u64 = 3_000;
pub const MAX_GPU_PROBE_STDERR_BYTES: usize = 4_096;
pub const NVIDIA_SMI_SOURCE: &str = "nvidia-smi";
pub const ROCM_SMI_SOURCE: &str = "rocm-smi";
pub const NO_GPU_SOURCE: &str = "none";

pub const NVIDIA_SMI_QUERY_ARGS: [&str; 2] = [
    "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu",
    "--format=csv,noheader,nounits",
];

pub const ROCM_SMI_QUERY_ARGS: [&str; 5] = [
    "--showid",
    "--showmeminfo",
    "vram",
    "--showuniqueid",
    "--csv",
];

const BYTES_PER_MIB: u64 = 1024 * 1024;
const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(10);
const MAX_STDERR_SNIPPET_BYTES: usize = 96;
const MAX_GPU_PROBE_TIMEOUT_SECS: u64 = 3_600;
const STDERR_DRAIN_SCRATCH_BYTES: usize = 4_096;
const MAX_GPU_PROBE_STDOUT_READ_BYTES: u64 = (MAX_GPU_PROBE_BYTES as u64) + 1;
const MAX_GPU_PROBE_STDERR_READ_BYTES: u64 = MAX_GPU_PROBE_STDERR_BYTES as u64;

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeCommand {
    pub program: OsString,
    pub prefix_args: Vec<OsString>,
}

impl ProbeCommand {
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            prefix_args: Vec::new(),
        }
    }

    pub fn with_prefix_args<I, S>(program: impl Into<OsString>, prefix_args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        Self {
            program: program.into(),
            prefix_args: prefix_args.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandGpuProbe {
    nvidia_cmd: ProbeCommand,
    rocm_cmd: ProbeCommand,
    timeout: Duration,
}

impl Default for CommandGpuProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandGpuProbe {
    pub fn new() -> Self {
        Self {
            nvidia_cmd: ProbeCommand::new(NVIDIA_SMI_SOURCE),
            rocm_cmd: ProbeCommand::new(ROCM_SMI_SOURCE),
            timeout: Duration::from_millis(DEFAULT_GPU_PROBE_TIMEOUT_MS),
        }
    }

    pub fn with_commands(
        nvidia_cmd: ProbeCommand,
        rocm_cmd: ProbeCommand,
        timeout: Duration,
    ) -> Self {
        Self {
            nvidia_cmd,
            rocm_cmd,
            timeout,
        }
    }

    pub fn nvidia_command(&self) -> &ProbeCommand {
        &self.nvidia_cmd
    }

    pub fn rocm_command(&self) -> &ProbeCommand {
        &self.rocm_cmd
    }

    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    fn probe_source(
        &self,
        source: &str,
        command: &ProbeCommand,
        args: &[&str],
        parser: fn(&str) -> Result<Vec<GpuDevice>, String>,
    ) -> Result<GpuInventory, String> {
        let stdout_bytes = run_bounded_probe_command(source, command, args, self.timeout)?;
        let stdout_text = String::from_utf8_lossy(&stdout_bytes);
        let devices = parser(&stdout_text).map_err(|err| format!("{source}: {err}"))?;
        if devices.is_empty() {
            return Err(format!("{source}: no GPU devices parsed"));
        }
        Ok(GpuInventory {
            devices,
            source: source.to_owned(),
            probe_error: None,
        })
    }
}

impl GpuProbe for CommandGpuProbe {
    fn probe(&self) -> Result<GpuInventory, CoreError> {
        let nvidia_err = match self.probe_source(
            NVIDIA_SMI_SOURCE,
            &self.nvidia_cmd,
            &NVIDIA_SMI_QUERY_ARGS,
            parse_nvidia_smi_csv,
        ) {
            Ok(inventory) => return Ok(inventory),
            Err(err) => err,
        };

        let rocm_err = match self.probe_source(
            ROCM_SMI_SOURCE,
            &self.rocm_cmd,
            &ROCM_SMI_QUERY_ARGS,
            parse_rocm_smi_csv,
        ) {
            Ok(inventory) => return Ok(inventory),
            Err(err) => err,
        };

        let combined = format!("{nvidia_err}; {rocm_err}");
        let bounded_reason = truncate_utf8_bytes(&combined, MAX_REASON_LEN);
        Ok(GpuInventory::unavailable(NO_GPU_SOURCE, bounded_reason))
    }
}

enum PipeReadEvent {
    Stdout(Vec<u8>),
    Stderr(Vec<u8>),
}

fn read_bounded_pipe<R: Read>(mut pipe: R, limit: u64) -> Vec<u8> {
    let mut buffer = Vec::new();
    let mut bounded = pipe.by_ref().take(limit);
    let _ = bounded.read_to_end(&mut buffer);
    buffer
}

fn read_bounded_and_drain_pipe<R: Read>(mut pipe: R, limit: u64) -> Vec<u8> {
    let mut buffer = Vec::new();
    let mut bounded = pipe.by_ref().take(limit);
    let _ = bounded.read_to_end(&mut buffer);
    let mut scratch = [0u8; STDERR_DRAIN_SCRATCH_BYTES];
    loop {
        match pipe.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    buffer
}

fn compute_probe_deadline(now: Instant, timeout: Duration) -> Instant {
    let clamped = timeout.min(Duration::from_secs(MAX_GPU_PROBE_TIMEOUT_SECS));
    now.checked_add(clamped)
        .or_else(|| now.checked_add(Duration::from_millis(DEFAULT_GPU_PROBE_TIMEOUT_MS)))
        .unwrap_or(now)
}

fn kill_and_reap(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn sanitize_stderr_snippet(stderr_bytes: &[u8]) -> Option<String> {
    if stderr_bytes.is_empty() {
        return None;
    }
    let raw = String::from_utf8_lossy(stderr_bytes);
    let cleaned: String = raw
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let compact = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() {
        return None;
    }
    Some(truncate_utf8_bytes(&compact, MAX_STDERR_SNIPPET_BYTES))
}

fn format_nonzero_exit(source: &str, status: ExitStatus, stderr_bytes: &[u8]) -> String {
    let status_desc = match status.code() {
        Some(code) => format!("exit code {code}"),
        None => "terminated by signal".to_owned(),
    };
    match sanitize_stderr_snippet(stderr_bytes) {
        Some(snippet) => format!("{source} failed ({status_desc}: {snippet})"),
        None => format!("{source} failed ({status_desc})"),
    }
}

fn run_bounded_probe_command(
    source: &str,
    probe_cmd: &ProbeCommand,
    probe_args: &[&str],
    timeout: Duration,
) -> Result<Vec<u8>, String> {
    #[cfg(windows)]
    use std::os::windows::process::CommandExt as _;

    if probe_cmd.program.is_empty() {
        return Err(format!("{source} command is empty"));
    }

    let mut cmd = Command::new(&probe_cmd.program);
    cmd.args(&probe_cmd.prefix_args);
    cmd.args(probe_args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            format!("{source} not found")
        } else {
            format!("{source} spawn failed: {}", err.kind())
        }
    })?;

    let Some(stdout_pipe) = child.stdout.take() else {
        kill_and_reap(&mut child);
        return Err(format!("{source} stdout pipe unavailable"));
    };
    let Some(stderr_pipe) = child.stderr.take() else {
        kill_and_reap(&mut child);
        return Err(format!("{source} stderr pipe unavailable"));
    };

    let (tx, rx) = mpsc::channel::<PipeReadEvent>();
    let stdout_tx = tx.clone();
    if let Err(err) = std::thread::Builder::new()
        .name("siftrun-gpu-stdout".to_owned())
        .spawn(move || {
            let bytes = read_bounded_pipe(stdout_pipe, MAX_GPU_PROBE_STDOUT_READ_BYTES);
            let _ = stdout_tx.send(PipeReadEvent::Stdout(bytes));
        })
    {
        kill_and_reap(&mut child);
        return Err(format!("{source} stdout reader failed: {}", err.kind()));
    }

    if let Err(err) = std::thread::Builder::new()
        .name("siftrun-gpu-stderr".to_owned())
        .spawn(move || {
            let bytes = read_bounded_and_drain_pipe(stderr_pipe, MAX_GPU_PROBE_STDERR_READ_BYTES);
            let _ = tx.send(PipeReadEvent::Stderr(bytes));
        })
    {
        kill_and_reap(&mut child);
        return Err(format!("{source} stderr reader failed: {}", err.kind()));
    }

    let deadline = compute_probe_deadline(Instant::now(), timeout);
    let mut exit_status: Option<ExitStatus> = None;
    let mut stdout_bytes: Option<Vec<u8>> = None;
    let mut stderr_bytes: Option<Vec<u8>> = None;

    loop {
        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => exit_status = Some(status),
                Ok(None) => {}
                Err(err) => {
                    kill_and_reap(&mut child);
                    return Err(format!("{source} wait failed: {}", err.kind()));
                }
            }
        }

        if let Some(bytes) = stdout_bytes.as_ref()
            && bytes.len() > MAX_GPU_PROBE_BYTES
        {
            if exit_status.is_none() {
                kill_and_reap(&mut child);
            }
            return Err(format!(
                "{source} output exceeded {MAX_GPU_PROBE_BYTES}-byte limit"
            ));
        }

        if exit_status.is_some() && stdout_bytes.is_some() && stderr_bytes.is_some() {
            break;
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            if exit_status.is_none() {
                kill_and_reap(&mut child);
            }
            return Err(format!(
                "{source} timed out after {}ms",
                timeout.as_millis()
            ));
        }

        let wait = if exit_status.is_some() {
            remaining
        } else {
            remaining.min(PROBE_POLL_INTERVAL)
        };

        if stdout_bytes.is_some() && stderr_bytes.is_some() {
            std::thread::sleep(wait);
        } else {
            match rx.recv_timeout(wait) {
                Ok(PipeReadEvent::Stdout(bytes)) => {
                    stdout_bytes = Some(bytes);
                }
                Ok(PipeReadEvent::Stderr(bytes)) => {
                    stderr_bytes = Some(bytes);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if stdout_bytes.is_none() {
                        stdout_bytes = Some(Vec::new());
                    }
                    if stderr_bytes.is_none() {
                        stderr_bytes = Some(Vec::new());
                    }
                }
            }
        }
    }

    let status = match exit_status {
        Some(status) => status,
        None => return Err(format!("{source} exit status unavailable")),
    };
    let stdout = stdout_bytes.unwrap_or_default();
    let stderr = stderr_bytes.unwrap_or_default();

    if stdout.len() > MAX_GPU_PROBE_BYTES {
        return Err(format!(
            "{source} output exceeded {MAX_GPU_PROBE_BYTES}-byte limit"
        ));
    }

    if !status.success() {
        return Err(format_nonzero_exit(source, status, &stderr));
    }

    Ok(stdout)
}

fn strip_matching_quotes(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].trim()
    } else {
        trimmed
    }
}

fn is_na_token(raw: &str) -> bool {
    let normalized = strip_matching_quotes(raw).to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "" | "n/a"
            | "[n/a]"
            | "na"
            | "[not supported]"
            | "not supported"
            | "[unknown error]"
            | "unknown"
            | "none"
    )
}

fn parse_optional_u32_field(raw: &str) -> Result<Option<u32>, ()> {
    if is_na_token(raw) {
        return Ok(None);
    }
    let cleaned = strip_matching_quotes(raw);
    cleaned.parse::<u32>().map(Some).map_err(|_| ())
}

fn parse_optional_rocm_u32_field(raw: &str) -> Result<Option<u32>, ()> {
    if is_na_token(raw) {
        return Ok(None);
    }
    let cleaned = strip_matching_quotes(raw).trim_end_matches('%').trim();
    if let Ok(value) = cleaned.parse::<u32>() {
        return Ok(Some(value));
    }
    if let Some((whole, frac)) = cleaned.split_once('.')
        && !whole.is_empty()
        && !frac.is_empty()
        && whole.bytes().all(|b| b.is_ascii_digit())
        && frac.bytes().all(|b| b.is_ascii_digit())
    {
        return whole.parse::<u32>().map(Some).map_err(|_| ());
    }
    Err(())
}

fn parse_nvidia_smi_line(line: &str) -> Option<GpuDevice> {
    let parts: Vec<&str> = line.split(',').collect();
    if parts.len() < 7 {
        return None;
    }
    let len = parts.len();
    let index = strip_matching_quotes(parts[0]).parse::<u32>().ok()?;
    let uuid_raw = strip_matching_quotes(parts[1]);
    if uuid_raw.is_empty() || is_na_token(uuid_raw) {
        return None;
    }
    let joined_name = parts[2..len - 4].join(",");
    let name = strip_matching_quotes(&joined_name);
    if name.is_empty() {
        return None;
    }
    let vram_total_mb = strip_matching_quotes(parts[len - 4]).parse::<u64>().ok()?;
    let vram_used_mb = strip_matching_quotes(parts[len - 3]).parse::<u64>().ok()?;
    let utilization_pct = parse_optional_u32_field(parts[len - 2]).ok()?;
    let temperature_c = parse_optional_u32_field(parts[len - 1]).ok()?;

    Some(GpuDevice {
        index,
        uuid: uuid_raw.to_owned(),
        name: name.to_owned(),
        vram_total_mb,
        vram_free_mb: vram_total_mb.saturating_sub(vram_used_mb),
        utilization_pct,
        temperature_c,
    })
}

pub fn parse_nvidia_smi_csv(raw: &str) -> Result<Vec<GpuDevice>, String> {
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut saw_non_empty = false;
    let mut devices = Vec::new();

    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        saw_non_empty = true;
        if let Some(device) = parse_nvidia_smi_line(line) {
            devices.push(device);
        }
    }

    if !saw_non_empty {
        return Err("empty nvidia-smi output".to_owned());
    }
    if devices.is_empty() {
        return Err("no valid GPU entries in nvidia-smi output".to_owned());
    }

    devices.sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.uuid.cmp(&b.uuid)));
    Ok(devices)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RocmMemoryUnit {
    Bytes,
    Kib,
    Mib,
    Gib,
}

impl RocmMemoryUnit {
    fn from_header(header_lower: &str) -> Self {
        if header_lower.contains("(gib)") || header_lower.contains("(gb)") {
            Self::Gib
        } else if header_lower.contains("(mib)") || header_lower.contains("(mb)") {
            Self::Mib
        } else if header_lower.contains("(kib)") || header_lower.contains("(kb)") {
            Self::Kib
        } else {
            Self::Bytes
        }
    }

    fn to_mib(self, raw_value: u64) -> u64 {
        match self {
            Self::Bytes => raw_value / BYTES_PER_MIB,
            Self::Kib => raw_value / 1024,
            Self::Mib => raw_value,
            Self::Gib => raw_value.saturating_mul(1024),
        }
    }
}

struct RocmHeaderLayout {
    device_col: usize,
    vram_total_col: usize,
    vram_total_unit: RocmMemoryUnit,
    vram_used_col: Option<usize>,
    vram_used_unit: RocmMemoryUnit,
    unique_id_col: Option<usize>,
    gpu_id_col: Option<usize>,
    name_col: Option<usize>,
    util_col: Option<usize>,
    temp_col: Option<usize>,
}

fn split_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' && current.trim().is_empty() {
            current.clear();
            in_quotes = true;
        } else if ch == ',' {
            fields.push(current.trim().to_owned());
            current.clear();
        } else {
            current.push(ch);
        }
    }

    fields.push(current.trim().to_owned());
    fields
}

fn detect_rocm_header(fields: &[String]) -> Option<RocmHeaderLayout> {
    let mut device_col = None;
    let mut vram_total_col = None;
    let mut vram_total_unit = RocmMemoryUnit::Bytes;
    let mut vram_used_col = None;
    let mut vram_used_unit = RocmMemoryUnit::Bytes;
    let mut unique_id_col = None;
    let mut gpu_id_col = None;
    let mut name_col = None;
    let mut util_col = None;
    let mut temp_col = None;

    for (idx, field) in fields.iter().enumerate() {
        let lower = field.trim().to_ascii_lowercase();
        if lower == "device" && device_col.is_none() {
            device_col = Some(idx);
        } else if lower.contains("vram") && lower.contains("used") && vram_used_col.is_none() {
            vram_used_col = Some(idx);
            vram_used_unit = RocmMemoryUnit::from_header(&lower);
        } else if lower.contains("vram") && lower.contains("total") && vram_total_col.is_none() {
            vram_total_col = Some(idx);
            vram_total_unit = RocmMemoryUnit::from_header(&lower);
        } else if (lower == "unique id" || lower == "unique_id" || lower.contains("unique id"))
            && unique_id_col.is_none()
        {
            unique_id_col = Some(idx);
        } else if (lower == "gpu id" || lower == "gpu_id") && gpu_id_col.is_none() {
            gpu_id_col = Some(idx);
        } else if (lower == "card model"
            || lower == "card series"
            || lower == "device name"
            || lower == "product name"
            || lower == "market name")
            && name_col.is_none()
        {
            name_col = Some(idx);
        } else if lower.contains("gpu use") && util_col.is_none() {
            util_col = Some(idx);
        } else if lower.contains("temperature") && temp_col.is_none() {
            temp_col = Some(idx);
        }
    }

    Some(RocmHeaderLayout {
        device_col: device_col?,
        vram_total_col: vram_total_col?,
        vram_total_unit,
        vram_used_col,
        vram_used_unit,
        unique_id_col,
        gpu_id_col,
        name_col,
        util_col,
        temp_col,
    })
}

fn parse_rocm_device_index(raw: &str) -> Option<u32> {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("card") {
        return rest.parse::<u32>().ok();
    }
    if let Some(rest) = lower.strip_prefix("gpu[") {
        return rest.strip_suffix(']')?.parse::<u32>().ok();
    }
    if let Some(rest) = lower.strip_prefix("gpu") {
        return rest.parse::<u32>().ok();
    }
    lower.parse::<u32>().ok()
}

fn parse_rocm_smi_row(fields: &[String], layout: &RocmHeaderLayout) -> Option<GpuDevice> {
    let device_cell = fields.get(layout.device_col)?;
    let index = parse_rocm_device_index(device_cell)?;

    let total_raw = fields.get(layout.vram_total_col)?.trim();
    let total_units = total_raw.parse::<u64>().ok()?;
    let vram_total_mb = layout.vram_total_unit.to_mib(total_units);

    let vram_used_mb = match layout.vram_used_col {
        Some(col) => match fields.get(col) {
            Some(cell) if !is_na_token(cell) => {
                let used_units = cell.trim().parse::<u64>().ok()?;
                layout.vram_used_unit.to_mib(used_units)
            }
            _ => 0,
        },
        None => 0,
    };

    let uuid = layout
        .unique_id_col
        .and_then(|col| fields.get(col))
        .map(|val| val.trim())
        .filter(|val| !val.is_empty() && !is_na_token(val))
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("rocm-{index}"));

    let name = layout
        .name_col
        .and_then(|col| fields.get(col))
        .map(|val| val.trim())
        .filter(|val| !val.is_empty() && !is_na_token(val))
        .or_else(|| {
            layout
                .gpu_id_col
                .and_then(|col| fields.get(col))
                .map(|val| val.trim())
                .filter(|val| !val.is_empty() && !is_na_token(val))
        })
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "AMD ROCm GPU".to_owned());

    let utilization_pct = match layout.util_col.and_then(|col| fields.get(col)) {
        Some(cell) => parse_optional_rocm_u32_field(cell).ok()?,
        None => None,
    };

    let temperature_c = match layout.temp_col.and_then(|col| fields.get(col)) {
        Some(cell) => parse_optional_rocm_u32_field(cell).ok()?,
        None => None,
    };

    Some(GpuDevice {
        index,
        uuid,
        name,
        vram_total_mb,
        vram_free_mb: vram_total_mb.saturating_sub(vram_used_mb),
        utilization_pct,
        temperature_c,
    })
}

pub fn parse_rocm_smi_csv(raw: &str) -> Result<Vec<GpuDevice>, String> {
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut saw_non_empty = false;
    let mut layout: Option<RocmHeaderLayout> = None;
    let mut devices = Vec::new();

    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        saw_non_empty = true;
        let fields = split_csv_fields(line);
        let Some(active_layout) = layout.as_ref() else {
            if let Some(detected) = detect_rocm_header(&fields) {
                layout = Some(detected);
            }
            continue;
        };
        if let Some(device) = parse_rocm_smi_row(&fields, active_layout) {
            devices.push(device);
        }
    }

    if !saw_non_empty {
        return Err("empty rocm-smi output".to_owned());
    }
    if layout.is_none() {
        return Err("rocm-smi CSV header not found".to_owned());
    }
    if devices.is_empty() {
        return Err("no valid GPU entries in rocm-smi output".to_owned());
    }

    devices.sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.uuid.cmp(&b.uuid)));
    Ok(devices)
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::time::{Duration, Instant};

    use siftrun_core::GpuDevice;

    use super::{
        CommandGpuProbe, DEFAULT_GPU_PROBE_TIMEOUT_MS, MAX_STDERR_SNIPPET_BYTES, NVIDIA_SMI_SOURCE,
        ProbeCommand, ROCM_SMI_SOURCE, compute_probe_deadline, parse_nvidia_smi_csv,
        parse_rocm_smi_csv, sanitize_stderr_snippet,
    };

    #[test]
    fn command_gpu_probe_defaults_and_custom_configuration() {
        let default_probe = CommandGpuProbe::new();
        assert_eq!(default_probe, CommandGpuProbe::default());
        assert_eq!(
            default_probe.nvidia_command(),
            &ProbeCommand::new(NVIDIA_SMI_SOURCE)
        );
        assert_eq!(
            default_probe.rocm_command(),
            &ProbeCommand::new(ROCM_SMI_SOURCE)
        );
        assert_eq!(
            default_probe.timeout(),
            Duration::from_millis(DEFAULT_GPU_PROBE_TIMEOUT_MS)
        );

        let custom = CommandGpuProbe::with_commands(
            ProbeCommand::with_prefix_args("/bin/sh", ["nvidia.sh"]),
            ProbeCommand::with_prefix_args("/bin/sh", ["rocm.sh"]),
            Duration::from_millis(500),
        );
        assert_eq!(custom.nvidia_command().program, "/bin/sh");
        assert_eq!(custom.nvidia_command().prefix_args.len(), 1);
        assert_eq!(custom.rocm_command().program, "/bin/sh");
        assert_eq!(custom.timeout(), Duration::from_millis(500));
    }

    #[test]
    fn parse_nvidia_smi_csv_parses_single_rtx_2080_ti() -> Result<(), Box<dyn Error>> {
        let raw = "\u{feff}0, GPU-12345678-1234-1234-1234-123456789abc, NVIDIA GeForce RTX 2080 Ti, 11264, 1024, 12, 45\r\n";
        let devices = parse_nvidia_smi_csv(raw)?;
        assert_eq!(
            devices,
            vec![GpuDevice {
                index: 0,
                uuid: "GPU-12345678-1234-1234-1234-123456789abc".to_owned(),
                name: "NVIDIA GeForce RTX 2080 Ti".to_owned(),
                vram_total_mb: 11264,
                vram_free_mb: 10240,
                utilization_pct: Some(12),
                temperature_c: Some(45),
            }]
        );
        Ok(())
    }

    #[test]
    fn parse_nvidia_smi_csv_parses_8x_h100_and_sorts_deterministically_by_index()
    -> Result<(), Box<dyn Error>> {
        let scrambled_indices = [7u32, 2, 0, 5, 1, 6, 3, 4];
        let mut lines = Vec::new();
        for idx in scrambled_indices {
            lines.push(format!(
                "{idx}, GPU-h100-{idx:02}, NVIDIA H100 80GB HBM3, 81559, {}, {}, {}",
                idx * 1000,
                idx * 10,
                30 + idx
            ));
        }
        let raw = lines.join("\n");
        let devices = parse_nvidia_smi_csv(&raw)?;
        assert_eq!(devices.len(), 8);
        for (expected_idx, device) in devices.iter().enumerate() {
            let idx = u32::try_from(expected_idx)?;
            assert_eq!(device.index, idx);
            assert_eq!(device.uuid, format!("GPU-h100-{idx:02}"));
            assert_eq!(device.name, "NVIDIA H100 80GB HBM3");
            assert_eq!(device.vram_total_mb, 81559);
            assert_eq!(device.vram_free_mb, 81559 - u64::from(idx) * 1000);
            assert_eq!(device.utilization_pct, Some(idx * 10));
            assert_eq!(device.temperature_c, Some(30 + idx));
        }
        Ok(())
    }

    #[test]
    fn parse_nvidia_smi_csv_handles_commas_in_gpu_name_and_na_fields() -> Result<(), Box<dyn Error>>
    {
        let raw = concat!(
            "1, GPU-aaaa, NVIDIA A100-SXM4-80GB, PCIe Gen4, 81920, 4096, [N/A], [Not Supported]\n",
            "0, GPU-bbbb, \"NVIDIA Tesla V100, SXM2 32GB\", 32768, 2048, N/A, \n",
        );
        let devices = parse_nvidia_smi_csv(raw)?;
        assert_eq!(devices.len(), 2);

        assert_eq!(devices[0].index, 0);
        assert_eq!(devices[0].uuid, "GPU-bbbb");
        assert_eq!(devices[0].name, "NVIDIA Tesla V100, SXM2 32GB");
        assert_eq!(devices[0].vram_total_mb, 32768);
        assert_eq!(devices[0].vram_free_mb, 30720);
        assert_eq!(devices[0].utilization_pct, None);
        assert_eq!(devices[0].temperature_c, None);

        assert_eq!(devices[1].index, 1);
        assert_eq!(devices[1].uuid, "GPU-aaaa");
        assert_eq!(devices[1].name, "NVIDIA A100-SXM4-80GB, PCIe Gen4");
        assert_eq!(devices[1].vram_total_mb, 81920);
        assert_eq!(devices[1].vram_free_mb, 77824);
        assert_eq!(devices[1].utilization_pct, None);
        assert_eq!(devices[1].temperature_c, None);
        Ok(())
    }

    #[test]
    fn parse_nvidia_smi_csv_saturates_used_exceeding_total_to_zero() -> Result<(), Box<dyn Error>> {
        let raw = "0, GPU-overflow, NVIDIA RTX 4090, 24576, 30000, 99, 78\n";
        let devices = parse_nvidia_smi_csv(raw)?;
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].vram_total_mb, 24576);
        assert_eq!(devices[0].vram_free_mb, 0);
        Ok(())
    }

    #[test]
    fn parse_nvidia_smi_csv_skips_malformed_lines_and_rejects_empty_or_garbage()
    -> Result<(), Box<dyn Error>> {
        let mixed = concat!(
            "index, uuid, name, memory.total, memory.used, utilization.gpu, temperature.gpu\n",
            "too,few,fields\n",
            "bad_idx, GPU-1, RTX 3090, 24576, 100, 5, 40\n",
            "2, GPU-valid, NVIDIA L40S, 46068, 6068, 15, 52\n",
            "3, GPU-bad-util, NVIDIA L40S, 46068, 100, bogus, 52\n",
            "4, , Empty UUID, 46068, 100, 10, 52\n",
        );
        let devices = parse_nvidia_smi_csv(mixed)?;
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].index, 2);
        assert_eq!(devices[0].uuid, "GPU-valid");
        assert_eq!(devices[0].vram_free_mb, 40000);

        assert!(parse_nvidia_smi_csv("").is_err());
        assert!(parse_nvidia_smi_csv("   \n\r\n  ").is_err());
        assert!(parse_nvidia_smi_csv("not a valid csv\nstill broken,1,2\n").is_err());
        Ok(())
    }

    #[test]
    fn parse_rocm_smi_csv_converts_bytes_to_mib_falls_back_uuid_and_sorts_by_index()
    -> Result<(), Box<dyn Error>> {
        let raw = concat!(
            "WARNING: sample driver notice before csv header\n",
            "device,GPU ID,Unique ID,VRAM Total Memory (B),VRAM Total Used Memory (B)\n",
            "card2,0x740c,0x1234567890abcdef,68719476736,2147483648\n",
            "malformed_row,bad,data\n",
            "card0,0x740c,N/A,34359738368,1073741824\n",
            "card1,0x740f,,17179869184,20000000000\n",
        );
        let devices = parse_rocm_smi_csv(raw)?;
        assert_eq!(devices.len(), 3);

        assert_eq!(
            devices[0],
            GpuDevice {
                index: 0,
                uuid: "rocm-0".to_owned(),
                name: "0x740c".to_owned(),
                vram_total_mb: 32768,
                vram_free_mb: 31744,
                utilization_pct: None,
                temperature_c: None,
            }
        );
        assert_eq!(
            devices[1],
            GpuDevice {
                index: 1,
                uuid: "rocm-1".to_owned(),
                name: "0x740f".to_owned(),
                vram_total_mb: 16384,
                vram_free_mb: 0,
                utilization_pct: None,
                temperature_c: None,
            }
        );
        assert_eq!(
            devices[2],
            GpuDevice {
                index: 2,
                uuid: "0x1234567890abcdef".to_owned(),
                name: "0x740c".to_owned(),
                vram_total_mb: 65536,
                vram_free_mb: 63488,
                utilization_pct: None,
                temperature_c: None,
            }
        );
        Ok(())
    }

    #[test]
    fn parse_rocm_smi_csv_rejects_empty_missing_header_or_garbage_rows() {
        assert!(parse_rocm_smi_csv("").is_err());
        assert!(parse_rocm_smi_csv("   \n  ").is_err());
        assert!(parse_rocm_smi_csv("some random error text\n").is_err());
        let header_only =
            "device,GPU ID,Unique ID,VRAM Total Memory (B),VRAM Total Used Memory (B)\n";
        assert!(parse_rocm_smi_csv(header_only).is_err());
        let bad_rows = concat!(
            "device,GPU ID,Unique ID,VRAM Total Memory (B),VRAM Total Used Memory (B)\n",
            "cardX,0x740c,0xabc,not_bytes,0\n",
        );
        assert!(parse_rocm_smi_csv(bad_rows).is_err());
    }

    #[test]
    fn sanitize_stderr_snippet_strips_control_chars_and_bounds_length() -> Result<(), Box<dyn Error>>
    {
        let snippet = sanitize_stderr_snippet(b"\x1b[31mERROR\x00bad\x07\x7f\n")
            .ok_or("expected non-empty sanitized snippet")?;
        assert!(
            !snippet.chars().any(char::is_control),
            "snippet={snippet:?}"
        );
        assert!(snippet.contains("ERROR"), "snippet={snippet:?}");
        assert!(snippet.contains("bad"), "snippet={snippet:?}");
        assert!(snippet.len() <= MAX_STDERR_SNIPPET_BYTES);

        assert_eq!(sanitize_stderr_snippet(b"\x00\x07\x1b\x7f\r\n\t"), None);

        let long_dirty = format!("\x1b[31m{}\x00\x07", "A".repeat(256));
        let truncated = sanitize_stderr_snippet(long_dirty.as_bytes())
            .ok_or("expected truncated sanitized snippet")?;
        assert!(truncated.len() <= MAX_STDERR_SNIPPET_BYTES);
        assert!(!truncated.chars().any(char::is_control));
        Ok(())
    }

    #[test]
    fn compute_probe_deadline_handles_duration_max_without_overflow() {
        let now = Instant::now();
        let deadline = compute_probe_deadline(now, Duration::MAX);
        assert!(deadline >= now);
    }
}
