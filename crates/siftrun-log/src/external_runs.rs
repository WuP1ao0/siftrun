use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use siftrun_core::{
    ExternalRunMetric, ExternalRunReader, ExternalRunSummary, MAX_EXTERNAL_RUN_BYTES,
    MAX_HYPERPARAMS_COUNT, truncate_utf8_bytes,
};
pub use siftrun_core::{MAX_HYPERPARAM_VALUE_BYTES, crc32c, masked_crc32c};

use crate::ansi;
use crate::extract_metrics;

pub const MAX_TOTAL_BYTES: u64 = MAX_EXTERNAL_RUN_BYTES as u64;
pub const MAX_RECORD_BYTES: usize = 1024 * 1024;
pub const MAX_TFEVENTS_FILES: usize = 64;
pub const MAX_EXTERNAL_SERIES: usize = 512;

pub const MAX_WANDB_SUMMARY_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_WANDB_CONFIG_BYTES: u64 = 256 * 1024;
pub const MAX_WANDB_OUTPUT_LOG_TAIL_BYTES: u64 = 64 * 1024;
pub const MAX_HYPERPARAMS: usize = MAX_HYPERPARAMS_COUNT;

const TFEVENTS_FILE_PREFIX: &str = "events.out.tfevents.";
const MEMORY_SOURCE_LABEL: &str = "<memory>";
const MAX_DEGRADED_NOTE_BYTES: usize = 256;
const WANDB_MARKER_FILES: &[&str] = &["wandb-summary.json", "config.yaml", "output.log"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalRunFormat {
    Tfevents,
    WandbOffline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalRunStatus {
    Ok,
    Degraded,
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalMetricSeries {
    pub tag: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub last: Option<f64>,
    pub last_step: Option<i64>,
    pub count: u64,
    pub non_finite_count: u64,
}

impl ExternalMetricSeries {
    fn new(tag: String) -> Self {
        Self {
            tag,
            min: None,
            max: None,
            last: None,
            last_step: None,
            count: 0,
            non_finite_count: 0,
        }
    }

    fn record_value(&mut self, value: f64, step: Option<i64>) {
        if !value.is_finite() {
            self.record_non_finite();
            return;
        }
        self.count = self.count.saturating_add(1);
        self.min = Some(match self.min {
            Some(current) => current.min(value),
            None => value,
        });
        self.max = Some(match self.max {
            Some(current) => current.max(value),
            None => value,
        });
        self.last = Some(value);
        if let Some(step_val) = step {
            self.last_step = Some(step_val);
        }
    }

    fn record_non_finite(&mut self) {
        self.non_finite_count = self.non_finite_count.saturating_add(1);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalRunParseResult {
    pub source_path: String,
    pub format: Option<ExternalRunFormat>,
    pub status: ExternalRunStatus,
    pub metrics: BTreeMap<String, ExternalMetricSeries>,
    pub hyperparams: BTreeMap<String, String>,
    pub skipped_records: u64,
    pub truncated: bool,
    pub reason: Option<String>,
}

impl ExternalRunParseResult {
    fn unavailable(
        source_path: String,
        format: Option<ExternalRunFormat>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            source_path,
            format,
            status: ExternalRunStatus::Unavailable,
            metrics: BTreeMap::new(),
            hyperparams: BTreeMap::new(),
            skipped_records: 0,
            truncated: false,
            reason: Some(reason.into()),
        }
    }
}

enum MetricSample {
    Value(f64),
    NonFinite,
}

enum MetricRecordOutcome {
    Recorded,
    InvalidTag,
    SeriesCapReached,
}

fn sanitize_metric_tag(raw: &str) -> Option<&str> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed)
}

fn record_metric_sample(
    metrics: &mut BTreeMap<String, ExternalMetricSeries>,
    raw_tag: &str,
    sample: MetricSample,
    step: Option<i64>,
) -> MetricRecordOutcome {
    let Some(tag) = sanitize_metric_tag(raw_tag) else {
        return MetricRecordOutcome::InvalidTag;
    };
    if let Some(existing) = metrics.get_mut(tag) {
        match sample {
            MetricSample::Value(value) => existing.record_value(value, step),
            MetricSample::NonFinite => existing.record_non_finite(),
        }
        return MetricRecordOutcome::Recorded;
    }
    if metrics.len() >= MAX_EXTERNAL_SERIES {
        return MetricRecordOutcome::SeriesCapReached;
    }
    let mut series = ExternalMetricSeries::new(tag.to_owned());
    match sample {
        MetricSample::Value(value) => series.record_value(value, step),
        MetricSample::NonFinite => series.record_non_finite(),
    }
    metrics.insert(tag.to_owned(), series);
    MetricRecordOutcome::Recorded
}

#[derive(Default)]
struct TfeventsAccumulator {
    metrics: BTreeMap<String, ExternalMetricSeries>,
    valid_records: u64,
    skipped_records: u64,
    truncated: bool,
    reasons: Vec<String>,
}

impl TfeventsAccumulator {
    fn push_reason(&mut self, reason: &str) {
        if !self.reasons.iter().any(|existing| existing == reason) {
            self.reasons.push(reason.to_owned());
        }
    }

    fn record_event(&mut self, event: DecodedEvent) {
        for (tag, value) in event.scalars {
            match record_metric_sample(
                &mut self.metrics,
                &tag,
                MetricSample::Value(f64::from(value)),
                event.step,
            ) {
                MetricRecordOutcome::Recorded => {}
                MetricRecordOutcome::InvalidTag => {
                    self.skipped_records = self.skipped_records.saturating_add(1);
                    self.push_reason("invalid metric tag skipped");
                }
                MetricRecordOutcome::SeriesCapReached => {
                    self.truncated = true;
                    self.skipped_records = self.skipped_records.saturating_add(1);
                    self.push_reason("external metric series cardinality cap reached");
                }
            }
        }
    }

    fn into_result(self, source_path: String) -> ExternalRunParseResult {
        let joined_reason = if self.reasons.is_empty() {
            None
        } else {
            Some(self.reasons.join("; "))
        };
        if self.valid_records == 0 {
            let reason =
                joined_reason.unwrap_or_else(|| "no valid tfevents records found".to_owned());
            return ExternalRunParseResult {
                source_path,
                format: Some(ExternalRunFormat::Tfevents),
                status: ExternalRunStatus::Unavailable,
                metrics: self.metrics,
                hyperparams: BTreeMap::new(),
                skipped_records: self.skipped_records,
                truncated: self.truncated,
                reason: Some(reason),
            };
        }
        let status = if self.skipped_records > 0 || self.truncated {
            ExternalRunStatus::Degraded
        } else {
            ExternalRunStatus::Ok
        };
        let reason = if status == ExternalRunStatus::Ok {
            None
        } else {
            joined_reason
        };
        ExternalRunParseResult {
            source_path,
            format: Some(ExternalRunFormat::Tfevents),
            status,
            metrics: self.metrics,
            hyperparams: BTreeMap::new(),
            skipped_records: self.skipped_records,
            truncated: self.truncated,
            reason,
        }
    }
}

struct DecodedEvent {
    step: Option<i64>,
    scalars: Vec<(String, f32)>,
}

pub fn parse_tfevents_bytes(bytes: &[u8]) -> ExternalRunParseResult {
    parse_tfevents_bytes_with_limits(bytes, MAX_TOTAL_BYTES, MAX_RECORD_BYTES)
}

fn parse_tfevents_bytes_with_limits(
    bytes: &[u8],
    max_total_bytes: u64,
    max_record_bytes: usize,
) -> ExternalRunParseResult {
    let mut acc = TfeventsAccumulator::default();
    let mut remaining_budget = max_total_bytes;
    let mut cursor = Cursor::new(bytes);
    parse_tfevents_stream(
        &mut cursor,
        &mut remaining_budget,
        max_record_bytes,
        &mut acc,
    );
    acc.into_result(MEMORY_SOURCE_LABEL.to_owned())
}

pub fn read_tfevents_path(path: &Path) -> ExternalRunParseResult {
    read_tfevents_path_with_limits(path, MAX_TOTAL_BYTES, MAX_RECORD_BYTES, MAX_TFEVENTS_FILES)
}

fn read_tfevents_path_with_limits(
    path: &Path,
    max_total_bytes: u64,
    max_record_bytes: usize,
    max_files: usize,
) -> ExternalRunParseResult {
    let source_path = path.to_string_lossy().into_owned();
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) => {
            return ExternalRunParseResult::unavailable(
                source_path,
                None,
                format!("tfevents path unavailable: {}", err.kind()),
            );
        }
    };
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return ExternalRunParseResult::unavailable(
            source_path,
            None,
            "symlink paths are not permitted",
        );
    }

    let mut acc = TfeventsAccumulator::default();
    let mut remaining_budget = max_total_bytes;

    if file_type.is_file() {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(err) => {
                return ExternalRunParseResult::unavailable(
                    source_path,
                    None,
                    format!("failed to open tfevents file: {}", err.kind()),
                );
            }
        };
        parse_tfevents_stream(&mut file, &mut remaining_budget, max_record_bytes, &mut acc);
        return acc.into_result(source_path);
    }

    if !file_type.is_dir() {
        return ExternalRunParseResult::unavailable(
            source_path,
            None,
            "tfevents path is neither a regular file nor a directory",
        );
    }

    let dir_entries = match std::fs::read_dir(path) {
        Ok(entries) => entries,
        Err(err) => {
            return ExternalRunParseResult::unavailable(
                source_path,
                None,
                format!("failed to read tfevents directory: {}", err.kind()),
            );
        }
    };

    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for entry_res in dir_entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let entry_path = entry.path();
        let Ok(entry_meta) = std::fs::symlink_metadata(&entry_path) else {
            continue;
        };
        let entry_type = entry_meta.file_type();
        if entry_type.is_symlink() || !entry_type.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.starts_with(TFEVENTS_FILE_PREFIX) {
            candidates.push((name, entry_path));
        }
    }

    candidates.sort_by(|left, right| left.0.cmp(&right.0));
    if candidates.is_empty() {
        return ExternalRunParseResult::unavailable(
            source_path,
            None,
            "no regular events.out.tfevents.* files found",
        );
    }

    if candidates.len() > max_files {
        candidates.truncate(max_files);
        acc.truncated = true;
        acc.push_reason("tfevents file count cap reached");
    }

    for (_, file_path) in candidates {
        let Ok(mut file) = File::open(&file_path) else {
            acc.skipped_records = acc.skipped_records.saturating_add(1);
            acc.push_reason("failed to open tfevents file");
            continue;
        };
        parse_tfevents_stream(&mut file, &mut remaining_budget, max_record_bytes, &mut acc);
        if remaining_budget == 0 && acc.truncated {
            break;
        }
    }

    acc.into_result(source_path)
}

fn parse_tfevents_stream<R: Read>(
    source: &mut R,
    remaining_budget: &mut u64,
    max_record_bytes: usize,
    acc: &mut TfeventsAccumulator,
) {
    let budget_for_file = *remaining_budget;
    if budget_for_file == 0 {
        if has_more_bytes(source) {
            acc.truncated = true;
            acc.push_reason("tfevents byte cap reached");
        }
        return;
    }

    let mut parsed_bytes: u64 = 0;
    let mut hit_eof_mid_record: Option<&'static str> = None;
    let mut stopped_on_clean_eof = false;

    {
        let mut limited = source.by_ref().take(budget_for_file);
        let mut reader = BufReader::new(&mut limited);

        loop {
            let mut len_bytes = [0u8; 8];
            let len_read = match read_up_to(&mut reader, &mut len_bytes) {
                Ok(n) => n,
                Err(_) => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason("io error reading tfevents length");
                    break;
                }
            };
            parsed_bytes = parsed_bytes.saturating_add(len_read as u64);
            if len_read == 0 {
                stopped_on_clean_eof = true;
                break;
            }
            if len_read < 8 {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                hit_eof_mid_record = Some("truncated tfevents record header");
                break;
            }

            let mut len_crc_bytes = [0u8; 4];
            let crc_read = match read_up_to(&mut reader, &mut len_crc_bytes) {
                Ok(n) => n,
                Err(_) => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason("io error reading tfevents length crc");
                    break;
                }
            };
            parsed_bytes = parsed_bytes.saturating_add(crc_read as u64);
            if crc_read < 4 {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                hit_eof_mid_record = Some("truncated tfevents length crc");
                break;
            }

            let expected_len_crc = u32::from_le_bytes(len_crc_bytes);
            if masked_crc32c(&len_bytes) != expected_len_crc {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                acc.push_reason("corrupt tfevents length crc");
                break;
            }

            let record_len = u64::from_le_bytes(len_bytes);
            let record_len_usize = match usize::try_from(record_len) {
                Ok(val) if val <= max_record_bytes => val,
                _ => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason("tfevents record exceeds max record size");
                    break;
                }
            };

            let payload = match read_n_bytes(&mut reader, record_len_usize) {
                Ok(buf) => buf,
                Err(_) => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason("io error reading tfevents payload");
                    break;
                }
            };
            parsed_bytes = parsed_bytes.saturating_add(payload.len() as u64);
            if payload.len() < record_len_usize {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                hit_eof_mid_record = Some("truncated tfevents record payload");
                break;
            }

            let mut data_crc_bytes = [0u8; 4];
            let data_crc_read = match read_up_to(&mut reader, &mut data_crc_bytes) {
                Ok(n) => n,
                Err(_) => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason("io error reading tfevents data crc");
                    break;
                }
            };
            parsed_bytes = parsed_bytes.saturating_add(data_crc_read as u64);
            if data_crc_read < 4 {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                hit_eof_mid_record = Some("truncated tfevents data crc");
                break;
            }

            let expected_data_crc = u32::from_le_bytes(data_crc_bytes);
            if masked_crc32c(&payload) != expected_data_crc {
                acc.skipped_records = acc.skipped_records.saturating_add(1);
                acc.push_reason("corrupt tfevents data crc");
                break;
            }

            match decode_event_protobuf(&payload) {
                Ok(event) => {
                    acc.valid_records = acc.valid_records.saturating_add(1);
                    acc.record_event(event);
                }
                Err(reason) => {
                    acc.skipped_records = acc.skipped_records.saturating_add(1);
                    acc.push_reason(reason);
                }
            }
        }
    }

    *remaining_budget = remaining_budget.saturating_sub(parsed_bytes);

    if (stopped_on_clean_eof || hit_eof_mid_record.is_some())
        && parsed_bytes >= budget_for_file
        && has_more_bytes(source)
    {
        acc.truncated = true;
        acc.push_reason("tfevents byte cap reached");
    } else if let Some(reason) = hit_eof_mid_record {
        acc.push_reason(reason);
    }
}

fn has_more_bytes<R: Read>(source: &mut R) -> bool {
    let mut probe = [0u8; 1];
    matches!(source.by_ref().take(1).read(&mut probe), Ok(1))
}

fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

fn read_n_bytes<R: Read>(reader: &mut R, target: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(target.min(64 * 1024));
    let mut chunk = [0u8; 8192];
    while out.len() < target {
        let need = (target - out.len()).min(chunk.len());
        match reader.read(&mut chunk[..need]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(out)
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let byte = *data.get(*pos).ok_or("truncated protobuf varint")?;
        *pos += 1;
        if shift == 63 && byte > 0x01 {
            return Err("malformed protobuf varint");
        }
        value |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(value);
        }
        shift += 7;
    }
    Err("malformed protobuf varint")
}

fn read_fixed4(data: &[u8], pos: &mut usize) -> Result<[u8; 4], &'static str> {
    let end = pos
        .checked_add(4)
        .filter(|&end| end <= data.len())
        .ok_or("truncated protobuf fixed32")?;
    let mut out = [0u8; 4];
    out.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(out)
}

fn read_fixed8(data: &[u8], pos: &mut usize) -> Result<[u8; 8], &'static str> {
    let end = pos
        .checked_add(8)
        .filter(|&end| end <= data.len())
        .ok_or("truncated protobuf fixed64")?;
    let mut out = [0u8; 8];
    out.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(out)
}

fn read_len_delimited<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], &'static str> {
    let raw_len = read_varint(data, pos)?;
    let len = usize::try_from(raw_len).map_err(|_| "protobuf length exceeds address space")?;
    let end = pos
        .checked_add(len)
        .filter(|&end| end <= data.len())
        .ok_or("truncated protobuf length-delimited field")?;
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

fn skip_wire_field(wire_type: u8, data: &[u8], pos: &mut usize) -> Result<(), &'static str> {
    match wire_type {
        0 => {
            let _ = read_varint(data, pos)?;
            Ok(())
        }
        1 => {
            let _ = read_fixed8(data, pos)?;
            Ok(())
        }
        2 => {
            let _ = read_len_delimited(data, pos)?;
            Ok(())
        }
        5 => {
            let _ = read_fixed4(data, pos)?;
            Ok(())
        }
        _ => Err("invalid protobuf wire type"),
    }
}

fn decode_event_protobuf(data: &[u8]) -> Result<DecodedEvent, &'static str> {
    let mut pos = 0usize;
    let mut step: Option<i64> = None;
    let mut scalars: Vec<(String, f32)> = Vec::new();

    while pos < data.len() {
        let key = read_varint(data, &mut pos)?;
        let field_number = key >> 3;
        let wire_type = (key & 0x07) as u8;
        if field_number == 0 {
            return Err("invalid protobuf field number 0");
        }
        match field_number {
            1 => {
                if wire_type != 1 {
                    return Err("invalid wire type for Event.wall_time");
                }
                let _ = read_fixed8(data, &mut pos)?;
            }
            2 => {
                if wire_type != 0 {
                    return Err("invalid wire type for Event.step");
                }
                let raw_step = read_varint(data, &mut pos)?;
                step = Some(raw_step as i64);
            }
            5 => {
                if wire_type != 2 {
                    return Err("invalid wire type for Event.summary");
                }
                let summary_bytes = read_len_delimited(data, &mut pos)?;
                decode_summary_protobuf(summary_bytes, &mut scalars)?;
            }
            _ => {
                skip_wire_field(wire_type, data, &mut pos)?;
            }
        }
    }

    Ok(DecodedEvent { step, scalars })
}

fn decode_summary_protobuf(
    data: &[u8],
    scalars: &mut Vec<(String, f32)>,
) -> Result<(), &'static str> {
    let mut pos = 0usize;
    while pos < data.len() {
        let key = read_varint(data, &mut pos)?;
        let field_number = key >> 3;
        let wire_type = (key & 0x07) as u8;
        if field_number == 0 {
            return Err("invalid protobuf field number 0");
        }
        match field_number {
            1 => {
                if wire_type != 2 {
                    return Err("invalid wire type for Summary.value");
                }
                let value_bytes = read_len_delimited(data, &mut pos)?;
                if let Some(pair) = decode_summary_value_protobuf(value_bytes)? {
                    scalars.push(pair);
                }
            }
            _ => {
                skip_wire_field(wire_type, data, &mut pos)?;
            }
        }
    }
    Ok(())
}

fn decode_summary_value_protobuf(data: &[u8]) -> Result<Option<(String, f32)>, &'static str> {
    let mut pos = 0usize;
    let mut tag: Option<String> = None;
    let mut simple_value: Option<f32> = None;

    while pos < data.len() {
        let key = read_varint(data, &mut pos)?;
        let field_number = key >> 3;
        let wire_type = (key & 0x07) as u8;
        if field_number == 0 {
            return Err("invalid protobuf field number 0");
        }
        match field_number {
            1 => {
                if wire_type != 2 {
                    return Err("invalid wire type for Value.tag");
                }
                let raw_tag = read_len_delimited(data, &mut pos)?;
                let decoded_tag =
                    std::str::from_utf8(raw_tag).map_err(|_| "invalid utf-8 in Value.tag")?;
                tag = Some(decoded_tag.to_owned());
            }
            2 => {
                if wire_type != 5 {
                    return Err("invalid wire type for Value.simple_value");
                }
                let raw_val = read_fixed4(data, &mut pos)?;
                simple_value = Some(f32::from_le_bytes(raw_val));
            }
            _ => {
                skip_wire_field(wire_type, data, &mut pos)?;
            }
        }
    }

    match simple_value {
        Some(val) => Ok(Some((tag.unwrap_or_default(), val))),
        None => Ok(None),
    }
}

enum CandidateFile {
    Found(PathBuf, u64),
    RejectedSymlink,
    RejectedNonRegular,
    Missing,
}

fn resolve_wandb_file(dir: &Path, files_dir_usable: bool, file_name: &str) -> CandidateFile {
    if files_dir_usable {
        let nested = dir.join("files").join(file_name);
        match inspect_regular_file(&nested) {
            CandidateFile::Missing => {}
            other => return other,
        }
    }
    inspect_regular_file(&dir.join(file_name))
}

fn inspect_regular_file(path: &Path) -> CandidateFile {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            let file_type = meta.file_type();
            if file_type.is_symlink() {
                CandidateFile::RejectedSymlink
            } else if file_type.is_file() {
                CandidateFile::Found(path.to_path_buf(), meta.len())
            } else {
                CandidateFile::RejectedNonRegular
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => CandidateFile::Missing,
        Err(_) => CandidateFile::RejectedNonRegular,
    }
}

fn read_bounded_bytes<R: Read>(reader: R, max_bytes: u64) -> io::Result<(Vec<u8>, bool)> {
    let probe_limit = max_bytes.saturating_add(1);
    let mut out = Vec::new();
    reader.take(probe_limit).read_to_end(&mut out)?;
    let max_usize = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    if out.len() > max_usize {
        out.truncate(max_usize);
        Ok((out, true))
    } else {
        Ok((out, false))
    }
}

fn push_unique_reason(reasons: &mut Vec<String>, reason: &str) {
    if !reasons.iter().any(|existing| existing == reason) {
        reasons.push(reason.to_owned());
    }
}

pub fn read_wandb_offline_dir(path: &Path) -> ExternalRunParseResult {
    let source_path = path.to_string_lossy().into_owned();
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) => {
            return ExternalRunParseResult::unavailable(
                source_path,
                None,
                format!("wandb offline directory unavailable: {}", err.kind()),
            );
        }
    };
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return ExternalRunParseResult::unavailable(
            source_path,
            None,
            "symlink paths are not permitted",
        );
    }
    if !file_type.is_dir() {
        return ExternalRunParseResult::unavailable(
            source_path,
            None,
            "wandb offline path is not a directory",
        );
    }

    let mut metrics: BTreeMap<String, ExternalMetricSeries> = BTreeMap::new();
    let mut hyperparams: BTreeMap<String, String> = BTreeMap::new();
    let mut skipped_records: u64 = 0;
    let mut truncated = false;
    let mut reasons: Vec<String> = Vec::new();
    let mut any_readable_file = false;
    let mut used_output_log_fallback = false;

    let files_dir = path.join("files");
    let files_dir_usable = match std::fs::symlink_metadata(&files_dir) {
        Ok(files_meta) => {
            let files_type = files_meta.file_type();
            if files_type.is_symlink() {
                skipped_records = skipped_records.saturating_add(1);
                push_unique_reason(&mut reasons, "symlink files directory rejected");
                false
            } else {
                files_type.is_dir()
            }
        }
        Err(_) => false,
    };

    match resolve_wandb_file(path, files_dir_usable, "wandb-summary.json") {
        CandidateFile::Found(summary_path, _) => {
            any_readable_file = true;
            match File::open(&summary_path)
                .and_then(|file| read_bounded_bytes(file, MAX_WANDB_SUMMARY_BYTES))
            {
                Ok((bytes, was_truncated)) => {
                    if was_truncated {
                        truncated = true;
                        push_unique_reason(&mut reasons, "wandb-summary.json exceeded byte cap");
                    }
                    match parse_wandb_summary_bytes(&bytes, &mut metrics) {
                        Ok(stats) => {
                            skipped_records = skipped_records.saturating_add(stats.skipped_records);
                            if stats.truncated {
                                truncated = true;
                            }
                            if stats.invalid_tags {
                                push_unique_reason(&mut reasons, "invalid metric tag skipped");
                            }
                            if stats.series_cap_reached {
                                push_unique_reason(
                                    &mut reasons,
                                    "external metric series cardinality cap reached",
                                );
                            }
                        }
                        Err(err_reason) => {
                            skipped_records = skipped_records.saturating_add(1);
                            push_unique_reason(&mut reasons, err_reason);
                        }
                    }
                }
                Err(_) => {
                    skipped_records = skipped_records.saturating_add(1);
                    push_unique_reason(&mut reasons, "failed to read wandb-summary.json");
                }
            }
        }
        CandidateFile::RejectedSymlink => {
            skipped_records = skipped_records.saturating_add(1);
            push_unique_reason(&mut reasons, "symlink wandb-summary.json rejected");
        }
        CandidateFile::RejectedNonRegular => {
            skipped_records = skipped_records.saturating_add(1);
            push_unique_reason(&mut reasons, "non-regular wandb-summary.json rejected");
        }
        CandidateFile::Missing => {}
    }

    match resolve_wandb_file(path, files_dir_usable, "config.yaml") {
        CandidateFile::Found(config_path, _) => {
            any_readable_file = true;
            match File::open(&config_path)
                .and_then(|file| read_bounded_bytes(file, MAX_WANDB_CONFIG_BYTES))
            {
                Ok((bytes, was_truncated)) => {
                    if was_truncated {
                        truncated = true;
                        push_unique_reason(&mut reasons, "config.yaml exceeded byte cap");
                    }
                    let decoded = String::from_utf8_lossy(&bytes);
                    let config_text = if was_truncated {
                        trim_trailing_partial_line(&decoded)
                    } else {
                        decoded.as_ref()
                    };
                    let config_stats = parse_wandb_config_yaml(config_text, &mut hyperparams);
                    if config_stats.hit_cap {
                        truncated = true;
                        push_unique_reason(
                            &mut reasons,
                            "config.yaml hyperparam count cap reached",
                        );
                    }
                    if config_stats.skipped_entries > 0 {
                        skipped_records =
                            skipped_records.saturating_add(config_stats.skipped_entries);
                        push_unique_reason(
                            &mut reasons,
                            "config.yaml contained invalid hyperparam entries",
                        );
                    }
                }
                Err(_) => {
                    skipped_records = skipped_records.saturating_add(1);
                    push_unique_reason(&mut reasons, "failed to read config.yaml");
                }
            }
        }
        CandidateFile::RejectedSymlink => {
            skipped_records = skipped_records.saturating_add(1);
            push_unique_reason(&mut reasons, "symlink config.yaml rejected");
        }
        CandidateFile::RejectedNonRegular => {
            skipped_records = skipped_records.saturating_add(1);
            push_unique_reason(&mut reasons, "non-regular config.yaml rejected");
        }
        CandidateFile::Missing => {}
    }

    if metrics.is_empty() {
        match resolve_wandb_file(path, files_dir_usable, "output.log") {
            CandidateFile::Found(log_path, file_len) => {
                any_readable_file = true;
                match read_wandb_output_log_tail(&log_path, file_len) {
                    Ok((text, was_tailed)) => {
                        if was_tailed {
                            truncated = true;
                            push_unique_reason(
                                &mut reasons,
                                "output.log tailed to last 65536 bytes",
                            );
                        }
                        let normalized_lines: Vec<String> = ansi::split_and_normalize_lines(&text)
                            .into_iter()
                            .map(Cow::into_owned)
                            .collect();
                        let extracted = extract_metrics(&normalized_lines);
                        for metric in extracted {
                            let sample = if let Some(val) = metric.value_f64 {
                                MetricSample::Value(val)
                            } else if metric.special_value.is_some() {
                                MetricSample::NonFinite
                            } else {
                                continue;
                            };
                            match record_metric_sample(
                                &mut metrics,
                                &metric.name,
                                sample,
                                metric.step,
                            ) {
                                MetricRecordOutcome::Recorded => {}
                                MetricRecordOutcome::InvalidTag => {
                                    skipped_records = skipped_records.saturating_add(1);
                                    push_unique_reason(&mut reasons, "invalid metric tag skipped");
                                }
                                MetricRecordOutcome::SeriesCapReached => {
                                    truncated = true;
                                    skipped_records = skipped_records.saturating_add(1);
                                    push_unique_reason(
                                        &mut reasons,
                                        "external metric series cardinality cap reached",
                                    );
                                }
                            }
                        }
                        if !metrics.is_empty() {
                            used_output_log_fallback = true;
                            push_unique_reason(
                                &mut reasons,
                                "extracted metrics from output.log fallback",
                            );
                        }
                    }
                    Err(_) => {
                        skipped_records = skipped_records.saturating_add(1);
                        push_unique_reason(&mut reasons, "failed to read output.log");
                    }
                }
            }
            CandidateFile::RejectedSymlink => {
                skipped_records = skipped_records.saturating_add(1);
                push_unique_reason(&mut reasons, "symlink output.log rejected");
            }
            CandidateFile::RejectedNonRegular => {
                skipped_records = skipped_records.saturating_add(1);
                push_unique_reason(&mut reasons, "non-regular output.log rejected");
            }
            CandidateFile::Missing => {}
        }
    }

    if !any_readable_file {
        let reason = if reasons.is_empty() {
            "no wandb-summary.json, config.yaml, or output.log found".to_owned()
        } else {
            reasons.join("; ")
        };
        return ExternalRunParseResult {
            source_path,
            format: None,
            status: ExternalRunStatus::Unavailable,
            metrics,
            hyperparams,
            skipped_records,
            truncated,
            reason: Some(reason),
        };
    }

    if metrics.is_empty() && hyperparams.is_empty() {
        let reason = if reasons.is_empty() {
            "no metrics or hyperparams extracted from wandb offline directory".to_owned()
        } else {
            reasons.join("; ")
        };
        return ExternalRunParseResult {
            source_path,
            format: Some(ExternalRunFormat::WandbOffline),
            status: ExternalRunStatus::Unavailable,
            metrics,
            hyperparams,
            skipped_records,
            truncated,
            reason: Some(reason),
        };
    }

    let status = if skipped_records > 0 || truncated || used_output_log_fallback {
        ExternalRunStatus::Degraded
    } else {
        ExternalRunStatus::Ok
    };
    let reason = if status == ExternalRunStatus::Ok || reasons.is_empty() {
        None
    } else {
        Some(reasons.join("; "))
    };

    ExternalRunParseResult {
        source_path,
        format: Some(ExternalRunFormat::WandbOffline),
        status,
        metrics,
        hyperparams,
        skipped_records,
        truncated,
        reason,
    }
}

fn read_wandb_output_log_tail(path: &Path, meta_len: u64) -> io::Result<(String, bool)> {
    let mut file = File::open(path)?;
    let actual_len = file.metadata().map(|m| m.len()).unwrap_or(meta_len);
    let start = actual_len.saturating_sub(MAX_WANDB_OUTPUT_LOG_TAIL_BYTES);
    let was_tailed = start > 0;
    if was_tailed {
        file.seek(SeekFrom::Start(start))?;
    }
    let mut buf = Vec::new();
    file.take(MAX_WANDB_OUTPUT_LOG_TAIL_BYTES)
        .read_to_end(&mut buf)?;
    let decoded = String::from_utf8_lossy(&buf);
    let body = if was_tailed {
        match decoded.find('\n') {
            Some(idx) => &decoded[idx + 1..],
            None => decoded.as_ref(),
        }
    } else {
        decoded.as_ref()
    };
    Ok((body.to_owned(), was_tailed))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct WandbSummaryParseStats {
    skipped_records: u64,
    truncated: bool,
    invalid_tags: bool,
    series_cap_reached: bool,
}

fn parse_wandb_summary_bytes(
    bytes: &[u8],
    metrics: &mut BTreeMap<String, ExternalMetricSeries>,
) -> Result<WandbSummaryParseStats, &'static str> {
    let parsed: JsonValue =
        serde_json::from_slice(bytes).map_err(|_| "invalid json in wandb-summary.json")?;
    let Some(obj) = parsed.as_object() else {
        return Err("wandb-summary.json root must be an object");
    };

    let step = obj.get("_step").and_then(json_number_to_step);
    let mut stats = WandbSummaryParseStats::default();

    for (key, value) in obj {
        if key.starts_with('_') {
            continue;
        }
        let JsonValue::Number(num) = value else {
            continue;
        };
        let Some(val_f64) = num.as_f64() else {
            continue;
        };
        if !key.chars().any(char::is_control) && key.trim().starts_with('_') {
            continue;
        }
        match record_metric_sample(metrics, key, MetricSample::Value(val_f64), step) {
            MetricRecordOutcome::Recorded => {}
            MetricRecordOutcome::InvalidTag => {
                stats.skipped_records = stats.skipped_records.saturating_add(1);
                stats.invalid_tags = true;
            }
            MetricRecordOutcome::SeriesCapReached => {
                stats.truncated = true;
                stats.skipped_records = stats.skipped_records.saturating_add(1);
                stats.series_cap_reached = true;
            }
        }
    }

    Ok(stats)
}

fn json_number_to_step(value: &JsonValue) -> Option<i64> {
    let JsonValue::Number(num) = value else {
        return None;
    };
    if let Some(i) = num.as_i64() {
        return Some(i);
    }
    if let Some(u) = num.as_u64() {
        return i64::try_from(u).ok();
    }
    let f = num.as_f64()?;
    if f.is_finite() && f >= (i64::MIN as f64) && f < 9_223_372_036_854_775_808.0 {
        Some(f.trunc() as i64)
    } else {
        None
    }
}

fn trim_trailing_partial_line(text: &str) -> &str {
    match text.rfind('\n') {
        Some(idx) => &text[..idx],
        None => text,
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct WandbConfigParseStats {
    hit_cap: bool,
    skipped_entries: u64,
}

enum YamlKeyCheck {
    Valid(String),
    IgnoredInternal,
    Invalid,
}

fn split_yaml_key_value(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    if bytes.first() == Some(&b'"') {
        let mut idx = 1usize;
        let mut escaped = false;
        while idx < bytes.len() {
            let b = bytes[idx];
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                let key_end = idx + 1;
                let rest = line[key_end..].trim_start_matches(' ');
                let after_colon = rest.strip_prefix(':')?;
                return Some((&line[..key_end], after_colon));
            }
            idx += 1;
        }
        return None;
    }
    if bytes.first() == Some(&b'\'') {
        let mut idx = 1usize;
        while idx < bytes.len() {
            if bytes[idx] == b'\'' {
                if bytes.get(idx + 1) == Some(&b'\'') {
                    idx += 2;
                    continue;
                }
                let key_end = idx + 1;
                let rest = line[key_end..].trim_start_matches(' ');
                let after_colon = rest.strip_prefix(':')?;
                return Some((&line[..key_end], after_colon));
            }
            idx += 1;
        }
        return None;
    }
    line.split_once(':')
}

fn sanitize_yaml_key(raw_key: &str) -> YamlKeyCheck {
    if raw_key.chars().any(char::is_control) {
        return YamlKeyCheck::Invalid;
    }
    let decoded = unquote_yaml_scalar(raw_key);
    if decoded.chars().any(char::is_control) {
        return YamlKeyCheck::Invalid;
    }
    let trimmed = decoded.trim();
    if trimmed.is_empty() {
        return YamlKeyCheck::Invalid;
    }
    if trimmed.starts_with('_') || trimmed == "wandb_version" {
        return YamlKeyCheck::IgnoredInternal;
    }
    YamlKeyCheck::Valid(trimmed.to_owned())
}

fn sanitize_yaml_value(raw_val: &str) -> Option<String> {
    let decoded = unquote_yaml_scalar(raw_val);
    if decoded.chars().any(char::is_control) {
        return None;
    }
    Some(decoded)
}

fn parse_wandb_config_yaml(
    text: &str,
    hyperparams: &mut BTreeMap<String, String>,
) -> WandbConfigParseStats {
    let mut current_top_key: Option<String> = None;
    let mut skip_section = false;
    let mut nested_value_indent: Option<usize> = None;
    let mut stats = WandbConfigParseStats::default();

    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" || trimmed == "..." {
            continue;
        }

        let indent = line
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();

        if indent == 0 {
            current_top_key = None;
            skip_section = false;
            nested_value_indent = None;

            let Some((raw_key, raw_rest)) = split_yaml_key_value(line) else {
                continue;
            };
            let key = match sanitize_yaml_key(raw_key) {
                YamlKeyCheck::Valid(valid_key) => valid_key,
                YamlKeyCheck::IgnoredInternal => {
                    skip_section = true;
                    continue;
                }
                YamlKeyCheck::Invalid => {
                    stats.skipped_entries = stats.skipped_entries.saturating_add(1);
                    skip_section = true;
                    continue;
                }
            };
            let rest = strip_yaml_inline_comment(raw_rest).trim();
            if rest.is_empty() {
                current_top_key = Some(key);
            } else if !matches!(rest, "|" | ">" | "|-" | ">-" | "|+" | ">+") {
                let Some(val) = sanitize_yaml_value(rest) else {
                    stats.skipped_entries = stats.skipped_entries.saturating_add(1);
                    continue;
                };
                if insert_hyperparam(hyperparams, key, val) {
                    stats.hit_cap = true;
                }
            }
            continue;
        }

        if skip_section {
            continue;
        }

        if let Some(block_indent) = nested_value_indent {
            if indent > block_indent {
                continue;
            }
            nested_value_indent = None;
        }

        let Some(top_key) = current_top_key.as_ref() else {
            continue;
        };
        let Some((sub_key_raw, sub_rest_raw)) = split_yaml_key_value(trimmed) else {
            continue;
        };
        if unquote_yaml_scalar(sub_key_raw.trim()) != "value" {
            continue;
        }
        let sub_rest = strip_yaml_inline_comment(sub_rest_raw).trim();
        if sub_rest.is_empty() || matches!(sub_rest, "|" | ">" | "|-" | ">-" | "|+" | ">+") {
            nested_value_indent = Some(indent);
            continue;
        }
        let Some(val) = sanitize_yaml_value(sub_rest) else {
            stats.skipped_entries = stats.skipped_entries.saturating_add(1);
            current_top_key = None;
            continue;
        };
        if insert_hyperparam(hyperparams, top_key.clone(), val) {
            stats.hit_cap = true;
        }
        current_top_key = None;
    }

    stats
}

fn insert_hyperparam(
    hyperparams: &mut BTreeMap<String, String>,
    key: String,
    value: String,
) -> bool {
    if !hyperparams.contains_key(&key) && hyperparams.len() >= MAX_HYPERPARAMS {
        return true;
    }
    let truncated_val = truncate_utf8_bytes(&value, MAX_HYPERPARAM_VALUE_BYTES);
    hyperparams.insert(key, truncated_val);
    false
}

fn strip_yaml_inline_comment(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for (idx, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && b == b'\\' {
            escaped = true;
            continue;
        }
        if !in_single && b == b'"' {
            in_double = !in_double;
            continue;
        }
        if !in_double && b == b'\'' {
            in_single = !in_single;
            continue;
        }
        if !in_single
            && !in_double
            && b == b'#'
            && (idx == 0 || matches!(bytes[idx - 1], b' ' | b'\t'))
        {
            return &raw[..idx];
        }
    }
    raw
}

fn decode_hex_escape(chars: &mut std::str::Chars<'_>, digits: usize) -> Option<char> {
    let mut probe = chars.clone();
    let mut value = 0u32;
    for _ in 0..digits {
        let ch = probe.next()?;
        let digit = ch.to_digit(16)?;
        value = (value << 4) | digit;
    }
    let decoded = char::from_u32(value)?;
    *chars = probe;
    Some(decoded)
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('0') => out.push('\0'),
                    Some('a') => out.push('\u{0007}'),
                    Some('b') => out.push('\u{0008}'),
                    Some('v') => out.push('\u{000B}'),
                    Some('f') => out.push('\u{000C}'),
                    Some('e') => out.push('\u{001B}'),
                    Some('x') => {
                        if let Some(decoded) = decode_hex_escape(&mut chars, 2) {
                            out.push(decoded);
                        } else {
                            out.push('\\');
                            out.push('x');
                        }
                    }
                    Some('u') => {
                        if let Some(decoded) = decode_hex_escape(&mut chars, 4) {
                            out.push(decoded);
                        } else {
                            out.push('\\');
                            out.push('u');
                        }
                    }
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    if trimmed.len() >= 2 && trimmed.starts_with('\'') && trimmed.ends_with('\'') {
        let inner = &trimmed[1..trimmed.len() - 1];
        return inner.replace("''", "'");
    }
    trimmed.to_owned()
}

fn strip_control_chars(raw: &str) -> String {
    raw.chars().filter(|ch| !ch.is_control()).collect()
}

fn sanitize_source_path(raw: &str) -> String {
    let cleaned = strip_control_chars(raw);
    if cleaned.trim().is_empty() {
        "<unknown>".to_owned()
    } else {
        cleaned
    }
}

fn sanitize_degraded_note(raw: &str) -> Option<String> {
    let cleaned = strip_control_chars(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(truncate_utf8_bytes(trimmed, MAX_DEGRADED_NOTE_BYTES))
    }
}

fn unavailable_external_summary(path: &Path, reason: impl AsRef<str>) -> ExternalRunSummary {
    ExternalRunSummary {
        path: sanitize_source_path(&path.to_string_lossy()),
        format: "unknown".to_owned(),
        status: "unavailable".to_owned(),
        metrics: Vec::new(),
        hyperparams: BTreeMap::new(),
        skipped_records: 0,
        degraded_note: sanitize_degraded_note(reason.as_ref()),
    }
}

pub fn external_run_parse_result_to_summary(res: &ExternalRunParseResult) -> ExternalRunSummary {
    let format = match res.format {
        Some(ExternalRunFormat::Tfevents) => "tfevents",
        Some(ExternalRunFormat::WandbOffline) => "wandb_offline",
        None => "unknown",
    };
    let status = match res.status {
        ExternalRunStatus::Ok => "ok",
        ExternalRunStatus::Degraded => "degraded",
        ExternalRunStatus::Unavailable => "unavailable",
    };
    let metrics = res
        .metrics
        .values()
        .filter_map(|series| {
            let tag = sanitize_metric_tag(&series.tag)?.to_owned();
            Some(ExternalRunMetric {
                tag,
                min_value: series.min.filter(|val| val.is_finite()),
                max_value: series.max.filter(|val| val.is_finite()),
                last_value: series.last.filter(|val| val.is_finite()),
                last_step: series.last_step,
                count: series.count,
            })
        })
        .collect();
    let mut hyperparams = BTreeMap::new();
    for (raw_key, raw_value) in &res.hyperparams {
        if hyperparams.len() >= MAX_HYPERPARAMS {
            break;
        }
        let cleaned_key = strip_control_chars(raw_key);
        let key = cleaned_key.trim();
        if key.is_empty() {
            continue;
        }
        let cleaned_val = strip_control_chars(raw_value);
        let val = truncate_utf8_bytes(&cleaned_val, MAX_HYPERPARAM_VALUE_BYTES);
        hyperparams.insert(key.to_owned(), val);
    }
    ExternalRunSummary {
        path: sanitize_source_path(&res.source_path),
        format: format.to_owned(),
        status: status.to_owned(),
        metrics,
        hyperparams,
        skipped_records: res.skipped_records,
        degraded_note: res.reason.as_deref().and_then(sanitize_degraded_note),
    }
}

fn dir_contains_tfevents(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let entry_path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&entry_path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(TFEVENTS_FILE_PREFIX))
        {
            return true;
        }
    }
    false
}

fn dir_looks_like_wandb_offline(dir: &Path) -> bool {
    for marker in WANDB_MARKER_FILES {
        if std::fs::symlink_metadata(dir.join(marker)).is_ok() {
            return true;
        }
    }
    let files_dir = dir.join("files");
    if let Ok(meta) = std::fs::symlink_metadata(&files_dir)
        && (meta.file_type().is_dir() || meta.file_type().is_symlink())
    {
        if meta.file_type().is_symlink() {
            return true;
        }
        for marker in WANDB_MARKER_FILES {
            if std::fs::symlink_metadata(files_dir.join(marker)).is_ok() {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultExternalRunReader;

impl ExternalRunReader for DefaultExternalRunReader {
    fn read_external_run(&self, path: &Path) -> ExternalRunSummary {
        let meta = match std::fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(err) => {
                return unavailable_external_summary(
                    path,
                    format!("external run path unavailable: {}", err.kind()),
                );
            }
        };
        let file_type = meta.file_type();
        if file_type.is_symlink() {
            return unavailable_external_summary(path, "symlink paths are not permitted");
        }
        if file_type.is_file() {
            let file_name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if file_name.starts_with(TFEVENTS_FILE_PREFIX) || file_name.contains("tfevents") {
                let parsed = read_tfevents_path(path);
                return external_run_parse_result_to_summary(&parsed);
            }
            if file_name == "wandb-summary.json" {
                let Some(parent) = path.parent() else {
                    return unavailable_external_summary(
                        path,
                        "wandb-summary.json has no parent directory",
                    );
                };
                let parsed = read_wandb_offline_dir(parent);
                let mut summary = external_run_parse_result_to_summary(&parsed);
                summary.path = sanitize_source_path(&path.to_string_lossy());
                return summary;
            }
            return unavailable_external_summary(path, "unrecognized external run file format");
        }
        if file_type.is_dir() {
            if dir_contains_tfevents(path) {
                let parsed = read_tfevents_path(path);
                return external_run_parse_result_to_summary(&parsed);
            }
            if dir_looks_like_wandb_offline(path) {
                let parsed = read_wandb_offline_dir(path);
                return external_run_parse_result_to_summary(&parsed);
            }
            return unavailable_external_summary(
                path,
                "unrecognized external run directory: no tfevents or offline wandb files found",
            );
        }
        unavailable_external_summary(
            path,
            "external run path is neither a regular file nor a directory",
        )
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::fmt::Write as _;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let base = std::env::temp_dir();
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            for attempt in 0..1000u32 {
                let candidate = base.join(format!("siftrun_ext_{label}_{pid}_{nanos}_{attempt}"));
                match std::fs::create_dir(&candidate) {
                    Ok(()) => return Ok(Self { path: candidate }),
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(err) => return Err(Box::new(err)),
                }
            }
            Err("failed to allocate unique temp directory".into())
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
        (actual - expected).abs() <= tol
    }

    fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn encode_len_field(field_number: u64, bytes: &[u8], out: &mut Vec<u8>) {
        encode_varint((field_number << 3) | 2, out);
        encode_varint(bytes.len() as u64, out);
        out.extend_from_slice(bytes);
    }

    fn encode_summary_value(tag: &str, value: f32) -> Vec<u8> {
        let mut out = Vec::new();
        encode_len_field(1, tag.as_bytes(), &mut out);
        encode_varint((2 << 3) | 5, &mut out);
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    fn encode_scalar_event(wall_time: f64, step: i64, entries: &[(&str, f32)]) -> Vec<u8> {
        let mut summary = Vec::new();
        for &(tag, val) in entries {
            let value_msg = encode_summary_value(tag, val);
            encode_len_field(1, &value_msg, &mut summary);
        }
        let mut event = Vec::new();
        encode_varint((1 << 3) | 1, &mut event);
        event.extend_from_slice(&wall_time.to_le_bytes());
        encode_varint(2 << 3, &mut event);
        encode_varint(step as u64, &mut event);
        encode_len_field(5, &summary, &mut event);
        event
    }

    fn wrap_tfrecord(payload: &[u8]) -> Vec<u8> {
        let len_bytes = (payload.len() as u64).to_le_bytes();
        let len_crc = masked_crc32c(&len_bytes).to_le_bytes();
        let data_crc = masked_crc32c(payload).to_le_bytes();
        let mut record = Vec::with_capacity(16 + payload.len());
        record.extend_from_slice(&len_bytes);
        record.extend_from_slice(&len_crc);
        record.extend_from_slice(payload);
        record.extend_from_slice(&data_crc);
        record
    }

    #[test]
    fn crc32c_matches_rfc3720_test_vector_and_mask_formula() {
        let crc = crc32c(b"123456789");
        assert_eq!(crc, 0xE306_9283);
        let expected_masked = crc.rotate_right(15).wrapping_add(0xA282_EAD8);
        assert_eq!(masked_crc32c(b"123456789"), expected_masked);
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(masked_crc32c(b""), 0xA282_EAD8);
    }

    #[test]
    fn parses_authentic_binary_tfrecord_events_with_three_steps() -> Result<(), Box<dyn Error>> {
        let mut stream = Vec::new();
        let mut file_ver_event = Vec::new();
        encode_varint((1 << 3) | 1, &mut file_ver_event);
        file_ver_event.extend_from_slice(&1_700_000_000.0f64.to_le_bytes());
        encode_len_field(3, b"brain.Event:2", &mut file_ver_event);
        stream.extend_from_slice(&wrap_tfrecord(&file_ver_event));

        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_001.0,
            10,
            &[("train/loss", 2.0), ("val/acc", 0.55)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_002.0,
            20,
            &[("train/loss", 1.25), ("val/acc", 0.72)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_003.0,
            30,
            &[("train/loss", 0.5), ("val/acc", 0.85)],
        )));

        let result = parse_tfevents_bytes(&stream);
        assert_eq!(result.format, Some(ExternalRunFormat::Tfevents));
        assert_eq!(result.status, ExternalRunStatus::Ok);
        assert_eq!(result.skipped_records, 0);
        assert!(!result.truncated);
        assert_eq!(result.reason, None);
        assert_eq!(result.metrics.len(), 2);

        let loss = result
            .metrics
            .get("train/loss")
            .ok_or("missing train/loss")?;
        assert_eq!(loss.tag, "train/loss");
        assert_eq!(loss.count, 3);
        assert_eq!(loss.non_finite_count, 0);
        assert_eq!(loss.last_step, Some(30));
        assert!(approx_eq(loss.min.ok_or("min")?, 0.5, 1e-6));
        assert!(approx_eq(loss.max.ok_or("max")?, 2.0, 1e-6));
        assert!(approx_eq(loss.last.ok_or("last")?, 0.5, 1e-6));

        let acc = result.metrics.get("val/acc").ok_or("missing val/acc")?;
        assert_eq!(acc.tag, "val/acc");
        assert_eq!(acc.count, 3);
        assert_eq!(acc.non_finite_count, 0);
        assert_eq!(acc.last_step, Some(30));
        assert!(approx_eq(acc.min.ok_or("min")?, 0.55, 1e-5));
        assert!(approx_eq(acc.max.ok_or("max")?, 0.85, 1e-5));
        assert!(approx_eq(acc.last.ok_or("last")?, 0.85, 1e-5));

        let serialized = serde_json::to_string(&result)?;
        assert!(serialized.contains("\"format\":\"tfevents\""));
        assert!(serialized.contains("\"status\":\"ok\""));
        Ok(())
    }

    #[test]
    fn non_finite_simple_values_increment_counter_without_poisoning_series()
    -> Result<(), Box<dyn Error>> {
        let mut stream = Vec::new();
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_001.0,
            1,
            &[("train/loss", 1.5), ("only_nan", f32::NAN)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_002.0,
            2,
            &[("train/loss", f32::NAN), ("grad/norm", f32::INFINITY)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_003.0,
            3,
            &[("train/loss", f32::NEG_INFINITY), ("grad/norm", 4.0)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_004.0,
            4,
            &[("train/loss", 0.75)],
        )));

        let result = parse_tfevents_bytes(&stream);
        assert_eq!(result.status, ExternalRunStatus::Ok);

        let loss = result
            .metrics
            .get("train/loss")
            .ok_or("missing train/loss")?;
        assert_eq!(loss.count, 2);
        assert_eq!(loss.non_finite_count, 2);
        assert!(approx_eq(loss.min.ok_or("min")?, 0.75, 1e-6));
        assert!(approx_eq(loss.max.ok_or("max")?, 1.5, 1e-6));
        assert!(approx_eq(loss.last.ok_or("last")?, 0.75, 1e-6));
        assert_eq!(loss.last_step, Some(4));

        let grad = result.metrics.get("grad/norm").ok_or("missing grad/norm")?;
        assert_eq!(grad.count, 1);
        assert_eq!(grad.non_finite_count, 1);
        assert!(approx_eq(grad.min.ok_or("min")?, 4.0, 1e-6));
        assert!(approx_eq(grad.max.ok_or("max")?, 4.0, 1e-6));
        assert!(approx_eq(grad.last.ok_or("last")?, 4.0, 1e-6));
        assert_eq!(grad.last_step, Some(3));

        let only_nan = result.metrics.get("only_nan").ok_or("missing only_nan")?;
        assert_eq!(only_nan.count, 0);
        assert_eq!(only_nan.non_finite_count, 1);
        assert_eq!(only_nan.min, None);
        assert_eq!(only_nan.max, None);
        assert_eq!(only_nan.last, None);
        assert_eq!(only_nan.last_step, None);
        Ok(())
    }

    #[test]
    fn handles_corrupt_crc_oversized_length_malformed_varint_and_truncation()
    -> Result<(), Box<dyn Error>> {
        let valid_first = wrap_tfrecord(&encode_scalar_event(
            1_700_000_001.0,
            1,
            &[("train/loss", 1.25)],
        ));

        let mut bad_len_crc = valid_first.clone();
        let mut corrupt_second = wrap_tfrecord(&encode_scalar_event(
            1_700_000_002.0,
            2,
            &[("train/loss", 0.5)],
        ));
        corrupt_second[8] ^= 0xFF;
        bad_len_crc.extend_from_slice(&corrupt_second);
        let res_len_crc = parse_tfevents_bytes(&bad_len_crc);
        assert_eq!(res_len_crc.status, ExternalRunStatus::Degraded);
        assert_eq!(res_len_crc.skipped_records, 1);
        assert_eq!(
            res_len_crc.metrics.get("train/loss").map(|s| s.count),
            Some(1)
        );

        let mut bad_data_crc = valid_first.clone();
        let mut corrupt_data = wrap_tfrecord(&encode_scalar_event(
            1_700_000_002.0,
            2,
            &[("train/loss", 0.5)],
        ));
        let last_idx = corrupt_data.len() - 1;
        corrupt_data[last_idx] ^= 0x01;
        bad_data_crc.extend_from_slice(&corrupt_data);
        let res_data_crc = parse_tfevents_bytes(&bad_data_crc);
        assert_eq!(res_data_crc.status, ExternalRunStatus::Degraded);
        assert_eq!(res_data_crc.skipped_records, 1);
        assert_eq!(
            res_data_crc.metrics.get("train/loss").map(|s| s.count),
            Some(1)
        );

        let mut oversized = valid_first.clone();
        let huge_len = ((MAX_RECORD_BYTES as u64) + 1).to_le_bytes();
        oversized.extend_from_slice(&huge_len);
        oversized.extend_from_slice(&masked_crc32c(&huge_len).to_le_bytes());
        let res_oversized = parse_tfevents_bytes(&oversized);
        assert_eq!(res_oversized.status, ExternalRunStatus::Degraded);
        assert_eq!(res_oversized.skipped_records, 1);
        assert_eq!(
            res_oversized.metrics.get("train/loss").map(|s| s.count),
            Some(1)
        );

        let mut malformed_proto = valid_first.clone();
        let overlong_varint_payload = [
            0x10u8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
        ];
        malformed_proto.extend_from_slice(&wrap_tfrecord(&overlong_varint_payload));
        let bad_wire_type_payload = [(9u8 << 3) | 3];
        malformed_proto.extend_from_slice(&wrap_tfrecord(&bad_wire_type_payload));
        let truncated_submsg_payload = [(5u8 << 3) | 2, 0x20, 0x0A, 0x01];
        malformed_proto.extend_from_slice(&wrap_tfrecord(&truncated_submsg_payload));
        malformed_proto.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_005.0,
            5,
            &[("train/loss", 0.25)],
        )));
        let res_proto = parse_tfevents_bytes(&malformed_proto);
        assert_eq!(res_proto.status, ExternalRunStatus::Degraded);
        assert_eq!(res_proto.skipped_records, 3);
        let loss = res_proto
            .metrics
            .get("train/loss")
            .ok_or("missing preserved train/loss")?;
        assert_eq!(loss.count, 2);
        assert_eq!(loss.last_step, Some(5));
        assert!(approx_eq(loss.last.ok_or("last")?, 0.25, 1e-6));

        let mut truncated_tail = valid_first.clone();
        truncated_tail.extend_from_slice(&valid_first[..10]);
        let res_trunc = parse_tfevents_bytes(&truncated_tail);
        assert_eq!(res_trunc.status, ExternalRunStatus::Degraded);
        assert_eq!(res_trunc.skipped_records, 1);
        assert!(!res_trunc.truncated);
        assert_eq!(
            res_trunc.metrics.get("train/loss").map(|s| s.count),
            Some(1)
        );

        let only_corrupt = parse_tfevents_bytes(&[0x01, 0x02, 0x03, 0x04, 0x05]);
        assert_eq!(only_corrupt.status, ExternalRunStatus::Unavailable);
        assert_eq!(only_corrupt.skipped_records, 1);
        Ok(())
    }

    #[test]
    fn reads_tfevents_directory_and_enforces_byte_and_file_caps() -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("tfevents_dir")?;
        let rec1 = wrap_tfrecord(&encode_scalar_event(1_700_000_001.0, 1, &[("loss", 2.0)]));
        let rec2 = wrap_tfrecord(&encode_scalar_event(1_700_000_002.0, 2, &[("loss", 1.0)]));
        let rec3 = wrap_tfrecord(&encode_scalar_event(1_700_000_003.0, 3, &[("loss", 0.5)]));

        std::fs::write(temp.path().join("events.out.tfevents.001"), &rec1)?;
        std::fs::write(temp.path().join("events.out.tfevents.002"), &rec2)?;
        std::fs::write(temp.path().join("events.out.tfevents.003"), &rec3)?;
        std::fs::write(temp.path().join("unrelated.bin"), b"ignored")?;

        let full = read_tfevents_path(temp.path());
        assert_eq!(full.status, ExternalRunStatus::Ok);
        assert_eq!(full.format, Some(ExternalRunFormat::Tfevents));
        assert!(!full.truncated);
        let loss = full.metrics.get("loss").ok_or("missing loss")?;
        assert_eq!(loss.count, 3);
        assert_eq!(loss.last_step, Some(3));
        assert!(approx_eq(loss.last.ok_or("last")?, 0.5, 1e-6));

        let byte_capped = read_tfevents_path_with_limits(
            temp.path(),
            (rec1.len() + 10) as u64,
            MAX_RECORD_BYTES,
            MAX_TFEVENTS_FILES,
        );
        assert_eq!(byte_capped.status, ExternalRunStatus::Degraded);
        assert!(byte_capped.truncated);
        assert_eq!(byte_capped.metrics.get("loss").map(|s| s.count), Some(1));
        assert_eq!(
            byte_capped.metrics.get("loss").and_then(|s| s.last_step),
            Some(1)
        );

        let exact_boundary_capped = read_tfevents_path_with_limits(
            temp.path(),
            rec1.len() as u64,
            MAX_RECORD_BYTES,
            MAX_TFEVENTS_FILES,
        );
        assert_eq!(exact_boundary_capped.status, ExternalRunStatus::Degraded);
        assert!(exact_boundary_capped.truncated);
        assert_eq!(exact_boundary_capped.skipped_records, 0);
        assert_eq!(
            exact_boundary_capped.metrics.get("loss").map(|s| s.count),
            Some(1)
        );

        let file_capped =
            read_tfevents_path_with_limits(temp.path(), MAX_TOTAL_BYTES, MAX_RECORD_BYTES, 2);
        assert_eq!(file_capped.status, ExternalRunStatus::Degraded);
        assert!(file_capped.truncated);
        assert_eq!(file_capped.metrics.get("loss").map(|s| s.count), Some(2));
        assert_eq!(
            file_capped.metrics.get("loss").and_then(|s| s.last_step),
            Some(2)
        );

        let single_file = read_tfevents_path(&temp.path().join("events.out.tfevents.001"));
        assert_eq!(single_file.status, ExternalRunStatus::Ok);
        assert_eq!(single_file.metrics.get("loss").map(|s| s.count), Some(1));

        let empty_dir = TempDirGuard::new("tfevents_empty")?;
        let empty_res = read_tfevents_path(empty_dir.path());
        assert_eq!(empty_res.status, ExternalRunStatus::Unavailable);
        assert!(empty_res.reason.is_some());
        Ok(())
    }

    #[test]
    fn reads_wandb_offline_summary_and_nested_config_yaml() -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("wandb_summary")?;
        let files_dir = temp.path().join("files");
        std::fs::create_dir(&files_dir)?;

        std::fs::write(
            temp.path().join("run-offline-001.wandb"),
            b"\x00\x01\x02binary-must-never-be-opened",
        )?;
        std::fs::write(
            files_dir.join("wandb-summary.json"),
            concat!(
                "{",
                "\"_step\": 42, ",
                "\"_runtime\": 128.4, ",
                "\"_timestamp\": 1700000100.0, ",
                "\"_wandb\": {\"runtime\": 128}, ",
                "\"train/loss\": 0.3125, ",
                "\"val/acc\": 91.5, ",
                "\"label\": \"best\", ",
                "\"nested\": {\"a\": 1}",
                "}"
            ),
        )?;
        std::fs::write(
            files_dir.join("config.yaml"),
            concat!(
                "wandb_version: 1\n",
                "\n",
                "_wandb:\n",
                "  desc: null\n",
                "  value:\n",
                "    python_version: 3.11.4\n",
                "    cli_version: 0.17.0\n",
                "lr:\n",
                "  desc: null\n",
                "  value: 0.001\n",
                "batch_size:\n",
                "  desc: \"Mini-batch size\"\n",
                "  value: 64 # tuned\n",
                "optimizer: \"adamw\"\n",
                "model_arch:\n",
                "  desc: null\n",
                "  value:\n",
                "    layers: 12\n",
                "long_desc: \"",
                "αβγδεζηθικλμνξοπρστυφχψωαβγδεζηθικλμνξοπ",
                "\"\n"
            ),
        )?;
        std::fs::write(
            files_dir.join("output.log"),
            "step=999 ignored_fallback_metric=7.77\n",
        )?;

        let result = read_wandb_offline_dir(temp.path());
        assert_eq!(result.format, Some(ExternalRunFormat::WandbOffline));
        assert_eq!(result.status, ExternalRunStatus::Ok);
        assert_eq!(result.skipped_records, 0);
        assert!(!result.truncated);
        assert_eq!(result.reason, None);
        assert_eq!(result.metrics.len(), 2);
        assert!(!result.metrics.contains_key("_step"));
        assert!(!result.metrics.contains_key("_runtime"));
        assert!(!result.metrics.contains_key("_timestamp"));
        assert!(!result.metrics.contains_key("_wandb"));
        assert!(!result.metrics.contains_key("ignored_fallback_metric"));

        let loss = result
            .metrics
            .get("train/loss")
            .ok_or("missing train/loss")?;
        assert!(approx_eq(loss.last.ok_or("last")?, 0.3125, 1e-6));
        assert!(approx_eq(loss.min.ok_or("min")?, 0.3125, 1e-6));
        assert!(approx_eq(loss.max.ok_or("max")?, 0.3125, 1e-6));
        assert_eq!(loss.last_step, Some(42));
        assert_eq!(loss.count, 1);

        let acc = result.metrics.get("val/acc").ok_or("missing val/acc")?;
        assert!(approx_eq(acc.last.ok_or("last")?, 91.5, 1e-6));
        assert_eq!(acc.last_step, Some(42));

        assert_eq!(
            result.hyperparams.get("lr").map(String::as_str),
            Some("0.001")
        );
        assert_eq!(
            result.hyperparams.get("batch_size").map(String::as_str),
            Some("64")
        );
        assert_eq!(
            result.hyperparams.get("optimizer").map(String::as_str),
            Some("adamw")
        );
        assert!(!result.hyperparams.contains_key("_wandb"));
        assert!(!result.hyperparams.contains_key("wandb_version"));
        assert!(!result.hyperparams.contains_key("model_arch"));
        let long_desc = result
            .hyperparams
            .get("long_desc")
            .ok_or("missing long_desc")?;
        assert!(long_desc.len() <= MAX_HYPERPARAM_VALUE_BYTES);
        assert!(!long_desc.is_empty());
        Ok(())
    }

    #[test]
    fn wandb_falls_back_to_tailed_output_log_and_enforces_hyperparam_cap()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("wandb_fallback")?;
        let files_dir = temp.path().join("files");
        std::fs::create_dir(&files_dir)?;

        let mut cfg = String::new();
        for idx in 0..40 {
            let _ = writeln!(cfg, "hp_{idx:02}: {idx}");
        }
        std::fs::write(files_dir.join("config.yaml"), cfg)?;

        let mut big_log = String::with_capacity(80_000);
        big_log.push_str("step=1 early_metric=9.99\n");
        for idx in 0..1400 {
            let _ = writeln!(
                big_log,
                "2026-12-30 INFO filler line number {idx:04} padding_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
            );
        }
        big_log.push_str("step=100 loss=0.450 acc=88.5%\n");
        big_log.push_str("step=101 loss=0.320 acc=91.0%\n");
        assert!(big_log.len() > MAX_WANDB_OUTPUT_LOG_TAIL_BYTES as usize);
        std::fs::write(files_dir.join("output.log"), big_log)?;

        let result = read_wandb_offline_dir(temp.path());
        assert_eq!(result.format, Some(ExternalRunFormat::WandbOffline));
        assert_eq!(result.status, ExternalRunStatus::Degraded);
        assert!(result.truncated);
        assert_eq!(result.hyperparams.len(), MAX_HYPERPARAMS);
        assert!(!result.metrics.contains_key("early_metric"));

        let loss = result.metrics.get("loss").ok_or("missing fallback loss")?;
        assert_eq!(loss.count, 2);
        assert_eq!(loss.last_step, Some(101));
        assert!(approx_eq(loss.min.ok_or("min")?, 0.32, 1e-6));
        assert!(approx_eq(loss.max.ok_or("max")?, 0.45, 1e-6));
        assert!(approx_eq(loss.last.ok_or("last")?, 0.32, 1e-6));

        let acc = result.metrics.get("acc").ok_or("missing fallback acc")?;
        assert_eq!(acc.count, 2);
        assert_eq!(acc.last_step, Some(101));
        assert!(approx_eq(acc.last.ok_or("last")?, 91.0, 1e-6));

        let missing_res = read_wandb_offline_dir(&temp.path().join("does_not_exist"));
        assert_eq!(missing_res.status, ExternalRunStatus::Unavailable);
        assert_eq!(missing_res.format, None);
        assert!(missing_res.reason.is_some());

        let empty_dir = TempDirGuard::new("wandb_empty")?;
        let empty_res = read_wandb_offline_dir(empty_dir.path());
        assert_eq!(empty_res.status, ExternalRunStatus::Unavailable);
        assert_eq!(empty_res.format, None);
        assert!(empty_res.reason.is_some());
        Ok(())
    }

    #[test]
    fn rejects_file_and_directory_symlinks_for_tfevents_and_wandb() -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("symlink_reject")?;
        let outside = TempDirGuard::new("symlink_outside")?;

        let real_event_file = outside.path().join("events.out.tfevents.real");
        std::fs::write(
            &real_event_file,
            wrap_tfrecord(&encode_scalar_event(
                1_700_000_001.0,
                1,
                &[("secret/loss", 0.1)],
            )),
        )?;

        let real_wandb_dir = outside.path().join("real_wandb");
        std::fs::create_dir(&real_wandb_dir)?;
        std::fs::write(
            real_wandb_dir.join("wandb-summary.json"),
            "{\"_step\": 1, \"secret_metric\": 1.0}",
        )?;

        let file_link = temp.path().join("events.out.tfevents.link");
        let dir_link = temp.path().join("linked_dir");
        let wandb_dir_link = temp.path().join("linked_wandb");

        let file_link_created = {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&real_event_file, &file_link).is_ok()
            }
            #[cfg(windows)]
            {
                std::os::windows::fs::symlink_file(&real_event_file, &file_link).is_ok()
            }
        };
        let dir_link_created = {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(outside.path(), &dir_link).is_ok()
                    && std::os::unix::fs::symlink(&real_wandb_dir, &wandb_dir_link).is_ok()
            }
            #[cfg(windows)]
            {
                std::os::windows::fs::symlink_dir(outside.path(), &dir_link).is_ok()
                    && std::os::windows::fs::symlink_dir(&real_wandb_dir, &wandb_dir_link).is_ok()
            }
        };

        if file_link_created {
            let direct_res = read_tfevents_path(&file_link);
            assert_eq!(direct_res.status, ExternalRunStatus::Unavailable);
            assert!(direct_res.metrics.is_empty());

            let dir_scan_res = read_tfevents_path(temp.path());
            assert_eq!(dir_scan_res.status, ExternalRunStatus::Unavailable);
            assert!(dir_scan_res.metrics.is_empty());

            let wandb_child_test = temp.path().join("wandb_child_symlink");
            std::fs::create_dir(&wandb_child_test)?;
            let summary_link = wandb_child_test.join("wandb-summary.json");
            let child_link_created = {
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(
                        real_wandb_dir.join("wandb-summary.json"),
                        &summary_link,
                    )
                    .is_ok()
                }
                #[cfg(windows)]
                {
                    std::os::windows::fs::symlink_file(
                        real_wandb_dir.join("wandb-summary.json"),
                        &summary_link,
                    )
                    .is_ok()
                }
            };
            if child_link_created {
                let child_res = read_wandb_offline_dir(&wandb_child_test);
                assert_eq!(child_res.status, ExternalRunStatus::Unavailable);
                assert!(child_res.metrics.is_empty());
                assert!(child_res.skipped_records >= 1);
            }
        }

        if dir_link_created {
            let tf_dir_res = read_tfevents_path(&dir_link);
            assert_eq!(tf_dir_res.status, ExternalRunStatus::Unavailable);
            assert!(tf_dir_res.metrics.is_empty());

            let wb_dir_res = read_wandb_offline_dir(&wandb_dir_link);
            assert_eq!(wb_dir_res.status, ExternalRunStatus::Unavailable);
            assert!(wb_dir_res.metrics.is_empty());
        }

        let not_a_dir_res = read_wandb_offline_dir(&real_event_file);
        assert_eq!(not_a_dir_res.status, ExternalRunStatus::Unavailable);
        Ok(())
    }

    #[test]
    fn skips_unknown_protobuf_wire_types_and_handles_field_order_and_invalid_utf8()
    -> Result<(), Box<dyn Error>> {
        let mut non_scalar_value = Vec::new();
        encode_len_field(1, b"hist/weights", &mut non_scalar_value);
        encode_len_field(5, &[0x01, 0x02, 0x03, 0x04], &mut non_scalar_value);

        let mut scalar_with_unknowns = Vec::new();
        encode_varint(10 << 3, &mut scalar_with_unknowns);
        encode_varint(77, &mut scalar_with_unknowns);
        encode_varint((11 << 3) | 1, &mut scalar_with_unknowns);
        scalar_with_unknowns.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        encode_len_field(1, b"eval/f1", &mut scalar_with_unknowns);
        encode_varint((12 << 3) | 5, &mut scalar_with_unknowns);
        scalar_with_unknowns.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        encode_varint((2 << 3) | 5, &mut scalar_with_unknowns);
        scalar_with_unknowns.extend_from_slice(&0.91f32.to_le_bytes());
        encode_len_field(9, b"metadata-blob", &mut scalar_with_unknowns);

        let mut summary = Vec::new();
        encode_len_field(1, &non_scalar_value, &mut summary);
        encode_len_field(1, &scalar_with_unknowns, &mut summary);

        let mut reordered_event = Vec::new();
        encode_len_field(5, &summary, &mut reordered_event);
        encode_varint(15 << 3, &mut reordered_event);
        encode_varint(999, &mut reordered_event);
        encode_varint((16 << 3) | 1, &mut reordered_event);
        reordered_event.extend_from_slice(&123.0f64.to_le_bytes());
        encode_varint((17 << 3) | 5, &mut reordered_event);
        reordered_event.extend_from_slice(&456u32.to_le_bytes());
        encode_varint(2 << 3, &mut reordered_event);
        encode_varint(77u64, &mut reordered_event);

        let mut invalid_utf8_val = Vec::new();
        encode_len_field(1, &[0xFF, 0xFE, 0x80], &mut invalid_utf8_val);
        encode_varint((2 << 3) | 5, &mut invalid_utf8_val);
        invalid_utf8_val.extend_from_slice(&1.0f32.to_le_bytes());
        let mut invalid_utf8_summary = Vec::new();
        encode_len_field(1, &invalid_utf8_val, &mut invalid_utf8_summary);
        let mut invalid_utf8_event = Vec::new();
        encode_len_field(5, &invalid_utf8_summary, &mut invalid_utf8_event);

        let mut stream = Vec::new();
        stream.extend_from_slice(&wrap_tfrecord(&reordered_event));
        stream.extend_from_slice(&wrap_tfrecord(&[(8u8 << 3) | 4]));
        stream.extend_from_slice(&wrap_tfrecord(&[(8u8 << 3) | 6]));
        stream.extend_from_slice(&wrap_tfrecord(&[(8u8 << 3) | 7]));
        stream.extend_from_slice(&wrap_tfrecord(&invalid_utf8_event));

        let res = parse_tfevents_bytes(&stream);
        assert_eq!(res.status, ExternalRunStatus::Degraded);
        assert_eq!(res.skipped_records, 4);
        assert_eq!(res.metrics.len(), 1);
        let f1 = res.metrics.get("eval/f1").ok_or("missing eval/f1")?;
        assert_eq!(f1.count, 1);
        assert_eq!(f1.last_step, Some(77));
        assert!(approx_eq(f1.last.ok_or("last")?, 0.91, 1e-5));
        assert!(!res.metrics.contains_key("hist/weights"));

        let mut full_rec = wrap_tfrecord(&reordered_event);
        let trunc_data_crc = &full_rec[..full_rec.len() - 2];
        let res_trunc_crc = parse_tfevents_bytes(trunc_data_crc);
        assert_eq!(res_trunc_crc.status, ExternalRunStatus::Unavailable);
        assert_eq!(res_trunc_crc.skipped_records, 1);

        full_rec.truncate(14);
        let res_trunc_payload = parse_tfevents_bytes(&full_rec);
        assert_eq!(res_trunc_payload.status, ExternalRunStatus::Unavailable);
        assert_eq!(res_trunc_payload.skipped_records, 1);
        Ok(())
    }

    #[test]
    fn wandb_root_layout_corrupt_summary_fallback_and_file_byte_caps() -> Result<(), Box<dyn Error>>
    {
        let root_temp = TempDirGuard::new("wandb_root")?;
        std::fs::write(
            root_temp.path().join("wandb-summary.json"),
            "{\"_step\": 12.0, \"loss\": 0.25}",
        )?;
        std::fs::write(
            root_temp.path().join("config.yaml"),
            "seed: 7\nmodel: 'tiny-gpt'\n",
        )?;
        let root_res = read_wandb_offline_dir(root_temp.path());
        assert_eq!(root_res.status, ExternalRunStatus::Ok);
        assert_eq!(
            root_res.metrics.get("loss").and_then(|s| s.last_step),
            Some(12)
        );
        assert_eq!(
            root_res.hyperparams.get("seed").map(String::as_str),
            Some("7")
        );
        assert_eq!(
            root_res.hyperparams.get("model").map(String::as_str),
            Some("tiny-gpt")
        );

        let corrupt_temp = TempDirGuard::new("wandb_corrupt_summary")?;
        std::fs::write(
            corrupt_temp.path().join("wandb-summary.json"),
            "{broken json",
        )?;
        std::fs::write(
            corrupt_temp.path().join("output.log"),
            "step=5 loss=0.80\nstep=6 loss=NaN\nstep=7 loss=0.60\n",
        )?;
        let corrupt_res = read_wandb_offline_dir(corrupt_temp.path());
        assert_eq!(corrupt_res.status, ExternalRunStatus::Degraded);
        assert_eq!(corrupt_res.skipped_records, 1);
        let loss = corrupt_res
            .metrics
            .get("loss")
            .ok_or("missing fallback loss")?;
        assert_eq!(loss.count, 2);
        assert_eq!(loss.non_finite_count, 1);
        assert_eq!(loss.last_step, Some(7));
        assert!(approx_eq(loss.min.ok_or("min")?, 0.60, 1e-6));
        assert!(approx_eq(loss.max.ok_or("max")?, 0.80, 1e-6));

        let cap_temp = TempDirGuard::new("wandb_caps")?;
        let mut oversized_summary = String::with_capacity((MAX_WANDB_SUMMARY_BYTES as usize) + 64);
        oversized_summary.push_str("{\"pad\":\"");
        for _ in 0..((MAX_WANDB_SUMMARY_BYTES as usize) + 32) {
            oversized_summary.push('a');
        }
        oversized_summary.push_str("\",\"loss\":0.1}");
        std::fs::write(
            cap_temp.path().join("wandb-summary.json"),
            oversized_summary,
        )?;

        let mut oversized_config = String::with_capacity((MAX_WANDB_CONFIG_BYTES as usize) + 128);
        oversized_config.push_str("lr: 0.001\n");
        while oversized_config.len() <= (MAX_WANDB_CONFIG_BYTES as usize) + 64 {
            oversized_config.push_str("# padding_comment_line_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n");
        }
        std::fs::write(cap_temp.path().join("config.yaml"), oversized_config)?;

        let cap_res = read_wandb_offline_dir(cap_temp.path());
        assert_eq!(cap_res.status, ExternalRunStatus::Degraded);
        assert!(cap_res.truncated);
        assert_eq!(cap_res.skipped_records, 1);
        assert_eq!(
            cap_res.hyperparams.get("lr").map(String::as_str),
            Some("0.001")
        );
        Ok(())
    }

    fn to_core_external_run_summary(
        res: &ExternalRunParseResult,
    ) -> siftrun_core::ExternalRunSummary {
        let format = match res.format {
            Some(ExternalRunFormat::Tfevents) => "tfevents",
            Some(ExternalRunFormat::WandbOffline) => "wandb_offline",
            None => "unknown",
        };
        let status = match res.status {
            ExternalRunStatus::Ok => "ok",
            ExternalRunStatus::Degraded => "degraded",
            ExternalRunStatus::Unavailable => "unavailable",
        };
        let metrics = res
            .metrics
            .values()
            .map(|series| siftrun_core::ExternalRunMetric {
                tag: series.tag.clone(),
                min_value: series.min,
                max_value: series.max,
                last_value: series.last,
                last_step: series.last_step,
                count: series.count,
            })
            .collect();
        siftrun_core::ExternalRunSummary {
            path: res.source_path.clone(),
            format: format.to_owned(),
            status: status.to_owned(),
            metrics,
            hyperparams: res.hyperparams.clone(),
            skipped_records: res.skipped_records,
            degraded_note: res.reason.clone(),
        }
    }

    #[test]
    fn core_crc32c_and_constants_parity_with_siftrun_core() {
        assert_eq!(MAX_TOTAL_BYTES, siftrun_core::MAX_EXTERNAL_RUN_BYTES as u64);
        assert_eq!(MAX_HYPERPARAMS, siftrun_core::MAX_HYPERPARAMS_COUNT);
        assert_eq!(
            MAX_HYPERPARAM_VALUE_BYTES,
            siftrun_core::MAX_HYPERPARAM_VALUE_BYTES
        );
        assert_eq!(MAX_EXTERNAL_SERIES, 512);

        let zero_u64 = 0u64.to_le_bytes();
        let twelve_u64 = 12u64.to_le_bytes();
        let zeros_32 = [0u8; 32];
        let ones_32 = [0xFFu8; 32];
        let samples: [&[u8]; 7] = [
            b"",
            b"123456789",
            &zeros_32,
            &ones_32,
            &zero_u64,
            &twelve_u64,
            b"hello world!",
        ];
        for sample in samples {
            assert_eq!(crc32c(sample), siftrun_core::crc32c(sample));
            assert_eq!(masked_crc32c(sample), siftrun_core::masked_crc32c(sample));
        }

        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(masked_crc32c(b"123456789"), 0xC78A_B0E5);
        assert_eq!(masked_crc32c(&zero_u64), 0x0798_0329);
        assert_eq!(masked_crc32c(&twelve_u64), 0x0AFE_C8F4);
        assert_eq!(masked_crc32c(b"hello world!"), 0x5171_7E6E);
    }

    #[test]
    fn wandb_config_yaml_rejects_control_and_whitespace_only_keys_and_values()
    -> Result<(), Box<dyn Error>> {
        let yaml = concat!(
            "wandb_version: 1\n",
            "_wandb:\n",
            "  value:\n",
            "    cli_version: 0.17.0\n",
            "\"   \": 1\n",
            "'   ': 2\n",
            "\"\": 3\n",
            "\"bad\\nkey\": 4\n",
            "\"bad\\tkey\": 5\n",
            "\"bad\\rkey\": 6\n",
            "\"bad\\0key\": 7\n",
            "\"trail\\n\": 8\n",
            "\"\\tlead\": 9\n",
            "\"hex\\x1bkey\": 10\n",
            "\"uni\\u0007key\": 11\n",
            "raw\ttab: 12\n",
            "\"nested\\nkey\":\n",
            "  desc: null\n",
            "  value: 99\n",
            "bad_inline_nl: \"line1\\nline2\"\n",
            "bad_inline_tab: \"a\\tb\"\n",
            "bad_inline_nul: \"a\\0b\"\n",
            "bad_nested_val:\n",
            "  desc: null\n",
            "  value: \"bad\\rval\"\n",
            "lr: 0.001\n",
            "\"  padded_key  \": \"clean_val\"\n",
            "\"colon:key\": \"ok\"\n",
            "nested_ok:\n",
            "  desc: \"valid\"\n",
            "  value: 42\n"
        );

        let mut direct_hp = BTreeMap::new();
        let stats = parse_wandb_config_yaml(yaml, &mut direct_hp);
        assert!(!stats.hit_cap);
        assert_eq!(stats.skipped_entries, 17);
        assert_eq!(direct_hp.len(), 4);
        assert_eq!(direct_hp.get("lr").map(String::as_str), Some("0.001"));
        assert_eq!(
            direct_hp.get("padded_key").map(String::as_str),
            Some("clean_val")
        );
        assert_eq!(direct_hp.get("colon:key").map(String::as_str), Some("ok"));
        assert_eq!(direct_hp.get("nested_ok").map(String::as_str), Some("42"));

        let temp = TempDirGuard::new("wandb_yaml_sanitize")?;
        let files_dir = temp.path().join("files");
        std::fs::create_dir(&files_dir)?;
        std::fs::write(files_dir.join("config.yaml"), yaml)?;
        std::fs::write(
            files_dir.join("wandb-summary.json"),
            "{\"_step\": 5, \"train/loss\": 0.42}",
        )?;

        let res = read_wandb_offline_dir(temp.path());
        assert_eq!(res.format, Some(ExternalRunFormat::WandbOffline));
        assert_eq!(res.status, ExternalRunStatus::Degraded);
        assert_eq!(res.skipped_records, 17);
        assert_eq!(res.hyperparams, direct_hp);
        to_core_external_run_summary(&res).validate()?;
        Ok(())
    }

    #[test]
    fn rejects_empty_whitespace_and_control_metric_tags_in_tfevents_and_wandb()
    -> Result<(), Box<dyn Error>> {
        let mut stream = Vec::new();
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_001.0,
            10,
            &[
                ("train/loss", 1.25),
                ("", 9.0),
                ("   ", 8.0),
                ("bad\ntag", 7.0),
                ("bad\ttag", 6.0),
                ("bad\0tag", 5.0),
                ("  padded/acc  ", 0.9),
            ],
        )));

        let tf_res = parse_tfevents_bytes(&stream);
        assert_eq!(tf_res.status, ExternalRunStatus::Degraded);
        assert_eq!(tf_res.skipped_records, 5);
        assert!(!tf_res.truncated);
        assert_eq!(tf_res.metrics.len(), 2);
        assert!(tf_res.metrics.contains_key("train/loss"));
        assert!(tf_res.metrics.contains_key("padded/acc"));
        to_core_external_run_summary(&tf_res).validate()?;

        let summary_json = concat!(
            "{",
            "\"_step\": 10,",
            "\"val/loss\": 0.4,",
            "\"\": 1.0,",
            "\"   \": 2.0,",
            "\"bad\\ntag\": 3.0,",
            "\"bad\\ttag\": 4.0,",
            "\"  trimmed/acc  \": 0.9",
            "}"
        );
        let mut wb_metrics = BTreeMap::new();
        let wb_stats = parse_wandb_summary_bytes(summary_json.as_bytes(), &mut wb_metrics)
            .map_err(|err| err.to_owned())?;
        assert_eq!(wb_stats.skipped_records, 4);
        assert!(wb_stats.invalid_tags);
        assert!(!wb_stats.truncated);
        assert!(!wb_stats.series_cap_reached);
        assert_eq!(wb_metrics.len(), 2);
        assert!(wb_metrics.contains_key("val/loss"));
        assert!(wb_metrics.contains_key("trimmed/acc"));

        let temp = TempDirGuard::new("wandb_bad_tags")?;
        std::fs::write(temp.path().join("wandb-summary.json"), summary_json)?;
        let wb_res = read_wandb_offline_dir(temp.path());
        assert_eq!(wb_res.status, ExternalRunStatus::Degraded);
        assert_eq!(wb_res.skipped_records, 4);
        assert_eq!(wb_res.metrics.len(), 2);
        to_core_external_run_summary(&wb_res).validate()?;
        Ok(())
    }

    #[test]
    fn tfevents_enforces_per_run_series_cardinality_cap_while_updating_existing_series()
    -> Result<(), Box<dyn Error>> {
        let total_unique = MAX_EXTERNAL_SERIES + 88;
        let mut stream = Vec::new();

        for idx in 0..total_unique {
            let tag = format!("tag_{idx:04}");
            let event = encode_scalar_event(
                1_700_000_000.0 + idx as f64,
                1,
                &[(tag.as_str(), idx as f32)],
            );
            stream.extend_from_slice(&wrap_tfrecord(&event));
        }

        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_001_000.0,
            2,
            &[("tag_0000", 0.25), ("tag_0511", 9.5)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_001_001.0,
            3,
            &[("tag_0000", f32::NAN)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_001_002.0,
            4,
            &[("tag_0000", 5.0)],
        )));
        stream.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_001_003.0,
            5,
            &[("tag_late_unseen", 1.0)],
        )));

        let res = parse_tfevents_bytes(&stream);
        assert_eq!(res.format, Some(ExternalRunFormat::Tfevents));
        assert_eq!(res.status, ExternalRunStatus::Degraded);
        assert!(res.truncated);
        assert_eq!(res.metrics.len(), MAX_EXTERNAL_SERIES);
        assert_eq!(res.skipped_records, 89);
        assert!(!res.metrics.contains_key("tag_0512"));
        assert!(!res.metrics.contains_key("tag_late_unseen"));

        let first = res.metrics.get("tag_0000").ok_or("missing tag_0000")?;
        assert_eq!(first.count, 3);
        assert_eq!(first.non_finite_count, 1);
        assert_eq!(first.last_step, Some(4));
        assert!(approx_eq(first.min.ok_or("min")?, 0.0, 1e-6));
        assert!(approx_eq(first.max.ok_or("max")?, 5.0, 1e-6));
        assert!(approx_eq(first.last.ok_or("last")?, 5.0, 1e-6));

        let last_kept = res.metrics.get("tag_0511").ok_or("missing tag_0511")?;
        assert_eq!(last_kept.count, 2);
        assert_eq!(last_kept.last_step, Some(2));
        assert!(approx_eq(last_kept.min.ok_or("min")?, 9.5, 1e-6));
        assert!(approx_eq(last_kept.max.ok_or("max")?, 511.0, 1e-6));
        assert!(approx_eq(last_kept.last.ok_or("last")?, 9.5, 1e-6));

        to_core_external_run_summary(&res).validate()?;
        Ok(())
    }

    #[test]
    fn wandb_summary_and_output_log_enforce_per_run_series_cardinality_cap()
    -> Result<(), Box<dyn Error>> {
        let total_unique = MAX_EXTERNAL_SERIES + 88;
        let mut json = String::from("{\"_step\": 1");
        for idx in 0..total_unique {
            let _ = write!(json, ",\"m_{idx:04}\": {idx}.0");
        }
        json.push('}');

        let mut direct_metrics = BTreeMap::new();
        let first_stats = parse_wandb_summary_bytes(json.as_bytes(), &mut direct_metrics)
            .map_err(|err| err.to_owned())?;
        assert_eq!(direct_metrics.len(), MAX_EXTERNAL_SERIES);
        assert!(first_stats.truncated);
        assert!(first_stats.series_cap_reached);
        assert_eq!(first_stats.skipped_records, 88);
        assert!(!direct_metrics.contains_key("m_0512"));

        let update_json = "{\"_step\": 9, \"m_0000\": 99.5, \"z_unseen\": 1.0}";
        let second_stats = parse_wandb_summary_bytes(update_json.as_bytes(), &mut direct_metrics)
            .map_err(|err| err.to_owned())?;
        assert_eq!(direct_metrics.len(), MAX_EXTERNAL_SERIES);
        assert!(second_stats.truncated);
        assert!(second_stats.series_cap_reached);
        assert_eq!(second_stats.skipped_records, 1);
        assert!(!direct_metrics.contains_key("z_unseen"));

        let updated = direct_metrics.get("m_0000").ok_or("missing m_0000")?;
        assert_eq!(updated.count, 2);
        assert_eq!(updated.last_step, Some(9));
        assert!(approx_eq(updated.min.ok_or("min")?, 0.0, 1e-6));
        assert!(approx_eq(updated.max.ok_or("max")?, 99.5, 1e-6));
        assert!(approx_eq(updated.last.ok_or("last")?, 99.5, 1e-6));

        let summary_temp = TempDirGuard::new("wandb_summary_cap")?;
        std::fs::write(summary_temp.path().join("wandb-summary.json"), &json)?;
        let summary_res = read_wandb_offline_dir(summary_temp.path());
        assert_eq!(summary_res.status, ExternalRunStatus::Degraded);
        assert!(summary_res.truncated);
        assert_eq!(summary_res.metrics.len(), MAX_EXTERNAL_SERIES);
        assert_eq!(summary_res.skipped_records, 88);
        to_core_external_run_summary(&summary_res).validate()?;

        let log_temp = TempDirGuard::new("wandb_output_log_cap")?;
        let mut output_log = String::new();
        for idx in 0..(MAX_EXTERNAL_SERIES + 28) {
            let _ = writeln!(output_log, "step=1 m{idx:03}=1.5");
        }
        output_log.push_str("step=2 m000=0.25\n");
        assert!(output_log.len() < MAX_WANDB_OUTPUT_LOG_TAIL_BYTES as usize);
        std::fs::write(log_temp.path().join("output.log"), &output_log)?;

        let log_res = read_wandb_offline_dir(log_temp.path());
        assert_eq!(log_res.status, ExternalRunStatus::Degraded);
        assert!(log_res.truncated);
        assert_eq!(log_res.metrics.len(), MAX_EXTERNAL_SERIES);
        assert_eq!(log_res.skipped_records, 28);
        assert!(!log_res.metrics.contains_key("m512"));
        let log_first = log_res.metrics.get("m000").ok_or("missing m000")?;
        assert_eq!(log_first.count, 2);
        assert_eq!(log_first.last_step, Some(2));
        assert!(approx_eq(log_first.min.ok_or("min")?, 0.25, 1e-6));
        assert!(approx_eq(log_first.max.ok_or("max")?, 1.5, 1e-6));
        assert!(approx_eq(log_first.last.ok_or("last")?, 0.25, 1e-6));
        to_core_external_run_summary(&log_res).validate()?;
        Ok(())
    }

    #[test]
    fn default_external_run_reader_auto_detects_tfevents_wandb_and_unavailable_paths()
    -> Result<(), Box<dyn Error>> {
        let reader = DefaultExternalRunReader;
        let temp = TempDirGuard::new("default_reader")?;

        let missing = reader.read_external_run(&temp.path().join("does_not_exist"));
        missing.validate()?;
        assert_eq!(missing.status, "unavailable");
        assert_eq!(missing.format, "unknown");
        assert!(missing.degraded_note.is_some());

        let unknown_file = temp.path().join("notes.txt");
        std::fs::write(&unknown_file, "hello")?;
        let unknown_file_summary = reader.read_external_run(&unknown_file);
        unknown_file_summary.validate()?;
        assert_eq!(unknown_file_summary.status, "unavailable");
        assert_eq!(unknown_file_summary.format, "unknown");

        let empty_dir = temp.path().join("empty_dir");
        std::fs::create_dir(&empty_dir)?;
        let empty_dir_summary = reader.read_external_run(&empty_dir);
        empty_dir_summary.validate()?;
        assert_eq!(empty_dir_summary.status, "unavailable");

        let tb_dir = temp.path().join("tb_run");
        std::fs::create_dir(&tb_dir)?;
        let tb_file = tb_dir.join("events.out.tfevents.1700000000.host");
        let mut tb_bytes = Vec::new();
        tb_bytes.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_001.0,
            10,
            &[("train/loss", 0.5)],
        )));
        tb_bytes.extend_from_slice(&wrap_tfrecord(&encode_scalar_event(
            1_700_000_002.0,
            20,
            &[("train/loss", 0.25)],
        )));
        std::fs::write(&tb_file, &tb_bytes)?;

        let tb_file_summary = reader.read_external_run(&tb_file);
        tb_file_summary.validate()?;
        assert_eq!(tb_file_summary.format, "tfevents");
        assert_eq!(tb_file_summary.status, "ok");
        assert_eq!(tb_file_summary.metrics.len(), 1);
        assert_eq!(tb_file_summary.metrics[0].tag, "train/loss");
        assert_eq!(tb_file_summary.metrics[0].last_step, Some(20));

        let tb_dir_summary = reader.read_external_run(&tb_dir);
        tb_dir_summary.validate()?;
        assert_eq!(tb_dir_summary.format, "tfevents");
        assert_eq!(tb_dir_summary.status, "ok");
        assert_eq!(tb_dir_summary.metrics.len(), 1);

        let wb_dir = temp.path().join("wandb_offline");
        let wb_files = wb_dir.join("files");
        std::fs::create_dir_all(&wb_files)?;
        let wb_summary_file = wb_files.join("wandb-summary.json");
        std::fs::write(
            &wb_summary_file,
            r#"{"_step": 42, "val/loss": 0.18, "val/acc": 92.5}"#,
        )?;
        std::fs::write(
            wb_files.join("config.yaml"),
            "lr:\n  desc: null\n  value: 0.0003\n",
        )?;

        let wb_dir_summary = reader.read_external_run(&wb_dir);
        wb_dir_summary.validate()?;
        assert_eq!(wb_dir_summary.format, "wandb_offline");
        assert_eq!(wb_dir_summary.status, "ok");
        assert_eq!(wb_dir_summary.metrics.len(), 2);
        assert_eq!(
            wb_dir_summary.hyperparams.get("lr").map(String::as_str),
            Some("0.0003")
        );

        let wb_file_summary = reader.read_external_run(&wb_summary_file);
        wb_file_summary.validate()?;
        assert_eq!(wb_file_summary.format, "wandb_offline");
        assert_eq!(wb_file_summary.status, "ok");
        assert_eq!(wb_file_summary.metrics.len(), 2);
        assert_eq!(
            wb_file_summary.hyperparams.get("lr").map(String::as_str),
            Some("0.0003")
        );
        Ok(())
    }
}
