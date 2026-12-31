use std::fmt;
use std::str::FromStr;

use crate::error::CoreError;
use crate::exec::LogStream;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricSpecialValue {
    Nan,
    PosInf,
    NegInf,
}

impl MetricSpecialValue {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nan => "nan",
            Self::PosInf => "pos_inf",
            Self::NegInf => "neg_inf",
        }
    }
}

impl fmt::Display for MetricSpecialValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MetricSpecialValue {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "nan" => Ok(Self::Nan),
            "pos_inf" => Ok(Self::PosInf),
            "neg_inf" => Ok(Self::NegInf),
            other => Err(CoreError::InvalidInput(format!(
                "unknown metric special value: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExtractedMetric {
    pub name: String,
    pub step: Option<i64>,
    pub epoch: Option<i64>,
    pub value_f64: Option<f64>,
    pub special_value: Option<MetricSpecialValue>,
    pub unit: Option<String>,
    pub is_anomaly: bool,
}

impl ExtractedMetric {
    pub fn from_f64(
        name: impl Into<String>,
        step: Option<i64>,
        epoch: Option<i64>,
        value: f64,
        unit: Option<String>,
        is_anomaly: bool,
    ) -> Self {
        if value.is_nan() {
            Self {
                name: name.into(),
                step,
                epoch,
                value_f64: None,
                special_value: Some(MetricSpecialValue::Nan),
                unit,
                is_anomaly: true,
            }
        } else if value.is_infinite() {
            let special = if value.is_sign_positive() {
                MetricSpecialValue::PosInf
            } else {
                MetricSpecialValue::NegInf
            };
            Self {
                name: name.into(),
                step,
                epoch,
                value_f64: None,
                special_value: Some(special),
                unit,
                is_anomaly: true,
            }
        } else {
            Self {
                name: name.into(),
                step,
                epoch,
                value_f64: Some(value),
                special_value: None,
                unit,
                is_anomaly,
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProcessedLogChunk {
    pub stream: LogStream,
    pub compacted_text: String,
    pub raw_bytes: usize,
    pub compacted_bytes: usize,
    pub raw_line_count: usize,
    pub compacted_line_count: usize,
    pub has_fatal_trace: bool,
    pub extracted_metrics: Vec<ExtractedMetric>,
}

pub trait LogProcessor: Send + Sync {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk;
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompressionStats {
    pub raw_bytes: u64,
    pub compacted_bytes: u64,
    pub compression_ratio: f64,
    pub has_fatal_trace: bool,
}

impl CompressionStats {
    pub fn from_totals(raw_bytes: u64, compacted_bytes: u64, has_fatal_trace: bool) -> Self {
        let compression_ratio = if raw_bytes == 0 {
            0.0
        } else {
            1.0 - (compacted_bytes as f64 / raw_bytes as f64)
        };
        Self {
            raw_bytes,
            compacted_bytes,
            compression_ratio,
            has_fatal_trace,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogLineView {
    pub seq: u64,
    pub stream: LogStream,
    pub text: String,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MetricPointView {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_f64: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special_value: Option<MetricSpecialValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_anomaly: bool,
}
