use crate::constants::{ENVELOPE_VERSION, MAX_ENVELOPE_BYTES, MAX_ENVELOPE_FALLBACK_BYTES};
use crate::error::{ErrorCode, StructuredError};
use crate::ids::{ArtifactRef, RequestId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeStatus {
    Ok,
    Degraded,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TruncationMeta {
    pub total_bytes: usize,
    pub omitted_items: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_ref: Option<ArtifactRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShrinkOutcome {
    pub omitted_delta: usize,
    pub next_cursor: Option<String>,
    pub artifact_ref: Option<ArtifactRef>,
}

pub trait EnvelopeShrinkable {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome>;

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        None
    }
}

impl EnvelopeShrinkable for () {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResponseEnvelope<T> {
    pub envelope_version: u32,
    pub tool: String,
    pub request_id: RequestId,
    pub status: EnvelopeStatus,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation_meta: Option<TruncationMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<StructuredError>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedJson(String);

impl BoundedJson {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

pub fn truncate_utf8_bytes(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

impl<T> ResponseEnvelope<T> {
    pub fn ok(tool: impl Into<String>, request_id: RequestId, data: T) -> Self {
        Self {
            envelope_version: ENVELOPE_VERSION,
            tool: tool.into(),
            request_id,
            status: EnvelopeStatus::Ok,
            truncated: false,
            truncation_meta: None,
            data: Some(data),
            error: None,
        }
    }

    pub fn degraded(tool: impl Into<String>, request_id: RequestId, data: T) -> Self {
        Self {
            envelope_version: ENVELOPE_VERSION,
            tool: tool.into(),
            request_id,
            status: EnvelopeStatus::Degraded,
            truncated: false,
            truncation_meta: None,
            data: Some(data),
            error: None,
        }
    }

    pub fn err(tool: impl Into<String>, request_id: RequestId, error: StructuredError) -> Self {
        Self {
            envelope_version: ENVELOPE_VERSION,
            tool: tool.into(),
            request_id,
            status: EnvelopeStatus::Error,
            truncated: false,
            truncation_meta: None,
            data: None,
            error: Some(error),
        }
    }

    pub fn into_bounded_json(mut self) -> BoundedJson
    where
        T: serde::Serialize + EnvelopeShrinkable,
    {
        let initial_json = serde_json::to_string(&self);
        if let Ok(json) = &initial_json
            && json.len() <= MAX_ENVELOPE_BYTES
        {
            return BoundedJson(json.clone());
        }

        let initial_total_bytes = initial_json.as_ref().map_or(0, String::len);
        let initial_artifact_ref = self
            .truncation_meta
            .as_ref()
            .and_then(|meta| meta.artifact_ref.clone())
            .or_else(|| {
                self.data
                    .as_ref()
                    .and_then(EnvelopeShrinkable::artifact_ref)
            });

        let mut omitted_items = self
            .truncation_meta
            .as_ref()
            .map_or(0, |meta| meta.omitted_items);
        let mut next_cursor = self
            .truncation_meta
            .as_ref()
            .and_then(|meta| meta.next_cursor.clone());
        let mut artifact_ref = initial_artifact_ref;

        for _ in 0..4096 {
            let mut progressed = false;
            if let Some(data) = self.data.as_mut()
                && let Some(outcome) = data.shrink_step()
            {
                omitted_items = omitted_items.saturating_add(outcome.omitted_delta);
                if outcome.next_cursor.is_some() {
                    next_cursor = outcome.next_cursor;
                }
                if outcome.artifact_ref.is_some() {
                    artifact_ref = outcome.artifact_ref;
                }
                progressed = true;
            } else if let Some(err) = self.error.as_mut()
                && err.message.len() > 160
            {
                err.message = truncate_utf8_bytes(&err.message, 160);
                progressed = true;
            }

            if !progressed {
                break;
            }

            self.truncated = true;
            self.truncation_meta = Some(TruncationMeta {
                total_bytes: initial_total_bytes,
                omitted_items,
                next_cursor: next_cursor.clone(),
                artifact_ref: artifact_ref.clone(),
            });

            if let Ok(candidate) = serde_json::to_string(&self)
                && candidate.len() <= MAX_ENVELOPE_BYTES
            {
                return BoundedJson(candidate);
            }
        }

        build_overflow_fallback(
            &self.tool,
            &self.request_id,
            initial_total_bytes,
            omitted_items,
            artifact_ref,
        )
    }
}

fn build_overflow_fallback(
    tool: &str,
    request_id: &RequestId,
    total_bytes: usize,
    omitted_items: usize,
    artifact_ref: Option<ArtifactRef>,
) -> BoundedJson {
    let safe_tool = truncate_utf8_bytes(tool, 48);
    let safe_req = RequestId::new(truncate_utf8_bytes(request_id.as_str(), 48))
        .unwrap_or_else(|_| request_id.clone());

    let primary = ResponseEnvelope::<()> {
        envelope_version: ENVELOPE_VERSION,
        tool: safe_tool.clone(),
        request_id: safe_req.clone(),
        status: EnvelopeStatus::Error,
        truncated: true,
        truncation_meta: Some(TruncationMeta {
            total_bytes,
            omitted_items,
            next_cursor: None,
            artifact_ref,
        }),
        data: None,
        error: Some(StructuredError {
            code: ErrorCode::EnvelopeOverflow,
            message: "response exceeded 4096 byte envelope limit".to_owned(),
            retryable: false,
        }),
    };

    if let Ok(json) = serde_json::to_string(&primary)
        && json.len() <= MAX_ENVELOPE_FALLBACK_BYTES
    {
        return BoundedJson(json);
    }

    let compact = ResponseEnvelope::<()> {
        envelope_version: ENVELOPE_VERSION,
        tool: truncate_utf8_bytes(&safe_tool, 24),
        request_id: RequestId::new(truncate_utf8_bytes(request_id.as_str(), 24))
            .unwrap_or(safe_req),
        status: EnvelopeStatus::Error,
        truncated: true,
        truncation_meta: Some(TruncationMeta {
            total_bytes,
            omitted_items,
            next_cursor: None,
            artifact_ref: None,
        }),
        data: None,
        error: Some(StructuredError {
            code: ErrorCode::EnvelopeOverflow,
            message: "envelope overflow".to_owned(),
            retryable: false,
        }),
    };

    if let Ok(json) = serde_json::to_string(&compact)
        && json.len() <= MAX_ENVELOPE_FALLBACK_BYTES
    {
        return BoundedJson(json);
    }

    BoundedJson(format!(
        r#"{{"envelope_version":{ENVELOPE_VERSION},"tool":"unknown","request_id":"overflow","status":"error","truncated":true,"truncation_meta":{{"total_bytes":{total_bytes},"omitted_items":{omitted_items},"next_cursor":null,"artifact_ref":null}},"error":{{"code":"ENVELOPE_OVERFLOW","message":"envelope overflow","retryable":false}}}}"#
    ))
}
