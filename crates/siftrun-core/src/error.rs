#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    InvalidInput,
    PathTraversalDenied,
    NotFound,
    InvalidStateTransition,
    StorageFailure,
    ExecutionFailure,
    ExecutionTimeout,
    AuditorUnavailable,
    EnvelopeOverflow,
    ResourceBusy,
    InternalError,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StructuredError {
    pub code: ErrorCode,
    pub message: String,
    pub retryable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CoreError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("path traversal denied: {0}")]
    PathTraversalDenied(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid state transition from {from} to {to}: {reason}")]
    InvalidStateTransition {
        from: String,
        to: String,
        reason: String,
    },
    #[error("storage failure: {0}")]
    StorageFailure(String),
    #[error("execution failure: {0}")]
    ExecutionFailure(String),
    #[error("execution timeout after {timeout_secs}s")]
    ExecutionTimeout { timeout_secs: u64 },
    #[error("auditor unavailable: {0}")]
    AuditorUnavailable(String),
    #[error("envelope overflow: {0}")]
    EnvelopeOverflow(String),
    #[error("resource busy: {0}")]
    ResourceBusy(String),
    #[error("internal error: {0}")]
    InternalError(String),
}

impl CoreError {
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidInput(_) => ErrorCode::InvalidInput,
            Self::PathTraversalDenied(_) => ErrorCode::PathTraversalDenied,
            Self::NotFound(_) => ErrorCode::NotFound,
            Self::InvalidStateTransition { .. } => ErrorCode::InvalidStateTransition,
            Self::StorageFailure(_) => ErrorCode::StorageFailure,
            Self::ExecutionFailure(_) => ErrorCode::ExecutionFailure,
            Self::ExecutionTimeout { .. } => ErrorCode::ExecutionTimeout,
            Self::AuditorUnavailable(_) => ErrorCode::AuditorUnavailable,
            Self::EnvelopeOverflow(_) => ErrorCode::EnvelopeOverflow,
            Self::ResourceBusy(_) => ErrorCode::ResourceBusy,
            Self::InternalError(_) => ErrorCode::InternalError,
        }
    }

    pub const fn retryable(&self) -> bool {
        matches!(
            self,
            Self::StorageFailure(_)
                | Self::ExecutionTimeout { .. }
                | Self::AuditorUnavailable(_)
                | Self::ResourceBusy(_)
        )
    }

    pub fn to_structured(&self) -> StructuredError {
        StructuredError {
            code: self.code(),
            message: self.to_string(),
            retryable: self.retryable(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CoreError, ErrorCode, StructuredError};

    #[test]
    fn error_codes_serialize_in_screaming_snake_case_and_round_trip()
    -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            (ErrorCode::InvalidInput, "\"INVALID_INPUT\""),
            (ErrorCode::PathTraversalDenied, "\"PATH_TRAVERSAL_DENIED\""),
            (ErrorCode::NotFound, "\"NOT_FOUND\""),
            (
                ErrorCode::InvalidStateTransition,
                "\"INVALID_STATE_TRANSITION\"",
            ),
            (ErrorCode::StorageFailure, "\"STORAGE_FAILURE\""),
            (ErrorCode::ExecutionFailure, "\"EXECUTION_FAILURE\""),
            (ErrorCode::ExecutionTimeout, "\"EXECUTION_TIMEOUT\""),
            (ErrorCode::AuditorUnavailable, "\"AUDITOR_UNAVAILABLE\""),
            (ErrorCode::EnvelopeOverflow, "\"ENVELOPE_OVERFLOW\""),
            (ErrorCode::ResourceBusy, "\"RESOURCE_BUSY\""),
            (ErrorCode::InternalError, "\"INTERNAL_ERROR\""),
        ];
        for (code, expected_json) in cases {
            let serialized = serde_json::to_string(&code)?;
            assert_eq!(serialized, expected_json);
            let parsed: ErrorCode = serde_json::from_str(&serialized)?;
            assert_eq!(parsed, code);
        }
        Ok(())
    }

    #[test]
    fn resource_busy_error_maps_to_retryable_structured_error()
    -> Result<(), Box<dyn std::error::Error>> {
        let err = CoreError::ResourceBusy("device 0 leased by exp_01".to_owned());
        assert_eq!(err.code(), ErrorCode::ResourceBusy);
        assert!(err.retryable());
        let structured = err.to_structured();
        assert_eq!(
            structured,
            StructuredError {
                code: ErrorCode::ResourceBusy,
                message: "resource busy: device 0 leased by exp_01".to_owned(),
                retryable: true,
            }
        );
        let json = serde_json::to_string(&structured)?;
        assert!(json.contains("\"code\":\"RESOURCE_BUSY\""));
        assert!(json.contains("\"retryable\":true"));
        assert_eq!(serde_json::from_str::<StructuredError>(&json)?, structured);
        Ok(())
    }
}
