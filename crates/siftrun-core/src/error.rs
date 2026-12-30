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
            Self::InternalError(_) => ErrorCode::InternalError,
        }
    }

    pub const fn retryable(&self) -> bool {
        matches!(
            self,
            Self::StorageFailure(_) | Self::ExecutionTimeout { .. } | Self::AuditorUnavailable(_)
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
