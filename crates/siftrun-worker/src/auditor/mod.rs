pub mod manusift;

use std::future::Future;
use std::pin::Pin;

use siftrun_core::{AuditRequest, AuditSummary, CoreError, PaperAuditor};

pub use manusift::{
    DEGRADED_AUDIT_TIMEOUT, DEGRADED_BINARY_NOT_FOUND, DEGRADED_INVALID_JSON,
    DEGRADED_MODULE_NOT_INSTALLED, DEGRADED_TERMINATED_BY_SIGNAL, MANUSIFT_AUDITOR_ID,
    MANUSIFT_AUDITOR_PROTOCOL_VERSION, MANUSIFT_REPO_AUDIT_CMD, MANUSIFT_WORKER_ENTRY_MODULE,
    MAX_MANUSIFT_OUTPUT_BYTES, ManuSiftAdapter, ManuSiftAdapterConfig,
};

pub const NOOP_AUDITOR_ID: &str = "noop";
pub const NO_EXTERNAL_AUDITOR_REASON: &str = "no_external_auditor_configured";

#[derive(Debug, Clone, Copy, Default)]
pub struct NoopPaperAuditor;

impl PaperAuditor for NoopPaperAuditor {
    fn auditor_id(&self) -> &'static str {
        NOOP_AUDITOR_ID
    }

    fn is_available(&self) -> bool {
        false
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        Box::pin(async move {
            Ok(AuditSummary::unavailable(
                NOOP_AUDITOR_ID,
                NO_EXTERNAL_AUDITOR_REASON,
                0,
            ))
        })
    }
}
