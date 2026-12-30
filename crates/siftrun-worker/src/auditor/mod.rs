use std::future::Future;
use std::pin::Pin;

use siftrun_core::{AuditRequest, AuditSummary, CoreError, PaperAuditor};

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
