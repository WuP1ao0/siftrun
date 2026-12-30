pub mod auditor;
pub mod config;
pub mod runtime;

#[cfg(test)]
mod test_doubles;
#[cfg(test)]
mod tests;

pub const CRATE_NAME: &str = "siftrun-worker";

pub use auditor::{NO_EXTERNAL_AUDITOR_REASON, NOOP_AUDITOR_ID, NoopPaperAuditor};
pub use config::{DEFAULT_AUDIT_TIMEOUT_MS, WorkerConfig};
pub use runtime::{WorkerRuntime, executors_from_iter};
