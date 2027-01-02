pub mod asset_cache;
pub mod auditor;
pub mod brief;
pub mod compare;
pub mod config;
mod dedup;
pub mod env_bootstrap;
mod framing;
pub mod gpu_lease;
pub mod gpu_queue;
pub mod guard_driver;
pub mod lineage;
pub mod paper_parser;
pub mod paper_service;
pub mod runtime;
pub mod snapshot;
mod summary;

#[cfg(test)]
mod manusift_tests;
#[cfg(test)]
mod test_doubles;
#[cfg(test)]
mod tests;

pub const CRATE_NAME: &str = "siftrun-worker";

pub use auditor::{
    DEGRADED_AUDIT_TIMEOUT, DEGRADED_BINARY_NOT_FOUND, DEGRADED_INVALID_JSON,
    DEGRADED_MODULE_NOT_INSTALLED, DEGRADED_TERMINATED_BY_SIGNAL, MANUSIFT_AUDITOR_ID,
    MANUSIFT_AUDITOR_PROTOCOL_VERSION, MANUSIFT_REPO_AUDIT_CMD, MANUSIFT_WORKER_ENTRY_MODULE,
    MAX_MANUSIFT_OUTPUT_BYTES, ManuSiftAdapter, ManuSiftAdapterConfig, NO_EXTERNAL_AUDITOR_REASON,
    NOOP_AUDITOR_ID, NoopPaperAuditor,
};
pub use brief::build_repro_brief;
pub use compare::{CompareExecutionContext, build_compare_data};
pub use config::{
    DEFAULT_AUDIT_TIMEOUT_MS, DEFAULT_MAX_RAW_ARTIFACT_BYTES, DEFAULT_STREAM_FLUSH_BYTES,
    DEFAULT_STREAM_FLUSH_INTERVAL_MS, WorkerConfig,
};
pub use gpu_queue::NoopGpuProbe;
pub use lineage::capture_run_lineage;
pub use runtime::{WorkerRuntime, executors_from_iter};
