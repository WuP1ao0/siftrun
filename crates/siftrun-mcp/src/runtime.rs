use std::sync::Arc;

use siftrun_core::{
    Clock, CommandExecutor, ExperimentId, ExperimentStore, ExternalRunReader, GpuProbe,
    LogProcessor, PaperAuditor, SystemClock,
};
#[cfg(feature = "ssh")]
use siftrun_exec::SshExecutor;
use siftrun_exec::{CommandGpuProbe, LocalExecutor};
use siftrun_log::{DefaultExternalRunReader, DeterministicLogProcessor};
use siftrun_store::SqliteExperimentStore;
use siftrun_worker::{
    ManuSiftAdapter, NoopPaperAuditor, WorkerConfig, WorkerRuntime, executors_from_iter,
};

use crate::McpAppError;
use crate::config::{ExternalAuditorConfig, LoadedWorkspace};

pub struct BootstrappedRuntime {
    pub runtime: Arc<WorkerRuntime>,
    pub recovered_orphans: Vec<ExperimentId>,
}

pub fn bootstrap_runtime(loaded: LoadedWorkspace) -> Result<BootstrappedRuntime, McpAppError> {
    let store: Arc<dyn ExperimentStore> = Arc::new(SqliteExperimentStore::open(&loaded.db_path)?);
    let executors = build_executors(&loaded);

    let log_processor: Arc<dyn LogProcessor> = Arc::new(DeterministicLogProcessor::new());
    let auditor = build_auditor(&loaded.auditor);
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);

    let mut worker_config = WorkerConfig::from_workspace(loaded.workspace_root, loaded.config);
    if let Some(timeout_ms) = loaded.auditor.timeout_ms {
        worker_config = worker_config.with_audit_timeout_ms(timeout_ms);
    }
    let external_run_reader: Arc<dyn ExternalRunReader> = Arc::new(DefaultExternalRunReader);
    let gpu_probe: Arc<dyn GpuProbe> = Arc::new(CommandGpuProbe::new());
    let runtime = Arc::new(
        WorkerRuntime::new(
            store,
            executors,
            log_processor,
            auditor,
            clock,
            worker_config,
        )?
        .with_external_run_reader(external_run_reader)
        .with_gpu_probe(gpu_probe),
    );

    let recovered_orphans = runtime.recover_orphans()?;

    Ok(BootstrappedRuntime {
        runtime,
        recovered_orphans,
    })
}

fn build_auditor(config: &ExternalAuditorConfig) -> Arc<dyn PaperAuditor> {
    match config.to_manusift_adapter_config() {
        Some(adapter_cfg) => Arc::new(ManuSiftAdapter::new(adapter_cfg)),
        None => Arc::new(NoopPaperAuditor),
    }
}

#[cfg(feature = "ssh")]
fn build_executors(
    loaded: &LoadedWorkspace,
) -> std::collections::HashMap<siftrun_core::ExecTargetKind, Arc<dyn CommandExecutor>> {
    let list: Vec<Arc<dyn CommandExecutor>> = vec![
        Arc::new(LocalExecutor::new()),
        Arc::new(SshExecutor::new(loaded.config.ssh_profiles.clone())),
    ];
    executors_from_iter(list)
}

#[cfg(not(feature = "ssh"))]
fn build_executors(
    _loaded: &LoadedWorkspace,
) -> std::collections::HashMap<siftrun_core::ExecTargetKind, Arc<dyn CommandExecutor>> {
    let list: Vec<Arc<dyn CommandExecutor>> = vec![Arc::new(LocalExecutor::new())];
    executors_from_iter(list)
}
