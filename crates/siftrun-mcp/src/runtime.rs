use std::sync::Arc;

use siftrun_core::{
    Clock, CommandExecutor, ExperimentId, ExperimentStore, LogProcessor, PaperAuditor, SystemClock,
};
use siftrun_exec::LocalExecutor;
#[cfg(feature = "ssh")]
use siftrun_exec::SshExecutor;
use siftrun_log::DeterministicLogProcessor;
use siftrun_store::SqliteExperimentStore;
use siftrun_worker::{NoopPaperAuditor, WorkerConfig, WorkerRuntime, executors_from_iter};

use crate::McpAppError;
use crate::config::LoadedWorkspace;

pub struct BootstrappedRuntime {
    pub runtime: Arc<WorkerRuntime>,
    pub recovered_orphans: Vec<ExperimentId>,
}

pub fn bootstrap_runtime(loaded: LoadedWorkspace) -> Result<BootstrappedRuntime, McpAppError> {
    let store: Arc<dyn ExperimentStore> = Arc::new(SqliteExperimentStore::open(&loaded.db_path)?);
    let executors = build_executors(&loaded);

    let log_processor: Arc<dyn LogProcessor> = Arc::new(DeterministicLogProcessor::new());
    let auditor: Arc<dyn PaperAuditor> = Arc::new(NoopPaperAuditor);
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);

    let worker_config = WorkerConfig::from_workspace(loaded.workspace_root, loaded.config);
    let runtime = Arc::new(WorkerRuntime::new(
        store,
        executors,
        log_processor,
        auditor,
        clock,
        worker_config,
    )?);

    let recovered_orphans = runtime.recover_orphans()?;

    Ok(BootstrappedRuntime {
        runtime,
        recovered_orphans,
    })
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
