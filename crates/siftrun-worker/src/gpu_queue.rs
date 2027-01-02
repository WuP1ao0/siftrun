use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use siftrun_core::{
    Clock, CoreError, ExperimentId, ExperimentRecord, ExperimentStatus, ExperimentStore,
    GpuInventory, GpuLeaseView, GpuPolicy, GpuProbe, MAX_REASON_LEN, QueuedRunView,
    StatusTransition, WorkspaceId, truncate_utf8_bytes,
};

use crate::gpu_lease::{GpuLeaseAcquisition, GpuLeaseManager, inject_gpu_env};

pub const GPU_LIVE_CACHE_TTL_MS: i64 = 2_000;
pub const GPU_LEASE_HEARTBEAT_INTERVAL_SECS: u64 = 30;
pub const MAX_QUEUE_SCAN: u32 = 1_024;
pub(crate) const QUEUE_WAIT_POLL_MS: u64 = 100;
pub(crate) const MAX_RECORDED_GPU_LEASES: usize = 64;
pub(crate) const QUEUED_GPU_NEXT_HINT: &str =
    "queued waiting for GPU; call exp_control(action='queue') or status(wait_secs<=45)";

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopGpuProbe;

impl GpuProbe for NoopGpuProbe {
    fn probe(&self) -> Result<GpuInventory, CoreError> {
        Ok(GpuInventory::unavailable(
            "none",
            "gpu_probe_not_configured",
        ))
    }
}

struct CachedGpuLive {
    cached_at_ms: i64,
    inventory: GpuInventory,
}

pub(crate) struct GpuLiveCache {
    cached: Mutex<Option<CachedGpuLive>>,
    inflight: tokio::sync::Mutex<()>,
}

impl GpuLiveCache {
    pub(crate) fn new() -> Self {
        Self {
            cached: Mutex::new(None),
            inflight: tokio::sync::Mutex::new(()),
        }
    }

    fn try_get_fresh(&self, now_ms: i64) -> Option<GpuInventory> {
        let guard = lock_unpoisoned(&self.cached);
        let entry = guard.as_ref()?;
        if now_ms >= entry.cached_at_ms
            && now_ms.saturating_sub(entry.cached_at_ms) < GPU_LIVE_CACHE_TTL_MS
        {
            Some(entry.inventory.clone())
        } else {
            None
        }
    }

    pub(crate) async fn get_or_probe(
        &self,
        probe: &Arc<dyn GpuProbe>,
        clock: &Arc<dyn Clock>,
    ) -> GpuInventory {
        let now_ms = clock.now_epoch_ms();
        if let Some(hit) = self.try_get_fresh(now_ms) {
            return hit;
        }
        let _inflight = self.inflight.lock().await;
        let recheck_ms = clock.now_epoch_ms();
        if let Some(hit) = self.try_get_fresh(recheck_ms) {
            return hit;
        }
        let inventory = probe_gpu_fresh(probe).await;
        let stored_at_ms = clock.now_epoch_ms();
        let mut guard = lock_unpoisoned(&self.cached);
        *guard = Some(CachedGpuLive {
            cached_at_ms: stored_at_ms,
            inventory: inventory.clone(),
        });
        inventory
    }
}

pub(crate) struct GpuLeaseHistoryCache {
    map: HashMap<ExperimentId, GpuLeaseView>,
    order: VecDeque<ExperimentId>,
}

impl GpuLeaseHistoryCache {
    pub(crate) fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(crate) fn insert(&mut self, exp_id: ExperimentId, lease: GpuLeaseView) {
        if let Some(existing) = self.map.get_mut(&exp_id) {
            *existing = lease;
            return;
        }
        while self.map.len() >= MAX_RECORDED_GPU_LEASES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
        self.order.push_back(exp_id.clone());
        self.map.insert(exp_id, lease);
    }

    pub(crate) fn get(&self, exp_id: &ExperimentId) -> Option<&GpuLeaseView> {
        self.map.get(exp_id)
    }
}

pub(crate) struct GpuLeaseHeartbeat {
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl GpuLeaseHeartbeat {
    pub(crate) fn spawn(
        lease_manager: Arc<GpuLeaseManager>,
        clock: Arc<dyn Clock>,
        active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
        lease: GpuLeaseView,
    ) -> Self {
        Self::spawn_with_interval(
            lease_manager,
            clock,
            active_leases,
            lease,
            Duration::from_secs(GPU_LEASE_HEARTBEAT_INTERVAL_SECS),
        )
    }

    fn spawn_with_interval(
        lease_manager: Arc<GpuLeaseManager>,
        clock: Arc<dyn Clock>,
        active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
        mut lease: GpuLeaseView,
        interval: Duration,
    ) -> Self {
        let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            loop {
                match tokio::time::timeout(interval, &mut stop_rx).await {
                    Ok(_) => break,
                    Err(_) => {
                        let lm = Arc::clone(&lease_manager);
                        let now_ms = clock.now_epoch_ms();
                        let current_lease = lease.clone();
                        match tokio::task::spawn_blocking(move || {
                            lm.refresh_heartbeat(&current_lease, now_ms)
                        })
                        .await
                        {
                            Ok(Ok(refreshed)) => {
                                {
                                    let mut guard = lock_unpoisoned(&active_leases);
                                    if guard.contains_key(&refreshed.exp_id) {
                                        guard.insert(refreshed.exp_id.clone(), refreshed.clone());
                                    }
                                }
                                lease = refreshed;
                            }
                            Ok(Err(_)) | Err(_) => break,
                        }
                    }
                }
            }
        });
        Self {
            stop_tx: Some(stop_tx),
            handle: Some(handle),
        }
    }

    pub(crate) async fn stop(mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for GpuLeaseHeartbeat {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

pub(crate) struct GpuLeaseHold {
    lease: GpuLeaseView,
    lease_manager: Arc<GpuLeaseManager>,
    active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
    heartbeat: Option<GpuLeaseHeartbeat>,
    released: bool,
}

impl GpuLeaseHold {
    pub(crate) fn new(
        lease_manager: Arc<GpuLeaseManager>,
        clock: Arc<dyn Clock>,
        active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
        lease: GpuLeaseView,
    ) -> Self {
        let heartbeat = GpuLeaseHeartbeat::spawn(
            Arc::clone(&lease_manager),
            clock,
            Arc::clone(&active_leases),
            lease.clone(),
        );
        Self {
            lease,
            lease_manager,
            active_leases,
            heartbeat: Some(heartbeat),
            released: false,
        }
    }

    pub(crate) async fn release_async(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let Some(heartbeat) = self.heartbeat.take() {
            heartbeat.stop().await;
        }
        {
            let mut guard = lock_unpoisoned(&self.active_leases);
            guard.remove(&self.lease.exp_id);
        }
        release_lease_blocking(
            &self.lease_manager,
            self.lease.exp_id.clone(),
            self.lease.gpu_uuid.clone(),
        )
        .await;
    }
}

impl Drop for GpuLeaseHold {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let _ = self.heartbeat.take();
        {
            let mut guard = lock_unpoisoned(&self.active_leases);
            guard.remove(&self.lease.exp_id);
        }
        let _ = self
            .lease_manager
            .release(&self.lease.exp_id, &self.lease.gpu_uuid);
    }
}

pub(crate) async fn probe_gpu_fresh(probe: &Arc<dyn GpuProbe>) -> GpuInventory {
    let probe_for_task = Arc::clone(probe);
    match tokio::task::spawn_blocking(move || probe_for_task.probe()).await {
        Ok(Ok(inventory)) => inventory,
        Ok(Err(err)) => GpuInventory::unavailable(
            "probe",
            truncate_utf8_bytes(&err.to_string(), MAX_REASON_LEN),
        ),
        Err(join_err) => GpuInventory::unavailable(
            "probe",
            truncate_utf8_bytes(
                &format!("gpu probe task failed: {join_err}"),
                MAX_REASON_LEN,
            ),
        ),
    }
}

pub(crate) fn is_storage_unsupported(err: &CoreError) -> bool {
    matches!(err, CoreError::StorageFailure(msg) if msg == "unsupported")
}

pub(crate) fn persist_experiment_gpu_policy(
    store: &Arc<dyn ExperimentStore>,
    exp_id: &ExperimentId,
    policy: &GpuPolicy,
) -> Result<(), CoreError> {
    match store.set_experiment_gpu_policy(exp_id, Some(policy)) {
        Ok(()) => Ok(()),
        Err(err) if is_storage_unsupported(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

pub(crate) fn load_optional_gpu_policy(
    store: &Arc<dyn ExperimentStore>,
    exp_id: &ExperimentId,
) -> Result<Option<GpuPolicy>, CoreError> {
    match store.get_experiment_gpu_policy(exp_id) {
        Ok(policy) => Ok(policy),
        Err(err) if is_storage_unsupported(&err) => Ok(None),
        Err(err) => Err(err),
    }
}

pub(crate) fn list_queued_records_lossy(
    store: &Arc<dyn ExperimentStore>,
    workspace_id: &WorkspaceId,
) -> Result<Vec<ExperimentRecord>, CoreError> {
    match store.list_queued_experiments(workspace_id, MAX_QUEUE_SCAN) {
        Ok(records) => Ok(records),
        Err(err) if is_storage_unsupported(&err) => Ok(Vec::new()),
        Err(err) => Err(err),
    }
}

pub(crate) fn is_experiment_terminal_or_missing(
    store: &dyn ExperimentStore,
    exp_id: &ExperimentId,
) -> bool {
    match store.get_experiment(exp_id) {
        Ok(Some(rec)) => rec.status.is_terminal(),
        Ok(None) => true,
        Err(_) => false,
    }
}

pub(crate) fn validate_gpu_env_conflicts(
    env: &BTreeMap<String, String>,
    policy: &GpuPolicy,
) -> Result<(), CoreError> {
    let mut probe_env = env.clone();
    inject_gpu_env(&mut probe_env, policy, None)
}

pub(crate) fn check_policy_impossible_for_inventory(
    policy: &GpuPolicy,
    inventory: &GpuInventory,
) -> Result<Option<(u64, u64)>, CoreError> {
    match policy {
        GpuPolicy::Pin { index } => {
            if inventory.devices.is_empty() {
                return Err(CoreError::InvalidInput(format!(
                    "pinned GPU index {index} not found in empty inventory"
                )));
            }
            if inventory.devices.iter().all(|dev| dev.index != *index) {
                return Err(CoreError::InvalidInput(format!(
                    "pinned GPU index {index} not found in inventory"
                )));
            }
            Ok(None)
        }
        GpuPolicy::MinVramMb { mb } => {
            if inventory.devices.is_empty() {
                return Ok(None);
            }
            let max_total_mb = inventory
                .devices
                .iter()
                .map(|dev| dev.vram_total_mb)
                .max()
                .unwrap_or(0);
            if max_total_mb < *mb {
                Ok(Some((*mb, max_total_mb)))
            } else {
                Ok(None)
            }
        }
        GpuPolicy::Auto | GpuPolicy::None => Ok(None),
    }
}

pub(crate) async fn acquire_lease_blocking(
    lease_manager: &Arc<GpuLeaseManager>,
    store: &Arc<dyn ExperimentStore>,
    policy: GpuPolicy,
    inventory: GpuInventory,
    exp_id: ExperimentId,
    pid: u32,
    now_ms: i64,
) -> Result<GpuLeaseAcquisition, CoreError> {
    let lm = Arc::clone(lease_manager);
    let store_for_task = Arc::clone(store);
    tokio::task::spawn_blocking(move || {
        lm.acquire_for_policy(&policy, &inventory, &exp_id, pid, now_ms, |other_id| {
            is_experiment_terminal_or_missing(store_for_task.as_ref(), other_id)
        })
    })
    .await
    .map_err(|err| CoreError::InternalError(format!("gpu lease acquire task failed: {err}")))?
}

pub(crate) async fn release_lease_blocking(
    lease_manager: &Arc<GpuLeaseManager>,
    exp_id: ExperimentId,
    gpu_uuid: String,
) {
    let lm = Arc::clone(lease_manager);
    let _ = tokio::task::spawn_blocking(move || {
        let _ = lm.release(&exp_id, &gpu_uuid);
    })
    .await;
}

pub(crate) async fn list_active_leases_blocking(
    lease_manager: &Arc<GpuLeaseManager>,
    store: &Arc<dyn ExperimentStore>,
    now_ms: i64,
) -> Result<Vec<GpuLeaseView>, CoreError> {
    let lm = Arc::clone(lease_manager);
    let store_for_task = Arc::clone(store);
    tokio::task::spawn_blocking(move || {
        lm.list_active_leases(now_ms, |other_id| {
            is_experiment_terminal_or_missing(store_for_task.as_ref(), other_id)
        })
    })
    .await
    .map_err(|err| CoreError::InternalError(format!("gpu lease list task failed: {err}")))?
}

pub(crate) fn build_queued_run_views(
    store: &Arc<dyn ExperimentStore>,
    records: &[ExperimentRecord],
) -> Vec<QueuedRunView> {
    records
        .iter()
        .enumerate()
        .map(|(idx, rec)| QueuedRunView {
            exp_id: rec.exp_id.clone(),
            name: rec.name.clone(),
            queue_position: u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX),
            gpu_policy: load_optional_gpu_policy(store, &rec.exp_id).ok().flatten(),
            created_at_ms: rec.created_at_ms,
        })
        .collect()
}

pub(crate) fn cancel_queued_rejected_experiment(
    store: &Arc<dyn ExperimentStore>,
    exp_id: &ExperimentId,
    reason: &str,
    now_ms: i64,
) {
    if !ExperimentStatus::Queued.can_transition_to(ExperimentStatus::Cancelled) {
        return;
    }
    let _ = store.transition_status(&StatusTransition {
        exp_id: exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Cancelled,
        reason: reason.to_owned(),
        exit_code: None,
        os_pid: None,
        now_ms,
    });
}

pub(crate) fn format_degraded_gpu_hint(base: &str, reason: &str, audit_unchanged: bool) -> String {
    let short_reason = truncate_utf8_bytes(reason, 48);
    if audit_unchanged {
        format!("{base}; gpu probe degraded ({short_reason}), CPU fallback; audit unchanged")
    } else {
        format!("{base}; gpu probe degraded ({short_reason}), CPU fallback")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::error::Error;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use siftrun_core::{Clock, ExperimentId, GpuDevice, GpuInventory, GpuPolicy};

    use super::{GpuLeaseHeartbeat, GpuLeaseManager, lock_unpoisoned};
    use crate::gpu_lease::GpuLeaseAcquisition;
    use crate::test_doubles::FakeClock;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siftrun_gpu_queue_unit_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path)?;
            Ok(Self { path })
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn gpu_lease_heartbeat_refreshes_expiry_and_stops_immediately() -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let temp = TempDirGuard::new("heartbeat")?;
        let lease_manager = Arc::new(GpuLeaseManager::new(&temp.path));
        let clock = Arc::new(FakeClock::new(1_700_000_000_000));
        let exp_id = ExperimentId::new("exp_hb_01")?;
        let inventory = GpuInventory {
            devices: vec![GpuDevice {
                index: 0,
                uuid: "GPU-hb-0001".to_owned(),
                name: "RTX 2080 Ti".to_owned(),
                vram_total_mb: 11_264,
                vram_free_mb: 10_240,
                utilization_pct: Some(0),
                temperature_c: Some(35),
            }],
            source: "nvidia-smi".to_owned(),
            probe_error: None,
        };
        let GpuLeaseAcquisition::Acquired(lease) = lease_manager.acquire_for_policy(
            &GpuPolicy::Auto,
            &inventory,
            &exp_id,
            std::process::id(),
            clock.now_epoch_ms(),
            |_| false,
        )?
        else {
            return Err("expected initial lease acquisition".into());
        };
        let initial_expiry = lease.lease_expires_at_ms;
        let active_leases = Arc::new(Mutex::new(HashMap::from([(exp_id.clone(), lease.clone())])));

        rt.block_on(async {
            clock.advance(45_000);
            let hb = GpuLeaseHeartbeat::spawn_with_interval(
                Arc::clone(&lease_manager),
                Arc::clone(&clock) as Arc<dyn Clock>,
                Arc::clone(&active_leases),
                lease.clone(),
                Duration::from_millis(20),
            );
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let updated_expiry = lock_unpoisoned(&active_leases)
                    .get(&exp_id)
                    .map(|l| l.lease_expires_at_ms)
                    .unwrap_or(0);
                if updated_expiry > initial_expiry {
                    break;
                }
                if Instant::now() >= deadline {
                    return Err("timed out waiting for heartbeat refresh".into());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            let stop_started = Instant::now();
            hb.stop().await;
            assert!(stop_started.elapsed() < Duration::from_millis(500));

            let on_disk = lease_manager.list_active_leases(clock.now_epoch_ms(), |_| false)?;
            assert_eq!(on_disk.len(), 1);
            assert!(on_disk[0].lease_expires_at_ms > initial_expiry);
            assert!(lease_manager.release(&exp_id, &lease.gpu_uuid)?);
            Ok::<(), Box<dyn Error>>(())
        })
    }
}
