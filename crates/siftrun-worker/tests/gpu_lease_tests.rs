use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    ErrorCode, ExperimentId, GPU_LEASE_TTL_MS, GpuDevice, GpuInventory, GpuLeaseView, GpuPolicy,
    sha256_hex,
};
use siftrun_worker::gpu_lease::{
    GpuLeaseAcquisition, GpuLeaseManager, GpuLeaseRecord, MAX_LOCK_FILE_BYTES, inject_gpu_env,
    sanitize_gpu_uuid,
};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let entropy = RandomState::new().hash_one((tag, nanos));
        let path = std::env::temp_dir().join(format!(
            "siftrun_gpu_lease_{tag}_{}_{entropy:016x}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        self.path.as_path()
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_device(
    index: u32,
    uuid: &str,
    vram_total_mb: u64,
    vram_free_mb: u64,
    utilization_pct: Option<u32>,
) -> GpuDevice {
    GpuDevice {
        index,
        uuid: uuid.to_owned(),
        name: format!("Test-GPU-{index}"),
        vram_total_mb,
        vram_free_mb,
        utilization_pct,
        temperature_c: Some(42),
    }
}

fn make_inventory(devices: Vec<GpuDevice>) -> GpuInventory {
    GpuInventory {
        devices,
        source: "static_test".to_owned(),
        probe_error: None,
    }
}

fn exp_id(raw: &str) -> Result<ExperimentId, Box<dyn Error>> {
    Ok(ExperimentId::new(raw)?)
}

fn never_terminal(_: &ExperimentId) -> bool {
    false
}

fn read_lock_record(path: &Path) -> Result<GpuLeaseRecord, Box<dyn Error>> {
    let raw = fs::read(path)?;
    Ok(serde_json::from_slice(&raw)?)
}

fn list_lock_dir_names(dir: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Ok(name) = entry.file_name().into_string() {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

fn lock_file_name(manager: &GpuLeaseManager, uuid: &str) -> Result<String, Box<dyn Error>> {
    let path = manager.lock_path_for_uuid(uuid)?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or("expected utf-8 lock filename")?;
    Ok(name.to_owned())
}

fn run_barrier_race(
    manager: Arc<GpuLeaseManager>,
    inventory: GpuInventory,
    thread_count: usize,
    now_ms: i64,
) -> Result<Vec<GpuLeaseAcquisition>, Box<dyn Error>> {
    let barrier = Arc::new(Barrier::new(thread_count));
    let mut handles = Vec::with_capacity(thread_count);
    for idx in 0..thread_count {
        let mgr = Arc::clone(&manager);
        let inv = inventory.clone();
        let sync = Arc::clone(&barrier);
        let eid = exp_id(&format!("exp_race_{idx:02}"))?;
        let pid = u32::try_from(10_000 + idx).map_err(|_| "pid conversion overflow")?;
        handles.push(std::thread::spawn(move || {
            sync.wait();
            mgr.acquire_for_policy(&GpuPolicy::Auto, &inv, &eid, pid, now_ms, never_terminal)
                .map_err(|err| err.to_string())
        }));
    }
    let mut outcomes = Vec::with_capacity(thread_count);
    for handle in handles {
        let outcome = match handle.join() {
            Ok(result) => result.map_err(|msg| format!("acquire failed: {msg}"))?,
            Err(_) => return Err("racing worker thread panicked".into()),
        };
        outcomes.push(outcome);
    }
    Ok(outcomes)
}

#[test]
fn concurrent_two_threads_enforce_single_gpu_mutual_exclusion() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("race2")?;
    let manager = Arc::new(GpuLeaseManager::new(ws.path()));
    let gpu_uuid = "GPU-race2-0001";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(5))]);
    let now_ms = 1_700_000_000_000;

    let outcomes = run_barrier_race(Arc::clone(&manager), inventory, 2, now_ms)?;
    let mut winners = Vec::new();
    let mut busy_count = 0usize;
    for outcome in outcomes {
        match outcome {
            GpuLeaseAcquisition::Acquired(lease) => winners.push(lease),
            GpuLeaseAcquisition::Busy => busy_count += 1,
            other => return Err(format!("unexpected acquisition outcome: {other:?}").into()),
        }
    }
    assert_eq!(winners.len(), 1);
    assert_eq!(busy_count, 1);

    let winner = winners
        .into_iter()
        .next()
        .ok_or("expected exactly one winner")?;
    assert_eq!(winner.gpu_uuid, gpu_uuid);
    assert_eq!(winner.gpu_index, 0);
    assert_eq!(winner.acquired_at_ms, now_ms);
    assert_eq!(winner.lease_expires_at_ms, now_ms + GPU_LEASE_TTL_MS);

    let lock_path = manager.lock_path_for_uuid(gpu_uuid)?;
    let on_disk = read_lock_record(&lock_path)?;
    assert_eq!(on_disk.exp_id, winner.exp_id);
    assert_eq!(on_disk.gpu_uuid, gpu_uuid);
    assert_eq!(Some(on_disk.pid), winner.pid);
    Ok(())
}

#[test]
fn concurrent_four_threads_enforce_single_gpu_mutual_exclusion() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("race4")?;
    let manager = Arc::new(GpuLeaseManager::new(ws.path()));
    let gpu_uuid = "GPU-race4-0001";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 22_000, Some(0))]);
    let now_ms = 1_700_000_100_000;

    let outcomes = run_barrier_race(Arc::clone(&manager), inventory, 4, now_ms)?;
    let mut winners = Vec::new();
    let mut busy_count = 0usize;
    for outcome in outcomes {
        match outcome {
            GpuLeaseAcquisition::Acquired(lease) => winners.push(lease),
            GpuLeaseAcquisition::Busy => busy_count += 1,
            other => return Err(format!("unexpected acquisition outcome: {other:?}").into()),
        }
    }
    assert_eq!(winners.len(), 1);
    assert_eq!(busy_count, 3);

    let winner = winners
        .into_iter()
        .next()
        .ok_or("expected exactly one winner")?;
    let lock_path = manager.lock_path_for_uuid(gpu_uuid)?;
    let on_disk = read_lock_record(&lock_path)?;
    assert_eq!(on_disk.exp_id, winner.exp_id);
    assert_eq!(on_disk.to_view(), winner);
    assert_eq!(GpuLeaseView::from(on_disk.clone()), winner);
    assert_eq!(GpuLeaseView::from(&on_disk), winner);

    let entries = list_lock_dir_names(manager.locks_dir())?;
    assert_eq!(entries, vec![lock_file_name(&manager, gpu_uuid)?]);
    Ok(())
}

#[test]
fn concurrent_four_threads_reclaim_expired_lock_with_single_winner() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("race_reclaim")?;
    let manager = Arc::new(GpuLeaseManager::new(ws.path()));
    let gpu_uuid = "GPU-reclaim-race-0001";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(2))]);
    let t0 = 1_700_000_200_000;

    let initial = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_stale_owner")?,
        999,
        t0,
        never_terminal,
    )?;
    assert!(matches!(initial, GpuLeaseAcquisition::Acquired(_)));

    let t_expired = t0 + GPU_LEASE_TTL_MS + 1;
    let outcomes = run_barrier_race(Arc::clone(&manager), inventory, 4, t_expired)?;
    let mut winners = Vec::new();
    let mut busy_count = 0usize;
    for outcome in outcomes {
        match outcome {
            GpuLeaseAcquisition::Acquired(lease) => winners.push(lease),
            GpuLeaseAcquisition::Busy => busy_count += 1,
            other => return Err(format!("unexpected acquisition outcome: {other:?}").into()),
        }
    }
    assert_eq!(winners.len(), 1);
    assert_eq!(busy_count, 3);

    let winner = winners
        .into_iter()
        .next()
        .ok_or("expected exactly one reclaim winner")?;
    let lock_path = manager.lock_path_for_uuid(gpu_uuid)?;
    let on_disk = read_lock_record(&lock_path)?;
    assert_eq!(on_disk.exp_id, winner.exp_id);
    assert_ne!(on_disk.exp_id, exp_id("exp_stale_owner")?);
    assert_eq!(on_disk.acquired_at_ms, t_expired);
    assert_eq!(
        list_lock_dir_names(manager.locks_dir())?,
        vec![lock_file_name(&manager, gpu_uuid)?]
    );
    Ok(())
}

#[test]
fn auto_policy_ranks_idle_then_free_vram_then_lowest_index_and_exhausts_to_busy()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("auto_rank")?;
    let manager = GpuLeaseManager::new(ws.path());
    let now_ms = 1_700_000_300_000;
    let inventory = make_inventory(vec![
        make_device(0, "GPU-high-util", 40_960, 39_000, Some(65)),
        make_device(3, "GPU-idle-tie-hi", 24_576, 16_000, Some(15)),
        make_device(1, "GPU-idle-tie-lo", 24_576, 16_000, Some(20)),
        make_device(2, "GPU-idle-best", 24_576, 22_000, None),
    ]);

    let first = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_auto_1")?,
        101,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease1) = first else {
        return Err(format!("expected first Acquired, got {first:?}").into());
    };
    assert_eq!(lease1.gpu_index, 2);
    assert_eq!(lease1.gpu_uuid, "GPU-idle-best");

    let second = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_auto_2")?,
        102,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease2) = second else {
        return Err(format!("expected second Acquired, got {second:?}").into());
    };
    assert_eq!(lease2.gpu_index, 1);
    assert_eq!(lease2.gpu_uuid, "GPU-idle-tie-lo");

    let third = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_auto_3")?,
        103,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease3) = third else {
        return Err(format!("expected third Acquired, got {third:?}").into());
    };
    assert_eq!(lease3.gpu_index, 3);
    assert_eq!(lease3.gpu_uuid, "GPU-idle-tie-hi");

    let fourth = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_auto_4")?,
        104,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease4) = fourth else {
        return Err(format!("expected fourth Acquired, got {fourth:?}").into());
    };
    assert_eq!(lease4.gpu_index, 0);
    assert_eq!(lease4.gpu_uuid, "GPU-high-util");

    let fifth = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_auto_5")?,
        105,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(fifth, GpuLeaseAcquisition::Busy);
    Ok(())
}

#[test]
fn auto_policy_two_gpu_exhaustion_returns_busy_on_third() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("auto_two")?;
    let manager = GpuLeaseManager::new(ws.path());
    let now_ms = 1_700_000_350_000;
    let inventory = make_inventory(vec![
        make_device(0, "GPU-two-0", 16_384, 15_000, Some(80)),
        make_device(1, "GPU-two-1", 16_384, 10_000, Some(5)),
    ]);

    let first = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_1")?,
        1,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease1) = first else {
        return Err(format!("expected Acquired, got {first:?}").into());
    };
    assert_eq!(lease1.gpu_index, 1);

    let second = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_2")?,
        2,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease2) = second else {
        return Err(format!("expected Acquired, got {second:?}").into());
    };
    assert_eq!(lease2.gpu_index, 0);

    let third = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_3")?,
        3,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(third, GpuLeaseAcquisition::Busy);
    Ok(())
}

#[test]
fn pin_policy_acquires_exact_index_reports_busy_and_rejects_missing_index()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("pin")?;
    let manager = GpuLeaseManager::new(ws.path());
    let now_ms = 1_700_000_400_000;
    let inventory = make_inventory(vec![
        make_device(0, "GPU-pin-0", 24_576, 24_000, Some(0)),
        make_device(1, "GPU-pin-1", 12_288, 4_000, Some(90)),
    ]);

    let first = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 1 },
        &inventory,
        &exp_id("exp_pin_1")?,
        201,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease) = first else {
        return Err(format!("expected Acquired, got {first:?}").into());
    };
    assert_eq!(lease.gpu_index, 1);
    assert_eq!(lease.gpu_uuid, "GPU-pin-1");

    let second = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 1 },
        &inventory,
        &exp_id("exp_pin_2")?,
        202,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(second, GpuLeaseAcquisition::Busy);

    let missing = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 7 },
        &inventory,
        &exp_id("exp_pin_3")?,
        203,
        now_ms,
        never_terminal,
    );
    assert_eq!(
        missing.err().map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}

#[test]
fn min_vram_policy_handles_qualifying_busy_insufficient_and_zero_validation()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("min_vram")?;
    let manager = GpuLeaseManager::new(ws.path());
    let now_ms = 1_700_000_500_000;
    let inventory = make_inventory(vec![
        make_device(0, "GPU-small", 12_288, 12_000, Some(0)),
        make_device(1, "GPU-big-busy-vram", 24_576, 8_000, Some(5)),
        make_device(2, "GPU-big-high-util", 24_576, 21_000, Some(75)),
        make_device(3, "GPU-big-idle", 24_576, 18_000, Some(10)),
    ]);

    let invalid = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 0 },
        &inventory,
        &exp_id("exp_zero")?,
        300,
        now_ms,
        never_terminal,
    );
    assert_eq!(
        invalid.err().map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let insufficient = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 40_960 },
        &inventory,
        &exp_id("exp_huge")?,
        301,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(
        insufficient,
        GpuLeaseAcquisition::InsufficientVram {
            required_mb: 40_960,
            max_total_mb: 24_576,
        }
    );

    let temporarily_low_free = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 22_000 },
        &inventory,
        &exp_id("exp_wait_vram")?,
        302,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(temporarily_low_free, GpuLeaseAcquisition::Busy);

    let acquired_first = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 16_384 },
        &inventory,
        &exp_id("exp_ok_vram_1")?,
        303,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease_first) = acquired_first else {
        return Err(format!("expected Acquired, got {acquired_first:?}").into());
    };
    assert_eq!(lease_first.gpu_index, 3);
    assert_eq!(lease_first.gpu_uuid, "GPU-big-idle");

    let acquired_second = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 16_384 },
        &inventory,
        &exp_id("exp_ok_vram_2")?,
        304,
        now_ms,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease_second) = acquired_second else {
        return Err(format!("expected second Acquired, got {acquired_second:?}").into());
    };
    assert_eq!(lease_second.gpu_index, 2);
    assert_eq!(lease_second.gpu_uuid, "GPU-big-high-util");

    let third = manager.acquire_for_policy(
        &GpuPolicy::MinVramMb { mb: 16_384 },
        &inventory,
        &exp_id("exp_third_vram")?,
        305,
        now_ms,
        never_terminal,
    )?;
    assert_eq!(third, GpuLeaseAcquisition::Busy);
    Ok(())
}

#[test]
fn none_policy_bypasses_locking_without_creating_locks_directory() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("none_bypass")?;
    let manager = GpuLeaseManager::new(ws.path());
    let inventory = make_inventory(vec![make_device(0, "GPU-none-0", 24_576, 20_000, Some(0))]);

    let result = manager.acquire_for_policy(
        &GpuPolicy::None,
        &inventory,
        &exp_id("exp_cpu_only")?,
        401,
        1_700_000_600_000,
        never_terminal,
    )?;
    assert_eq!(result, GpuLeaseAcquisition::NotRequested);
    assert!(!manager.locks_dir().exists());
    Ok(())
}

#[test]
fn cpu_only_and_probe_error_inventories_degrade_auto_and_min_vram_but_reject_pin()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("degraded")?;
    let manager = GpuLeaseManager::new(ws.path());
    let now_ms = 1_700_000_700_000;

    let unavailable = GpuInventory::unavailable("none", "nvidia-smi not found");
    for policy in [GpuPolicy::Auto, GpuPolicy::MinVramMb { mb: 8_192 }] {
        let outcome = manager.acquire_for_policy(
            &policy,
            &unavailable,
            &exp_id("exp_degraded")?,
            501,
            now_ms,
            never_terminal,
        )?;
        assert_eq!(
            outcome,
            GpuLeaseAcquisition::DegradedNoGpu {
                reason: "nvidia-smi not found".to_owned(),
            }
        );
    }
    let pin_unavailable = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 0 },
        &unavailable,
        &exp_id("exp_pin_unavail")?,
        501,
        now_ms,
        never_terminal,
    );
    assert_eq!(
        pin_unavailable.err().map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let empty_ok = make_inventory(Vec::new());
    for policy in [GpuPolicy::Auto, GpuPolicy::MinVramMb { mb: 4_096 }] {
        let outcome = manager.acquire_for_policy(
            &policy,
            &empty_ok,
            &exp_id("exp_empty_ok")?,
            502,
            now_ms,
            never_terminal,
        )?;
        assert_eq!(
            outcome,
            GpuLeaseAcquisition::DegradedNoGpu {
                reason: "no_gpus_detected".to_owned(),
            }
        );
    }
    let pin_empty = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 0 },
        &empty_ok,
        &exp_id("exp_pin_empty")?,
        503,
        now_ms,
        never_terminal,
    );
    assert_eq!(
        pin_empty.err().map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert!(!manager.locks_dir().exists());
    Ok(())
}

#[test]
fn stale_ttl_expiry_and_terminal_experiment_reclamation_work_cleanly() -> Result<(), Box<dyn Error>>
{
    let ws = TempWorkspace::new("reclaim")?;
    let manager = GpuLeaseManager::new(ws.path());
    let gpu_uuid = "GPU-reclaim-0";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(5))]);
    let t0 = 1_700_000_800_000;

    let first = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_owner_1")?,
        601,
        t0,
        never_terminal,
    )?;
    assert!(matches!(first, GpuLeaseAcquisition::Acquired(_)));

    let just_before_expiry = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_owner_2")?,
        602,
        t0 + GPU_LEASE_TTL_MS - 1,
        never_terminal,
    )?;
    assert_eq!(just_before_expiry, GpuLeaseAcquisition::Busy);

    let at_expiry = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_owner_2")?,
        602,
        t0 + GPU_LEASE_TTL_MS,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease2) = at_expiry else {
        return Err(format!("expected reclaimed Acquired at TTL, got {at_expiry:?}").into());
    };
    assert_eq!(lease2.exp_id, exp_id("exp_owner_2")?);
    assert_eq!(lease2.pid, Some(602));
    assert_eq!(lease2.acquired_at_ms, t0 + GPU_LEASE_TTL_MS);
    assert_eq!(lease2.lease_expires_at_ms, t0 + (GPU_LEASE_TTL_MS * 2));

    let owner_2 = exp_id("exp_owner_2")?;
    let reclaimed_terminal = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_owner_3")?,
        603,
        t0 + GPU_LEASE_TTL_MS + 1_000,
        |candidate| *candidate == owner_2,
    )?;
    let GpuLeaseAcquisition::Acquired(lease3) = reclaimed_terminal else {
        return Err(format!(
            "expected reclaimed Acquired via terminal_check, got {reclaimed_terminal:?}"
        )
        .into());
    };
    assert_eq!(lease3.exp_id, exp_id("exp_owner_3")?);
    assert_eq!(lease3.pid, Some(603));
    assert_eq!(
        list_lock_dir_names(manager.locks_dir())?,
        vec![lock_file_name(&manager, gpu_uuid)?]
    );
    Ok(())
}

#[test]
fn corrupted_empty_and_oversized_locks_respect_mtime_ttl_guard() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("corrupt_guard")?;
    let manager = GpuLeaseManager::new(ws.path());
    let gpu_uuid = "GPU-corrupt-0";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(0))]);
    let lock_path = manager.lock_path_for_uuid(gpu_uuid)?;
    fs::create_dir_all(manager.locks_dir())?;
    let now_ms = 1_700_000_900_000;

    let cases: [(&str, Vec<u8>); 3] = [
        ("empty", Vec::new()),
        ("malformed", b"{not-valid-json".to_vec()),
        ("oversized", vec![b'x'; MAX_LOCK_FILE_BYTES + 128]),
    ];

    for (label, bytes) in cases {
        let _ = fs::remove_file(&lock_path);
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&lock_path)?;
            file.write_all(&bytes)?;
            file.flush()?;
        }

        let fresh_attempt = manager.acquire_for_policy(
            &GpuPolicy::Auto,
            &inventory,
            &exp_id(&format!("exp_fresh_{label}"))?,
            701,
            now_ms,
            never_terminal,
        )?;
        assert_eq!(fresh_attempt, GpuLeaseAcquisition::Busy);
        assert_eq!(fs::read(&lock_path)?, bytes);

        let old_time = SystemTime::now()
            .checked_sub(Duration::from_millis(
                u64::try_from(GPU_LEASE_TTL_MS).unwrap_or(120_000) + 10_000,
            ))
            .ok_or("system clock before UNIX_EPOCH")?;
        let file = File::options().write(true).open(&lock_path)?;
        file.set_modified(old_time)?;
        drop(file);

        let stale_attempt = manager.acquire_for_policy(
            &GpuPolicy::Auto,
            &inventory,
            &exp_id(&format!("exp_reclaim_{label}"))?,
            702,
            now_ms,
            never_terminal,
        )?;
        let GpuLeaseAcquisition::Acquired(lease) = stale_attempt else {
            return Err(format!(
                "expected old {label} lock to be reclaimed, got {stale_attempt:?}"
            )
            .into());
        };
        assert_eq!(lease.exp_id, exp_id(&format!("exp_reclaim_{label}"))?);
    }
    Ok(())
}

#[test]
fn ownership_protection_and_heartbeat_refresh_preserve_lease_integrity()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("ownership_hb")?;
    let manager = GpuLeaseManager::new(ws.path());
    let gpu_uuid = "GPU-own-0";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(3))]);
    let t0 = 1_700_001_000_000;
    let owner = exp_id("exp_owner")?;
    let intruder = exp_id("exp_intruder")?;

    let missing_hb = manager.refresh_heartbeat(
        &GpuLeaseView {
            exp_id: owner.clone(),
            gpu_uuid: gpu_uuid.to_owned(),
            gpu_index: 0,
            pid: Some(801),
            acquired_at_ms: t0,
            lease_expires_at_ms: t0 + GPU_LEASE_TTL_MS,
        },
        t0 + 1_000,
    );
    assert_eq!(
        missing_hb.err().map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert!(!manager.release(&owner, gpu_uuid)?);

    let acquired = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &owner,
        801,
        t0,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease) = acquired else {
        return Err(format!("expected Acquired, got {acquired:?}").into());
    };

    assert!(!manager.release(&intruder, gpu_uuid)?);

    let mut forged = lease.clone();
    forged.exp_id = intruder.clone();
    let forged_hb = manager.refresh_heartbeat(&forged, t0 + 30_000);
    assert_eq!(
        forged_hb.err().map(|err| err.code()),
        Some(ErrorCode::InvalidStateTransition)
    );

    let lock_path = manager.lock_path_for_uuid(gpu_uuid)?;
    let unchanged = read_lock_record(&lock_path)?;
    assert_eq!(unchanged.exp_id, owner);
    assert_eq!(unchanged.lease_expires_at_ms, t0 + GPU_LEASE_TTL_MS);

    let t1 = t0 + 60_000;
    let refreshed = manager.refresh_heartbeat(&lease, t1)?;
    assert_eq!(refreshed.exp_id, owner);
    assert_eq!(refreshed.gpu_uuid, gpu_uuid);
    assert_eq!(refreshed.gpu_index, 0);
    assert_eq!(refreshed.pid, Some(801));
    assert_eq!(refreshed.acquired_at_ms, t0);
    assert_eq!(refreshed.lease_expires_at_ms, t1 + GPU_LEASE_TTL_MS);

    let on_disk = read_lock_record(&lock_path)?;
    assert_eq!(on_disk.to_view(), refreshed);
    assert_eq!(
        list_lock_dir_names(manager.locks_dir())?,
        vec![lock_file_name(&manager, gpu_uuid)?]
    );

    let saturated = manager.refresh_heartbeat(&refreshed, i64::MAX - 10)?;
    assert_eq!(saturated.lease_expires_at_ms, i64::MAX);

    assert!(manager.release(&owner, gpu_uuid)?);
    assert!(!lock_path.exists());
    assert!(!manager.release(&owner, gpu_uuid)?);
    Ok(())
}

#[test]
fn list_active_leases_sorts_reclaims_stale_and_ignores_temp_and_stale_artifacts()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("list_active")?;
    let manager = GpuLeaseManager::new(ws.path());
    let t0 = 1_700_002_000_000;

    assert!(manager.list_active_leases(t0, never_terminal)?.is_empty());
    assert!(!manager.locks_dir().exists());

    let inventory = make_inventory(vec![
        make_device(2, "GPU-list-2", 24_576, 20_000, Some(0)),
        make_device(0, "GPU-list-0", 24_576, 20_000, Some(0)),
        make_device(1, "GPU-list-1", 24_576, 20_000, Some(0)),
        make_device(3, "GPU-list-3", 24_576, 20_000, Some(0)),
    ]);

    let _ = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 2 },
        &inventory,
        &exp_id("exp_live_2")?,
        902,
        t0,
        never_terminal,
    )?;
    let _ = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 0 },
        &inventory,
        &exp_id("exp_live_0")?,
        900,
        t0 + 5_000,
        never_terminal,
    )?;
    let _ = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 1 },
        &inventory,
        &exp_id("exp_expired_1")?,
        901,
        t0 - GPU_LEASE_TTL_MS - 1_000,
        never_terminal,
    )?;
    let _ = manager.acquire_for_policy(
        &GpuPolicy::Pin { index: 3 },
        &inventory,
        &exp_id("exp_terminal_3")?,
        903,
        t0,
        never_terminal,
    )?;

    let stale_artifact = manager.locks_dir().join("gpu-list-0.lock.stale.1.2.3");
    let tmp_artifact = manager.locks_dir().join("gpu-list-0.lock.tmp.1.2.4");
    let unrelated_file = manager.locks_dir().join("README.txt");
    let old_corrupt = manager.locks_dir().join("gpu-old-corrupt.lock");
    let fresh_corrupt = manager.locks_dir().join("gpu-fresh-corrupt.lock");
    fs::write(&stale_artifact, b"stale")?;
    fs::write(&tmp_artifact, b"tmp")?;
    fs::write(&unrelated_file, b"note")?;
    fs::write(&old_corrupt, b"{broken")?;
    fs::write(&fresh_corrupt, b"")?;

    let old_time = SystemTime::now()
        .checked_sub(Duration::from_millis(
            u64::try_from(GPU_LEASE_TTL_MS).unwrap_or(120_000) + 10_000,
        ))
        .ok_or("system clock before UNIX_EPOCH")?;
    let file = File::options().write(true).open(&old_corrupt)?;
    file.set_modified(old_time)?;
    drop(file);

    let terminal_id = exp_id("exp_terminal_3")?;
    let active = manager.list_active_leases(t0 + 10_000, |candidate| *candidate == terminal_id)?;
    let summary: Vec<(u32, String, String)> = active
        .iter()
        .map(|lease| {
            (
                lease.gpu_index,
                lease.gpu_uuid.clone(),
                lease.exp_id.as_str().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (0, "GPU-list-0".to_owned(), "exp_live_0".to_owned()),
            (2, "GPU-list-2".to_owned(), "exp_live_2".to_owned()),
        ]
    );

    assert!(!manager.lock_path_for_uuid("GPU-list-1")?.exists());
    assert!(!manager.lock_path_for_uuid("GPU-list-3")?.exists());
    assert!(!old_corrupt.exists());
    assert!(fresh_corrupt.exists());
    assert!(stale_artifact.exists());
    assert!(tmp_artifact.exists());
    assert!(unrelated_file.exists());
    Ok(())
}

#[test]
fn inject_gpu_env_enforces_case_insensitive_conflict_rules_and_none_bypass()
-> Result<(), Box<dyn Error>> {
    let conflict_cases = [
        (
            "CUDA_VISIBLE_DEVICES",
            "invalid input: CUDA_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "cuda_visible_devices",
            "invalid input: CUDA_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "Cuda_Visible_Devices",
            "invalid input: CUDA_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "HIP_VISIBLE_DEVICES",
            "invalid input: HIP_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "hip_visible_devices",
            "invalid input: HIP_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "ROCR_VISIBLE_DEVICES",
            "invalid input: ROCR_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
        (
            "RoCr_ViSiBlE_dEvIcEs",
            "invalid input: ROCR_VISIBLE_DEVICES conflicts with gpu_policy",
        ),
    ];

    for policy in [
        GpuPolicy::Auto,
        GpuPolicy::Pin { index: 0 },
        GpuPolicy::MinVramMb { mb: 8_192 },
    ] {
        for (var_name, expected_msg) in conflict_cases {
            let mut env = BTreeMap::new();
            env.insert(var_name.to_owned(), "0".to_owned());
            env.insert("EXISTING".to_owned(), "keep".to_owned());
            let err = inject_gpu_env(&mut env, &policy, Some(1))
                .err()
                .ok_or("expected conflict error")?;
            assert_eq!(err.code(), ErrorCode::InvalidInput);
            assert_eq!(err.to_string(), expected_msg);
            assert_eq!(env.get(var_name).map(String::as_str), Some("0"));
            assert_eq!(env.len(), 2);
        }
    }

    let mut none_env = BTreeMap::new();
    none_env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "2,3".to_owned());
    inject_gpu_env(&mut none_env, &GpuPolicy::None, None)?;
    assert_eq!(
        none_env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
        Some("2,3")
    );
    assert!(!none_env.contains_key("HIP_VISIBLE_DEVICES"));
    assert!(!none_env.contains_key("ROCR_VISIBLE_DEVICES"));

    let mut none_with_index = BTreeMap::new();
    none_with_index.insert("EXISTING".to_owned(), "1".to_owned());
    inject_gpu_env(&mut none_with_index, &GpuPolicy::None, Some(0))?;
    assert_eq!(none_with_index.len(), 1);
    assert_eq!(
        none_with_index.get("EXISTING").map(String::as_str),
        Some("1")
    );
    assert!(!none_with_index.contains_key("CUDA_VISIBLE_DEVICES"));
    assert!(!none_with_index.contains_key("HIP_VISIBLE_DEVICES"));
    assert!(!none_with_index.contains_key("ROCR_VISIBLE_DEVICES"));

    let mut leased_env = BTreeMap::new();
    GpuLeaseManager::inject_gpu_env(&mut leased_env, &GpuPolicy::Auto, Some(3))?;
    assert_eq!(
        leased_env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
        Some("3")
    );
    assert_eq!(
        leased_env.get("HIP_VISIBLE_DEVICES").map(String::as_str),
        Some("3")
    );
    assert_eq!(
        leased_env.get("ROCR_VISIBLE_DEVICES").map(String::as_str),
        Some("3")
    );

    let mut degraded_env = BTreeMap::new();
    inject_gpu_env(&mut degraded_env, &GpuPolicy::Auto, None)?;
    assert!(degraded_env.is_empty());
    Ok(())
}

#[test]
fn uuid_sanitization_prevents_traversal_case_aliasing_and_surfaces_storage_errors()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("sanitize")?;
    let manager = GpuLeaseManager::new(ws.path());

    for invalid in ["", "   ", "\t\n"] {
        assert_eq!(
            sanitize_gpu_uuid(invalid).err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    let clean_lower = "gpu-00000000-0000-0000-0000-000000000001";
    assert_eq!(sanitize_gpu_uuid(clean_lower)?, clean_lower);

    let case_lower = "gpu-abc";
    let case_mixed = "GPU-abc";
    let case_upper = "GPU-ABC";
    let path_lower = manager.lock_path_for_uuid(case_lower)?;
    let path_mixed = manager.lock_path_for_uuid(case_mixed)?;
    let path_upper = manager.lock_path_for_uuid(case_upper)?;
    assert_ne!(path_lower, path_mixed);
    assert_ne!(path_mixed, path_upper);
    assert_ne!(path_lower, path_upper);
    for path in [&path_lower, &path_mixed, &path_upper] {
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .ok_or("expected utf-8 lock filename")?;
        assert_eq!(name, name.to_ascii_lowercase());
    }

    let case_inv = make_inventory(vec![
        make_device(0, case_mixed, 16_384, 15_000, Some(0)),
        make_device(1, case_upper, 16_384, 15_000, Some(0)),
        make_device(2, case_lower, 16_384, 15_000, Some(0)),
    ]);
    for (idx, eid) in [
        (0u32, "exp_case_0"),
        (1u32, "exp_case_1"),
        (2u32, "exp_case_2"),
    ] {
        let acq = manager.acquire_for_policy(
            &GpuPolicy::Pin { index: idx },
            &case_inv,
            &exp_id(eid)?,
            950 + idx,
            1_700_002_900_000,
            never_terminal,
        )?;
        assert!(matches!(acq, GpuLeaseAcquisition::Acquired(_)));
    }
    assert_eq!(list_lock_dir_names(manager.locks_dir())?.len(), 3);

    let traversal_a = "../GPU:0";
    let traversal_b = "..\\GPU:0";
    let colon_only = "GPU:0";
    let slash_only = "GPU/0";
    let punct_only = "../../../:::";

    let mut paths = Vec::new();
    for raw in [traversal_a, traversal_b, colon_only, slash_only, punct_only] {
        let sanitized = sanitize_gpu_uuid(raw)?;
        assert!(sanitized.len() <= 96);
        assert!(
            sanitized
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        );
        let expected_hash = sha256_hex(raw.as_bytes());
        assert!(sanitized.ends_with(&expected_hash[..12]));

        let lock_path = manager.lock_path_for_uuid(raw)?;
        assert_eq!(lock_path.parent(), Some(manager.locks_dir()));
        let file_name = lock_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("expected utf-8 lock file name")?;
        assert!(file_name.starts_with("gpu-"));
        assert!(file_name.ends_with(".lock"));
        assert!(!file_name.contains(".."));
        assert!(!file_name.contains('/'));
        assert!(!file_name.contains('\\'));
        paths.push(lock_path);
    }
    let unique_count = {
        let mut sorted = paths.clone();
        sorted.sort();
        sorted.dedup();
        sorted.len()
    };
    assert_eq!(unique_count, paths.len());

    let long_a = format!("{}a", "g".repeat(100));
    let long_b = format!("{}b", "g".repeat(100));
    let san_a = sanitize_gpu_uuid(&long_a)?;
    let san_b = sanitize_gpu_uuid(&long_b)?;
    assert!(san_a.len() <= 96);
    assert!(san_b.len() <= 96);
    assert_ne!(san_a, san_b);

    let trav_ws = TempWorkspace::new("sanitize_trav")?;
    let trav_mgr = GpuLeaseManager::new(trav_ws.path());
    let inv = make_inventory(vec![
        make_device(0, traversal_a, 16_384, 15_000, Some(0)),
        make_device(1, colon_only, 16_384, 15_000, Some(0)),
    ]);
    let lease_a = trav_mgr.acquire_for_policy(
        &GpuPolicy::Pin { index: 0 },
        &inv,
        &exp_id("exp_trav_a")?,
        1001,
        1_700_003_000_000,
        never_terminal,
    )?;
    let lease_b = trav_mgr.acquire_for_policy(
        &GpuPolicy::Pin { index: 1 },
        &inv,
        &exp_id("exp_trav_b")?,
        1002,
        1_700_003_000_000,
        never_terminal,
    )?;
    assert!(matches!(lease_a, GpuLeaseAcquisition::Acquired(_)));
    assert!(matches!(lease_b, GpuLeaseAcquisition::Acquired(_)));
    assert_eq!(list_lock_dir_names(trav_mgr.locks_dir())?.len(), 2);

    let blocked_ws = TempWorkspace::new("blocked_dir")?;
    fs::write(blocked_ws.path().join(".siftrun"), b"not-a-directory")?;
    let blocked_mgr = GpuLeaseManager::new(blocked_ws.path());
    let storage_err = blocked_mgr.acquire_for_policy(
        &GpuPolicy::Auto,
        &inv,
        &exp_id("exp_blocked")?,
        1003,
        1_700_003_000_000,
        never_terminal,
    );
    assert_eq!(
        storage_err.err().map(|err| err.code()),
        Some(ErrorCode::StorageFailure)
    );
    Ok(())
}

#[test]
fn orphaned_reclaim_guard_self_heals_quickly_while_protecting_live_lease_and_sorting_list()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("reclaim_heal")?;
    let manager = GpuLeaseManager::new(ws.path());
    let gpu_uuid = "gpu-heal-0";
    let inventory = make_inventory(vec![make_device(0, gpu_uuid, 24_576, 20_000, Some(0))]);
    let t0 = 1_700_004_000_000;
    let live_owner = exp_id("exp_live_owner")?;

    let initial = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &live_owner,
        1100,
        t0,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(live_lease) = initial else {
        return Err(format!("expected Acquired, got {initial:?}").into());
    };

    let guard_path = manager
        .locks_dir()
        .join(format!("{}.reclaim", lock_file_name(&manager, gpu_uuid)?));
    fs::write(&guard_path, b"")?;

    let blocked_hb = manager.refresh_heartbeat(&live_lease, t0 + 10_000);
    assert_eq!(
        blocked_hb.err().map(|err| err.code()),
        Some(ErrorCode::ResourceBusy)
    );

    let short_aged_time = SystemTime::now()
        .checked_sub(Duration::from_secs(10))
        .ok_or("system clock before UNIX_EPOCH")?;
    let guard_file = File::options().write(true).open(&guard_path)?;
    guard_file.set_modified(short_aged_time)?;
    drop(guard_file);

    let refreshed = manager.refresh_heartbeat(&live_lease, t0 + 15_000)?;
    assert_eq!(refreshed.exp_id, live_owner);
    assert_eq!(
        refreshed.lease_expires_at_ms,
        t0 + 15_000 + GPU_LEASE_TTL_MS
    );
    assert!(!guard_path.exists());

    fs::write(&guard_path, b"")?;
    let guard_file = File::options().write(true).open(&guard_path)?;
    guard_file.set_modified(short_aged_time)?;
    drop(guard_file);

    let competitor = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_competitor")?,
        1101,
        t0 + 20_000,
        never_terminal,
    )?;
    assert_eq!(competitor, GpuLeaseAcquisition::Busy);

    assert!(manager.release(&live_owner, gpu_uuid)?);
    assert!(!guard_path.exists());

    let expired_owner = exp_id("exp_crashed_owner")?;
    let reacquired = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &expired_owner,
        1102,
        t0,
        never_terminal,
    )?;
    assert!(matches!(reacquired, GpuLeaseAcquisition::Acquired(_)));

    fs::write(&guard_path, b"")?;
    let blocked_by_fresh_guard = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_blocked_guard")?,
        1103,
        t0 + GPU_LEASE_TTL_MS + 1,
        never_terminal,
    )?;
    assert_eq!(blocked_by_fresh_guard, GpuLeaseAcquisition::Busy);

    let guard_file = File::options().write(true).open(&guard_path)?;
    guard_file.set_modified(short_aged_time)?;
    drop(guard_file);

    let healed = manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &inventory,
        &exp_id("exp_healed_owner")?,
        1104,
        t0 + GPU_LEASE_TTL_MS + 2,
        never_terminal,
    )?;
    let GpuLeaseAcquisition::Acquired(lease) = healed else {
        return Err(format!("expected healed Acquired, got {healed:?}").into());
    };
    assert_eq!(lease.exp_id, exp_id("exp_healed_owner")?);
    assert!(!guard_path.exists());

    let tie_records = [
        GpuLeaseRecord {
            exp_id: exp_id("exp_b")?,
            gpu_uuid: "gpu-tie-a".to_owned(),
            gpu_index: 1,
            pid: 1201,
            acquired_at_ms: t0,
            lease_expires_at_ms: t0 + (GPU_LEASE_TTL_MS * 4),
        },
        GpuLeaseRecord {
            exp_id: exp_id("exp_a")?,
            gpu_uuid: "gpu-tie-a".to_owned(),
            gpu_index: 1,
            pid: 1202,
            acquired_at_ms: t0,
            lease_expires_at_ms: t0 + (GPU_LEASE_TTL_MS * 4),
        },
        GpuLeaseRecord {
            exp_id: exp_id("exp_z")?,
            gpu_uuid: "gpu-tie-b".to_owned(),
            gpu_index: 1,
            pid: 1203,
            acquired_at_ms: t0,
            lease_expires_at_ms: t0 + (GPU_LEASE_TTL_MS * 4),
        },
    ];
    for (idx, record) in tie_records.iter().enumerate() {
        let path = manager.locks_dir().join(format!("gpu-tie-{idx}.lock"));
        fs::write(&path, serde_json::to_vec(record)?)?;
    }

    let sorted = manager.list_active_leases(t0 + GPU_LEASE_TTL_MS + 5, never_terminal)?;
    let keys: Vec<(u32, String, String)> = sorted
        .iter()
        .map(|item| {
            (
                item.gpu_index,
                item.gpu_uuid.clone(),
                item.exp_id.as_str().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        keys,
        vec![
            (0, "gpu-heal-0".to_owned(), "exp_healed_owner".to_owned()),
            (1, "gpu-tie-a".to_owned(), "exp_a".to_owned()),
            (1, "gpu-tie-a".to_owned(), "exp_b".to_owned()),
            (1, "gpu-tie-b".to_owned(), "exp_z".to_owned()),
        ]
    );

    let dir_lock_ws = TempWorkspace::new("non_file_lock")?;
    let dir_lock_mgr = GpuLeaseManager::new(dir_lock_ws.path());
    fs::create_dir_all(dir_lock_mgr.locks_dir())?;
    let dir_as_lock = dir_lock_mgr.lock_path_for_uuid("dir-lock")?;
    fs::create_dir(&dir_as_lock)?;
    let dir_inv = make_inventory(vec![make_device(0, "dir-lock", 24_576, 20_000, Some(0))]);
    assert_eq!(
        dir_lock_mgr
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &dir_inv,
                &exp_id("exp_dir_lock")?,
                1250,
                t0,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert!(
        dir_lock_mgr
            .list_active_leases(t0, never_terminal)?
            .is_empty()
    );

    let guard_dir_inv = make_inventory(vec![make_device(0, "dir-guard", 24_576, 20_000, Some(0))]);
    let _ = dir_lock_mgr.acquire_for_policy(
        &GpuPolicy::Auto,
        &guard_dir_inv,
        &exp_id("exp_dir_guard_old")?,
        1251,
        t0,
        never_terminal,
    )?;
    let dir_as_guard = dir_lock_mgr.locks_dir().join(format!(
        "{}.reclaim",
        lock_file_name(&dir_lock_mgr, "dir-guard")?
    ));
    fs::create_dir(&dir_as_guard)?;
    assert_eq!(
        dir_lock_mgr
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &guard_dir_inv,
                &exp_id("exp_dir_guard_new")?,
                1252,
                t0 + GPU_LEASE_TTL_MS + 1,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    Ok(())
}

#[cfg(windows)]
#[test]
fn windows_directory_junction_locks_dir_is_rejected_without_outside_side_effects()
-> Result<(), Box<dyn Error>> {
    use std::process::{Command, Stdio};

    let ws = TempWorkspace::new("win_junc_ws")?;
    let victim = TempWorkspace::new("win_junc_victim")?;
    let now_ms = 1_700_005_000_000;

    let victim_record = GpuLeaseRecord {
        exp_id: exp_id("exp_outside_victim")?,
        gpu_uuid: "victim".to_owned(),
        gpu_index: 0,
        pid: 4242,
        acquired_at_ms: now_ms - GPU_LEASE_TTL_MS - 5_000,
        lease_expires_at_ms: now_ms - 5_000,
    };
    let victim_bytes = serde_json::to_vec(&victim_record)?;
    let victim_lock = victim.path().join("gpu-victim.lock");
    fs::write(&victim_lock, &victim_bytes)?;

    let siftrun_dir = ws.path().join(".siftrun");
    fs::create_dir_all(&siftrun_dir)?;
    let locks_junction = siftrun_dir.join("locks");
    let status = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&locks_junction)
        .arg(victim.path())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    assert!(status.success());

    let manager = GpuLeaseManager::new(ws.path());
    let inventory = make_inventory(vec![make_device(
        0,
        "escape-target",
        24_576,
        20_000,
        Some(0),
    )]);
    let probe_id = exp_id("exp_escape_probe")?;
    let probe_view = GpuLeaseView {
        exp_id: probe_id.clone(),
        gpu_uuid: "victim".to_owned(),
        gpu_index: 0,
        pid: Some(1301),
        acquired_at_ms: now_ms,
        lease_expires_at_ms: now_ms + GPU_LEASE_TTL_MS,
    };

    assert_eq!(
        manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &inventory,
                &probe_id,
                1301,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        manager
            .list_active_leases(now_ms, never_terminal)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        manager
            .refresh_heartbeat(&probe_view, now_ms + 1_000)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        manager
            .release(&exp_id("exp_outside_victim")?, "victim")
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    assert!(victim_lock.exists());
    assert_eq!(fs::read(&victim_lock)?, victim_bytes);
    assert_eq!(
        list_lock_dir_names(victim.path())?,
        vec!["gpu-victim.lock".to_owned()]
    );
    let _ = fs::remove_dir(&locks_junction);

    let ws_root_junc = TempWorkspace::new("win_junc_siftrun")?;
    let victim_root = TempWorkspace::new("win_junc_root_victim")?;
    let siftrun_junction = ws_root_junc.path().join(".siftrun");
    let root_status = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&siftrun_junction)
        .arg(victim_root.path())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    assert!(root_status.success());

    let root_manager = GpuLeaseManager::new(ws_root_junc.path());
    assert_eq!(
        root_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &inventory,
                &probe_id,
                1302,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        root_manager
            .list_active_leases(now_ms, never_terminal)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert!(!victim_root.path().join("locks").exists());
    let _ = fs::remove_dir(&siftrun_junction);
    Ok(())
}

#[cfg(unix)]
#[test]
fn unix_symlinks_for_locks_dir_and_lock_files_are_rejected_without_outside_access()
-> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let now_ms = 1_700_005_000_000;
    let probe_id = exp_id("exp_unix_probe")?;
    let inventory = make_inventory(vec![make_device(
        0,
        "escape-target",
        24_576,
        20_000,
        Some(0),
    )]);

    let ws_dir_link = TempWorkspace::new("unix_dir_link")?;
    let victim_dir = TempWorkspace::new("unix_victim_dir")?;
    let victim_record = GpuLeaseRecord {
        exp_id: exp_id("exp_outside_victim")?,
        gpu_uuid: "victim".to_owned(),
        gpu_index: 0,
        pid: 4242,
        acquired_at_ms: now_ms - GPU_LEASE_TTL_MS - 5_000,
        lease_expires_at_ms: now_ms - 5_000,
    };
    let victim_bytes = serde_json::to_vec(&victim_record)?;
    let victim_lock = victim_dir.path().join("gpu-victim.lock");
    fs::write(&victim_lock, &victim_bytes)?;

    fs::create_dir_all(ws_dir_link.path().join(".siftrun"))?;
    symlink(
        victim_dir.path(),
        ws_dir_link.path().join(".siftrun").join("locks"),
    )?;
    let dir_manager = GpuLeaseManager::new(ws_dir_link.path());
    let probe_view = GpuLeaseView {
        exp_id: probe_id.clone(),
        gpu_uuid: "victim".to_owned(),
        gpu_index: 0,
        pid: Some(1401),
        acquired_at_ms: now_ms,
        lease_expires_at_ms: now_ms + GPU_LEASE_TTL_MS,
    };
    assert_eq!(
        dir_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &inventory,
                &probe_id,
                1401,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        dir_manager
            .list_active_leases(now_ms, never_terminal)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        dir_manager
            .refresh_heartbeat(&probe_view, now_ms + 1_000)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        dir_manager
            .release(&exp_id("exp_outside_victim")?, "victim")
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(fs::read(&victim_lock)?, victim_bytes);
    assert_eq!(
        list_lock_dir_names(victim_dir.path())?,
        vec!["gpu-victim.lock".to_owned()]
    );

    let ws_file_links = TempWorkspace::new("unix_file_links")?;
    let outside_secret_dir = TempWorkspace::new("unix_outside_secret")?;
    let secret_path = outside_secret_dir.path().join("secret.txt");
    let secret_bytes = b"outside-secret-payload";
    fs::write(&secret_path, secret_bytes)?;
    let dangling_target = outside_secret_dir.path().join("does-not-exist.txt");

    let file_manager = GpuLeaseManager::new(ws_file_links.path());
    fs::create_dir_all(file_manager.locks_dir())?;
    let escape_lock = file_manager.lock_path_for_uuid("escape")?;
    let dangling_lock = file_manager.lock_path_for_uuid("dangling")?;
    symlink(&secret_path, &escape_lock)?;
    symlink(&dangling_target, &dangling_lock)?;

    let escape_inv = make_inventory(vec![make_device(0, "escape", 24_576, 20_000, Some(0))]);
    let dangling_inv = make_inventory(vec![make_device(0, "dangling", 24_576, 20_000, Some(0))]);
    assert_eq!(
        file_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &escape_inv,
                &probe_id,
                1402,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        file_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &dangling_inv,
                &probe_id,
                1403,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        file_manager
            .release(&probe_id, "escape")
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        file_manager
            .refresh_heartbeat(
                &GpuLeaseView {
                    exp_id: probe_id.clone(),
                    gpu_uuid: "escape".to_owned(),
                    gpu_index: 0,
                    pid: Some(1402),
                    acquired_at_ms: now_ms,
                    lease_expires_at_ms: now_ms + GPU_LEASE_TTL_MS,
                },
                now_ms + 1_000,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    let active = file_manager.list_active_leases(now_ms, never_terminal)?;
    assert!(active.is_empty());

    let guarded_inv = make_inventory(vec![make_device(0, "guarded", 24_576, 20_000, Some(0))]);
    let _ = file_manager.acquire_for_policy(
        &GpuPolicy::Auto,
        &guarded_inv,
        &exp_id("exp_guarded_old")?,
        1405,
        now_ms - GPU_LEASE_TTL_MS - 5_000,
        never_terminal,
    )?;
    let guarded_reclaim = file_manager.locks_dir().join("gpu-guarded.lock.reclaim");
    symlink(&secret_path, &guarded_reclaim)?;
    assert_eq!(
        file_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &guarded_inv,
                &probe_id,
                1406,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(fs::read(&secret_path)?, secret_bytes);
    assert!(!dangling_target.exists());

    let ws_siftrun_link = TempWorkspace::new("unix_siftrun_link")?;
    let victim_root = TempWorkspace::new("unix_victim_root")?;
    symlink(victim_root.path(), ws_siftrun_link.path().join(".siftrun"))?;
    let root_manager = GpuLeaseManager::new(ws_siftrun_link.path());
    assert_eq!(
        root_manager
            .acquire_for_policy(
                &GpuPolicy::Auto,
                &inventory,
                &probe_id,
                1404,
                now_ms,
                never_terminal,
            )
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert_eq!(
        root_manager
            .list_active_leases(now_ms, never_terminal)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    assert!(!victim_root.path().join("locks").exists());
    Ok(())
}
