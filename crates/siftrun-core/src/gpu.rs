use crate::envelope::{EnvelopeShrinkable, ShrinkOutcome};
use crate::error::CoreError;
use crate::ids::ExperimentId;

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum GpuPolicy {
    #[default]
    Auto,
    None,
    Pin {
        index: u32,
    },
    MinVramMb {
        mb: u64,
    },
}

impl GpuPolicy {
    pub fn validate(&self) -> Result<(), CoreError> {
        if let Self::MinVramMb { mb } = self
            && *mb == 0
        {
            return Err(CoreError::InvalidInput(
                "gpu_policy min_vram_mb must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    pub const fn requires_gpu(&self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuDevice {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utilization_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuInventory {
    #[serde(default)]
    pub devices: Vec<GpuDevice>,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
}

impl GpuInventory {
    pub fn unavailable(source: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            devices: Vec::new(),
            source: source.into(),
            probe_error: Some(reason.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuLeaseView {
    pub exp_id: ExperimentId,
    pub gpu_uuid: String,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub acquired_at_ms: i64,
    pub lease_expires_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QueuedRunView {
    pub exp_id: ExperimentId,
    pub name: String,
    pub queue_position: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_policy: Option<GpuPolicy>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QueueSnapshot {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub running_leases: Vec<GpuLeaseView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued: Vec<QueuedRunView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promoted: Vec<ExperimentId>,
}

impl EnvelopeShrinkable for QueueSnapshot {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if self.queued.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.running_leases.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.promoted.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        None
    }
}

pub trait GpuProbe: Send + Sync {
    fn probe(&self) -> Result<GpuInventory, CoreError>;
}

#[cfg(test)]
mod tests {
    use super::{
        GpuDevice, GpuInventory, GpuLeaseView, GpuPolicy, GpuProbe, QueueSnapshot, QueuedRunView,
    };
    use crate::constants::GPU_LEASE_TTL_MS;
    use crate::envelope::EnvelopeShrinkable;
    use crate::error::{CoreError, ErrorCode};
    use crate::ids::ExperimentId;

    struct StaticGpuProbe {
        inventory: GpuInventory,
    }

    impl GpuProbe for StaticGpuProbe {
        fn probe(&self) -> Result<GpuInventory, CoreError> {
            Ok(self.inventory.clone())
        }
    }

    #[test]
    fn gpu_policy_round_trips_and_validates() -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            (GpuPolicy::Auto, r#"{"mode":"auto"}"#, true),
            (GpuPolicy::None, r#"{"mode":"none"}"#, false),
            (
                GpuPolicy::Pin { index: 1 },
                r#"{"mode":"pin","index":1}"#,
                true,
            ),
            (
                GpuPolicy::MinVramMb { mb: 16384 },
                r#"{"mode":"min_vram_mb","mb":16384}"#,
                true,
            ),
        ];
        for (policy, expected_json, requires_gpu) in cases {
            policy.validate()?;
            assert_eq!(policy.requires_gpu(), requires_gpu);
            let json = serde_json::to_string(&policy)?;
            assert_eq!(json, expected_json);
            let parsed: GpuPolicy = serde_json::from_str(&json)?;
            assert_eq!(parsed, policy);
        }

        assert_eq!(
            GpuPolicy::MinVramMb { mb: 0 }
                .validate()
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }

    #[test]
    fn gpu_inventory_queue_snapshot_and_probe_trait_round_trip()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = GpuDevice {
            index: 0,
            uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
            name: "Accelerator-24G".to_owned(),
            vram_total_mb: 24576,
            vram_free_mb: 22000,
            utilization_pct: Some(5),
            temperature_c: None,
        };
        let device_json = serde_json::to_string(&device)?;
        assert!(!device_json.contains("\"temperature_c\""));
        assert_eq!(serde_json::from_str::<GpuDevice>(&device_json)?, device);

        let inventory = GpuInventory {
            devices: vec![device],
            source: "static_probe".to_owned(),
            probe_error: None,
        };
        let probe: Box<dyn GpuProbe> = Box::new(StaticGpuProbe {
            inventory: inventory.clone(),
        });
        let probed = probe.probe()?;
        assert_eq!(probed, inventory);
        let inv_json = serde_json::to_string(&probed)?;
        assert!(!inv_json.contains("\"probe_error\""));
        assert_eq!(serde_json::from_str::<GpuInventory>(&inv_json)?, probed);

        let degraded = GpuInventory::unavailable("static_probe", "probe_unavailable");
        assert!(degraded.devices.is_empty());
        assert_eq!(degraded.probe_error.as_deref(), Some("probe_unavailable"));

        let mut snapshot = QueueSnapshot {
            running_leases: vec![GpuLeaseView {
                exp_id: ExperimentId::new("exp_gpu_01")?,
                gpu_uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
                gpu_index: 0,
                pid: Some(4321),
                acquired_at_ms: 1_700_000_000_000,
                lease_expires_at_ms: 1_700_000_000_000 + GPU_LEASE_TTL_MS,
            }],
            queued: vec![QueuedRunView {
                exp_id: ExperimentId::new("exp_gpu_02")?,
                name: "seed_2".to_owned(),
                queue_position: 1,
                gpu_policy: Some(GpuPolicy::Auto),
                created_at_ms: 1_700_000_001_000,
            }],
            promoted: vec![ExperimentId::new("exp_gpu_00")?],
        };
        let snap_json = serde_json::to_string(&snapshot)?;
        assert_eq!(serde_json::from_str::<QueueSnapshot>(&snap_json)?, snapshot);

        assert!(snapshot.shrink_step().is_some());
        assert!(snapshot.queued.is_empty());
        assert!(snapshot.shrink_step().is_some());
        assert!(snapshot.running_leases.is_empty());
        assert!(snapshot.shrink_step().is_some());
        assert!(snapshot.promoted.is_empty());
        assert!(snapshot.shrink_step().is_none());

        let empty_json = serde_json::to_string(&snapshot)?;
        assert_eq!(empty_json, "{}");
        Ok(())
    }
}
