use std::collections::{HashMap, VecDeque};

use siftrun_core::{
    CoreError, EarlyStopGuard, ExperimentId, ExperimentStore, ExtractedMetric, GuardDecision,
    GuardState, GuardTrigger, GuardVerdict, MetricPointView, MetricQuery, MetricRecord,
    evaluate_guard,
};

pub(crate) const MAX_CACHED_GUARD_VERDICTS: usize = 256;
const GUARD_RECONSTRUCT_METRIC_SCAN_LIMIT: u32 = 512;

pub(crate) const fn guard_trigger_reason(trigger: GuardTrigger) -> &'static str {
    trigger.reason_code()
}

pub(crate) fn parse_guard_trigger_reason(reason: &str) -> Option<GuardTrigger> {
    match reason.trim() {
        "guard.target_reached" => Some(GuardTrigger::TargetReached),
        "guard.non_finite" => Some(GuardTrigger::NonFinite),
        "guard.plateau" => Some(GuardTrigger::Plateau),
        _ => None,
    }
}

pub(crate) fn is_guard_failure_reason(reason: &str) -> bool {
    matches!(
        parse_guard_trigger_reason(reason),
        Some(GuardTrigger::NonFinite | GuardTrigger::Plateau)
    )
}

pub(crate) fn is_unsupported_store_error(err: &CoreError) -> bool {
    matches!(err, CoreError::StorageFailure(msg) if msg == "unsupported")
}

pub(crate) struct GuardVerdictCache {
    map: HashMap<ExperimentId, GuardVerdict>,
    order: VecDeque<ExperimentId>,
    capacity: usize,
}

impl GuardVerdictCache {
    pub(crate) fn new() -> Self {
        Self::with_capacity(MAX_CACHED_GUARD_VERDICTS)
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            capacity,
        }
    }

    pub(crate) fn insert(&mut self, exp_id: ExperimentId, verdict: GuardVerdict) {
        if self.capacity == 0 {
            return;
        }
        if let Some(existing) = self.map.get_mut(&exp_id) {
            *existing = verdict;
            return;
        }
        while self.map.len() >= self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
        self.order.push_back(exp_id.clone());
        self.map.insert(exp_id, verdict);
    }

    pub(crate) fn get(&self, exp_id: &ExperimentId) -> Option<GuardVerdict> {
        self.map.get(exp_id).cloned()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

pub(crate) struct StreamingGuardEvaluator {
    guard: EarlyStopGuard,
    state: GuardState,
    verdict: Option<GuardVerdict>,
}

impl StreamingGuardEvaluator {
    pub(crate) fn new(guard: EarlyStopGuard) -> Self {
        Self {
            guard,
            state: GuardState::default(),
            verdict: None,
        }
    }

    pub(crate) fn evaluate_chunk_metrics(
        &mut self,
        metrics: &[ExtractedMetric],
    ) -> Option<GuardVerdict> {
        if self.verdict.is_some() || self.state.triggered {
            return None;
        }
        for metric in metrics {
            let view = extracted_metric_to_view(metric);
            if let GuardDecision::Stop(verdict) =
                evaluate_guard(&self.guard, &mut self.state, &view)
            {
                self.verdict = Some(verdict.clone());
                return Some(verdict);
            }
        }
        None
    }

    pub(crate) fn verdict(&self) -> Option<GuardVerdict> {
        self.verdict.clone()
    }
}

fn extracted_metric_to_view(metric: &ExtractedMetric) -> MetricPointView {
    MetricPointView {
        name: metric.name.clone(),
        step: metric.step,
        epoch: metric.epoch,
        value_f64: metric.value_f64,
        special_value: metric.special_value,
        unit: metric.unit.clone(),
        is_anomaly: metric.is_anomaly,
    }
}

fn metric_record_to_view(record: &MetricRecord) -> MetricPointView {
    MetricPointView {
        name: record.name.clone(),
        step: record.step,
        epoch: record.epoch,
        value_f64: record.value_f64,
        special_value: record.special_value,
        unit: record.unit.clone(),
        is_anomaly: record.is_anomaly,
    }
}

fn metric_name_matches(metric_name: &str, target: &str) -> bool {
    let candidate = metric_name.trim();
    if candidate.is_ascii() && target.is_ascii() {
        candidate.eq_ignore_ascii_case(target)
    } else {
        candidate.to_lowercase() == target.to_lowercase()
    }
}

pub(crate) fn reconstruct_guard_verdict_from_store(
    store: &dyn ExperimentStore,
    exp_id: &ExperimentId,
) -> Option<GuardVerdict> {
    let events = store.list_experiment_events(exp_id).ok()?;
    let trigger = events
        .iter()
        .rev()
        .find_map(|event| parse_guard_trigger_reason(&event.reason))?;

    let configured_guard = store.get_experiment_guard(exp_id).ok().flatten();
    if let Some(guard) = configured_guard {
        let target = guard.target_metric.trim().to_owned();
        let targeted = store
            .query_metrics(&MetricQuery {
                exp_id: exp_id.clone(),
                names: Some(vec![target.clone()]),
                limit: GUARD_RECONSTRUCT_METRIC_SCAN_LIMIT,
            })
            .ok()
            .filter(|rows| !rows.is_empty());
        let records = match targeted {
            Some(rows) => Some(rows),
            None => store
                .query_metrics(&MetricQuery {
                    exp_id: exp_id.clone(),
                    names: None,
                    limit: GUARD_RECONSTRUCT_METRIC_SCAN_LIMIT,
                })
                .ok(),
        };
        if let Some(records) = records {
            let mut replay_state = GuardState::default();
            for record in &records {
                let view = metric_record_to_view(record);
                if let GuardDecision::Stop(verdict) =
                    evaluate_guard(&guard, &mut replay_state, &view)
                    && verdict.trigger == trigger
                {
                    return Some(verdict);
                }
            }

            let mut last_matching_finite: Option<(f64, Option<i64>)> = None;
            let mut last_matching_non_finite_step: Option<i64> = None;
            for record in &records {
                if !metric_name_matches(&record.name, &target) {
                    continue;
                }
                if record.special_value.is_some()
                    || record.value_f64.is_none_or(|value| !value.is_finite())
                {
                    last_matching_non_finite_step = record.step;
                } else if let Some(value) = record.value_f64 {
                    last_matching_finite = Some((value, record.step));
                }
            }
            let (observed_value, step) = match trigger {
                GuardTrigger::NonFinite => (None, last_matching_non_finite_step),
                GuardTrigger::TargetReached | GuardTrigger::Plateau => match last_matching_finite {
                    Some((value, step)) => (Some(value), step),
                    None => (None, None),
                },
            };
            return Some(GuardVerdict {
                trigger,
                observed_value,
                step,
                message: format!(
                    "early stop triggered ({}) for metric {target}",
                    guard_trigger_reason(trigger)
                ),
            });
        }
        return Some(GuardVerdict {
            trigger,
            observed_value: None,
            step: None,
            message: format!(
                "early stop triggered ({}) for metric {target}",
                guard_trigger_reason(trigger)
            ),
        });
    }

    Some(GuardVerdict {
        trigger,
        observed_value: None,
        step: None,
        message: format!("early stop triggered ({})", guard_trigger_reason(trigger)),
    })
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use siftrun_core::{EarlyStopGuard, ExperimentId, ExtractedMetric, GuardGoal, GuardTrigger};

    use super::{
        GuardVerdict, GuardVerdictCache, StreamingGuardEvaluator, guard_trigger_reason,
        is_guard_failure_reason, parse_guard_trigger_reason,
    };

    #[test]
    fn guard_verdict_cache_enforces_fifo_capacity() -> Result<(), Box<dyn Error>> {
        let mut cache = GuardVerdictCache::with_capacity(2);
        let id1 = ExperimentId::new("exp_gv_1")?;
        let id2 = ExperimentId::new("exp_gv_2")?;
        let id3 = ExperimentId::new("exp_gv_3")?;
        let v1 = GuardVerdict {
            trigger: GuardTrigger::TargetReached,
            observed_value: Some(0.2),
            step: Some(2),
            message: "v1".to_owned(),
        };
        let v2 = GuardVerdict {
            trigger: GuardTrigger::NonFinite,
            observed_value: None,
            step: Some(3),
            message: "v2".to_owned(),
        };
        let v3 = GuardVerdict {
            trigger: GuardTrigger::Plateau,
            observed_value: Some(0.5),
            step: Some(25),
            message: "v3".to_owned(),
        };
        cache.insert(id1.clone(), v1);
        cache.insert(id2.clone(), v2.clone());
        assert_eq!(cache.len(), 2);
        cache.insert(id3.clone(), v3.clone());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&id1), None);
        assert_eq!(cache.get(&id2), Some(v2));
        assert_eq!(cache.get(&id3), Some(v3));
        Ok(())
    }

    #[test]
    fn guard_trigger_reason_round_trips_and_classifies_failures() {
        for trigger in [
            GuardTrigger::TargetReached,
            GuardTrigger::NonFinite,
            GuardTrigger::Plateau,
        ] {
            let reason = guard_trigger_reason(trigger);
            assert_eq!(parse_guard_trigger_reason(reason), Some(trigger));
        }
        assert_eq!(parse_guard_trigger_reason("cancelled"), None);
        assert!(!is_guard_failure_reason("guard.target_reached"));
        assert!(is_guard_failure_reason("guard.non_finite"));
        assert!(is_guard_failure_reason("guard.plateau"));
        assert!(!is_guard_failure_reason("cancelled_by_user"));
    }

    #[test]
    fn streaming_evaluator_fires_once_and_remains_sticky() {
        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        let mut evaluator = StreamingGuardEvaluator::new(guard);
        let chunk1 = vec![ExtractedMetric::from_f64(
            "loss",
            Some(1),
            None,
            0.9,
            None,
            false,
        )];
        assert!(evaluator.evaluate_chunk_metrics(&chunk1).is_none());
        let chunk2 = vec![
            ExtractedMetric::from_f64("loss", Some(2), None, 0.20, None, false),
            ExtractedMetric::from_f64("loss", Some(3), None, 0.10, None, false),
        ];
        let verdict = evaluator.evaluate_chunk_metrics(&chunk2);
        assert!(matches!(
            verdict,
            Some(GuardVerdict {
                trigger: GuardTrigger::TargetReached,
                observed_value: Some(v),
                step: Some(2),
                ..
            }) if (v - 0.20).abs() < f64::EPSILON
        ));
        let chunk3 = vec![ExtractedMetric::from_f64(
            "loss",
            Some(4),
            None,
            0.05,
            None,
            false,
        )];
        assert!(evaluator.evaluate_chunk_metrics(&chunk3).is_none());
        assert_eq!(evaluator.verdict(), verdict);
    }
}
