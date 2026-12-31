use std::collections::HashMap;

use siftrun_core::{ExtractedMetric, MetricSpecialValue};

pub(crate) const MAX_TRACKED_UNCOORD_METRICS: usize = 4_096;

#[derive(Debug, Clone, PartialEq, Eq)]
struct UncoordMetricState {
    value_bits: Option<u64>,
    special_value: Option<MetricSpecialValue>,
    unit: Option<String>,
    is_anomaly: bool,
}

impl UncoordMetricState {
    fn from_metric(metric: &ExtractedMetric) -> Self {
        Self {
            value_bits: metric.value_f64.map(f64::to_bits),
            special_value: metric.special_value,
            unit: metric.unit.clone(),
            is_anomaly: metric.is_anomaly,
        }
    }

    fn matches(&self, metric: &ExtractedMetric) -> bool {
        self.value_bits == metric.value_f64.map(f64::to_bits)
            && self.special_value == metric.special_value
            && self.unit == metric.unit
            && self.is_anomaly == metric.is_anomaly
    }
}

pub(crate) struct CrossChunkMetricDedup {
    last_by_name: HashMap<String, UncoordMetricState>,
    max_entries: usize,
}

impl CrossChunkMetricDedup {
    pub(crate) fn new() -> Self {
        Self::with_capacity_limit(MAX_TRACKED_UNCOORD_METRICS)
    }

    pub(crate) fn with_capacity_limit(max_entries: usize) -> Self {
        Self {
            last_by_name: HashMap::new(),
            max_entries,
        }
    }

    pub(crate) fn filter_batch(&mut self, metrics: Vec<ExtractedMetric>) -> Vec<ExtractedMetric> {
        if metrics.is_empty() {
            return metrics;
        }
        let mut filtered = Vec::new();
        for metric in metrics {
            if metric.step.is_some() || metric.epoch.is_some() {
                filtered.push(metric);
                continue;
            }
            if let Some(prev) = self.last_by_name.get_mut(&metric.name) {
                if prev.matches(&metric) {
                    continue;
                }
                *prev = UncoordMetricState::from_metric(&metric);
                filtered.push(metric);
            } else {
                if self.last_by_name.len() < self.max_entries {
                    self.last_by_name.insert(
                        metric.name.clone(),
                        UncoordMetricState::from_metric(&metric),
                    );
                }
                filtered.push(metric);
            }
        }
        filtered
    }
}
