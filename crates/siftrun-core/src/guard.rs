use std::fmt;
use std::str::FromStr;

use crate::constants::MAX_NAME_LEN;
use crate::error::CoreError;
use crate::log::{MetricPointView, MetricSpecialValue};

pub const DEFAULT_GUARD_PATIENCE_STEPS: u32 = 10;
pub const DEFAULT_GUARD_PLATEAU_EPSILON: f64 = 1e-4;
pub const DEFAULT_GUARD_NAN_PATIENCE: u32 = 5;
pub const GUARD_PLATEAU_MIN_WARMUP_STEPS: u64 = 20;

const fn default_patience_steps() -> u32 {
    DEFAULT_GUARD_PATIENCE_STEPS
}

const fn default_plateau_epsilon() -> f64 {
    DEFAULT_GUARD_PLATEAU_EPSILON
}

const fn default_nan_patience() -> u32 {
    DEFAULT_GUARD_NAN_PATIENCE
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardGoal {
    Min,
    Max,
}

impl GuardGoal {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Min => "min",
            Self::Max => "max",
        }
    }
}

impl fmt::Display for GuardGoal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GuardGoal {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            other => Err(CoreError::InvalidInput(format!(
                "unknown guard goal: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardTrigger {
    TargetReached,
    NonFinite,
    Plateau,
}

impl GuardTrigger {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TargetReached => "target_reached",
            Self::NonFinite => "non_finite",
            Self::Plateau => "plateau",
        }
    }

    pub const fn reason_code(self) -> &'static str {
        match self {
            Self::TargetReached => "guard.target_reached",
            Self::NonFinite => "guard.non_finite",
            Self::Plateau => "guard.plateau",
        }
    }
}

impl fmt::Display for GuardTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GuardTrigger {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "target_reached" => Ok(Self::TargetReached),
            "non_finite" => Ok(Self::NonFinite),
            "plateau" => Ok(Self::Plateau),
            other => Err(CoreError::InvalidInput(format!(
                "unknown guard trigger: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EarlyStopGuard {
    pub target_metric: String,
    pub goal: GuardGoal,
    pub threshold: f64,
    #[serde(default = "default_patience_steps")]
    pub patience_steps: u32,
    #[serde(default = "default_plateau_epsilon")]
    pub plateau_epsilon: f64,
    #[serde(default = "default_nan_patience")]
    pub nan_patience: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_warmup_steps: Option<u64>,
}

pub fn is_reserved_guard_reason(reason: &str) -> bool {
    let trimmed = reason.trim();
    trimmed
        .as_bytes()
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"guard."))
}

impl EarlyStopGuard {
    pub fn validate(&self) -> Result<(), CoreError> {
        let trimmed = self.target_metric.trim();
        if trimmed.is_empty() {
            return Err(CoreError::InvalidInput(
                "guard target_metric must not be empty".to_owned(),
            ));
        }
        if trimmed.chars().count() > MAX_NAME_LEN {
            return Err(CoreError::InvalidInput(format!(
                "guard target_metric exceeds limit {MAX_NAME_LEN}"
            )));
        }
        if self.target_metric.chars().any(char::is_control) {
            return Err(CoreError::InvalidInput(
                "guard target_metric must not contain control characters".to_owned(),
            ));
        }
        if !self.threshold.is_finite() {
            return Err(CoreError::InvalidInput(
                "guard threshold must be finite".to_owned(),
            ));
        }
        if !self.plateau_epsilon.is_finite() || self.plateau_epsilon < 0.0 {
            return Err(CoreError::InvalidInput(
                "guard plateau_epsilon must be finite and non-negative".to_owned(),
            ));
        }
        if self.patience_steps == 0 {
            return Err(CoreError::InvalidInput(
                "guard patience_steps must be greater than zero".to_owned(),
            ));
        }
        if self.nan_patience == 0 {
            return Err(CoreError::InvalidInput(
                "guard nan_patience must be greater than zero".to_owned(),
            ));
        }
        if self.min_warmup_steps == Some(0) {
            return Err(CoreError::InvalidInput(
                "guard min_warmup_steps must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GuardState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_best: Option<f64>,
    #[serde(default)]
    pub no_improve_steps: u32,
    #[serde(default)]
    pub non_finite_streak: u32,
    #[serde(default)]
    pub observed_steps: u64,
    #[serde(default)]
    pub triggered: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GuardVerdict {
    pub trigger: GuardTrigger,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardDecision {
    Continue,
    Stop(GuardVerdict),
}

fn metric_name_matches(metric_name: &str, target: &str) -> bool {
    let candidate = metric_name.trim();
    if candidate.is_ascii() && target.is_ascii() {
        candidate.eq_ignore_ascii_case(target)
    } else {
        candidate.to_lowercase() == target.to_lowercase()
    }
}

pub fn evaluate_guard(
    guard: &EarlyStopGuard,
    state: &mut GuardState,
    metric: &MetricPointView,
) -> GuardDecision {
    if state.triggered {
        return GuardDecision::Continue;
    }

    let target = guard.target_metric.trim();
    if target.is_empty() || !metric_name_matches(&metric.name, target) {
        return GuardDecision::Continue;
    }

    let finite_value = if metric.special_value.is_some() {
        None
    } else {
        metric.value_f64.filter(|value| value.is_finite())
    };

    let Some(value) = finite_value else {
        state.non_finite_streak = state.non_finite_streak.saturating_add(1);
        if guard.nan_patience > 0 && state.non_finite_streak >= guard.nan_patience {
            state.triggered = true;
            let special = metric
                .special_value
                .map_or("non_finite", MetricSpecialValue::as_str);
            return GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::NonFinite,
                observed_value: None,
                step: metric.step,
                message: format!(
                    "metric {target} reported {special} for {} consecutive points (limit {})",
                    state.non_finite_streak, guard.nan_patience
                ),
            });
        }
        return GuardDecision::Continue;
    };

    state.non_finite_streak = 0;
    state.observed_steps = state.observed_steps.saturating_add(1);

    let target_reached = guard.threshold.is_finite()
        && match guard.goal {
            GuardGoal::Min => value <= guard.threshold,
            GuardGoal::Max => value >= guard.threshold,
        };
    if target_reached {
        state.last_best = Some(match state.last_best {
            Some(best) => match guard.goal {
                GuardGoal::Min => best.min(value),
                GuardGoal::Max => best.max(value),
            },
            None => value,
        });
        state.no_improve_steps = 0;
        state.triggered = true;
        let comparator = match guard.goal {
            GuardGoal::Min => "<=",
            GuardGoal::Max => ">=",
        };
        return GuardDecision::Stop(GuardVerdict {
            trigger: GuardTrigger::TargetReached,
            observed_value: Some(value),
            step: metric.step,
            message: format!(
                "metric {target} reached target {comparator} {} with value {value}",
                guard.threshold
            ),
        });
    }

    match state.last_best {
        None => {
            state.last_best = Some(value);
            state.no_improve_steps = 0;
        }
        Some(best) => {
            let improved = match guard.goal {
                GuardGoal::Min => best - value > guard.plateau_epsilon,
                GuardGoal::Max => value - best > guard.plateau_epsilon,
            };
            if improved {
                state.last_best = Some(value);
                state.no_improve_steps = 0;
            } else {
                state.no_improve_steps = state.no_improve_steps.saturating_add(1);
            }
        }
    }

    let warmup_steps = guard
        .min_warmup_steps
        .unwrap_or(GUARD_PLATEAU_MIN_WARMUP_STEPS)
        .max(u64::from(guard.patience_steps));
    if guard.patience_steps > 0
        && state.observed_steps >= warmup_steps
        && u64::from(state.no_improve_steps) >= u64::from(guard.patience_steps)
    {
        state.triggered = true;
        let best_text = state
            .last_best
            .map_or_else(|| "none".to_owned(), |best| best.to_string());
        return GuardDecision::Stop(GuardVerdict {
            trigger: GuardTrigger::Plateau,
            observed_value: Some(value),
            step: metric.step,
            message: format!(
                "metric {target} plateaued for {} steps without > {} improvement (best {best_text}, current {value})",
                state.no_improve_steps, guard.plateau_epsilon
            ),
        });
    }

    GuardDecision::Continue
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_GUARD_NAN_PATIENCE, DEFAULT_GUARD_PATIENCE_STEPS, DEFAULT_GUARD_PLATEAU_EPSILON,
        EarlyStopGuard, GuardDecision, GuardGoal, GuardState, GuardTrigger, GuardVerdict,
        evaluate_guard, is_reserved_guard_reason,
    };
    use crate::error::ErrorCode;
    use crate::log::{MetricPointView, MetricSpecialValue};

    fn finite_point(name: &str, step: i64, value: f64) -> MetricPointView {
        MetricPointView {
            name: name.to_owned(),
            step: Some(step),
            epoch: None,
            value_f64: Some(value),
            special_value: None,
            unit: None,
            is_anomaly: false,
        }
    }

    fn special_point(name: &str, step: i64, special: MetricSpecialValue) -> MetricPointView {
        MetricPointView {
            name: name.to_owned(),
            step: Some(step),
            epoch: None,
            value_f64: None,
            special_value: Some(special),
            unit: None,
            is_anomaly: true,
        }
    }

    #[test]
    fn guard_defaults_serde_round_trip_and_enum_parsing() -> Result<(), Box<dyn std::error::Error>>
    {
        let parsed: EarlyStopGuard = serde_json::from_str(
            r#"{"target_metric":"total_loss","goal":"min","threshold":0.25}"#,
        )?;
        parsed.validate()?;
        assert_eq!(parsed.patience_steps, DEFAULT_GUARD_PATIENCE_STEPS);
        assert_eq!(parsed.plateau_epsilon, DEFAULT_GUARD_PLATEAU_EPSILON);
        assert_eq!(parsed.nan_patience, DEFAULT_GUARD_NAN_PATIENCE);
        assert_eq!(parsed.min_warmup_steps, None);
        let serialized = serde_json::to_string(&parsed)?;
        assert!(!serialized.contains("\"min_warmup_steps\""));
        assert_eq!(serde_json::from_str::<EarlyStopGuard>(&serialized)?, parsed);

        for (raw, goal) in [("min", GuardGoal::Min), ("max", GuardGoal::Max)] {
            assert_eq!(goal.as_str(), raw);
            assert_eq!(goal.to_string(), raw);
            assert_eq!(raw.parse::<GuardGoal>()?, goal);
        }
        assert!(serde_json::from_str::<GuardGoal>("\"avg\"").is_err());

        for (raw, reason, trigger) in [
            (
                "target_reached",
                "guard.target_reached",
                GuardTrigger::TargetReached,
            ),
            ("non_finite", "guard.non_finite", GuardTrigger::NonFinite),
            ("plateau", "guard.plateau", GuardTrigger::Plateau),
        ] {
            assert_eq!(trigger.as_str(), raw);
            assert_eq!(trigger.reason_code(), reason);
            assert_eq!(trigger.to_string(), raw);
            assert_eq!(raw.parse::<GuardTrigger>()?, trigger);
        }
        assert!("unknown".parse::<GuardTrigger>().is_err());

        let verdict = GuardVerdict {
            trigger: GuardTrigger::NonFinite,
            observed_value: None,
            step: Some(12),
            message: "nan streak".to_owned(),
        };
        let verdict_json = serde_json::to_string(&verdict)?;
        assert!(!verdict_json.contains("\"observed_value\""));
        assert_eq!(
            serde_json::from_str::<GuardVerdict>(&verdict_json)?,
            verdict
        );
        Ok(())
    }

    #[test]
    fn guard_validate_rejects_invalid_configurations() {
        let valid = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        assert!(valid.validate().is_ok());

        let invalid_cases = [
            EarlyStopGuard {
                target_metric: "   ".to_owned(),
                ..valid.clone()
            },
            EarlyStopGuard {
                target_metric: "loss\n".to_owned(),
                ..valid.clone()
            },
            EarlyStopGuard {
                threshold: f64::NAN,
                ..valid.clone()
            },
            EarlyStopGuard {
                threshold: f64::INFINITY,
                ..valid.clone()
            },
            EarlyStopGuard {
                plateau_epsilon: -0.001,
                ..valid.clone()
            },
            EarlyStopGuard {
                plateau_epsilon: f64::NAN,
                ..valid.clone()
            },
            EarlyStopGuard {
                patience_steps: 0,
                ..valid.clone()
            },
            EarlyStopGuard {
                nan_patience: 0,
                ..valid.clone()
            },
            EarlyStopGuard {
                min_warmup_steps: Some(0),
                ..valid
            },
        ];
        for case in invalid_cases {
            assert_eq!(
                case.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput)
            );
        }
    }

    #[test]
    fn target_reached_triggers_on_exact_threshold_for_min_and_max_and_stays_sticky() {
        let min_guard = EarlyStopGuard {
            target_metric: "total_loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        let mut min_state = GuardState::default();
        assert_eq!(
            evaluate_guard(
                &min_guard,
                &mut min_state,
                &finite_point("total_loss", 1, 0.30)
            ),
            GuardDecision::Continue
        );
        let decision = evaluate_guard(
            &min_guard,
            &mut min_state,
            &finite_point("TOTAL_LOSS", 2, 0.25),
        );
        assert!(matches!(
            decision,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::TargetReached,
                observed_value: Some(v),
                step: Some(2),
                ..
            }) if (v - 0.25).abs() < f64::EPSILON
        ));
        assert!(min_state.triggered);
        assert_eq!(min_state.last_best, Some(0.25));
        assert_eq!(
            evaluate_guard(
                &min_guard,
                &mut min_state,
                &finite_point("total_loss", 3, 0.10)
            ),
            GuardDecision::Continue
        );

        let max_guard = EarlyStopGuard {
            target_metric: "val_acc".to_owned(),
            goal: GuardGoal::Max,
            threshold: 0.90,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        let mut max_state = GuardState::default();
        assert_eq!(
            evaluate_guard(
                &max_guard,
                &mut max_state,
                &finite_point("val_acc", 1, 0.85)
            ),
            GuardDecision::Continue
        );
        let max_decision = evaluate_guard(
            &max_guard,
            &mut max_state,
            &finite_point("Val_Acc", 2, 0.90),
        );
        assert!(matches!(
            max_decision,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::TargetReached,
                observed_value: Some(v),
                step: Some(2),
                ..
            }) if (v - 0.90).abs() < f64::EPSILON
        ));
        assert!(max_state.triggered);
        assert_eq!(
            evaluate_guard(
                &max_guard,
                &mut max_state,
                &finite_point("val_acc", 3, 0.95)
            ),
            GuardDecision::Continue
        );
    }

    #[test]
    fn non_finite_streak_resets_on_finite_preserves_progress_and_triggers_at_limit() {
        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.10,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 3,
            min_warmup_steps: None,
        };
        let mut state = GuardState::default();

        assert_eq!(
            evaluate_guard(&guard, &mut state, &finite_point("loss", 1, 0.80)),
            GuardDecision::Continue
        );
        assert_eq!(state.observed_steps, 1);
        assert_eq!(state.last_best, Some(0.80));

        assert_eq!(
            evaluate_guard(
                &guard,
                &mut state,
                &special_point("loss", 2, MetricSpecialValue::Nan)
            ),
            GuardDecision::Continue
        );
        assert_eq!(
            evaluate_guard(&guard, &mut state, &finite_point("loss", 3, f64::INFINITY)),
            GuardDecision::Continue
        );
        assert_eq!(state.non_finite_streak, 2);
        assert_eq!(state.observed_steps, 1);
        assert_eq!(state.last_best, Some(0.80));

        assert_eq!(
            evaluate_guard(&guard, &mut state, &finite_point("loss", 4, 0.75)),
            GuardDecision::Continue
        );
        assert_eq!(state.non_finite_streak, 0);
        assert_eq!(state.observed_steps, 2);
        assert_eq!(state.last_best, Some(0.75));

        assert_eq!(
            evaluate_guard(
                &guard,
                &mut state,
                &special_point("loss", 5, MetricSpecialValue::Nan)
            ),
            GuardDecision::Continue
        );
        assert_eq!(
            evaluate_guard(
                &guard,
                &mut state,
                &special_point("loss", 6, MetricSpecialValue::PosInf)
            ),
            GuardDecision::Continue
        );
        let decision = evaluate_guard(
            &guard,
            &mut state,
            &special_point("loss", 7, MetricSpecialValue::NegInf),
        );
        assert!(matches!(
            decision,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::NonFinite,
                observed_value: None,
                step: Some(7),
                ..
            })
        ));
        assert!(state.triggered);
        assert_eq!(state.observed_steps, 2);
        assert_eq!(state.last_best, Some(0.75));
        assert_eq!(
            evaluate_guard(
                &guard,
                &mut state,
                &special_point("loss", 8, MetricSpecialValue::Nan)
            ),
            GuardDecision::Continue
        );
    }

    #[test]
    fn plateau_respects_warmup_micro_drift_and_significant_improvement_reset() {
        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.10,
            patience_steps: 5,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        let mut state = GuardState::default();

        for step in 1..=19i64 {
            let value = 0.50 - (step as f64) * 1e-6;
            assert_eq!(
                evaluate_guard(&guard, &mut state, &finite_point("loss", step, value)),
                GuardDecision::Continue
            );
        }
        assert_eq!(state.observed_steps, 19);
        assert_eq!(state.no_improve_steps, 18);
        assert!(!state.triggered);

        let decision = evaluate_guard(
            &guard,
            &mut state,
            &finite_point("loss", 20, 0.50 - 20.0 * 1e-6),
        );
        assert!(matches!(
            decision,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::Plateau,
                observed_value: Some(_),
                step: Some(20),
                ..
            })
        ));
        assert!(state.triggered);

        let mut improving_state = GuardState::default();
        for step in 1..=19i64 {
            assert_eq!(
                evaluate_guard(
                    &guard,
                    &mut improving_state,
                    &finite_point("loss", step, 0.50)
                ),
                GuardDecision::Continue
            );
        }
        assert_eq!(
            evaluate_guard(
                &guard,
                &mut improving_state,
                &finite_point("loss", 20, 0.49)
            ),
            GuardDecision::Continue
        );
        assert_eq!(improving_state.last_best, Some(0.49));
        assert_eq!(improving_state.no_improve_steps, 0);

        for step in 21..=24i64 {
            assert_eq!(
                evaluate_guard(
                    &guard,
                    &mut improving_state,
                    &finite_point("loss", step, 0.49)
                ),
                GuardDecision::Continue
            );
        }
        assert_eq!(improving_state.no_improve_steps, 4);
        let delayed_plateau = evaluate_guard(
            &guard,
            &mut improving_state,
            &finite_point("loss", 25, 0.49),
        );
        assert!(matches!(
            delayed_plateau,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::Plateau,
                step: Some(25),
                ..
            })
        ));
    }

    #[test]
    fn unrelated_metrics_do_not_mutate_guard_state() {
        let guard = EarlyStopGuard {
            target_metric: "  val_loss  ".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.20,
            patience_steps: 5,
            plateau_epsilon: 1e-4,
            nan_patience: 2,
            min_warmup_steps: None,
        };
        let mut state = GuardState::default();

        assert_eq!(
            evaluate_guard(&guard, &mut state, &finite_point("train_loss", 1, 0.01)),
            GuardDecision::Continue
        );
        assert_eq!(
            evaluate_guard(
                &guard,
                &mut state,
                &special_point("grad_norm", 2, MetricSpecialValue::Nan)
            ),
            GuardDecision::Continue
        );
        assert_eq!(state, GuardState::default());

        let matched = evaluate_guard(&guard, &mut state, &finite_point("VAL_LOSS", 3, 0.19));
        assert!(matches!(
            matched,
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::TargetReached,
                step: Some(3),
                ..
            })
        ));
    }

    #[test]
    fn min_warmup_steps_override_triggers_plateau_on_short_run_and_round_trips()
    -> Result<(), Box<dyn std::error::Error>> {
        let guard = EarlyStopGuard {
            target_metric: "val_loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.05,
            patience_steps: 4,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: Some(4),
        };
        guard.validate()?;
        let json = serde_json::to_string(&guard)?;
        assert!(json.contains("\"min_warmup_steps\":4"));
        assert_eq!(serde_json::from_str::<EarlyStopGuard>(&json)?, guard);

        let mut state = GuardState::default();
        let mut stopped_step = None;
        for step in 1..=10i64 {
            let decision = evaluate_guard(&guard, &mut state, &finite_point("val_loss", step, 0.5));
            if let GuardDecision::Stop(verdict) = decision {
                assert_eq!(verdict.trigger, GuardTrigger::Plateau);
                stopped_step = verdict.step;
                break;
            }
        }
        assert_eq!(stopped_step, Some(5));

        let lower_warmup = EarlyStopGuard {
            min_warmup_steps: Some(2),
            ..guard.clone()
        };
        lower_warmup.validate()?;
        let mut lower_state = GuardState::default();
        for step in 1..=4i64 {
            assert_eq!(
                evaluate_guard(
                    &lower_warmup,
                    &mut lower_state,
                    &finite_point("val_loss", step, 0.5)
                ),
                GuardDecision::Continue
            );
        }
        assert!(matches!(
            evaluate_guard(
                &lower_warmup,
                &mut lower_state,
                &finite_point("val_loss", 5, 0.5)
            ),
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::Plateau,
                step: Some(5),
                ..
            })
        ));

        let higher_warmup = EarlyStopGuard {
            min_warmup_steps: Some(8),
            ..guard
        };
        higher_warmup.validate()?;
        let mut higher_state = GuardState::default();
        for step in 1..=7i64 {
            assert_eq!(
                evaluate_guard(
                    &higher_warmup,
                    &mut higher_state,
                    &finite_point("val_loss", step, 0.5)
                ),
                GuardDecision::Continue
            );
        }
        assert!(matches!(
            evaluate_guard(
                &higher_warmup,
                &mut higher_state,
                &finite_point("val_loss", 8, 0.5)
            ),
            GuardDecision::Stop(GuardVerdict {
                trigger: GuardTrigger::Plateau,
                step: Some(8),
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn reserved_guard_reason_matches_case_insensitive_trimmed_prefix() {
        assert!(is_reserved_guard_reason("guard.target_reached"));
        assert!(is_reserved_guard_reason("guard.non_finite"));
        assert!(is_reserved_guard_reason("guard.plateau"));
        assert!(is_reserved_guard_reason("  GUARD.custom  "));
        assert!(is_reserved_guard_reason("\tGuard."));
        assert!(!is_reserved_guard_reason("guard"));
        assert!(!is_reserved_guard_reason("guard_plateau"));
        assert!(!is_reserved_guard_reason("user.guard.plateau"));
        assert!(!is_reserved_guard_reason(""));
        assert!(!is_reserved_guard_reason("   "));
    }
}
