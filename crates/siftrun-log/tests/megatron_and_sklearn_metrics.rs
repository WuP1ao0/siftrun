use std::error::Error;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_megatron_lm_pipe_delimited_multi_word_metrics_without_truncation_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        " iteration      500/   10000 | consumed samples: 64000 | elapsed time per iteration (ms): 412.5 | learning rate: 1.500E-04 | global batch size: 128 | lm loss: 1.842310E+00 | grad norm: 0.412\n",
        "[2026-12-30 12:00:00] iteration      501/   10000 | consumed samples: 64128 | elapsed time per iteration (ms): 410.1 | learning rate: 1.490E-04 | global batch size: 128 | lm loss: 1.810000E+00 | loss scale: 65536.0 | grad norm: 0.398 | step latency (ms): 12.5 | val acc (%): 88.5 ± 0.4\n",
        "iteration      502/   10000 | lm loss: NaN | grad norm: inf | learning rate: 1.480E-04\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let lm_loss_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lm_loss" && m.step == Some(500))
        .ok_or("missing lm_loss step 500")?;
    assert_eq!(lm_loss_500.epoch, None);
    assert!(approx_eq(
        lm_loss_500.value_f64.ok_or("finite lm_loss")?,
        1.84231,
        1e-6
    ));

    let grad_norm_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(500))
        .ok_or("missing grad_norm step 500")?;
    assert!(approx_eq(
        grad_norm_500.value_f64.ok_or("finite grad_norm")?,
        0.412,
        1e-6
    ));

    let lr_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "learning_rate" && m.step == Some(500))
        .ok_or("missing learning_rate step 500")?;
    assert!(approx_eq(
        lr_500.value_f64.ok_or("finite learning_rate")?,
        1.5e-4,
        1e-9
    ));

    let loss_scale_501 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss_scale" && m.step == Some(501))
        .ok_or("missing loss_scale step 501")?;
    assert!(!loss_scale_501.is_anomaly);
    assert!(approx_eq(
        loss_scale_501.value_f64.ok_or("finite loss_scale")?,
        65536.0,
        1e-6
    ));

    let latency_501 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "step_latency" && m.step == Some(501))
        .ok_or("missing step_latency step 501")?;
    assert_eq!(latency_501.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        latency_501.value_f64.ok_or("finite step_latency")?,
        12.5,
        1e-6
    ));

    let val_acc_501 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.step == Some(501))
        .ok_or("missing val_acc step 501")?;
    assert_eq!(val_acc_501.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc_501.value_f64.ok_or("finite val_acc")?,
        88.5,
        1e-6
    ));

    let lm_loss_502 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lm_loss" && m.step == Some(502))
        .ok_or("missing lm_loss step 502")?;
    assert_eq!(lm_loss_502.special_value, Some(MetricSpecialValue::Nan));
    assert!(lm_loss_502.is_anomaly);

    let grad_norm_502 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(502))
        .ok_or("missing grad_norm step 502")?;
    assert_eq!(
        grad_norm_502.special_value,
        Some(MetricSpecialValue::PosInf)
    );
    assert!(grad_norm_502.is_anomaly);

    for forbidden in [
        "rate",
        "norm",
        "size",
        "samples",
        "loss",
        "scale",
        "global_batch_size",
        "consumed_samples",
        "elapsed_time_per_iteration",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected Megatron FP or ignored metric: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), 12);
    Ok(())
}

#[test]
fn extracts_bare_iteration_and_iter_coords_and_preserves_single_word_pipe_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 1 | Step 10 | train/loss: 0.45 | val/acc@1: 88.5%\n",
        "iteration      500/   10000 | train/loss: 0.32 | val/acc@1: 91.2%\n",
        "iter 750 loss=0.25 lr=2e-4\n",
        "Epoch 2/10 | iter 800 / 2000 | train/loss: 0.21\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let loss_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(10) && m.epoch == Some(1))
        .ok_or("missing single-word pipe train/loss step 10")?;
    assert!(approx_eq(loss_10.value_f64.ok_or("finite")?, 0.45, 1e-6));

    let acc_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(10) && m.epoch == Some(1))
        .ok_or("missing single-word pipe val/acc@1 step 10")?;
    assert_eq!(acc_10.unit.as_deref(), Some("%"));
    assert!(approx_eq(acc_10.value_f64.ok_or("finite")?, 88.5, 1e-6));

    let loss_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(500))
        .ok_or("missing bare iteration train/loss step 500")?;
    assert!(approx_eq(loss_500.value_f64.ok_or("finite")?, 0.32, 1e-6));

    let acc_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(500))
        .ok_or("missing bare iteration val/acc@1 step 500")?;
    assert_eq!(acc_500.unit.as_deref(), Some("%"));
    assert!(approx_eq(acc_500.value_f64.ok_or("finite")?, 91.2, 1e-6));

    let loss_750 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(750))
        .ok_or("missing bare iter loss step 750")?;
    assert!(approx_eq(loss_750.value_f64.ok_or("finite")?, 0.25, 1e-6));

    let lr_750 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lr" && m.step == Some(750))
        .ok_or("missing bare iter lr step 750")?;
    assert!(approx_eq(lr_750.value_f64.ok_or("finite")?, 2e-4, 1e-9));

    let loss_800 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(800) && m.epoch == Some(2))
        .ok_or("missing spaced slash iter train/loss step 800")?;
    assert!(approx_eq(loss_800.value_f64.ok_or("finite")?, 0.21, 1e-6));

    assert_eq!(chunk.extracted_metrics.len(), 7);
    Ok(())
}

#[test]
fn extracts_sklearn_classification_report_aggregates_and_resumes_normal_parsing()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "              precision    recall  f1-score   support\n",
        "\n",
        "      class0       0.91      0.88      0.89       120\n",
        "     class A       0.86      0.90      0.88       115\n",
        "         cat       0.80      0.85      0.82        50\n",
        "\n",
        "    accuracy                           0.89       285\n",
        "   macro avg       0.86      0.88      0.87       285\n",
        "weighted avg       0.89      0.89      0.88       285\n",
        "   micro avg       0.90      0.90      0.90       285\n",
        " samples avg       0.87      0.87      0.87       285\n",
        "Epoch 3 | Step 1200 | post_loss: 0.145\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected = [
        ("accuracy", 0.89),
        ("macro_avg_precision", 0.86),
        ("macro_avg_recall", 0.88),
        ("macro_avg_f1", 0.87),
        ("weighted_avg_precision", 0.89),
        ("weighted_avg_recall", 0.89),
        ("weighted_avg_f1", 0.88),
        ("micro_avg_precision", 0.90),
        ("micro_avg_recall", 0.90),
        ("micro_avg_f1", 0.90),
    ];

    for (name, val) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing sklearn aggregate {name}"))?;
        assert_eq!(metric.step, None);
        assert_eq!(metric.epoch, None);
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }

    let post_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "post_loss" && m.step == Some(1200) && m.epoch == Some(3))
        .ok_or("missing post-report metric post_loss")?;
    assert!(approx_eq(post_loss.value_f64.ok_or("finite")?, 0.145, 1e-6));

    for forbidden in ["class0", "class_a", "cat", "precision", "recall", "support"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected sklearn per-class or header metric: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected.len() + 1);
    Ok(())
}

#[test]
fn handles_deepspeed_equals_pipe_segments_with_epoch_and_url() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 2/10 | iteration 500/10000 | run url: https://example.com/r1 | learning rate = 2.5e-4 | lm loss = 1.25 | grad norm = 0.35\n",
        "Epoch 1 | Step 10 | train/loss: 0.45 | val/acc@1: 88.5%\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let lm_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lm_loss" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing deepspeed lm_loss")?;
    assert!(approx_eq(lm_loss.value_f64.ok_or("finite")?, 1.25, 1e-6));

    let grad_norm = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing deepspeed grad_norm")?;
    assert!(approx_eq(grad_norm.value_f64.ok_or("finite")?, 0.35, 1e-6));

    let lr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "learning_rate" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing deepspeed learning_rate")?;
    assert!(approx_eq(lr.value_f64.ok_or("finite")?, 2.5e-4, 1e-9));

    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}

#[test]
fn sklearn_report_handles_identical_consecutive_lines_and_epoch_banner()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 4/10\n",
        "              precision    recall  f1-score   support\n",
        "\n",
        "      class0       0.91      0.88      0.89       120\n",
        "      class0       0.91      0.88      0.89       120\n",
        "\n",
        "    accuracy                           0.89       235\n",
        "   macro avg       0.89      0.89      0.89       235\n",
        "weighted avg       0.89      0.89      0.88       235\n",
        "done\n",
        "    accuracy                           0.11       999\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "accuracy")
        .ok_or("missing accuracy")?;
    assert_eq!(acc.epoch, Some(4));
    assert!(approx_eq(acc.value_f64.ok_or("finite")?, 0.89, 1e-6));

    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "accuracy" && m.value_f64.is_some_and(|v| approx_eq(v, 0.11, 1e-6)))
    );
    assert_eq!(chunk.extracted_metrics.len(), 7);
    Ok(())
}
