use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn eval_style_01_pytorch_tqdm_noisy_preserves_summary_and_extracts_metrics()
-> Result<(), Box<dyn Error>> {
    let processor: Box<dyn LogProcessor> = Box::new(DeterministicLogProcessor::new());
    let mut raw = String::new();
    for epoch in 1..=3 {
        for step in 1..=100 {
            let global_step = (epoch - 1) * 100 + step;
            let loss = if global_step == 100 {
                2.3415
            } else {
                2.8 - (global_step as f64) * 0.004
            };
            let acc = if global_step == 100 {
                0.412
            } else {
                0.2 + (global_step as f64) * 0.002
            };
            let _ = write!(
                raw,
                "\x1b[36mEpoch {epoch}/3:  50%|█████     | {step}/100 [00:01<00:01]\x1b[0m\r\x1b[32mEpoch {epoch}/3 | step={global_step} | loss={loss:.4} acc={acc:.3}\x1b[0m\n"
            );
        }
        let _ = writeln!(raw, "Epoch {epoch}/3 completed");
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(!chunk.has_fatal_trace);
    assert!(stats.compression_ratio >= 0.90);
    assert!(chunk.compacted_text.contains("Epoch 3/3 completed"));

    let loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing step 100 loss")?;
    assert!(approx_eq(loss.value_f64.ok_or("finite")?, 2.3415, 1e-6));

    let acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing step 100 acc")?;
    assert!(approx_eq(acc.value_f64.ok_or("finite")?, 0.412, 1e-6));
    Ok(())
}

#[test]
fn eval_style_02_hf_trainer_json_metrics_and_warnings() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "{\"level\": \"warning\", \"msg\": \"gradient checkpointing enabled\", \"step\": 0}\n",
        "{\"step\": 50, \"epoch\": 1.0, \"loss\": 1.421, \"learning_rate\": 5e-5}\n",
        "{\"step\": 100, \"epoch\": 2.0, \"eval_loss\": 0.854, \"eval_f1\": 0.912, \"learning_rate\": 2.5e-5}\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.extracted_metrics.len(), 5);

    let f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval_f1" && m.step == Some(100))
        .ok_or("missing eval_f1")?;
    assert_eq!(f1.epoch, Some(2));
    assert!(approx_eq(f1.value_f64.ok_or("finite")?, 0.912, 1e-6));
    Ok(())
}

#[test]
fn eval_style_03_and_04_oom_and_nan_table_recall() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut oom_raw = String::new();
    for step in 1..=5000 {
        let loss = if step == 50 { 1.802 } else { 2.0 };
        let _ = writeln!(oom_raw, "Epoch 1/2 step={step} loss={loss:.3}");
    }
    oom_raw.push_str("Traceback (most recent call last):\n");
    oom_raw.push_str("  File \"train.py\", line 99, in <module>\n");
    oom_raw.push_str("    loss.backward()\n");
    oom_raw.push_str("torch.cuda.OutOfMemoryError: CUDA out of memory.\n");

    let oom_chunk = processor.process_chunk(LogStream::Stderr, oom_raw.as_bytes());
    let oom_stats = CompressionStats::from_totals(
        oom_chunk.raw_bytes as u64,
        oom_chunk.compacted_bytes as u64,
        oom_chunk.has_fatal_trace,
    );
    assert!(oom_chunk.has_fatal_trace);
    assert!(oom_stats.compression_ratio >= 0.98);
    assert!(
        oom_chunk
            .compacted_text
            .contains("Traceback (most recent call last):")
    );
    assert!(
        oom_chunk
            .compacted_text
            .contains("torch.cuda.OutOfMemoryError")
    );
    let step50 = oom_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(50) && m.epoch == Some(1))
        .ok_or("missing step 50 loss")?;
    assert!(approx_eq(step50.value_f64.ok_or("finite")?, 1.802, 1e-6));

    let table_raw = concat!(
        "| step | epoch | loss | grad_norm |\n",
        "| :--- | :---: | ---: | ---: |\n",
        "| 100 | 1 | 0.95 | 1.12 |\n",
        "| 200 | 2 | NaN | inf |\n",
        "NaN detected at step 200\n"
    );
    let table_chunk = processor.process_chunk(LogStream::Stdout, table_raw.as_bytes());
    assert!(table_chunk.compacted_text.contains("NaN detected"));
    assert_eq!(table_chunk.extracted_metrics.len(), 4);
    let nan_loss = table_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(200) && m.epoch == Some(2))
        .ok_or("missing table nan loss")?;
    assert_eq!(nan_loss.special_value, Some(MetricSpecialValue::Nan));
    assert!(nan_loss.is_anomaly);
    let inf_grad = table_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(200) && m.epoch == Some(2))
        .ok_or("missing table inf grad_norm")?;
    assert_eq!(inf_grad.special_value, Some(MetricSpecialValue::PosInf));
    assert!(inf_grad.is_anomaly);
    Ok(())
}
