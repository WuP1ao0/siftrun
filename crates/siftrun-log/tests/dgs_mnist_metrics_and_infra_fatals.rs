use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_3dgs_eval_metrics_with_iter_step_and_rejects_prose() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "[ITER 7000] Evaluating train: L1 0.0189 PSNR 31.12\n",
        "[ITER 7000] Evaluating test: L1 0.0234 PSNR 29.85\n",
        "2026-12-31 03:00:00 [rank0] [ ITER  30000 ] evaluating val_0: L1 0.0142, PSNR 32.40 dB; SSIM 0.945 LPIPS 0.081\n",
        "[ITER 35000] Evaluating test: L1 NaN PSNR inf\n",
        "[ITER 10] Evaluating plan: nothing numeric\n",
        "[ITER 10] Evaluating plan: next step pending\n",
        "[ITER 12] Evaluating train: unknown_key 1.23 another_key 4.56\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected_finite: [(&str, i64, f64, Option<&str>); 8] = [
        ("train/l1", 7000, 0.0189, None),
        ("train/psnr", 7000, 31.12, None),
        ("test/l1", 7000, 0.0234, None),
        ("test/psnr", 7000, 29.85, None),
        ("val_0/l1", 30000, 0.0142, None),
        ("val_0/psnr", 30000, 32.40, Some("dB")),
        ("val_0/ssim", 30000, 0.945, None),
        ("val_0/lpips", 30000, 0.081, None),
    ];

    for (name, step, val, unit) in expected_finite {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name && m.step == Some(step))
            .ok_or_else(|| format!("missing 3DGS metric {name} at step {step}"))?;
        assert_eq!(metric.unit.as_deref(), unit);
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }

    let test_l1_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/l1" && m.step == Some(35000))
        .ok_or("missing test/l1 NaN at step 35000")?;
    assert_eq!(test_l1_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(test_l1_nan.is_anomaly);

    let test_psnr_inf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/psnr" && m.step == Some(35000))
        .ok_or("missing test/psnr inf at step 35000")?;
    assert_eq!(
        test_psnr_inf.special_value,
        Some(MetricSpecialValue::PosInf)
    );
    assert!(test_psnr_inf.is_anomaly);

    assert_eq!(chunk.extracted_metrics.len(), 10);
    Ok(())
}

#[test]
fn extracts_pytorch_official_fraction_percent_and_guards_ratios() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Test set: Average loss: 0.0412, Accuracy: 9842/10000 (98.42%)\n",
        "Val Accuracy: 4512/5000 (90.24%), F1: 0.912\n",
        "Top1: 764/1000 (76.4%)\n",
        "Epoch 3/10\n",
        "Step [50/200]\n",
        "iteration 500/10000\n",
        "100/200 [00:15<00:15]\n",
        "Ratio: 12/24\n",
        "BadZero: 0/0 (0%)\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing MNIST average loss")?;
    assert_eq!(loss.unit, None);
    assert!(approx_eq(loss.value_f64.ok_or("finite")?, 0.0412, 1e-6));

    let mnist_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "accuracy" && m.value_f64.is_some_and(|v| approx_eq(v, 98.42, 1e-6)))
        .ok_or("missing MNIST accuracy 98.42%")?;
    assert_eq!(mnist_acc.unit.as_deref(), Some("%"));

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "accuracy" && m.value_f64.is_some_and(|v| approx_eq(v, 90.24, 1e-6)))
        .ok_or("missing Val Accuracy 90.24%")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));

    let f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "f1")
        .ok_or("missing trailing F1 after fraction percent")?;
    assert_eq!(f1.unit, None);
    assert!(approx_eq(f1.value_f64.ok_or("finite")?, 0.912, 1e-6));

    let top1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "top1")
        .ok_or("missing Top1 76.4%")?;
    assert_eq!(top1.unit.as_deref(), Some("%"));
    assert!(approx_eq(top1.value_f64.ok_or("finite")?, 76.4, 1e-6));

    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}

#[test]
fn extracts_scientific_db_units_attached_and_spaced_without_identifier_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Step 500: SNR = 24.50 dB, SDR = 18.75 dB\n",
        "Step 510: PSNR: 31.42 dB, SI_SNR = 15.20 db\n",
        "Step 520: psnr=29.85dB, snr=21.10db\n",
        "Step 530: gain = 12.5 db_loss=0.14\n",
        "Step 540: score = 9.5 debug=1\n",
        "Step 550: power_gain = 8.0 db0\n",
        "Step 560: metric_a = 4.2 db = 1.5\n",
        "sha=12db\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let snr_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "snr" && m.step == Some(500))
        .ok_or("missing snr at step 500")?;
    assert_eq!(snr_500.unit.as_deref(), Some("dB"));
    assert!(approx_eq(snr_500.value_f64.ok_or("finite")?, 24.5, 1e-6));

    let sdr_500 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "sdr" && m.step == Some(500))
        .ok_or("missing sdr at step 500")?;
    assert_eq!(sdr_500.unit.as_deref(), Some("dB"));
    assert!(approx_eq(sdr_500.value_f64.ok_or("finite")?, 18.75, 1e-6));

    let psnr_510 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(510))
        .ok_or("missing psnr at step 510")?;
    assert_eq!(psnr_510.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr_510.value_f64.ok_or("finite")?, 31.42, 1e-6));

    let si_snr_510 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "si_snr" && m.step == Some(510))
        .ok_or("missing si_snr at step 510")?;
    assert_eq!(si_snr_510.unit.as_deref(), Some("dB"));
    assert!(approx_eq(
        si_snr_510.value_f64.ok_or("finite")?,
        15.20,
        1e-6
    ));

    let psnr_520 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(520))
        .ok_or("missing psnr at step 520")?;
    assert_eq!(psnr_520.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr_520.value_f64.ok_or("finite")?, 29.85, 1e-6));

    let snr_520 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "snr" && m.step == Some(520))
        .ok_or("missing snr at step 520")?;
    assert_eq!(snr_520.unit.as_deref(), Some("dB"));
    assert!(approx_eq(snr_520.value_f64.ok_or("finite")?, 21.10, 1e-6));

    let gain_530 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "gain" && m.step == Some(530))
        .ok_or("missing gain at step 530")?;
    assert_eq!(gain_530.unit, None);
    let db_loss_530 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "db_loss" && m.step == Some(530))
        .ok_or("missing db_loss at step 530")?;
    assert!(approx_eq(
        db_loss_530.value_f64.ok_or("finite")?,
        0.14,
        1e-6
    ));

    let score_540 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "score" && m.step == Some(540))
        .ok_or("missing score at step 540")?;
    assert_eq!(score_540.unit, None);

    let power_gain_550 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "power_gain" && m.step == Some(550))
        .ok_or("missing power_gain at step 550")?;
    assert_eq!(power_gain_550.unit, None);

    let metric_a_560 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "metric_a" && m.step == Some(560))
        .ok_or("missing metric_a at step 560")?;
    assert_eq!(metric_a_560.unit, None);
    let db_560 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "db" && m.step == Some(560))
        .ok_or("missing db key at step 560")?;
    assert!(approx_eq(db_560.value_f64.ok_or("finite")?, 1.5, 1e-6));

    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "sha"));
    Ok(())
}

#[test]
fn detects_cluster_and_infra_non_traceback_fatals_without_prose_fps() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let fatal_samples = [
        "OSError: [Errno 28] No space left on device",
        "No space left on device",
        "Disk quota exceeded",
        "git@github.com: Permission denied (publickey).",
        "/mnt/data/train.pt: Permission denied",
        "Aborted",
        "run.sh: line 12: 4512 Aborted   python train.py",
        "4512 Aborted (core dumped)",
        "4512 Aborted   python train.py",
        "18492 Killed   python train.py",
        "mpirun noticed that process rank 3 with PID 0 on node gpu-02 exited on signal 9 (Killed).",
        "mpirun noticed that process rank 1 with PID 8841 on node gpu-04 exited on signal 15 (Terminated).",
    ];

    for sample in fatal_samples {
        let mut raw = String::new();
        for idx in 1..=30 {
            let _ = writeln!(raw, "INFO warmup step {idx} loading shard");
        }
        raw.push_str(sample);
        raw.push('\n');
        for idx in 1..=30 {
            let _ = writeln!(raw, "INFO teardown worker slot {idx} closed");
        }
        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for infra fatal sample: {sample}"
        );
        assert!(
            chunk.compacted_text.contains(sample),
            "expected compacted text to preserve fatal line: {sample}"
        );
        assert!(
            chunk.extracted_metrics.is_empty(),
            "expected zero metrics for fatal sample: {sample}, got {:?}",
            chunk.extracted_metrics
        );
    }

    let benign_samples = [
        "user aborted cleanly",
        "operation aborted",
        "request aborted by client",
        "permission denied errors are caught",
        "INFO summary: 3 aborted requests",
        "0 aborted tasks",
        "Aborted by user request",
    ];
    for sample in benign_samples {
        let chunk = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            !chunk.has_fatal_trace,
            "expected has_fatal_trace=false for benign sample: {sample}"
        );
    }
    Ok(())
}
