use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_v24b_multiword_eq_and_fraction_percent_metrics_with_strict_antifp()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Best Val Acc = 91.42%\n",
        "Mean Reward = 412.5\n",
        "Train Accuracy: 980/1000 (98.00%)\n",
        "Test Accuracy: 924/1000 (92.40%)\n",
        "Batch size = 32\n",
        "Total steps = 500\n",
        "Num steps = 1000\n",
        "Exit code = 0\n",
        "INFO loss = 0.42\n",
        "DEBUG acc = 0.91\n",
        "ERROR acc = 0.91\n",
        "FATAL loss = 0.42\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let expected: [(&str, f64, Option<&str>); 5] = [
        ("best_val_acc", 91.42, Some("%")),
        ("mean_reward", 412.5, None),
        ("train_accuracy", 98.0, Some("%")),
        ("test_accuracy", 92.4, Some("%")),
        ("loss", 0.42, None),
    ];

    for (name, val, unit) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected metric {name}"))?;
        assert_eq!(
            metric.unit.as_deref(),
            unit,
            "unexpected unit for metric {name}"
        );
        assert!(
            approx_eq(metric.value_f64.ok_or("finite value")?, val, 1e-6),
            "unexpected value for metric {name}: {:?}",
            metric.value_f64
        );
    }

    for forbidden in [
        "size",
        "steps",
        "code",
        "batch_size",
        "total_steps",
        "num_steps",
        "exit_code",
        "info_loss",
        "debug_acc",
        "error_acc",
        "fatal_loss",
        "accuracy",
        "reward",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected false positive or collided metric: {forbidden}"
        );
    }

    let eq_fraction_raw = concat!(
        "Train Accuracy = 980/1000 (98.00%)\n",
        "Test Accuracy = 924/1000 (92.40%)\n",
        "Test set: Average loss: 0.0412, Accuracy: 9842/10000 (98.42%)\n",
        "Train Accuracy: 980/0 (0.00%)\n"
    );
    let eq_frac_chunk = processor.process_chunk(LogStream::Stdout, eq_fraction_raw.as_bytes());
    let train_eq = eq_frac_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_accuracy")
        .ok_or("missing train_accuracy from = fraction line")?;
    assert!(approx_eq(
        train_eq.value_f64.ok_or("finite train_accuracy")?,
        98.0,
        1e-6
    ));
    assert_eq!(train_eq.unit.as_deref(), Some("%"));

    let test_eq = eq_frac_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test_accuracy")
        .ok_or("missing test_accuracy from = fraction line")?;
    assert!(approx_eq(
        test_eq.value_f64.ok_or("finite test_accuracy")?,
        92.4,
        1e-6
    ));
    assert_eq!(test_eq.unit.as_deref(), Some("%"));

    let mnist_acc = eq_frac_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "accuracy")
        .ok_or("missing Cycle 20 MNIST accuracy metric")?;
    assert!(approx_eq(
        mnist_acc.value_f64.ok_or("finite mnist accuracy")?,
        98.42,
        1e-6
    ));
    assert_eq!(mnist_acc.unit.as_deref(), Some("%"));

    let zero_denom_chunk =
        processor.process_chunk(LogStream::Stdout, b"Train Accuracy: 980/0 (0.00%)\n");
    assert!(
        !zero_denom_chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "train_accuracy"),
        "zero-denominator fraction must not emit train_accuracy"
    );

    Ok(())
}

#[test]
fn compacts_v24c_ray_and_lightning_startup_chatter_above_80_percent_preserving_warning_and_fatal()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str(
        "2026-12-31 07:40:01,123\tINFO worker.py:1749 -- Started a local Ray instance. View the dashboard at 127.0.0.1:8265\n",
    );
    for idx in 0..10 {
        let pid = 12301 + idx;
        let _ = writeln!(
            raw,
            "(RayWorkerWrapper pid={pid}) INFO 12-31 07:40:02 worker.py:227] Initializing worker rank {idx}"
        );
    }
    raw.push_str("GPU available: True (cuda), used: True\n");
    raw.push_str("TPU available: False, using: 0 TPU cores\n");
    raw.push_str("HPU available: False, using: 0 HPUs\n");
    raw.push_str("MPS available: False, using: 0 MPS devices\n");
    for rank in 0..8 {
        let member = rank + 1;
        let _ = writeln!(
            raw,
            "Initializing distributed: GLOBAL_RANK: {rank}, MEMBER: {member}/8"
        );
    }
    for rank in 0..8 {
        let _ = writeln!(
            raw,
            "LOCAL_RANK: {rank} - CUDA_VISIBLE_DEVICES: [0,1,2,3,4,5,6,7]"
        );
    }
    raw.push_str(
        "(RayWorkerWrapper pid=12303) WARNING 12-31 07:40:05 worker.py:310] Slow interconnect on rank 2\n",
    );
    raw.push_str("RuntimeError: NCCL communicator was aborted on rank 3\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected >= 0.80 compression ratio on V24-C Ray+Lightning log, got {:.4} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated 10x]"));
    assert!(chunk.compacted_text.contains(
        "(RayWorkerWrapper pid=12303) WARNING 12-31 07:40:05 worker.py:310] Slow interconnect on rank 2"
    ));
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: NCCL communicator was aborted on rank 3")
    );

    Ok(())
}

#[test]
fn detects_v24d_seven_glibc_cpp_uv_pip_fatals_with_strict_antifp() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let fatal_cases = [
        ("glibc_double_free", "double free or corruption (fasttop)"),
        ("glibc_malloc", "malloc(): corrupted top size"),
        ("glibc_free_ptr", "free(): invalid pointer"),
        ("glibc_munmap_chunk", "munmap_chunk(): invalid pointer"),
        (
            "glibc_corrupted_size",
            "corrupted size vs. prev_size in fastbins",
        ),
        ("pure_virtual", "pure virtual method called"),
        (
            "uv_ascii_no_sol",
            "x No solution found when resolving dependencies:",
        ),
        (
            "uv_unicode_no_sol",
            "\u{00d7} No solution found when resolving dependencies:",
        ),
        (
            "pip_no_match",
            "No matching distribution found for flash-attn==9.9.9",
        ),
    ];

    for (label, line) in fatal_cases {
        let mut raw = String::new();
        let _ = writeln!(raw, "{line}");
        for idx in 0..35 {
            let _ = writeln!(
                raw,
                "INFO teardown subsystem_{idx:02} flushed_buffer_{idx:02} cleanly"
            );
        }
        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for {label}: {line}"
        );
        assert!(
            chunk.compacted_text.contains(line),
            "expected fatal line preserved verbatim for {label}: {line}"
        );
    }

    let benign_cases = [
        "0 distributions found in local cache",
        "free memory: 24 GB available on GPU 0",
        "solution found in 14 iterations",
        "malloc stats ok: 128 MB active",
    ];

    for line in benign_cases {
        let raw = format!("{line}\n");
        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert!(
            !chunk.has_fatal_trace,
            "unexpected fatal false positive on benign line: {line}"
        );
    }

    Ok(())
}
