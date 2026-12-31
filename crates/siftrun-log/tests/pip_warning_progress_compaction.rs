use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn folds_pip_and_uv_install_bursts_above_90_percent_while_preserving_fatal_error()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for i in 0..60 {
        let _ = writeln!(
            raw,
            "Requirement already satisfied: pkg-alpha-{i}>=1.{i}.0 in /opt/conda/lib/python3.11/site-packages (1.{i}.2)"
        );
    }
    for i in 0..60 {
        let _ = writeln!(raw, "Collecting ml-dep-{i}==2.{i}.0");
        if i % 3 == 0 {
            let _ = writeln!(
                raw,
                "  Using cached ml_dep_{i}-2.{i}.0-cp311-manylinux_2_17_x86_64.whl ({}.4 MB)",
                (i % 9) + 1
            );
        } else {
            let _ = writeln!(
                raw,
                "  Downloading ml_dep_{i}-2.{i}.0-cp311-manylinux_2_17_x86_64.whl ({}.8 MB)",
                (i % 15) + 2
            );
        }
    }
    raw.push_str(
        "ERROR: Could not find a version that satisfies the requirement flash-attn==2.5.9\n",
    );
    raw.push_str("ERROR: No matching distribution found for flash-attn==2.5.9\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.90,
        "expected >= 0.90 compression on pip/uv burst, got {}",
        stats.compression_ratio
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(chunk.compacted_text.contains(
        "ERROR: Could not find a version that satisfies the requirement flash-attn==2.5.9"
    ));
    assert!(
        chunk
            .compacted_text
            .contains("ERROR: No matching distribution found for flash-attn==2.5.9")
    );
    assert!(chunk.extracted_metrics.is_empty());
    Ok(())
}

#[test]
fn folds_varying_space_hf_tqdm_download_bars_to_three_lines() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for step in 1..=20 {
        let pct = step * 5;
        let filled = step;
        let empty = 20 - step;
        let bar = format!("{}{}", "█".repeat(filled), " ".repeat(empty));
        let done_files = (step * 12).div_ceil(20);
        let elapsed = step * 2;
        let remaining = (20 - step) * 2;
        let _ = writeln!(
            raw,
            "Fetching 12 files: {pct:3}%|{bar}| {done_files}/12 [00:{elapsed:02}<00:{remaining:02}, 1.42it/s]"
        );
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.compacted_line_count <= 3,
        "expected <= 3 lines after folding 20 varying-width tqdm bars, got {}:\n{}",
        chunk.compacted_line_count,
        chunk.compacted_text
    );
    assert!(chunk.compacted_text.contains("  5%|"));
    assert!(chunk.compacted_text.contains("[repeated 18x]"));
    assert!(chunk.compacted_text.contains("100%|"));
    Ok(())
}

#[test]
fn folds_distinct_third_party_warnings_while_preserving_runtime_error_and_nan_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let libraries = [
        "/opt/conda/lib/python3.11/site-packages/torch/nn/modules/rnn.py",
        "/opt/conda/lib/python3.11/site-packages/transformers/tokenization_utils.py",
        "/usr/local/lib/python3.10/dist-packages/timm/models/layers.py",
        "C:\\Users\\dev\\.venv\\Lib\\site-packages\\pydantic\\_internal\\_config.py",
        "/opt/conda/lib/python3.11/site-packages/accelerate/accelerator.py",
    ];
    let warning_kinds = [
        "FutureWarning",
        "UserWarning",
        "DeprecationWarning",
        "PendingDeprecationWarning",
        "RuntimeWarning",
    ];

    let mut raw = String::new();
    for i in 0..25 {
        let lib_path = libraries[i % libraries.len()];
        let kind = warning_kinds[i % warning_kinds.len()];
        let _ = writeln!(
            raw,
            "{lib_path}:{}: {kind}: deprecated parameter legacy_opt_{i} will be removed in v5.",
            100 + i
        );
        let _ = writeln!(
            raw,
            "  warnings.warn(\"legacy_opt_{i} is deprecated\", {kind})"
        );
    }
    raw.push_str("Epoch 1 | Step 50 | train/loss: NaN | val/acc@1: 12.50%\n");
    raw.push_str("WARNING: loss is NaN detected after mixed precision overflow\n");
    raw.push_str("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.70,
        "expected >= 0.70 compression on mixed third-party warnings, got {}",
        stats.compression_ratio
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("Epoch 1 | Step 50 | train/loss: NaN | val/acc@1: 12.50%")
    );
    assert!(
        chunk
            .compacted_text
            .contains("WARNING: loss is NaN detected after mixed precision overflow")
    );
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
    );

    let nan_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(50) && m.epoch == Some(1))
        .ok_or("missing train/loss NaN metric")?;
    assert_eq!(nan_loss.special_value, Some(MetricSpecialValue::Nan));
    assert!(nan_loss.is_anomaly);

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(50) && m.epoch == Some(1))
        .ok_or("missing val/acc@1 metric")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(val_acc.value_f64.ok_or("finite")?, 12.5, 1e-6));
    Ok(())
}

#[test]
fn compacts_combined_v6_style_setup_warning_tqdm_run_above_90_percent() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for i in 0..60 {
        let _ = writeln!(
            raw,
            "Requirement already satisfied: dep_{i}>=1.0 in /opt/conda/lib/python3.11/site-packages (1.{i}.0)"
        );
    }
    for i in 0..60 {
        let _ = writeln!(raw, "Collecting pkg_{i}==0.{i}.1");
        let _ = writeln!(
            raw,
            "Downloading pkg_{i}-0.{i}.1-py3-none-any.whl ({}.2 MB)",
            (i % 20) + 1
        );
    }
    for i in 0..60 {
        let _ = writeln!(
            raw,
            "/opt/conda/lib/python3.11/site-packages/transformers/models/mod_{i}.py:{}: FutureWarning: deprecated parameter legacy_flag_{i} will be removed in v5.",
            200 + i
        );
        let _ = writeln!(
            raw,
            "  warnings.warn(\"legacy_flag_{i} is deprecated\", FutureWarning)"
        );
    }
    for step in 1..=19 {
        let pct = step * 5;
        let bar = format!("{}{}", "█".repeat(step), " ".repeat(20 - step));
        let done_files = (step * 12).div_ceil(20);
        let _ = writeln!(
            raw,
            "Fetching 12 files: {pct:3}%|{bar}| {done_files}/12 [00:{:02}<00:{:02}, 1.42it/s]",
            step * 2,
            (20 - step) * 2
        );
    }
    raw.push_str("Epoch 1 | Step 50 | train/loss: NaN | val/acc@1: 12.50%\n");
    raw.push_str("WARNING: loss is NaN detected after mixed precision overflow\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(!chunk.has_fatal_trace);
    assert!(chunk.raw_bytes > 24_000);
    assert!(chunk.compacted_bytes < 1_500);
    assert!(chunk.compacted_line_count <= 20);
    assert!(
        stats.compression_ratio >= 0.94,
        "expected >= 0.94 compression on combined v6-style log, got {} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(
        chunk
            .compacted_text
            .contains("Epoch 1 | Step 50 | train/loss: NaN | val/acc@1: 12.50%")
    );
    assert!(
        chunk
            .compacted_text
            .contains("WARNING: loss is NaN detected after mixed precision overflow")
    );
    Ok(())
}

#[test]
fn folds_fractional_unicode_rich_and_ascii_progress_bars_and_protects_all_fatal_classes()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    let fractional = ['▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];
    for step in 1..=16 {
        let pct = step * 6;
        let full = step / 2;
        let frac = fractional[step % fractional.len()];
        let pad = 16usize.saturating_sub(full + 1);
        let _ = writeln!(
            raw,
            "Downloading shards: {pct:3}%|{}{frac}{}| {step}/16 [00:{step:02}<00:{:02}, 2.10it/s]",
            "█".repeat(full),
            " ".repeat(pad),
            16 - step
        );
    }
    for step in 1..=12 {
        let pct = step * 8;
        let _ = writeln!(
            raw,
            "Upload weights: {pct:3}%|{}>{}| {step}/12",
            "=".repeat(step),
            "-".repeat(12 - step)
        );
    }
    raw.push_str("/workspace/train.py:42: UserWarning: custom model config override\n");
    raw.push_str("Traceback (most recent call last):\n");
    raw.push_str("  File \"/workspace/train.py\", line 118, in main\n");
    raw.push_str("    import flash_attn\n");
    raw.push_str("ModuleNotFoundError: No module named 'flash_attn'\n");
    raw.push_str("slurmstepd: error: *** JOB 42 CANCELLED AT 2026-12-30 DUE TO TIME LIMIT ***\n");
    raw.push_str("RuntimeError: NCCL communicator aborted\n");
    raw.push_str("thread 'main' panicked at src/lib.rs:10:5:\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains("[repeated 14x]"));
    assert!(chunk.compacted_text.contains("[repeated 9x]"));
    assert!(chunk.compacted_text.contains("Upload weights:  96%|"));
    assert!(
        chunk
            .compacted_text
            .contains("/workspace/train.py:42: UserWarning: custom model config override")
    );
    assert!(
        chunk
            .compacted_text
            .contains("ModuleNotFoundError: No module named 'flash_attn'")
    );
    assert!(chunk.compacted_text.contains("DUE TO TIME LIMIT"));
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: NCCL communicator aborted")
    );
    assert!(
        chunk
            .compacted_text
            .contains("thread 'main' panicked at src/lib.rs:10:5:")
    );
    Ok(())
}
