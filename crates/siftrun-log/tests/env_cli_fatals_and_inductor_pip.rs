use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn detects_v21a_env_cli_nvcc_apt_pytest_conda_fatals_and_rejects_benign_prose() {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let fatals = [
        "python3: can't open file '/workspace/train.py': [Errno 2] No such file or directory\n",
        "python: can't open file 'train.py'\n",
        "/usr/bin/env: 'python3\\r': No such file or directory\n",
        "bash: ./scripts/train.sh: No such file or directory\n",
        "nvcc fatal   : Unsupported gpu architecture 'compute_90'\n",
        "nvcc fatal\t: Unsupported gpu architecture 'compute_89'\n",
        "E: Unable to locate package libnccl-dev\n",
        "E: Sub-process /usr/bin/dpkg returned an error code (1)\n",
        "ERROR collecting tests/test_flash_attn.py\n",
        "ResolvePackageNotFound:\n",
        "conda.exceptions.ResolvePackageNotFound:\n",
    ];

    for fatal in fatals {
        let chunk = processor.process_chunk(LogStream::Stderr, fatal.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for fatal line: {fatal:?}"
        );
        assert!(
            chunk.compacted_text.contains(fatal.trim()),
            "expected fatal line preserved verbatim: {fatal:?}"
        );
    }

    let benign = [
        "E: 0.42\n",
        "E: 12\n",
        "E: X = 1.0\n",
        "e: Unable to locate package libnccl-dev\n",
        "handled no such file or directory gracefully\n",
        "non-fatal: ok\n",
        "nonfatal: ok\n",
        "non_fatal: ok\n",
        "error collecting metrics in report\n",
        "MyResolvePackageNotFound:\n",
    ];

    for line in benign {
        let chunk = processor.process_chunk(LogStream::Stdout, line.as_bytes());
        assert!(
            !chunk.has_fatal_trace,
            "unexpected fatal false positive for benign line: {line:?}"
        );
    }
}

#[test]
fn protects_conda_resolve_package_not_found_indented_continuation_lines() {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let mut raw = String::new();
    raw.push_str("ResolvePackageNotFound:\n");
    raw.push_str("  - flash-attn==2.6.3\n");
    raw.push_str("  - triton==3.0.0\n");
    raw.push_str("  - xformers==0.0.27\n");
    for idx in 0..8 {
        let _ = writeln!(raw, "INFO cleanup step {idx}");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains("ResolvePackageNotFound:"));
    assert!(chunk.compacted_text.contains("  - flash-attn==2.6.3"));
    assert!(chunk.compacted_text.contains("  - triton==3.0.0"));
    assert!(chunk.compacted_text.contains("  - xformers==0.0.27"));
    assert!(chunk.compacted_text.contains("[repeated "));
}

#[test]
fn compacts_v21b_inductor_autotune_hf_init_and_pip_notice_preserving_fatal_and_clean_v21c_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    for i in 0..15 {
        let _ = writeln!(raw, "AUTOTUNE mm({}x768, 768x3072)", i + 1);
        let _ = writeln!(raw, "  triton_mm_{i} 0.04{i:02} ms 100.0%");
        let _ = writeln!(raw, "  cublas_mm_{i} 0.05{i:02} ms 79.2%");
    }
    let hf_pip_lines = [
        "Some weights of LlamaForCausalLM were not initialized from the model checkpoint at meta-llama/Llama-3-8B and are newly initialized: ['lm_head.weight']",
        "You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.",
        "Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.",
        "All model checkpoint weights were used when initializing BertModel.",
        "WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager.",
        "[notice] A new release of pip is available: 24.0 -> 24.3.1",
        "[notice] To update, run: pip install --upgrade pip",
    ];
    for _ in 0..3 {
        for line in hf_pip_lines {
            let _ = writeln!(raw, "{line}");
        }
    }
    raw.push_str("step=100 val_loss=0.3412 val_acc=91.20%\n");
    raw.push_str("RuntimeError: fatal_v21bc_sentinel\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected v21b compression_ratio >= 0.80, got {:.6} ({} -> {})",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: fatal_v21bc_sentinel")
    );

    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "available"),
        "unexpected bogus 'available' metric from pip [notice] line: {:?}",
        chunk.extracted_metrics
    );

    let val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing val_loss metric")?;
    assert_eq!(val_loss.step, Some(100));
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val_loss")?,
        0.3412,
        1e-6
    ));

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc")
        .ok_or("missing val_acc metric")?;
    assert_eq!(val_acc.step, Some(100));
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("finite val_acc")?,
        91.20,
        1e-6
    ));

    Ok(())
}

#[test]
fn skips_pip_notice_metrics_case_insensitively_and_preserves_error_inductor_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let raw = concat!(
        "[NOTICE] A new release of pip is available: 24.0 -> 24.3.1\n",
        "  [notice] To update, run: pip install --upgrade pip\n",
        "val_loss=0.3412, val_acc=91.20%\n",
        "AUTOTUNE mm(1x768, 768x3072)\n",
        "  aten_mm 0.0600 ms 66.7%\n",
        "  cutlass_mm_0 0.0450 ms 88.9%\n",
        "  extern_mm_0 0.0420 ms 95.2%\n",
        "AUTOTUNE mm(2x768, 768x3072) failed with error: out of memory\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(
        chunk
            .compacted_text
            .contains("AUTOTUNE mm(2x768, 768x3072) failed with error: out of memory")
    );
    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "available")
    );
    let val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing val_loss")?;
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val_loss")?,
        0.3412,
        1e-6
    ));
    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc")
        .ok_or("missing val_acc")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("finite val_acc")?,
        91.20,
        1e-6
    ));
    Ok(())
}
