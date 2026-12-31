use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_wandb_run_summary_and_ignores_internal_and_prose_lines() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "wandb: Currently logged in as: researcher (team)\n",
        "wandb: Tracking run with wandb version 0.17.5\n",
        "wandb: Syncing run exp-cycle9-01\n",
        "wandb: View run at https://wandb.ai/team/proj/runs/abc123\n",
        "wandb: Run history:\n",
        "wandb:   eval/acc ▁▃▅▆█\n",
        "wandb:  eval/loss █▆▄▂▁\n",
        "wandb: Run summary:\n",
        "wandb:      eval/acc 0.9142\n",
        "wandb:      eval/acc 0.9142\n",
        "wandb:     eval/loss 0.2418\n",
        "wandb:    train/loss 0.1035\n",
        "wandb:   val/top1 91.42%\n",
        "wandb:   grad_norm NaN\n",
        "wandb:  _runtime 142.5\n",
        "wandb:     _step 500\n",
        "wandb: _timestamp 1735600000.12\n",
        "wandb:    _wandb 1\n",
        "wandb:      step 500\n",
        "wandb:     epoch 10\n",
        "wandb:       pid 9912\n",
        "wandb:     model resnet50\n",
        "wandb: This prose sentence has extra tokens 42.0\n",
        "wandb: Synced 5 W&B file(s), 0 media file(s), 0 artifact file(s)\n",
        "wandb:     after_sync/loss 9.9999\n",
        "wandb: View project at https://wandb.ai/team/proj\n",
        "wandb: Find logs at: ./wandb/run-123/logs\n",
        "wandb: Waiting for W&B process to finish (success).\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let eval_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/acc")
        .ok_or("missing wandb eval/acc")?;
    assert_eq!(eval_acc.step, None);
    assert_eq!(eval_acc.epoch, None);
    assert!(approx_eq(
        eval_acc.value_f64.ok_or("finite eval/acc")?,
        0.9142,
        1e-6
    ));

    let eval_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/loss")
        .ok_or("missing wandb eval/loss")?;
    assert!(approx_eq(
        eval_loss.value_f64.ok_or("finite eval/loss")?,
        0.2418,
        1e-6
    ));

    let train_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss")
        .ok_or("missing wandb train/loss")?;
    assert!(approx_eq(
        train_loss.value_f64.ok_or("finite train/loss")?,
        0.1035,
        1e-6
    ));

    let val_top1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/top1")
        .ok_or("missing wandb val/top1")?;
    assert_eq!(val_top1.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_top1.value_f64.ok_or("finite val/top1")?,
        91.42,
        1e-6
    ));

    let grad_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm")
        .ok_or("missing wandb grad_norm NaN")?;
    assert_eq!(grad_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(grad_nan.is_anomaly);

    for forbidden in [
        "_runtime",
        "_step",
        "_timestamp",
        "_wandb",
        "step",
        "epoch",
        "pid",
        "model",
        "after_sync/loss",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected forbidden wandb metric: {forbidden}"
        );
    }
    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}

#[test]
fn resets_wandb_summary_state_on_terminators_empty_and_non_wandb_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 3/5\n",
        "WANDB: RUN SUMMARY:\n",
        "WANDB: RUN SUMMARY:\n",
        "wandb:   test/acc 0.8800\n",
        "wandb:\n",
        "wandb:   ignored_after_blank 0.1111\n",
        "wandb: Run summary:\n",
        "wandb:   test/f1 0.8750\n",
        "plain stdout line resets summary state\n",
        "wandb:   ignored_after_plain 0.2222\n",
        "wandb: Run summary:\n",
        "wandb:   test/bleu 34.5\n",
        "wandb: Run history:\n",
        "wandb:   ignored_after_history 0.3333\n",
        "wandb: Run summary:\n",
        "wandb:   test/ppl 12.4\n",
        "wandb: Waiting for sync...\n",
        "wandb:   ignored_after_waiting 0.4444\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.extracted_metrics.len(), 4);

    for (name, expected) in [
        ("test/acc", 0.8800),
        ("test/f1", 0.8750),
        ("test/bleu", 34.5),
        ("test/ppl", 12.4),
    ] {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or("missing expected wandb metric")?;
        assert_eq!(metric.epoch, Some(3));
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, expected, 1e-6));
    }
    Ok(())
}

#[test]
fn extracts_lmeval_markdown_unicode_and_ascii_tables_with_zero_fps() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "wandb: Run summary:\n",
        "wandb:      eval/acc 0.9142\n",
        "wandb:     eval/loss 0.2418\n",
        "wandb:    train/loss 0.1035\n",
        "wandb:  _runtime 142.5\n",
        "|  Tasks  |Version|Filter|n-shot|   Metric    |   |Value |   |Stderr|\n",
        "|---------|------:|------|-----:|-------------|---|-----:|---|-----:|\n",
        "|mmlu     |      2|none  |     5|acc          |↑  |0.6842|±  |0.0038|\n",
        "|gsm8k    |      3|strict|     5|exact_match  |↑  |0.7420|±  |0.0121|\n",
        "\n",
        "|      Tasks       |Version|     Filter     |n-shot|           Metric           |   |Value |   |Stderr|\n",
        "|------------------|------:|----------------|-----:|----------------------------|---|-----:|---|-----:|\n",
        "|hellaswag         |      1|none            |    10|acc,none                    |↑  |0.6120|±  |0.0049|\n",
        "|                  |       |none            |    10|acc_norm,none               |↑  |0.8150|±  |0.0039|\n",
        "| - abstract_alg   |      1|strict-match    |     5|exact_match,strict-match    |↑  |0.5100|±  |0.0502|\n",
        "\n",
        "┌─────────┬─────────┬────────┬────────┬───────────────────────────┬───┬────────┬───┬────────┐\n",
        "│  Tasks  │ Version │ Filter │ n-shot │          Metric           │   │ Value  │   │ Stderr │\n",
        "├─────────┼─────────┼────────┼────────┼───────────────────────────┼───┼────────┼───┼────────┤\n",
        "│ arc_c   │       1 │ none   │     25 │ acc_norm,flexible-extract │ ↑ │ 0.5980 │ ± │ 0.0143 │\n",
        "│         │         │ none   │     25 │ acc,none                  │ ↑ │ 0.5410 │ ± │ 0.0145 │\n",
        "└─────────┴─────────┴────────┴────────┴───────────────────────────┴───┴────────┴───┴────────┘\n",
        "│ bogus   │       1 │ none   │      0 │ acc,none                  │ ↑ │ 0.9999 │ ± │ 0.0001 │\n",
        "\n",
        "+-------+--------+-------+--------+--------+\n",
        "| Task  | Filter | Metric| Score  | Stderr |\n",
        "+=======+========+=======+========+========+\n",
        "| wino  | none   | acc   | 0.7735 | 0.0118 |\n",
        "+-------+--------+-------+--------+--------+\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected = [
        ("eval/acc", 0.9142),
        ("eval/loss", 0.2418),
        ("train/loss", 0.1035),
        ("mmlu/acc", 0.6842),
        ("gsm8k/exact_match", 0.7420),
        ("hellaswag/acc", 0.6120),
        ("hellaswag/acc_norm", 0.8150),
        ("abstract_alg/exact_match", 0.5100),
        ("arc_c/acc_norm", 0.5980),
        ("arc_c/acc", 0.5410),
        ("wino/acc", 0.7735),
    ];

    for (name, val) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected metric {name}"))?;
        assert!(approx_eq(
            metric.value_f64.ok_or("finite value")?,
            val,
            1e-6
        ));
    }

    for forbidden in [
        "version",
        "n-shot",
        "stderr",
        "filter",
        "value",
        "score",
        "_runtime",
        "bogus/acc",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected FP metric from lm-eval table: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected.len());
    Ok(())
}

#[test]
fn protects_pytest_compiler_and_ninja_fatal_diagnostics_through_compaction()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let mut pytest_raw = String::new();
    for i in 0..80 {
        let _ = writeln!(
            pytest_raw,
            "tests/test_layer_{i}.py::test_forward PASSED [ {i}%]"
        );
    }
    pytest_raw.push_str(
        "=================================== FAILURES ===================================\n",
    );
    pytest_raw.push_str(
        "_______________________________ test_rotary_emb ________________________________\n",
    );
    pytest_raw.push_str("    def test_rotary_emb():\n");
    pytest_raw
        .push_str(">       assert out.shape == (4, 8, 64), f\"shape mismatch {out.shape}\"\n");
    pytest_raw.push_str("E       AssertionError: shape mismatch (4, 16, 64)\n");
    pytest_raw.push_str("tests/test_rope.py:42: AssertionError\n");
    pytest_raw.push_str(
        "=========================== short test summary info ============================\n",
    );
    pytest_raw.push_str(
        "FAILED tests/test_rope.py::test_rotary_emb - AssertionError: shape mismatch (4, 16, 64)\n",
    );
    for i in 0..50 {
        let _ = writeln!(
            pytest_raw,
            "teardown cleanup_cache_slot_{i} completed ok status=clean"
        );
    }

    let pytest_chunk = processor.process_chunk(LogStream::Stdout, pytest_raw.as_bytes());
    let pytest_stats = CompressionStats::from_totals(
        pytest_chunk.raw_bytes as u64,
        pytest_chunk.compacted_bytes as u64,
        pytest_chunk.has_fatal_trace,
    );
    assert!(pytest_chunk.has_fatal_trace);
    assert!(pytest_stats.compression_ratio >= 0.60);
    assert!(
        pytest_chunk
            .compacted_text
            .contains(">       assert out.shape == (4, 8, 64)")
    );
    assert!(
        pytest_chunk
            .compacted_text
            .contains("E       AssertionError: shape mismatch (4, 16, 64)")
    );
    assert!(
        pytest_chunk
            .compacted_text
            .contains("FAILED tests/test_rope.py::test_rotary_emb")
    );
    assert!(pytest_chunk.extracted_metrics.is_empty());

    let mut nvcc_raw = String::new();
    for i in 0..80 {
        let _ = writeln!(
            nvcc_raw,
            "[{}/100] Building CUDA object build/obj_{i}.cu.o",
            i + 1
        );
    }
    nvcc_raw.push_str("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined\n");
    nvcc_raw.push_str("src/kernel.cu(42): error: expected a \";\"\n");
    nvcc_raw.push_str("src/kernel.cu(58,12): error: incompatible argument type\n");
    nvcc_raw.push_str("ninja: build stopped: subcommand failed.\n");
    for i in 0..60 {
        let _ = writeln!(nvcc_raw, "build_ext cleanup temp_artifact_{i} removed ok");
    }

    let nvcc_chunk = processor.process_chunk(LogStream::Stdout, nvcc_raw.as_bytes());
    let nvcc_stats = CompressionStats::from_totals(
        nvcc_chunk.raw_bytes as u64,
        nvcc_chunk.compacted_bytes as u64,
        nvcc_chunk.has_fatal_trace,
    );
    assert!(nvcc_chunk.has_fatal_trace);
    assert!(nvcc_stats.compression_ratio >= 0.65);
    assert!(
        nvcc_chunk
            .compacted_text
            .contains("csrc/flash_attn.cu:142:21: error:")
    );
    assert!(
        nvcc_chunk
            .compacted_text
            .contains("src/kernel.cu(42): error:")
    );
    assert!(
        nvcc_chunk
            .compacted_text
            .contains("src/kernel.cu(58,12): error:")
    );
    assert!(
        nvcc_chunk
            .compacted_text
            .contains("ninja: build stopped: subcommand failed.")
    );
    assert!(nvcc_chunk.extracted_metrics.is_empty());

    let fatal_samples = [
        "FAILED tests/test_rope.py::test_rotary_emb",
        "csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined",
        "csrc/flash_attn.cu:142: error: undefined reference",
        "csrc/flash_attn.cu:142:21:error: missing colon space",
        "src/kernel.cu(42): error: syntax error",
        "C:\\repo\\src\\kernel.cu(42): error: syntax error",
        "crates/train/src/lib.rs:10:5: error[E0308]: mismatched types",
        "error[E0425]: cannot find value `x` in this scope",
        "ninja: build stopped: subcommand failed.",
        "[build] NINJA: Build Stopped: interrupted by user",
    ];
    for sample in fatal_samples {
        let res = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            res.has_fatal_trace,
            "expected has_fatal_trace=true for sample: {sample}"
        );
    }

    let benign_samples = [
        "csrc/flash_attn.cu:142:21: warning: unused variable `tmp`",
        "ninja: no work to do.",
        "2026-12-30 12:00:00 INFO train_error: 0.1234",
        "failed retries: 0",
        "std_error[0]: 0.05",
    ];
    for sample in benign_samples {
        let res = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            !res.has_fatal_trace,
            "expected has_fatal_trace=false for benign sample: {sample}"
        );
    }
    Ok(())
}
