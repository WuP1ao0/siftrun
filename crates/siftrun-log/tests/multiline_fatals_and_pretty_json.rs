use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

fn zero_context_processor() -> DeterministicLogProcessor {
    DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    })
}

#[test]
fn protects_multiline_einops_and_pydantic_validation_error_blocks_through_compaction()
-> Result<(), Box<dyn Error>> {
    let processor = zero_context_processor();
    let mut raw = String::new();
    for idx in 1..=20 {
        let _ = writeln!(raw, "INFO warmup step {idx} completed");
    }
    raw.push_str(
        "einops.EinopsError: Error while processing rearrange pattern b n (h d) -> b h n d.\n",
    );
    raw.push_str("  Input tensor shape: (4, 128, 768). Additional info: h=16 d=64.\n");
    raw.push_str("  Input tensor shape: (4, 128, 768). Additional info: h=16 d=64.\n");
    raw.push_str("  Shape mismatch, can't divide axis of length 768 in chunks of 1024\n");
    raw.push_str(
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig\n",
    );
    raw.push_str("hidden_size\n");
    raw.push_str("  Input should be a valid integer [type=int_parsing, input_value='auto']\n");
    raw.push_str(
        "    For further information visit https://errors.pydantic.dev/2.10/v/int_parsing\n",
    );
    raw.push_str("num_heads\n");
    raw.push_str("  Field required [type=missing, input_value={}]\n");
    raw.push_str("model.layers.0\n");
    raw.push_str("  Input should be greater than 0 [type=greater_than, input_value=-1]\n");
    for idx in 1..=20 {
        let _ = writeln!(raw, "wrapper teardown released handle_{idx} cleanly");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    for needle in [
        "einops.EinopsError: Error while processing rearrange pattern",
        "Input tensor shape: (4, 128, 768).",
        "Shape mismatch, can't divide axis of length 768 in chunks of 1024",
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig",
        "hidden_size",
        "Input should be a valid integer [type=int_parsing, input_value='auto']",
        "For further information visit https://errors.pydantic.dev/2.10/v/int_parsing",
        "num_heads",
        "Field required [type=missing, input_value={}]",
        "model.layers.0",
        "Input should be greater than 0 [type=greater_than, input_value=-1]",
    ] {
        assert!(
            chunk.compacted_text.contains(needle),
            "expected compacted text to preserve fatal continuation line: {needle}"
        );
    }
    assert!(chunk.compacted_text.contains("[repeated "));
    Ok(())
}

#[test]
fn protects_rustc_span_and_abseil_xla_fatals_and_enforces_twelve_line_cap()
-> Result<(), Box<dyn Error>> {
    let processor = zero_context_processor();
    let mut raw = String::new();
    for idx in 1..=20 {
        let _ = writeln!(raw, "Compiling worker_crate_{idx} v0.1.{idx}");
    }
    raw.push_str("error[E0308]: mismatched types\n");
    raw.push_str("  --> crates/kernel/src/attn.rs:88:17\n");
    raw.push_str("   |\n");
    raw.push_str("88 |     let scale: f32 = head_dim;\n");
    raw.push_str("   |                ---   ^^^^^^^^ expected f32, found usize\n");
    raw.push_str("   = note: expected type `f32`, found type `usize`\n");
    raw.push_str("   = help: convert using `head_dim as f32`\n");
    raw.push_str("F1230 23:00:01.123456 12345 pjrt_client.cc:412] Check failed: device_count > 0 (0 vs. 0) No CUDA GPUs\n");
    raw.push_str("E1230 23:00:01.124000 12345 xla_compiler.cc:901] FAILED_PRECONDITION: DNN library initialization failed\n");
    raw.push_str("E1230 23:00:01.125000 12345 allocator.cc:210] RESOURCE_EXHAUSTED: Out of memory on device 0\n");
    raw.push_str(
        "E1230 23:00:01.126000 12345 storage.cc:77] DATA_LOSS: corrupted checkpoint header\n",
    );
    for idx in 1..=20 {
        let _ = writeln!(raw, "postrun cleanup flushed buffer_{idx} ok");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    for needle in [
        "error[E0308]: mismatched types",
        "--> crates/kernel/src/attn.rs:88:17",
        "88 |     let scale: f32 = head_dim;",
        "expected f32, found usize",
        "= note: expected type `f32`, found type `usize`",
        "= help: convert using `head_dim as f32`",
        "Check failed: device_count > 0",
        "FAILED_PRECONDITION: DNN library initialization failed",
        "RESOURCE_EXHAUSTED: Out of memory on device 0",
        "DATA_LOSS: corrupted checkpoint header",
    ] {
        assert!(
            chunk.compacted_text.contains(needle),
            "expected compacted text to preserve rustc/XLA diagnostic line: {needle}"
        );
    }

    for sample in [
        "F1230 23:00:01.123456 12345 pjrt_client.cc:412] Check failed: device_count > 0",
        "E1230 23:00:01.124000 12345 xla_compiler.cc:901] FAILED_PRECONDITION: DNN init failed",
        "E1230 23:00:01.125000 12345 allocator.cc:210] RESOURCE_EXHAUSTED: device full",
        "E1230 23:00:01.126000 12345 storage.cc:77] DATA_LOSS: bad crc",
        "error[E0308]: mismatched types",
        "error: aborting due to 1 previous error",
    ] {
        let res = processor.process_chunk(LogStream::Stderr, sample.as_bytes());
        assert!(res.has_fatal_trace, "expected fatal for sample: {sample}");
    }

    let mut capped = String::from("ValueError: excessive indented details\n");
    for idx in 1..=25 {
        let _ = writeln!(capped, "  indented detail row {idx} repeating template");
    }
    let capped_chunk = processor.process_chunk(LogStream::Stderr, capped.as_bytes());
    assert!(capped_chunk.has_fatal_trace);
    assert!(
        capped_chunk
            .compacted_text
            .contains("indented detail row 12 ")
    );
    assert!(capped_chunk.compacted_text.contains("[repeated "));
    assert!(
        !capped_chunk
            .compacted_text
            .contains("indented detail row 15 ")
    );
    Ok(())
}

#[test]
fn protects_multiline_validation_error_after_python_traceback() -> Result<(), Box<dyn Error>> {
    let processor = zero_context_processor();
    let mut raw = String::new();
    raw.push_str("Traceback (most recent call last):\n");
    raw.push_str("  File \"/workspace/config.py\", line 31, in load_config\n");
    raw.push_str("    return ModelConfig(**payload)\n");
    raw.push_str(
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig\n",
    );
    raw.push_str("hidden_size\n");
    raw.push_str("  Input should be a valid integer [type=int_parsing, input_value='auto']\n");
    raw.push_str("num_heads\n");
    raw.push_str("  Field required [type=missing, input_value={}]\n");
    for idx in 1..=20 {
        let _ = writeln!(raw, "cleanup thread {idx} exited");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains("hidden_size"));
    assert!(chunk.compacted_text.contains("num_heads"));
    assert!(
        chunk
            .compacted_text
            .contains("Field required [type=missing")
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    Ok(())
}

#[test]
fn extracts_pretty_printed_json_and_python_dict_metrics_with_zero_fps() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 4/10\n",
        "{\n",
        "  \"eval_loss\": 0.2412,\n",
        "  \"eval_accuracy\": 0.9185,\n",
        "  \"eval_f1\": 0.9120,\n",
        "  \"val/perplexity\": 8.42,\n",
        "  \"model\": \"llama\",\n",
        "  \"ok\": true,\n",
        "  \"enabled\": false,\n",
        "  \"py_flag\": True,\n",
        "  \"py_none\": None,\n",
        "  \"empty\": null,\n",
        "  \"id\": \"12345\",\n",
        "  \"run_tag\": \"12345\",\n",
        "  \"version\": \"v1.2\",\n",
        "  \"command\": \"python train.py loss=99.9\",\n",
        "  \"nested\": {\n",
        "    \"step\": 50,\n",
        "    \"epoch\": 4,\n",
        "    \"acc_pct\": \"89.5%\",\n",
        "    \"ci_score\": \"0.91 ± 0.02\",\n",
        "    \"grad_norm\": \"NaN\"\n",
        "  },\n",
        "  \"items\": [1, 2, 3]\n",
        "}\n",
        "{\n",
        "  'train_loss': 0.198,\n",
        "  'lr': 1.5e-4,\n",
        "  'tag': '54321'\n",
        "}\n",
        "ROUGE-1: 42.15 | ROUGE-2: 19.84 | ROUGE-L: 38.92 | BLEU-4: 31.60\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected_finite = [
        ("eval_loss", 0.2412, None),
        ("eval_accuracy", 0.9185, None),
        ("eval_f1", 0.9120, None),
        ("val/perplexity", 8.42, None),
        ("acc_pct", 89.5, Some("%")),
        ("ci_score", 0.91, None),
        ("train_loss", 0.198, None),
        ("lr", 1.5e-4, None),
        ("rouge-1", 42.15, None),
        ("rouge-2", 19.84, None),
        ("rouge-l", 38.92, None),
        ("bleu-4", 31.60, None),
    ];

    for (name, val, unit) in expected_finite {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected pretty-json/rouge metric: {name}"))?;
        assert_eq!(metric.epoch, Some(4));
        assert_eq!(metric.unit.as_deref(), unit);
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }

    let grad_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm")
        .ok_or("missing quoted NaN grad_norm")?;
    assert_eq!(grad_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(grad_nan.is_anomaly);
    assert_eq!(grad_nan.epoch, Some(4));

    for forbidden in [
        "model", "ok", "enabled", "py_flag", "py_none", "empty", "id", "run_tag", "version",
        "command", "loss", "nested", "items", "tag", "step", "epoch",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected false-positive metric: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected_finite.len() + 1);
    Ok(())
}
