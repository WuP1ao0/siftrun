use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_v23a_multiword_colon_metrics_and_markdown_row_labeled_table_with_zero_prose_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Top-1 Acc: 78.4%\n",
        "Top-5 Acc: 94.2%\n",
        "Exact Match: 82.3\n",
        "F1 Score: 86.7\n",
        "CLIP Score: 31.42\n",
        "Mean IoU: 64.8%\n",
        "Val Top-1 Acc: 79.1%\n",
        "Mean Latency: 12.4 ms\n",
        "Total steps: 500\n",
        "Batch size: 32\n",
        "Exit code: 0\n",
        "Mean Latency: 12.4 ms with extra trailing prose\n",
        "Elapsed score: 99.9\n",
        "| Task | Acc | F1 |\n",
        "| --- | --- | --- |\n",
        "| gsm8k | 78.5 | 81.2 |\n",
        "| mmlu | 69.4 | 71.0 |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected: [(&str, f64, Option<&str>); 12] = [
        ("top_1_acc", 78.4, Some("%")),
        ("top_5_acc", 94.2, Some("%")),
        ("exact_match", 82.3, None),
        ("f1_score", 86.7, None),
        ("clip_score", 31.42, None),
        ("mean_iou", 64.8, Some("%")),
        ("val_top_1_acc", 79.1, Some("%")),
        ("mean_latency", 12.4, Some("ms")),
        ("gsm8k/acc", 78.5, None),
        ("gsm8k/f1", 81.2, None),
        ("mmlu/acc", 69.4, None),
        ("mmlu/f1", 71.0, None),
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
        "acc",
        "match",
        "iou",
        "f1",
        "steps",
        "size",
        "code",
        "total_steps",
        "batch_size",
        "exit_code",
        "elapsed_score",
        "task",
        "gsm8k",
        "mmlu",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected false positive or collided metric: {forbidden}"
        );
    }

    let clean_v23a_raw = concat!(
        "Top-1 Acc: 78.4%\n",
        "Top-5 Acc: 94.2%\n",
        "Exact Match: 82.3\n",
        "F1 Score: 86.7\n",
        "CLIP Score: 31.42\n",
        "Mean IoU: 64.8%\n",
        "Total steps: 500\n",
        "Batch size: 32\n",
        "Exit code: 0\n",
        "| Task | Acc | F1 |\n",
        "| --- | --- | --- |\n",
        "| gsm8k | 78.5 | 81.2 |\n",
        "| mmlu | 69.4 | 71.0 |\n"
    );
    let clean_chunk = processor.process_chunk(LogStream::Stdout, clean_v23a_raw.as_bytes());
    assert_eq!(clean_chunk.extracted_metrics.len(), 10);
    for forbidden in [
        "steps", "size", "code", "acc", "score", "match", "iou", "f1",
    ] {
        assert!(
            !clean_chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "unexpected V23-A FP metric: {forbidden}"
        );
    }

    Ok(())
}

#[test]
fn compacts_v23b_deepspeed_and_vllm_startup_chatter_above_80_percent_preserving_warning_and_oom()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let ds_keys = [
        "activation_checkpointing_config",
        "aio_config",
        "amp_enabled",
        "autotuning_config",
        "bfloat16_config",
        "comms_logger_config",
        "compression_config",
        "curriculum_enabled",
        "data_efficiency_config",
        "eigenvalue_enabled",
        "fp16_config",
        "gradient_accumulation_steps",
        "gradient_clipping",
        "monitor_config",
        "optimizer_params",
        "scheduler_params",
        "sparse_attention",
        "steps_per_print",
        "tensorboard_config",
        "zero_optimization",
    ];
    let vllm_lines = [
        "INFO 12-31 07:10:01 llm_engine.py:237] Initializing an LLM engine (v0.6.3) with config: model=meta-llama/Llama-3.1-8B",
        "INFO 12-31 07:10:02 selector.py:135] Using Flash Attention backend.",
        "INFO 12-31 07:10:03 pynccl.py:63] vLLM is using nccl==2.20.5",
        "INFO 12-31 07:10:04 weight_utils.py:243] Using model weights format [*.safetensors]",
        "(EngineCore_0 pid=18492) INFO 12-31 07:10:05 model_runner.py:1072] Loading model weights took 14.9595 GB",
        "(RayWorkerWrapper pid=18493) INFO 12-31 07:10:06 worker.py:241] Memory profiling takes 1.23 seconds",
        "INFO 12-31 07:10:07 [cache_engine.py:52] # GPU blocks: 4096, # CPU blocks: 512",
        "INFO 12-31 07:10:08 model_runner.py:1415] Capturing cudagraphs for decoding.",
        "INFO 12-31 07:10:09 model_runner.py:1530] Graph capturing finished in 8 secs, took 0.42 GiB",
        "INFO 12-31 07:10:10 engine_client.py:112] init engine (profile, create kv cache, warmup model) took 21.45 seconds",
    ];

    let mut raw = String::new();
    for (idx, key) in ds_keys.iter().enumerate() {
        let _ = writeln!(
            raw,
            "[2026-12-31 07:10:{idx:02},123] [INFO] [config.py:1004:print]   {key} ..................... {{enabled: False}}"
        );
    }
    for line in vllm_lines {
        let _ = writeln!(raw, "{line}");
    }
    raw.push_str(
        "WARNING 12-31 07:10:11 worker.py:402] KV cache utilization reached 98.5% before allocation\n",
    );
    raw.push_str("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected >= 0.80 compression ratio on V23-B DeepSpeed+vLLM log, got {:.4} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(chunk.compacted_text.contains(
        "WARNING 12-31 07:10:11 worker.py:402] KV cache utilization reached 98.5% before allocation"
    ));
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
    );

    let protected_signals = concat!(
        "[2026-12-31 07:10:00,123] [INFO] [config.py:1004:print]   activation_checkpointing_config ..................... {enabled: False}\n",
        "[2026-12-31 07:10:01.123] [INFO] [train.py:42:step] step=20 loss=0.388 acc=0.92\n",
        "[2026-12-31 07:10:02,123] [INFO] [config.py:1004:print]   zero_optimization ..................... {enabled: False}\n",
        "INFO 12-31 07:10:03 selector.py:135] Using Flash Attention backend.\n",
        "INFO 12-31 07:10:04 bench.py:89] Output token throughput (tok/s): 428.1\n",
        "INFO 12-31 07:10:05 pynccl.py:63] vLLM is using nccl==2.20.5\n"
    );
    let signal_chunk = processor.process_chunk(LogStream::Stdout, protected_signals.as_bytes());
    assert!(signal_chunk.compacted_text.contains("step=20 loss=0.388"));
    assert!(
        signal_chunk
            .compacted_text
            .contains("Output token throughput (tok/s): 428.1")
    );
    Ok(())
}

#[test]
fn detects_v23c_eight_polyglot_infra_fatals_with_strict_antifp() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let fatal_cases = [
        (
            "torchrun_local_rank",
            "W1231 07:10:05.412000 18400 api.py:858] failed (exitcode: -9) local_rank: 0 (pid: 18492) of binary: /usr/bin/python3",
        ),
        (
            "torchrun_elastic_path",
            "W1231 07:10:05.412000 18400 torch/distributed/elastic/multiprocessing/api.py:858] failed (exitcode: 1) of binary: /usr/bin/python3",
        ),
        (
            "rust_cargo_test_case",
            "test attention::tests::flash_kernel_parity ... FAILED",
        ),
        (
            "rust_cargo_test_summary",
            "test result: FAILED. 14 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s",
        ),
        ("go_test_fail", "--- FAIL: TestDistributedAllReduce (0.04s)"),
        (
            "r_error_in",
            "Error in library(DESeq2) : there is no package called 'DESeq2'",
        ),
        ("r_execution_halted", "Execution halted"),
        (
            "docker_daemon",
            "docker: Error response from daemon: pull access denied for myorg/repro, repository does not exist",
        ),
        (
            "oci_runtime",
            "OCI runtime create failed: container_linux.go:380: starting container process caused: exec: \"python\": executable file not found in $PATH",
        ),
        (
            "nvml_mismatch",
            "Failed to initialize NVML: Driver/library version mismatch",
        ),
        (
            "bibtex_database",
            "I couldn't open database file references.bib",
        ),
        ("bibtex_aux", "I couldn't open file name `paper.aux'"),
        (
            "latexmk_errors",
            "Latexmk: Errors, so I did not complete making targets",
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
        "test result: ok. 42 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s",
        "test attention::tests::flash_kernel_parity ... ok",
        "Summary: 0 failed, 18 passed in 1.24s",
        "INFO multitask eval: 42 aborted trials skipped, acc=0.88",
        "INFO subtask runner: 3 killed workers cleaned up",
        "Error in the input sentence without a delimiter",
        "--- PASS: TestDistributedAllReduce (0.04s)",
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

#[test]
fn preserves_log_level_prefixed_kv_metrics_and_blocks_num_steps_and_non_metric_tables()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let log_prefixed = concat!(
        "INFO loss: 0.42\n",
        "DEBUG acc: 0.91\n",
        "WARNING latency: 12.4 ms\n",
        "ERROR loss: 0.42\n",
        "FATAL loss: 0.42\n",
        "NOTE score: 0.85\n"
    );
    let chunk = processor.process_chunk(LogStream::Stdout, log_prefixed.as_bytes());

    let loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing loss from INFO loss: 0.42")?;
    assert!(approx_eq(loss.value_f64.ok_or("finite loss")?, 0.42, 1e-6));

    let acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc")
        .ok_or("missing acc from DEBUG acc: 0.91")?;
    assert!(approx_eq(acc.value_f64.ok_or("finite acc")?, 0.91, 1e-6));

    let latency = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency")
        .ok_or("missing latency from WARNING latency: 12.4 ms")?;
    assert_eq!(latency.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        latency.value_f64.ok_or("finite latency")?,
        12.4,
        1e-6
    ));

    for forbidden in [
        "info_loss",
        "debug_acc",
        "warning_latency",
        "error_loss",
        "fatal_loss",
        "note_score",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected mangled log-level metric: {forbidden}"
        );
    }

    let num_steps_chunk = processor.process_chunk(LogStream::Stdout, b"Num steps: 1000\n");
    assert!(
        num_steps_chunk.extracted_metrics.is_empty(),
        "expected zero metrics for Num steps: 1000, got {:?}",
        num_steps_chunk.extracted_metrics
    );

    let non_metric_tables = concat!(
        "| Layer | Params |\n",
        "|---|---|\n",
        "| conv1 | 1024 |\n",
        "\n",
        "| Key | Value |\n",
        "|---|---|\n",
        "| seed | 42 |\n"
    );
    let table_chunk = processor.process_chunk(LogStream::Stdout, non_metric_tables.as_bytes());
    assert!(
        table_chunk.extracted_metrics.is_empty(),
        "expected zero metrics for non-metric 2-column Markdown tables, got {:?}",
        table_chunk.extracted_metrics
    );

    Ok(())
}
