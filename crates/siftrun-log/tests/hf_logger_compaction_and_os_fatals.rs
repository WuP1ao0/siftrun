use std::error::Error;
use std::time::{Duration, Instant};

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_v27a_hf_logger_stream_above_78pct_preserving_metrics_warning_and_oom()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let metric_line = "[INFO|trainer.py:2200] 2026-12-31 09:12:00,000 >> {'loss': 0.412, 'learning_rate': 5e-5, 'epoch': 1.0}";
    let warning_line = "[WARNING|modeling_utils.py:4300] 2026-12-31 09:12:01,000 >> Some weights of LlamaForCausalLM were not initialized from the model checkpoint";
    let oom_line = "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 23.69 GiB total capacity)";

    let raw = [
        "[INFO|configuration_utils.py:728] 2026-12-31 09:10:01,123 >> loading configuration file config.json from cache at /root/.cache/hf/config.json",
        "[INFO|configuration_utils.py:791] 2026-12-31 09:10:01,124 >> Model config LlamaConfig {architectures: [LlamaForCausalLM], hidden_size: 4096}",
        "[INFO|modeling_utils.py:3474] 2026-12-31 09:10:02,456 >> loading weights file model.safetensors.index.json from cache at /root/.cache/hf/idx.json",
        "[INFO|modeling_utils.py:1519] 2026-12-31 09:10:03,789 >> Instantiating LlamaForCausalLM model under default dtype torch.bfloat16.",
        "[INFO|generation_utils.py:120] 2026-12-31 09:10:03,800 >> Generate config GenerationConfig {bos_token_id: 1, eos_token_id: 2}",
        "[INFO|modeling_utils.py:4280] 2026-12-31 09:10:04,001 >> All model checkpoint weights were used when initializing LlamaForCausalLM.",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,012 >> loading file tokenizer.model from cache at /root/.cache/hf/tokenizer.model",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,015 >> loading file tokenizer.json from cache at /root/.cache/hf/tokenizer.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,018 >> loading file added_tokens.json from cache at /root/.cache/hf/added.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,021 >> loading file special_tokens_map.json from cache at /root/.cache/hf/spec.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,024 >> loading file tokenizer_config.json from cache at /root/.cache/hf/tcfg.json",
        "[INFO|trainer.py:642] 2026-12-31 09:10:05,234 >> Using auto half precision backend",
        "[INFO|trainer.py:2128] 2026-12-31 09:10:05,240 >> ***** Running training *****",
        "[INFO|trainer.py:2129] 2026-12-31 09:10:05,241 >>   Num examples = 52,002",
        "[INFO|trainer.py:2130] 2026-12-31 09:10:05,242 >>   Num Epochs = 3",
        "[INFO|trainer.py:2131] 2026-12-31 09:10:05,243 >>   Instantaneous batch size per device = 4",
        "[INFO|trainer.py:2134] 2026-12-31 09:10:05,244 >>   Gradient Accumulation steps = 8",
        "[INFO|trainer.py:2135] 2026-12-31 09:10:05,245 >>   Total optimization steps = 4,875",
        "[INFO|trainer.py:2136] 2026-12-31 09:10:05,246 >>   Number of trainable parameters = 6,815,744",
        "[INFO|trainer.py:2140] 2026-12-31 09:10:05,250 >> Saving model checkpoint metadata to /workspace/out/run_01",
        "[INFO|trainer.py:2141] 2026-12-31 09:10:05,251 >> Enabling gradient checkpointing on decoder blocks",
        "[INFO|trainer.py:2142] 2026-12-31 09:10:05,252 >> Preparing dataloader workers with persistent_workers=True",
        metric_line,
        warning_line,
        oom_line,
    ]
    .join("\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.78,
        "expected V27-A compression_ratio >= 0.78, got {:.4} ({} B -> {} B)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(
        chunk.compacted_text.contains("[repeated 21x]"),
        "expected head-only <HF_LOGGER_INFO> fold marker [repeated 21x], got:\n{}",
        chunk.compacted_text
    );
    assert!(
        !chunk
            .compacted_text
            .contains("Preparing dataloader workers with persistent_workers=True"),
        "expected head-only fold to omit tail boilerplate line"
    );
    assert!(
        chunk.compacted_text.contains(metric_line),
        "expected metric dict line preserved verbatim"
    );
    assert!(
        chunk.compacted_text.contains(warning_line),
        "expected [WARNING|...] line preserved verbatim"
    );
    assert!(
        chunk.compacted_text.contains(oom_line),
        "expected RuntimeError: CUDA out of memory preserved verbatim"
    );

    let loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing extracted loss=0.412 metric")?;
    assert!(approx_eq(loss.value_f64.ok_or("finite loss")?, 0.412, 1e-6));

    Ok(())
}

#[test]
fn preserves_hf_logger_guard_signals_while_folding_startup_boilerplate()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let boilerplate = [
        "[INFO|configuration_utils.py:728] 2026-12-31 09:10:01,123 >> loading configuration file config.json from cache at /root/.cache/hf/config.json",
        "[INFO|trainer.py:2134] 2026-12-31 09:10:05,244 >>   Gradient Accumulation steps = 8",
        "[INFO|modeling_utils.py:3474] 2026-12-31 09:10:02,456 >> loading weights file model.safetensors.index.json from cache at /root/.cache/hf/idx.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:04,012 >> loading file tokenizer.model from cache at /root/.cache/hf/tokenizer.model",
    ];
    let guarded = [
        "[INFO|trainer.py:2201] 2026-12-31 09:12:01,000 >> error encountered while syncing rank 1",
        "[INFO|trainer.py:2202] 2026-12-31 09:12:02,000 >> checkpoint upload failed for step 50",
        "[INFO|trainer.py:2203] 2026-12-31 09:12:03,000 >> gradient norm became nan during step 51",
        "[INFO|trainer.py:2204] 2026-12-31 09:12:04,000 >> gradient norm became inf during step 52",
        "[INFO|trainer.py:2205] 2026-12-31 09:12:05,000 >> val_loss=0.388",
        "[INFO|trainer.py:2206] 2026-12-31 09:12:06,000 >> eval_loss=0.371",
        "[INFO|trainer.py:2207] 2026-12-31 09:12:07,000 >> perplexity=11.84",
        "[INFO|trainer.py:2208] 2026-12-31 09:12:08,000 >> accuracy=0.914",
    ];

    let mut lines = Vec::new();
    lines.extend_from_slice(&boilerplate);
    lines.extend_from_slice(&guarded);
    lines.extend_from_slice(&boilerplate);
    let raw = lines.join("\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(
        chunk.compacted_text.contains("[repeated 3x]"),
        "expected startup boilerplate run including Gradient Accumulation steps = 8 to fold, got:\n{}",
        chunk.compacted_text
    );
    assert!(
        !chunk
            .compacted_text
            .contains("Gradient Accumulation steps = 8"),
        "expected Gradient Accumulation steps = 8 to be folded as startup boilerplate"
    );
    for expected in guarded {
        assert!(
            chunk.compacted_text.contains(expected),
            "expected guarded HF INFO line preserved verbatim: {expected}"
        );
    }

    Ok(())
}

#[test]
fn classifies_lander_c28_npm_preempt_and_five_os_ddp_cpu_fd_fatals_without_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let fatal_cases: [(&str, &str); 10] = [
        (
            "npm err! missing script: build",
            "npm err! missing script: build",
        ),
        ("[rank0]: npm err! code ERESOLVE", "npm err! code ERESOLVE"),
        (
            "slurmstepd: job 42 preempted by higher priority partition",
            "preempted by higher priority partition",
        ),
        (
            "TCPStore: Address already in use on port 29500",
            "Address already in use",
        ),
        (
            "bind(0.0.0.0:29500) failed: address already in use",
            "address already in use",
        ),
        (
            "open(/mnt/data/shard_042.tar): Too many open files",
            "Too many open files",
        ),
        (
            "mmap(size=16777216): Cannot allocate memory",
            "Cannot allocate memory",
        ),
        (
            "run.sh: line 14: 8192 Illegal instruction (core dumped)",
            "Illegal instruction",
        ),
        ("Illegal instruction", "Illegal instruction"),
        (
            "ncclSocketRecv: Connection reset by peer",
            "Connection reset by peer",
        ),
    ];

    for (fatal_line, needle) in fatal_cases {
        let mut raw = String::new();
        for idx in 0..20 {
            raw.push_str(&format!("INFO warmup step {idx} ok\n"));
        }
        raw.push_str(fatal_line);
        raw.push('\n');
        for idx in 0..20 {
            raw.push_str(&format!("INFO teardown step {idx} ok\n"));
        }
        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for fatal line: {fatal_line}"
        );
        assert!(
            chunk.compacted_text.contains(needle),
            "expected fatal needle '{needle}' preserved for line: {fatal_line}"
        );
    }

    let benign_raw = concat!(
        "INFO 0 open files remaining in pool\n",
        "INFO instruction count: 42\n",
        "INFO peer connected on rank 1\n",
        "INFO allocated memory: 12 GB\n",
        "npm error_count=0\n",
        "INFO npm err! telemetry counter=0\n",
        "INFO address pool initialized for 8 ranks\n",
    );
    let benign_chunk = processor.process_chunk(LogStream::Stdout, benign_raw.as_bytes());
    assert!(
        !benign_chunk.has_fatal_trace,
        "unexpected fatal classification on benign lines"
    );

    Ok(())
}

#[test]
fn cycle_29_hf_logger_and_os_fatal_parsers_stay_linear_on_adversarial_inputs()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("[INFO|");
    raw.push_str(&"a".repeat(8192));
    raw.push_str(":123] 2026-12-31 09:10:01,123 >> ");
    raw.push_str(&"loading configuration ".repeat(512));
    raw.push('\n');
    raw.push_str(&"INFO address already ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO too many open ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO cannot allocate ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO illegal ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO connection reset ".repeat(2048));
    raw.push('\n');

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    assert!(!chunk.has_fatal_trace);
    assert!(
        elapsed < Duration::from_secs(2),
        "adversarial Cycle 29 inputs took too long: {:?}",
        elapsed
    );

    Ok(())
}
