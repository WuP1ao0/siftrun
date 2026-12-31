use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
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
fn preserves_cpp_cuda_dynamo_sanitizer_curl_and_sigfpe_fatals_and_continuations()
-> Result<(), Box<dyn Error>> {
    let processor = zero_context_processor();
    let cases: [(&str, &[&str], &[&str]); 6] = [
        (
            "cuda_device_assert",
            &[
                "python: aten/src/ATen/native/cuda/Indexing.cu:1289: indexSelectLargeIndex: block: [0,0,0], thread: [0,0,0] Assertion `srcIndex < srcSelectDimSize` failed.",
            ],
            &["Assertion `srcIndex < srcSelectDimSize` failed."],
        ),
        (
            "cpp_terminate",
            &[
                "terminate called after throwing an instance of 'c10::Error'",
                "  what():  CUDA allocator failed to reserve 4096 MiB",
            ],
            &[
                "terminate called after throwing",
                "what():  CUDA allocator failed",
            ],
        ),
        (
            "torch_dynamo_compile",
            &[
                "torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:",
                "  Lowering failure in custom_flash_op(q, k, v)",
            ],
            &[
                "BackendCompilerFailed",
                "Lowering failure in custom_flash_op",
            ],
        ),
        (
            "asan_heap_overflow",
            &[
                "==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000014",
                "    #0 0x7f123456 in flash_fwd_kernel csrc/flash_attn.cu:88",
            ],
            &[
                "AddressSanitizer: heap-buffer-overflow",
                "flash_fwd_kernel csrc/flash_attn.cu:88",
            ],
        ),
        (
            "curl_dns_error",
            &["curl: (6) Could not resolve host: datasets.example.invalid"],
            &["curl: (6) Could not resolve host"],
        ),
        (
            "sigfpe_crash",
            &["Floating point exception (core dumped)"],
            &["Floating point exception (core dumped)"],
        ),
    ];

    for (name, fatal_lines, expected_needles) in cases {
        let mut raw = String::new();
        for idx in 1..=20 {
            let _ = writeln!(raw, "INFO warmup step {idx} elapsed=0.05s");
        }
        for line in fatal_lines {
            raw.push_str(line);
            raw.push('\n');
        }
        for idx in 1..=20 {
            let _ = writeln!(raw, "INFO teardown worker_{idx} closed ok");
        }

        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(chunk.has_fatal_trace, "expected fatal trace for {name}");
        for needle in expected_needles {
            assert!(
                chunk.compacted_text.contains(needle),
                "case {name} missing preserved fatal line: {needle}"
            );
        }
        assert!(
            chunk.compacted_text.contains("[repeated "),
            "case {name} expected surrounding noise to fold"
        );
    }

    let safe_log = concat!(
        "INFO test assertion passed for batch 1\n",
        "INFO test assertion passed for batch 2\n",
        "INFO test assertion passed for batch 3\n",
        "INFO Floating point exceptions are disabled\n",
        "INFO Epoch 1/3 step=10 loss=0.412\n"
    );
    let safe_chunk = processor.process_chunk(LogStream::Stdout, safe_log.as_bytes());
    assert!(!safe_chunk.has_fatal_trace);
    Ok(())
}

#[test]
fn compacts_hf_multifile_tqdm_and_curl_progress_above_85pct_with_clean_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "merges.txt",
        "special_tokens_map.json",
        "model-00001-of-00006.safetensors",
        "model-00002-of-00006.safetensors",
        "model-00003-of-00006.safetensors",
        "model-00004-of-00006.safetensors",
        "model-00005-of-00006.safetensors",
        "model-00006-of-00006.safetensors",
    ];

    let mut raw = String::new();
    for file in files {
        let _ = writeln!(
            raw,
            "{file}:  45%|████▌     | 2.24G/4.98G [00:12<00:15, 182MB/s]"
        );
        let _ = writeln!(
            raw,
            "{file}: 100%|██████████| 4.98G/4.98G [00:27<00:00, 184MB/s]"
        );
    }
    raw.push_str(
        "  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current\n",
    );
    raw.push_str("                                 Dload  Upload   Total   Spent    Left  Speed\n");
    raw.push_str(
        "  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0\n",
    );
    for pct in (4..=100).step_by(4) {
        let dl = if pct >= 10 {
            format!("{}M", pct * 45)
        } else {
            format!("{}k", pct * 900)
        };
        let sp = if pct >= 12 { "82.4M" } else { "940k" };
        let spent = pct / 2;
        let left = 54 - spent;
        let _ = writeln!(
            raw,
            "{pct:3} 4521M {pct:3} {dl:>6}    0     0 {sp:>6}      0  0:00:54  0:00:{spent:02}  0:00:{left:02} {sp:>6}"
        );
    }
    raw.push_str("curl: (22) The requested URL returned error: 404\n");
    raw.push_str(
        "Epoch 4: 100%|██████████| 250/250 [00:42<00:00,  5.92it/s, v_num=0, train_loss=0.312, val_acc=0.924]\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.85,
        "expected v17c compression_ratio >= 0.85, got {:.6} ({} -> {})",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(
        chunk
            .compacted_text
            .contains("curl: (22) The requested URL returned error: 404")
    );
    assert!(chunk.compacted_text.contains(
        "Epoch 4: 100%|██████████| 250/250 [00:42<00:00,  5.92it/s, v_num=0, train_loss=0.312, val_acc=0.924]"
    ));
    assert!(chunk.compacted_text.contains("[repeated "));

    assert_eq!(chunk.extracted_metrics.len(), 2);
    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "v_num"));
    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "curl"));

    let train_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_loss")
        .ok_or("missing train_loss metric")?;
    assert_eq!(train_loss.epoch, Some(4));
    assert!(approx_eq(
        train_loss.value_f64.ok_or("finite train_loss")?,
        0.312,
        1e-6
    ));

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc")
        .ok_or("missing val_acc metric")?;
    assert_eq!(val_acc.epoch, Some(4));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("finite val_acc")?,
        0.924,
        1e-6
    ));
    Ok(())
}
