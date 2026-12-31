use std::error::Error;
use std::fmt::Write as _;
use std::time::Instant;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_v29b_split_scoped_bleu_rouge_and_at_range_metrics_without_collision()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let v29b_exact = concat!(
        "Val BLEU-4: 34.81\n",
        "Test ROUGE-L: 41.52\n",
        "Val mAP@0.5:0.95: 0.395\n",
        "Test mAP@0.5:0.95: 0.412\n",
    );
    let chunk = processor.process_chunk(LogStream::Stdout, v29b_exact.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected: [(&str, f64); 4] = [
        ("val_bleu_4", 34.81),
        ("test_rouge_l", 41.52),
        ("val_map@0.5:0.95", 0.395),
        ("test_map@0.5:0.95", 0.412),
    ];
    for (name, exp_val) in expected {
        let found = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| {
                format!(
                    "missing split-scoped metric {name}: {:?}",
                    chunk.extracted_metrics
                )
            })?;
        assert!(
            approx_eq(found.value_f64.ok_or("finite value")?, exp_val, 1e-6),
            "metric {name}: expected {exp_val}, got {:?}",
            found.value_f64
        );
    }

    for leaked in ["bleu-4", "rouge-l", "map@0.5:0.95"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == leaked),
            "unexpected bare metric leak {leaked}: {:?}",
            chunk.extracted_metrics
        );
    }
    assert_eq!(chunk.extracted_metrics.len(), 4);

    let extended = concat!(
        "Val mAP@0.5:0.95 = 0.395\n",
        "Test AP@0.50:0.95 = 42.3\n",
        "Val AR@0.5:0.95: 0.614\n",
        "Test Acc@1: 82.4%\n",
        "Val NDCG@10: 0.742\n",
        "Val Recall@20 = 0.885\n",
        "Test Pass@1: 64.2%\n",
        "Val Hits@10: 0.910\n",
        "Test MRR@10: 0.553\n",
        "Val F1-Macro: 0.871\n",
        "Test F1-Micro = 0.902\n",
        "Val Top-1: 78.5%\n",
        "Test Top-5: 94.1%\n",
        "Best Val BLEU-4: 35.90\n",
        "Mean Val mAP@0.5:0.95: 0.405\n",
        "INFO BLEU-4: 1.0\n",
        "WARNING ROUGE-L: 2.0\n",
        "ERROR mAP@0.5:0.95: 0.5\n",
        "Total BLEU-4: 3.0\n",
        "Val user@host:22: 1.0\n",
        "Val root@10.0.0.1:22: 1.0\n",
        "Val mAP@0.5:0.95:0.05: 1.0\n",
        "12:34:56 Val mAP@0.5:0.95: 0.395\n",
        "Val Top-Level: 1.0\n",
    );
    let ext_chunk = processor.process_chunk(LogStream::Stdout, extended.as_bytes());
    assert!(!ext_chunk.has_fatal_trace);

    let ext_expected: [(&str, f64, Option<&str>); 15] = [
        ("val_map@0.5:0.95", 0.395, None),
        ("test_ap@0.50:0.95", 42.3, None),
        ("val_ar@0.5:0.95", 0.614, None),
        ("test_acc@1", 82.4, Some("%")),
        ("val_ndcg@10", 0.742, None),
        ("val_recall@20", 0.885, None),
        ("test_pass@1", 64.2, Some("%")),
        ("val_hits@10", 0.910, None),
        ("test_mrr@10", 0.553, None),
        ("val_f1_macro", 0.871, None),
        ("test_f1_micro", 0.902, None),
        ("val_top_1", 78.5, Some("%")),
        ("test_top_5", 94.1, Some("%")),
        ("best_val_bleu_4", 35.90, None),
        ("mean_val_map@0.5:0.95", 0.405, None),
    ];
    for (name, exp_val, exp_unit) in ext_expected {
        let found = ext_chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| {
                format!(
                    "missing extended split-scoped metric {name}: {:?}",
                    ext_chunk.extracted_metrics
                )
            })?;
        assert!(
            approx_eq(found.value_f64.ok_or("finite value")?, exp_val, 1e-6),
            "metric {name}: expected {exp_val}, got {:?}",
            found.value_f64
        );
        assert_eq!(
            found.unit.as_deref(),
            exp_unit,
            "metric {name}: expected unit {exp_unit:?}, got {:?}",
            found.unit
        );
    }

    for forbidden in [
        "info_bleu_4",
        "warning_rouge_l",
        "error_map@0.5:0.95",
        "total_bleu_4",
        "val_user@host:22",
        "val_root@10.0.0.1:22",
        "val_top_level",
    ] {
        assert!(
            !ext_chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "forbidden or invalid metric must not be emitted: {forbidden}"
        );
    }

    Ok(())
}

#[test]
fn compacts_v29c_s3_gcs_sync_and_mamba_transaction_table_above_80_percent()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    for idx in 0..18 {
        let _ = writeln!(
            raw,
            "download: s3://paper-datasets/imagenet/shard_{idx:04}.tar to data/shard_{idx:04}.tar"
        );
    }
    let mamba_rows = [
        "  + pytorch          2.4.0    py3.12_cuda12.1    conda-forge/linux-64   1.4 GB",
        "  + torchvision      0.19.0   py312_cu121        conda-forge/linux-64   7.2 MB",
        "  + numpy            1.26.4   py312h0510_0       conda-forge/linux-64   6.8 MB",
        "  + scipy            1.13.1   py312h1234_0       conda-forge/linux-64   15.4 MB",
        "  + transformers     4.44.2   pyhd8ed1ab_0       conda-forge/linux-64   3.1 MB",
        "  + accelerate       0.33.0   pyhd8ed1ab_0       conda-forge/linux-64   210 KB",
        "  + datasets         2.21.0   pyhd8ed1ab_0       conda-forge/linux-64   490 KB",
        "  + einops           0.8.0    pyhd8ed1ab_0       conda-forge/linux-64   54 KB",
        "  + triton           3.0.0    py312h9999_0       conda-forge/linux-64   204 MB",
        "  + flash-attn       2.6.3    py312_cu121        conda-forge/linux-64   112 MB",
    ];
    for row in mamba_rows {
        raw.push_str(row);
        raw.push('\n');
    }
    let fatal_line = "RuntimeError: Found no NVIDIA driver on your system";
    raw.push_str(fatal_line);
    raw.push('\n');

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(
        chunk.has_fatal_trace,
        "V29-C must report has_fatal_trace=true"
    );
    assert!(
        chunk.compacted_text.contains(fatal_line),
        "V29-C must preserve fatal line verbatim:\n{}",
        chunk.compacted_text
    );
    assert!(
        stats.compression_ratio >= 0.80,
        "expected V29-C compression_ratio >= 0.80, got {:.4} ({} -> {} B):\n{}",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes,
        chunk.compacted_text
    );
    assert!(
        chunk.compacted_text.contains("[repeated 17x]"),
        "expected 18 S3 downloads head-only folded to [repeated 17x]:\n{}",
        chunk.compacted_text
    );

    let mut upload_and_gcs = String::new();
    for idx in 0..8 {
        let _ = writeln!(
            upload_and_gcs,
            "upload: out/ckpt_{idx:02}.pt to s3://paper-runs/exp1/ckpt_{idx:02}.pt"
        );
    }
    for idx in 0..8 {
        let _ = writeln!(
            upload_and_gcs,
            "Copying gs://paper-datasets/shards/part_{idx:04}.parquet [Content-Type=application/octet-stream]..."
        );
    }
    for idx in 0..6 {
        let _ = writeln!(
            upload_and_gcs,
            "  + pkg-{idx}   1.{idx}.0   py312_0   conda-forge/linux-64   1{idx}MB"
        );
    }
    let cloud_chunk = processor.process_chunk(LogStream::Stdout, upload_and_gcs.as_bytes());
    assert!(!cloud_chunk.has_fatal_trace);
    assert!(
        cloud_chunk.compacted_text.contains("[repeated 15x]"),
        "expected S3 upload and GCS copy runs to fold head-only into [repeated 15x]:\n{}",
        cloud_chunk.compacted_text
    );
    assert!(
        cloud_chunk.compacted_text.contains("[repeated 5x]"),
        "expected joined-size mamba rows to fold head-only:\n{}",
        cloud_chunk.compacted_text
    );

    let mut gcs_only = String::new();
    for idx in 0..8 {
        let _ = writeln!(
            gcs_only,
            "Copying gs://paper-datasets/shards/part_{idx:04}.parquet [Content-Type=application/octet-stream]..."
        );
    }
    let gcs_chunk = processor.process_chunk(LogStream::Stdout, gcs_only.as_bytes());
    assert!(!gcs_chunk.has_fatal_trace);
    assert!(
        gcs_chunk.compacted_text.contains("[repeated 7x]"),
        "expected 8 GCS copy lines to fold head-only into [repeated 7x]:\n{}",
        gcs_chunk.compacted_text
    );

    let antifp_diff = concat!(
        "+ let alpha = 1; let beta = 2; // 10 MB\n",
        "+ let gamma = 3; let delta = 4; // 20 MB\n",
        "+ let epsilon = 5; let zeta = 6; // 30 MB\n",
        "+ fn compute_a(a: i32, b: i32, c: i32)\n",
        "+ fn compute_b(a: i32, b: i32, c: i32)\n",
        "+ fn compute_c(a: i32, b: i32, c: i32)\n",
        "download: s3://paper-datasets/a.tar to data/a.tar access denied\n",
        "download: s3://paper-datasets/b.tar to data/b.tar connection timeout\n",
        "download: s3://paper-datasets/c.tar to data/c.tar failed with status 500\n",
        "  + pkg-a 1.0 py312 conflict 10 MB\n",
        "  + pkg-b 1.0 py312 conflict 20 MB\n",
        "  + pkg-c 1.0 py312 conflict 30 MB\n",
    );
    let antifp_chunk = processor.process_chunk(LogStream::Stdout, antifp_diff.as_bytes());
    for must_keep in [
        "+ let alpha = 1; let beta = 2; // 10 MB",
        "+ let gamma = 3; let delta = 4; // 20 MB",
        "+ let epsilon = 5; let zeta = 6; // 30 MB",
        "+ fn compute_a(a: i32, b: i32, c: i32)",
        "+ fn compute_b(a: i32, b: i32, c: i32)",
        "+ fn compute_c(a: i32, b: i32, c: i32)",
        "download: s3://paper-datasets/a.tar to data/a.tar access denied",
        "download: s3://paper-datasets/b.tar to data/b.tar connection timeout",
        "download: s3://paper-datasets/c.tar to data/c.tar failed with status 500",
        "  + pkg-a 1.0 py312 conflict 10 MB",
        "  + pkg-b 1.0 py312 conflict 20 MB",
        "  + pkg-c 1.0 py312 conflict 30 MB",
    ] {
        assert!(
            antifp_chunk.compacted_text.contains(must_keep),
            "anti-FP line must stay verbatim: {must_keep}\ncompacted:\n{}",
            antifp_chunk.compacted_text
        );
    }

    Ok(())
}

#[test]
fn detects_v29d1_five_gpu_hf_429_keyboard_interrupt_fatals_with_antifp_and_linear_complexity()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let positive_cases: [(&str, &str); 9] = [
        (
            "cuda_driver_insufficient",
            "CUDA driver version is insufficient for CUDA runtime version",
        ),
        (
            "cuda_driver_insufficient_mixed_case",
            "torch.cuda: cuda driver version is insufficient (driver 515.0, required 535.0)",
        ),
        (
            "no_nvidia_driver",
            "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU",
        ),
        (
            "hf_gated_repo",
            "Cannot access gated repo for url https://huggingface.co/meta-llama/Llama-3.1-8B/resolve/main/config.json.",
        ),
        (
            "http_429_too_many_requests",
            "HTTP/1.1 429 Too Many Requests from https://huggingface.co/api/models",
        ),
        (
            "http_429_lowercase",
            "hf_hub: 429 too many requests while fetching shard metadata",
        ),
        ("keyboard_interrupt_bare", "KeyboardInterrupt"),
        (
            "keyboard_interrupt_colon",
            "KeyboardInterrupt: user abort during epoch 3",
        ),
        (
            "keyboard_interrupt_rank_prefixed",
            "[rank0]: KeyboardInterrupt",
        ),
    ];

    for (label, fatal_line) in positive_cases {
        let mut raw = String::new();
        for idx in 0..8 {
            let _ = writeln!(raw, "INFO warmup stage_{idx:02} ok");
        }
        raw.push_str(fatal_line);
        raw.push('\n');
        for idx in 0..35 {
            let _ = writeln!(
                raw,
                "INFO teardown subsystem_{idx:02} flushed_buffer_{idx:02} cleanly"
            );
        }
        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "case {label} must classify as fatal: {fatal_line}"
        );
        assert!(
            chunk.compacted_text.contains(fatal_line),
            "case {label} must preserve fatal line verbatim: {fatal_line}\ncompacted:\n{}",
            chunk.compacted_text
        );
    }

    let indented_rank_kbi = "  [rank0]: KeyboardInterrupt: interrupted\n";
    let indented_chunk = processor.process_chunk(LogStream::Stderr, indented_rank_kbi.as_bytes());
    assert!(
        indented_chunk.has_fatal_trace,
        "indented [rank0]: KeyboardInterrupt: interrupted must classify as fatal"
    );

    let benign_lines = [
        "nvidia driver version: 550.54",
        "gated attention layer initialized",
        "0 requests pending in queue",
        "catching KeyboardInterrupt cleanly",
        "KeyboardInterruptHandler ready",
        "keyboardinterrupt: lowercase should not match",
        "HTTP 200 OK after 429 retries",
    ];
    let benign_raw = format!("{}\n", benign_lines.join("\n"));
    let benign_chunk = processor.process_chunk(LogStream::Stdout, benign_raw.as_bytes());
    assert!(
        !benign_chunk.has_fatal_trace,
        "anti-FP benign lines must not trigger has_fatal_trace:\n{}",
        benign_chunk.compacted_text
    );

    let adversarial_429 = format!("INFO {}\n", "429 ".repeat(8192));
    let adversarial_kbi = format!("INFO {}\n", "KeyboardInterrupt ".repeat(4096));
    let adversarial_s3 = format!("download: s3://bucket/{} to data/out\n", "a/".repeat(4096));
    let started = Instant::now();
    let adv1 = processor.process_chunk(LogStream::Stdout, adversarial_429.as_bytes());
    let adv2 = processor.process_chunk(LogStream::Stdout, adversarial_kbi.as_bytes());
    let adv3 = processor.process_chunk(LogStream::Stdout, adversarial_s3.as_bytes());
    let elapsed = started.elapsed();

    assert!(!adv1.has_fatal_trace);
    assert!(!adv2.has_fatal_trace);
    assert!(!adv3.has_fatal_trace);
    assert!(
        elapsed.as_millis() < 1000,
        "adversarial O(n) scan took too long: {elapsed:?}"
    );

    Ok(())
}
