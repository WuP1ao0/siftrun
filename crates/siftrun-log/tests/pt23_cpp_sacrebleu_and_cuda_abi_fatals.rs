use std::error::Error;
use std::fmt::Write as _;
use std::time::Instant;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_v28a_pt23_cpp_c10d_startup_above_82_percent_and_preserves_fatal_verbatim()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    for rank in 0..8 {
        let _ = writeln!(
            raw,
            "[I1231 09:10:01.00000{rank} ProcessGroupNCCL.cpp:915] [Rank {rank}] ProcessGroupNCCL initialization options: size: 8, global rank: {rank}, TIMEOUT(ms): 1800000"
        );
        let _ = writeln!(
            raw,
            "[I1231 09:10:01.00001{rank} ProcessGroupNCCL.cpp:1022] [Rank {rank}] ProcessGroupNCCL created with device cuda:{rank} on host gpu01"
        );
        let _ = writeln!(
            raw,
            "[W1231 09:10:02.00000{rank} socket.cpp:697] [c10d] The client socket has failed to connect to [gpu01]:29500 (errno: 111 - Connection refused)."
        );
    }
    let fatal_line = "[E1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] Caught collective operation error on device 3";
    raw.push_str(fatal_line);
    raw.push('\n');

    assert_eq!(raw.len(), 3305);

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    let ratio = stats.compression_ratio;

    assert!(
        chunk.has_fatal_trace,
        "V28-A must report has_fatal_trace=true for [E1231 ... ProcessGroupNCCL.cpp:1538]"
    );
    assert!(
        ratio >= 0.82,
        "expected V28-A compression_ratio >= 0.82, got {ratio:.4} ({} -> {} B):\n{}",
        chunk.raw_bytes,
        chunk.compacted_bytes,
        chunk.compacted_text
    );
    assert!(
        chunk.compacted_text.contains(fatal_line),
        "expected [E1231 ... ProcessGroupNCCL.cpp:1538] preserved verbatim:\n{}",
        chunk.compacted_text
    );
    assert!(
        chunk.compacted_text.contains("[repeated 21x]"),
        "expected interleaved [I...] + [W... socket.cpp] startup block folded into [repeated 21x]:\n{}",
        chunk.compacted_text
    );

    let mut benign_only = String::new();
    for rank in 0..8 {
        let _ = writeln!(
            benign_only,
            "[I1231 09:10:01.00000{rank} ProcessGroupNCCL.cpp:915] [Rank {rank}] ProcessGroupNCCL initialization options: size: 8, global rank: {rank}, TIMEOUT(ms): 1800000"
        );
        let _ = writeln!(
            benign_only,
            "[I1231 09:10:01.00001{rank} ProcessGroupNCCL.cpp:1022] [Rank {rank}] ProcessGroupNCCL created with device cuda:{rank} on host gpu01"
        );
        let _ = writeln!(
            benign_only,
            "[W1231 09:10:02.00000{rank} socket.cpp:697] [c10d] The client socket has failed to connect to [gpu01]:29500 (errno: 111 - Connection refused)."
        );
    }
    let benign_chunk = processor.process_chunk(LogStream::Stderr, benign_only.as_bytes());
    assert!(
        !benign_chunk.has_fatal_trace,
        "benign PyTorch 2.3+ C++ startup chatter must not trigger has_fatal_trace"
    );
    assert_eq!(benign_chunk.compacted_line_count, 2);
    assert!(benign_chunk.compacted_text.contains("[repeated 23x]"));

    let non_foldable = concat!(
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8, global rank: 0, TIMEOUT(ms): 1800000\n",
        "[I1231 09:10:01.000001 ProcessGroupNCCL.cpp:915] [Rank 1] ProcessGroupNCCL initialization options: size: 8, global rank: 1, TIMEOUT(ms): 1800000\n",
        "[I1231 09:10:01.000002 ProcessGroupNCCL.cpp:915] [Rank 2] ProcessGroupNCCL initialization options: size: 8, global rank: 2, TIMEOUT(ms): 1800000\n",
        "[W1231 09:10:02.000000 TCPStore.cpp:320] [c10d] Non-socket warning must stay verbatim\n",
        "[W1231 09:10:02.000001 socket.cpp:697] [c10d] Peer connection watchdog timeout exceeded\n",
        "[W1231 09:10:02.000002 socket.cpp:697] [c10d] fatal socket initialization abort\n",
        "[I1231 09:10:03.000000 tensor.cpp:44] observed nan in gradient buffer\n",
        "[I1231 09:10:03.000001 tensor.cpp:45] observed inf in gradient buffer\n",
        "[I1231 09:10:03.000002 tensor.cpp:46] unexpected error during broadcast\n",
        "[I1231 09:10:03.000003 tensor.cpp:47] host allocator hit oom condition\n",
        "[I1231 09:10:03.000004 tensor.cpp:48] caught runtime exception in worker\n",
    );
    let nf_chunk = processor.process_chunk(LogStream::Stderr, non_foldable.as_bytes());
    for must_keep in [
        "[W1231 09:10:02.000000 TCPStore.cpp:320] [c10d] Non-socket warning must stay verbatim",
        "[W1231 09:10:02.000001 socket.cpp:697] [c10d] Peer connection watchdog timeout exceeded",
        "[W1231 09:10:02.000002 socket.cpp:697] [c10d] fatal socket initialization abort",
        "[I1231 09:10:03.000000 tensor.cpp:44] observed nan in gradient buffer",
        "[I1231 09:10:03.000001 tensor.cpp:45] observed inf in gradient buffer",
        "[I1231 09:10:03.000002 tensor.cpp:46] unexpected error during broadcast",
        "[I1231 09:10:03.000003 tensor.cpp:47] host allocator hit oom condition",
        "[I1231 09:10:03.000004 tensor.cpp:48] caught runtime exception in worker",
    ] {
        assert!(
            nf_chunk.compacted_text.contains(must_keep),
            "expected excluded line to remain verbatim: {must_keep}\ncompacted:\n{}",
            nf_chunk.compacted_text
        );
    }

    Ok(())
}

#[test]
fn extracts_v28b_sacrebleu_v1_signature_and_multiword_grad_norm_with_special_floats()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let v28b_exact = concat!(
        "BLEU+case.mixed+numrefs.1+smooth.exp+tok.13a+version.1.5.1 = 34.81 67.2/42.1/28.9/20.4 (BP = 0.985, ratio = 0.985)\n",
        "Grad Norm: inf\n",
    );
    let chunk = processor.process_chunk(LogStream::Stdout, v28b_exact.as_bytes());
    let bleu = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "bleu")
        .ok_or("missing bleu from SacreBLEU v1 signature line")?;
    assert!(approx_eq(bleu.value_f64.ok_or("finite bleu")?, 34.81, 1e-6));
    assert!(!bleu.is_anomaly);

    let grad_norm_inf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm")
        .ok_or("missing grad_norm from Grad Norm: inf")?;
    assert_eq!(grad_norm_inf.value_f64, None);
    assert_eq!(
        grad_norm_inf.special_value,
        Some(MetricSpecialValue::PosInf)
    );
    assert!(grad_norm_inf.is_anomaly);

    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "norm"),
        "Grad Norm: inf must not emit bare norm false positive: {:?}",
        chunk.extracted_metrics
    );

    let extended = concat!(
        "BLEU = 35.12 68.0/43.0/29.5/21.0 (BP = 0.990, ratio = 0.990)\n",
        "Grad Norm: 1.24\n",
        "Gradient Norm = 0.85\n",
        "Mean Grad Norm: 0.42\n",
        "Clip Norm = -inf\n",
        "Weight Norm: NaN\n",
        "INFO norm: 1.0\n",
        "ERROR norm: 2.0\n",
        "Total norm: 3.0\n",
        "BLEU+malformed = 12.3\n",
    );
    let ext_chunk = processor.process_chunk(LogStream::Stdout, extended.as_bytes());

    let v2_bleu = ext_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "bleu")
        .ok_or("missing SacreBLEU v2 bleu")?;
    assert!(approx_eq(
        v2_bleu.value_f64.ok_or("finite v2 bleu")?,
        35.12,
        1e-6
    ));
    assert_eq!(
        ext_chunk
            .extracted_metrics
            .iter()
            .filter(|m| m.name == "bleu")
            .count(),
        1,
        "malformed BLEU+malformed without dotted signature must not emit bleu"
    );

    for (name, expected_val) in [
        ("grad_norm", 1.24),
        ("gradient_norm", 0.85),
        ("mean_grad_norm", 0.42),
    ] {
        let metric = ext_chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing {name}"))?;
        assert!(approx_eq(
            metric.value_f64.ok_or("finite metric")?,
            expected_val,
            1e-6
        ));
        assert!(!metric.is_anomaly);
    }

    let clip_norm = ext_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "clip_norm")
        .ok_or("missing clip_norm -inf")?;
    assert_eq!(clip_norm.special_value, Some(MetricSpecialValue::NegInf));
    assert!(clip_norm.is_anomaly);

    let weight_norm = ext_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "weight_norm")
        .ok_or("missing weight_norm NaN")?;
    assert_eq!(weight_norm.special_value, Some(MetricSpecialValue::Nan));
    assert!(weight_norm.is_anomaly);

    for forbidden in ["info_norm", "error_norm", "total_norm"] {
        assert!(
            !ext_chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "forbidden lead must not emit {forbidden}"
        );
    }

    Ok(())
}

#[test]
fn detects_v28c_five_cuda_abi_nccl_systemexit_fatals_with_antifp_and_linear_complexity()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let positive_cases: [(&str, &str); 11] = [
        (
            "glibcxx_backtick_not_found",
            "/lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by _ext.so)",
        ),
        (
            "glibc_single_quote_not_found",
            "libfoo.so: version 'GLIBC_2.34' not found (required by worker)",
        ),
        (
            "glibc_backtick_not_found",
            "libc.so.6: version `GLIBC_2.38' not found",
        ),
        (
            "undefined_symbol",
            "/opt/venv/lib/python3.11/site-packages/flash_attn_2_cuda.so: undefined symbol: _ZN3c104cuda9SetDeviceEi",
        ),
        (
            "nccl_unhandled_system_error",
            "gpu01:1234:1234 [0] NCCL WARN Cuda failure 'unhandled system error'",
        ),
        (
            "nccl_unhandled_cuda_error",
            "gpu01:1234:1234 [0] NCCL WARN Cuda failure 'unhandled cuda error'",
        ),
        (
            "cuda_illegal_memory_access",
            "CUDA kernel failure: an illegal memory access was encountered",
        ),
        (
            "cuda_device_side_assert",
            "CUDA kernel failure: device-side assert triggered",
        ),
        ("system_exit_code", "SystemExit: 2"),
        ("system_exit_bare", "SystemExit"),
        ("system_exit_rank_prefixed", "[rank0]: SystemExit: 1"),
    ];

    for (label, line) in positive_cases {
        let mut raw = String::new();
        for idx in 0..6 {
            let _ = writeln!(raw, "INFO warmup step={idx} status=ok");
        }
        raw.push_str(line);
        raw.push('\n');
        for idx in 0..6 {
            let _ = writeln!(raw, "INFO teardown step={idx} status=ok");
        }
        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "case {label} must classify as fatal: {line}"
        );
        assert!(
            chunk.compacted_text.contains(line),
            "case {label} must preserve fatal line verbatim: {line}"
        );
    }

    let indented_rank_sysexit = "  [rank0]: SystemExit: 1\n";
    let indented_chunk =
        processor.process_chunk(LogStream::Stderr, indented_rank_sysexit.as_bytes());
    assert!(
        indented_chunk.has_fatal_trace,
        "indented [rank0]: SystemExit: 1 must classify as fatal"
    );

    let benign_lines = [
        "GLIBCXX_3.4.30 available",
        "version 'GLIBC_2.34' detected on host",
        "0 undefined symbols",
        "memory access latency: 12ns",
        "catching SystemExit cleanly in test harness",
        "SystemExitHandler initialized",
        "systemexit: 2",
        "file not found in local cache",
    ];
    let benign_raw = format!("{}\n", benign_lines.join("\n"));
    let benign_chunk = processor.process_chunk(LogStream::Stdout, benign_raw.as_bytes());
    assert!(
        !benign_chunk.has_fatal_trace,
        "anti-FP benign lines must not trigger has_fatal_trace:\n{}",
        benign_chunk.compacted_text
    );

    let adversarial_glibc = format!("INFO {}\n", "GLIBCXX_3.4.30 ".repeat(4096));
    let adversarial_not_found = format!("INFO {}\n", "not found ".repeat(4096));
    let adversarial_pg = format!(
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] {}\n",
        "ProcessGroupNCCL ".repeat(4096)
    );
    let started = Instant::now();
    let adv1 = processor.process_chunk(LogStream::Stdout, adversarial_glibc.as_bytes());
    let adv2 = processor.process_chunk(LogStream::Stdout, adversarial_not_found.as_bytes());
    let adv3 = processor.process_chunk(LogStream::Stdout, adversarial_pg.as_bytes());
    let elapsed = started.elapsed();

    assert!(!adv1.has_fatal_trace);
    assert!(!adv2.has_fatal_trace);
    assert!(!adv3.has_fatal_trace);
    assert!(
        elapsed.as_millis() < 500,
        "adversarial O(n) scan took too long: {elapsed:?}"
    );

    Ok(())
}
