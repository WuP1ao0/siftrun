use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_vllm_sglang_serving_benchmark_metrics_with_units_and_zero_prose_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "============ Serving Benchmark Result ============\n",
        "Benchmark duration (s):                  48.21\n",
        "Request throughput (req/s):              20.74\n",
        "Output token throughput (tok/s):         1842.50\n",
        "Total token throughput (tok/s):          2650.10\n",
        "Mean TTFT (ms):                          42.15\n",
        "Median TTFT (ms):                        38.90\n",
        "P99 TTFT (ms):                           118.40\n",
        "Mean TPOT (ms):                          12.30\n",
        "P99 TPOT (ms):                           18.75\n",
        "==================================================\n",
        "Note (s): 12 items left\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected = [
        ("benchmark_duration", 48.21, "s"),
        ("request_throughput", 20.74, "req/s"),
        ("output_token_throughput", 1842.50, "tok/s"),
        ("total_token_throughput", 2650.10, "tok/s"),
        ("mean_ttft", 42.15, "ms"),
        ("median_ttft", 38.90, "ms"),
        ("p99_ttft", 118.40, "ms"),
        ("mean_tpot", 12.30, "ms"),
        ("p99_tpot", 18.75, "ms"),
    ];

    assert_eq!(chunk.extracted_metrics.len(), expected.len());
    for (name, val, unit) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing serving metric {name}"))?;
        assert_eq!(metric.unit.as_deref(), Some(unit));
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }
    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "note"));

    let negative_only = processor.process_chunk(LogStream::Stdout, b"Note (s): 12 items left\n");
    assert!(negative_only.extracted_metrics.is_empty());
    Ok(())
}

#[test]
fn extracts_ultralytics_yolo_v8_v11_eval_table_and_resets_after_non_table_line()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 12.3it/s 0.3s\n",
        "                   all        128        929      0.842      0.791      0.856      0.623\n",
        "                person        128        254      0.881      0.834      0.892      0.651\n",
        "         traffic light         14         29      0.712      0.655      0.701      0.412\n",
        "Results saved to runs/detect/val\n",
        "               ignored         10         20      0.100      0.200      0.300      0.400\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected = [
        ("all/p", 0.842),
        ("all/r", 0.791),
        ("all/map50", 0.856),
        ("all/map50_95", 0.623),
        ("person/p", 0.881),
        ("person/r", 0.834),
        ("person/map50", 0.892),
        ("person/map50_95", 0.651),
        ("traffic_light/p", 0.712),
        ("traffic_light/r", 0.655),
        ("traffic_light/map50", 0.701),
        ("traffic_light/map50_95", 0.412),
    ];

    assert_eq!(chunk.extracted_metrics.len(), expected.len());
    for (name, val) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing YOLO metric {name}"))?;
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }
    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name.starts_with("ignored/"))
    );
    Ok(())
}

#[test]
fn compacts_v13c_conda_docker_pull_and_buildkit_above_85_percent_preserving_fatal_error()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let conda_pkgs = [
        ("pytorch-2.3.1", "1.42 GB"),
        ("cuda-runtime-12.1.0", "21 KB"),
        ("libcublas-12.1.3.1", "352.4 MB"),
        ("libcufft-11.0.2.54", "104.2 MB"),
        ("libcurand-10.3.2.106", "51.6 MB"),
        ("libcusolver-11.4.5.107", "112.9 MB"),
        ("libcusparse-12.1.0.106", "174.1 MB"),
        ("libnccl-2.21.5", "183.7 MB"),
        ("mkl-2024.1.0", "134.8 MB"),
        ("numpy-1.26.4", "6.8 MB"),
        ("scipy-1.14.0", "38.2 MB"),
        ("pillow-10.4.0", "4.5 MB"),
        ("torchvision-0.18.1", "7.3 MB"),
        ("torchaudio-2.3.1", "3.4 MB"),
        ("triton-2.3.1", "167.2 MB"),
        ("sympy-1.13.1", "11.5 MB"),
        ("networkx-3.3", "2.8 MB"),
        ("jinja2-3.1.4", "294 KB"),
        ("filelock-3.15.4", "16 KB"),
        ("fsspec-2024.6.1", "178 KB"),
    ];

    let docker_layers = [
        ("a2abf6c4d29d", "Pulling fs layer"),
        ("c7a4e4382001", "Waiting"),
        (
            "4044b9ba67c9",
            "Downloading [=====>          ]  5.12MB/52.4MB",
        ),
        (
            "4044b9ba67c9",
            "Downloading [===========>    ] 32.10MB/52.4MB",
        ),
        ("4044b9ba67c9", "Verifying Checksum"),
        ("4044b9ba67c9", "Download complete"),
        (
            "a2abf6c4d29d",
            "Extracting [=====>          ] 12.40MB/52.4MB",
        ),
        (
            "a2abf6c4d29d",
            "Extracting [==============> ] 48.90MB/52.4MB",
        ),
        ("a2abf6c4d29d", "Pull complete"),
        ("e9afc4f90ab0", "Already exists"),
        ("f1b5933fe4b5", "Pulling fs layer"),
        (
            "f1b5933fe4b5",
            "Downloading [==============> ] 41.20MB/42.1MB",
        ),
        ("f1b5933fe4b5", "Download complete"),
        (
            "f1b5933fe4b5",
            "Extracting [==============> ] 41.20MB/42.1MB",
        ),
        ("f1b5933fe4b5", "Pull complete"),
        ("b8c4e1092fa3", "Pushing [===========>    ] 18.20MB/30.0MB"),
        ("b8c4e1092fa3", "Pushed"),
    ];

    let mut raw = String::new();
    for (idx, (pkg, size)) in conda_pkgs.iter().enumerate() {
        let bar = if idx % 2 == 0 {
            "#####################################"
        } else {
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        };
        let _ = writeln!(raw, "{pkg:<24} | {size:<9} | {bar} | 100%");
    }
    for (layer_id, status) in docker_layers {
        let _ = writeln!(raw, "{layer_id}: {status}");
    }
    for idx in 1..=28 {
        let _ = writeln!(
            raw,
            "#12 {:.3} copying build/lib/flash_attn/kernel_{idx}.py -> build/bdist.linux-x86_64/wheel/flash_attn",
            0.100 * (idx as f64)
        );
    }
    raw.push_str(
        "ERROR: failed to solve: process \"/bin/sh -c pip install flash-attn\" did not complete successfully: exit code: 1\n",
    );

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.85,
        "expected >= 0.85 compression on v13c conda/docker/buildkit log, got {} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(chunk.compacted_text.contains(
        "ERROR: failed to solve: process \"/bin/sh -c pip install flash-attn\" did not complete successfully: exit code: 1"
    ));
    assert!(chunk.extracted_metrics.is_empty());
    Ok(())
}
