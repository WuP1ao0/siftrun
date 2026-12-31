use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn detects_and_protects_hydra_and_omegaconf_fatal_errors() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    for i in 1..=60 {
        let _ = writeln!(
            raw,
            "2026-12-30 12:00:{:02} INFO hydra init step {i}",
            i % 60
        );
    }
    raw.push_str("Could not override 'model.hidden_size'.\n");
    raw.push_str("To append to your config use +model.hidden_size=4096\n");
    raw.push_str("Key 'hidden_size' is not in struct\n");
    raw.push_str("    full_key: model.hidden_size\n");
    raw.push_str("Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.\n");
    for i in 1..=60 {
        let _ = writeln!(raw, "teardown worker cleanup slot {i} done");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(
        chunk
            .compacted_text
            .contains("Could not override 'model.hidden_size'.")
    );
    assert!(
        chunk
            .compacted_text
            .contains("Key 'hidden_size' is not in struct")
    );
    assert!(chunk.compacted_text.contains("HYDRA_FULL_ERROR=1"));
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(chunk.extracted_metrics.is_empty());

    let fatal_samples = [
        "Could not override 'trainer.max_epochs'.",
        "[rank0]: Could not override 'model.layers'.",
        "Key 'hidden_size' is not in struct",
        "Key \"hidden_size\" is not in struct",
        "'hidden_size' is not in struct",
        "Key hidden_size is not in struct",
        "Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.",
        "In 'config': Could not find 'model/gpt4'",
        "In \"base.yaml\": Could not load 'dataset/imagenet'",
    ];
    for sample in fatal_samples {
        let res = processor.process_chunk(LogStream::Stderr, sample.as_bytes());
        assert!(
            res.has_fatal_trace,
            "expected has_fatal_trace=true for Hydra sample: {sample}"
        );
    }

    let benign_samples = [
        "This field is not in struct layout documentation",
        "monkey is not in struct registry",
        "In 'train.py': loaded 100 samples successfully",
        "In \"config.yaml\": parsed defaults",
    ];
    for sample in benign_samples {
        let res = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            !res.has_fatal_trace,
            "expected has_fatal_trace=false for benign Hydra-like sample: {sample}"
        );
    }
    Ok(())
}

#[test]
fn groups_bare_python_syntax_errors_and_avoids_standalone_file_header_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let mut raw = String::new();
    for i in 1..=40 {
        let _ = writeln!(raw, "INFO warmup loading shard {i}/40");
    }
    raw.push_str("  File \"models/rope.py\", line 42\n");
    raw.push_str("    return (x * cos + rotate_half(x) * sin\n");
    raw.push_str("           ^\n");
    raw.push_str("SyntaxError: '(' was never closed\n");
    for i in 1..=40 {
        let _ = writeln!(raw, "INFO cleanup release buffer {i}/40");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(
        chunk
            .compacted_text
            .contains("  File \"models/rope.py\", line 42")
    );
    assert!(
        chunk
            .compacted_text
            .contains("    return (x * cos + rotate_half(x) * sin")
    );
    assert!(chunk.compacted_text.contains("           ^"));
    assert!(
        chunk
            .compacted_text
            .contains("SyntaxError: '(' was never closed")
    );

    let indent_err = concat!(
        "  File \"models/attn.py\", line 18\n",
        "    if mask is not None:\n",
        "    ~~~~~~~~~~~~~~~~~~~~\n",
        "\n",
        "IndentationError: expected an indented block after 'if' statement on line 18\n"
    );
    let indent_chunk = processor.process_chunk(LogStream::Stderr, indent_err.as_bytes());
    assert!(indent_chunk.has_fatal_trace);
    assert!(
        indent_chunk
            .compacted_text
            .contains("  File \"models/attn.py\", line 18")
    );
    assert!(
        indent_chunk
            .compacted_text
            .contains("IndentationError: expected an indented block")
    );

    let tab_err = concat!(
        "[rank0]:   File \"models/mlp.py\", line 7\n",
        "[rank0]: \treturn x\n",
        "[rank0]: TabError: inconsistent use of tabs and spaces in indentation\n"
    );
    let tab_chunk = processor.process_chunk(LogStream::Stderr, tab_err.as_bytes());
    assert!(tab_chunk.has_fatal_trace);
    assert!(
        tab_chunk
            .compacted_text
            .contains("[rank0]:   File \"models/mlp.py\", line 7")
    );
    assert!(tab_chunk.compacted_text.contains("TabError:"));

    let standalone_cases = [
        "File \"foo.py\", line 10\n",
        "  File \"foo.py\", line 10\n    x = 1\nINFO training done\n",
        "  File \"foo.py\", line 10\n    return x + 1\n    pass\nINFO ok\n",
    ];
    for sample in standalone_cases {
        let res = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            !res.has_fatal_trace,
            "expected has_fatal_trace=false for standalone File header sample: {sample}"
        );
    }

    let mut intervening = String::new();
    for i in 1..=6 {
        let _ = writeln!(intervening, "  File \"foo.py\", line {i}");
    }
    intervening.push_str("INFO unrelated unindented line\n");
    intervening.push_str("SyntaxError: late error\n");
    let intervening_chunk = processor.process_chunk(LogStream::Stderr, intervening.as_bytes());
    assert!(intervening_chunk.has_fatal_trace);
    assert!(intervening_chunk.compacted_text.contains("[repeated "));
    Ok(())
}

#[test]
fn detects_cmake_linker_make_missing_tool_and_siftrun_synthetic_crash_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for i in 1..=50 {
        let _ = writeln!(
            raw,
            "[{i}/100] Building CXX object csrc/CMakeFiles/ext.dir/unit_{i}.cpp.o"
        );
    }
    raw.push_str("CMake Error at CMakeLists.txt:42 (find_package):\n");
    raw.push_str("/usr/bin/ld: cannot find -lcudart\n");
    raw.push_str("flash_attn.o: undefined reference to `cublasGemmEx'\n");
    raw.push_str("kernel_a.o: multiple definition of `launch_attn'\n");
    raw.push_str("ld returned 1 exit status\n");
    raw.push_str("make[1]: *** [CMakeFiles/Makefile2:83: CMakeFiles/ext.dir/all] Error 1\n");
    raw.push_str("make: *** [Makefile:12: all] Error 2\n");
    raw.push_str("bash: line 1: nvcc: command not found\n");
    raw.push_str("'nvcc' is not recognized as an internal or external command,\n");
    raw.push_str("/usr/bin/python3: No module named 'flash_attn'\n");
    raw.push_str(
        "[siftrun] terminated_by_signal: signal 9, exit_code 137 (SIGKILL (likely OOM killer))\n",
    );
    for i in 51..=100 {
        let _ = writeln!(
            raw,
            "[{i}/100] Building CXX object csrc/CMakeFiles/ext.dir/unit_{i}.cpp.o"
        );
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    for needle in [
        "CMake Error at CMakeLists.txt:42 (find_package):",
        "/usr/bin/ld: cannot find -lcudart",
        "undefined reference to `cublasGemmEx'",
        "multiple definition of `launch_attn'",
        "ld returned 1 exit status",
        "make[1]: *** [CMakeFiles/Makefile2:83: CMakeFiles/ext.dir/all] Error 1",
        "make: *** [Makefile:12: all] Error 2",
        "bash: line 1: nvcc: command not found",
        "'nvcc' is not recognized as an internal or external command,",
        "No module named 'flash_attn'",
        "[siftrun] terminated_by_signal",
    ] {
        assert!(
            chunk.compacted_text.contains(needle),
            "expected compacted output to preserve: {needle}"
        );
    }
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk.extracted_metrics.is_empty(),
        "expected zero false-positive metrics from fatal build/crash lines, got {:?}",
        chunk.extracted_metrics
    );

    let fatal_samples = [
        "CMake Error at CMakeLists.txt:42 (find_package):",
        "/usr/bin/ld: cannot find -lcudart",
        "undefined reference to `cudaMalloc'",
        "multiple definition of `foo'",
        "ld returned 1 exit status",
        "make: *** [Makefile:12: all] Error 2",
        "make[1]: *** [CMakeFiles/Makefile2:83: all] Error 1",
        "bash: line 1: nvcc: command not found",
        "'python3' is not recognized as an internal or external command",
        "No module named 'flash_attn'",
        "[siftrun] terminated_by_signal",
        "[siftrun] terminated_by_signal: signal 11, exit_code 139 (SIGSEGV)",
        "[siftrun] execution_error: failed to spawn child process",
        "[siftrun] execution_timeout: exceeded timeout_secs=120",
        "[siftrun] process exited silently with exit_code=137 (SIGKILL (likely OOM killer); no stdout/stderr output)",
    ];
    for sample in fatal_samples {
        let res = processor.process_chunk(LogStream::Stderr, sample.as_bytes());
        assert!(
            res.has_fatal_trace,
            "expected has_fatal_trace=true for sample: {sample}"
        );
        assert!(
            res.extracted_metrics.is_empty(),
            "expected zero metrics for fatal sample: {sample}"
        );
    }

    let benign_samples = [
        "make[1]: Entering directory '/workspace/build'",
        "make: Nothing to be done for 'all'.",
        "[siftrun] raw artifact truncated at 2048 bytes",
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

#[test]
fn detects_pytest_plain_assertion_diffs_without_false_positives() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for i in 1..=50 {
        let _ = writeln!(raw, "tests/test_suite_{i}.py::test_case PASSED [{i}%]");
    }
    raw.push_str(">       assert score == 0.85\n");
    raw.push_str("E       assert 0.421 == 0.85\n");
    raw.push_str("E        +  where 0.421 = eval_score()\n");
    for i in 1..=50 {
        let _ = writeln!(raw, "teardown fixture cleanup {i} ok");
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(chunk.has_fatal_trace);
    assert!(stats.compression_ratio >= 0.60);
    assert!(
        chunk
            .compacted_text
            .contains("E       assert 0.421 == 0.85")
    );
    assert!(
        chunk
            .compacted_text
            .contains("E        +  where 0.421 = eval_score()")
    );

    for sample in [
        "E       assert 0.421 == 0.85",
        "E   assert False",
        "E\tassert out.shape == (2, 4)",
        "[rank0]: E       assert 0.421 == 0.85",
    ] {
        let res = processor.process_chunk(LogStream::Stdout, sample.as_bytes());
        assert!(
            res.has_fatal_trace,
            "expected has_fatal_trace=true for pytest diff sample: {sample}"
        );
    }

    for benign in [
        "Epoch 1/10",
        "E: info message",
        "E: Unable to locate package libfoo-dev",
        "E single space token",
        "E  two spaces token",
        "E   ",
        "  E   indented text",
    ] {
        let res = processor.process_chunk(LogStream::Stdout, benign.as_bytes());
        assert!(
            !res.has_fatal_trace,
            "expected has_fatal_trace=false for non-pytest sample: {benign}"
        );
    }
    Ok(())
}

#[test]
fn extracts_full_pycocotools_ap_ar_summary_with_zero_iou_or_maxdets_fps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 12/24\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.423\n",
        " Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.618\n",
        " Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.456\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.241\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.458\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.562\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.341\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.542\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.579\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.371\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.612\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.728\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000\n",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000\n",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = N/A\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected = [
        ("coco/ap", 0.423),
        ("coco/ap50", 0.618),
        ("coco/ap75", 0.456),
        ("coco/aps", 0.241),
        ("coco/apm", 0.458),
        ("coco/apl", 0.562),
        ("coco/ar1", 0.341),
        ("coco/ar10", 0.542),
        ("coco/ar100", 0.579),
        ("coco/ars", 0.371),
        ("coco/arm", 0.612),
        ("coco/arl", 0.728),
    ];

    for (name, val) in expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected COCO metric: {name}"))?;
        assert_eq!(metric.epoch, Some(12));
        assert_eq!(metric.step, None);
        assert!(!metric.is_anomaly);
        assert!(approx_eq(
            metric.value_f64.ok_or("expected finite COCO value")?,
            val,
            1e-6
        ));
    }

    for forbidden in ["iou", "maxdets", "area"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected forbidden COCO FP metric: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected.len());
    Ok(())
}

#[test]
fn handles_coco_variants_zero_values_anomalies_and_fallback_naming() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        " Average Precision @[ IoU=0.50:0.95 | area=all | maxDets=100 ] = 0.000\n",
        " Average Precision (AP) @[ IoU=0.50:0.95 | area=all | maxDets=300 ] = 0.445\n",
        " Average Recall (AR) @[ IoU=0.50 | area=all | maxDets=100 ] = 0.662\n",
        " Average Precision (AP) @[ IoU=0.75 | area=all | maxDets=100 ] = NaN\n",
        " Average Recall (AR) @[ IoU=0.50:0.95 | area=large | maxDets=100 ] = inf\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let ap_zero = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/ap")
        .ok_or("missing coco/ap 0.000")?;
    assert!(approx_eq(ap_zero.value_f64.ok_or("finite")?, 0.0, 1e-9));

    let ap_300 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/ap_0.50_0.95_all_300")
        .ok_or("missing fallback coco/ap_0.50_0.95_all_300")?;
    assert!(approx_eq(ap_300.value_f64.ok_or("finite")?, 0.445, 1e-6));

    let ar_50 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/ar_0.50_all_100")
        .ok_or("missing fallback coco/ar_0.50_all_100")?;
    assert!(approx_eq(ar_50.value_f64.ok_or("finite")?, 0.662, 1e-6));

    let ap75_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/ap75")
        .ok_or("missing coco/ap75 NaN")?;
    assert_eq!(ap75_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(ap75_nan.is_anomaly);

    let arl_inf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/arl")
        .ok_or("missing coco/arl inf")?;
    assert_eq!(arl_inf.special_value, Some(MetricSpecialValue::PosInf));
    assert!(arl_inf.is_anomaly);

    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "iou" || m.name == "maxdets")
    );
    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}
