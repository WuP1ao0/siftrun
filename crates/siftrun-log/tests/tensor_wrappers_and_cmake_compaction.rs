use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_scalar_tensor_numpy_jax_tf_wrappers_across_dicts_and_kv_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "{'epoch': 2, 'train/loss': tensor(0.3412, device='cuda:0'), 'val/acc': np.float64(89.45), 'grad_l2': np.float32(1.24)}\n",
        "eval_loss: tensor(0.2815, grad_fn=<MeanBackward0>) | eval_f1: np.float64(0.9132) | jax_loss: Array(0.4120, dtype=float32)\n",
        "step=np.int64(150) torch_loss=torch.tensor(0.15, dtype=torch.float32) tf_acc=tf.Tensor(0.95, shape=(), dtype=float32) dev_loss=DeviceArray(0.33, dtype=float32, weak_type=True) jnp_auc=jnp.array(0.91, dtype=jnp.float32)\n",
        "fp16_loss=np.float16(0.5) i32_score=np.int32(42) np_f32=numpy.float32(2.25) np_f64=numpy.float64(3.75) int_tensor=tensor(1., device='cuda:0')\n",
        "{\n",
        "  'pretty_torch': tensor(0.184, device='cuda:0'),\n",
        "  'pretty_numpy': np.float64(94.25),\n",
        "  'pretty_jax': Array(0.275, dtype=float32),\n",
        "  'pretty_tf': tf.Tensor(0.88, shape=(), dtype=float32),\n",
        "  'pretty_nan': tensor(nan, device='cuda:0'),\n",
        "  'pretty_vec': tensor([1.0, 2.0]),\n",
        "  'pretty_fn': foo(3.14),\n",
        "}\n",
        "{\"epoch\": 4, \"json_loss\": tensor(0.215, device='cuda:0'), \"json_acc\": np.float64(92.1)}\n",
        "Train Loss: tensor(0.3125, device='cuda:0') | Val Accuracy: np.float64(90.5) | Jax Metric: Array(0.425, dtype=float32)\n",
        "{'epoch': 3, 'nan_loss': tensor(nan, device='cuda:0'), 'inf_grad': tensor(-inf, device='cuda:0')}\n",
        "vec_bad: tensor([1.0, 2.0]) | vec_cuda: tensor([1.0, 2.0], device='cuda:0') | vec_kwarg: tensor([1.0, 2.0], scale=2.0) | fn_bad: foo(3.14) | my_bad: my_tensor(2.5) | pair_bad: tensor(1.0, 2.0) | shape_bad: tf.Tensor(0.95, shape=(2,), dtype=float32)\n",
        "{'bad_vec': tensor([1.0, 2.0]), 'bad_fn': foo(3.14)}\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());

    let expected_finite = [
        ("train/loss", Some(2), None, 0.3412),
        ("val/acc", Some(2), None, 89.45),
        ("grad_l2", Some(2), None, 1.24),
        ("eval_loss", None, None, 0.2815),
        ("eval_f1", None, None, 0.9132),
        ("jax_loss", None, None, 0.4120),
        ("torch_loss", None, Some(150), 0.15),
        ("tf_acc", None, Some(150), 0.95),
        ("dev_loss", None, Some(150), 0.33),
        ("jnp_auc", None, Some(150), 0.91),
        ("fp16_loss", None, None, 0.5),
        ("i32_score", None, None, 42.0),
        ("np_f32", None, None, 2.25),
        ("np_f64", None, None, 3.75),
        ("int_tensor", None, None, 1.0),
        ("pretty_torch", None, None, 0.184),
        ("pretty_numpy", None, None, 94.25),
        ("pretty_jax", None, None, 0.275),
        ("pretty_tf", None, None, 0.88),
        ("json_loss", Some(4), None, 0.215),
        ("json_acc", Some(4), None, 92.1),
        ("train_loss", None, None, 0.3125),
        ("val_accuracy", None, None, 90.5),
        ("jax_metric", None, None, 0.425),
    ];

    for (name, epoch, step, val) in expected_finite {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing scalar wrapper metric: {name}"))?;
        assert_eq!(metric.epoch, epoch, "epoch mismatch for {name}");
        assert_eq!(metric.step, step, "step mismatch for {name}");
        assert!(
            approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6),
            "value mismatch for {name}: {:?}",
            metric.value_f64
        );
    }

    let pretty_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "pretty_nan")
        .ok_or("missing pretty_nan anomaly metric")?;
    assert_eq!(pretty_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(pretty_nan.is_anomaly);

    let nan_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "nan_loss")
        .ok_or("missing nan_loss anomaly metric")?;
    assert_eq!(nan_loss.epoch, Some(3));
    assert_eq!(nan_loss.special_value, Some(MetricSpecialValue::Nan));
    assert!(nan_loss.is_anomaly);

    let inf_grad = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "inf_grad")
        .ok_or("missing inf_grad anomaly metric")?;
    assert_eq!(inf_grad.epoch, Some(3));
    assert_eq!(inf_grad.special_value, Some(MetricSpecialValue::NegInf));
    assert!(inf_grad.is_anomaly);

    for forbidden in [
        "pretty_vec",
        "pretty_fn",
        "vec_bad",
        "vec_cuda",
        "fn_bad",
        "my_bad",
        "pair_bad",
        "shape_bad",
        "bad_vec",
        "bad_fn",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected false-positive metric from non-scalar or unknown call: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected_finite.len() + 3);
    Ok(())
}

#[test]
fn compacts_forty_line_cmake_configure_log_above_80_percent_and_preserves_missing_and_error()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    let checks = [
        "-- The C compiler identification is GNU 11.4.0",
        "-- The CXX compiler identification is GNU 11.4.0",
        "-- The CUDA compiler identification is NVIDIA 12.1.105",
        "-- Detecting C compiler ABI info",
        "-- Detecting C compiler ABI info - done",
        "-- Check for working C compiler: /usr/bin/cc - skipped",
        "-- Detecting C compile features",
        "-- Detecting C compile features - done",
        "-- Detecting CXX compiler ABI info",
        "-- Detecting CXX compiler ABI info - done",
        "-- Check for working CXX compiler: /usr/bin/c++ - skipped",
        "-- Detecting CXX compile features",
        "-- Detecting CXX compile features - done",
        "-- Detecting CUDA compiler ABI info",
        "-- Detecting CUDA compiler ABI info - done",
        "-- Check for working CUDA compiler: /usr/local/cuda/bin/nvcc - skipped",
        "-- Detecting CUDA compile features",
        "-- Detecting CUDA compile features - done",
        "-- Found Python3: /usr/bin/python3 (found version \"3.11.8\")",
        "-- Found Torch: /opt/conda/lib/python3.11/site-packages/torch/lib/libtorch.so",
        "-- Found CUDA: /usr/local/cuda (found version \"12.1\")",
        "-- Found CUDAToolkit: /usr/local/cuda/include (found version \"12.1.105\")",
        "-- Found OpenMP_C: -fopenmp (found version \"4.5\")",
        "-- Found OpenMP_CXX: -fopenmp (found version \"4.5\")",
        "-- Found OpenMP: TRUE (found version \"4.5\")",
        "-- Found Threads: TRUE",
        "-- Found ZLIB: /usr/lib/x86_64-linux-gnu/libz.so (found version \"1.2.11\")",
        "-- Found OpenSSL: /usr/lib/x86_64-linux-gnu/libcrypto.so (found version \"3.0.2\")",
        "-- Looking for pthread.h",
        "-- Looking for pthread.h - found",
        "-- Looking for stdint.h",
        "-- Looking for stdint.h - found",
        "-- Looking for unistd.h",
        "-- Looking for unistd.h - found",
        "-- Looking for dlfcn.h",
        "-- Looking for dlfcn.h - found",
        "-- Performing Test CMAKE_HAVE_LIBC_PTHREAD",
        "-- Performing Test CMAKE_HAVE_LIBC_PTHREAD - Success",
        "-- Performing Test HAS_CXX17_FLAG",
        "-- Performing Test HAS_CXX17_FLAG - Success",
    ];
    assert_eq!(checks.len(), 40);
    for line in checks {
        let _ = writeln!(raw, "{line}");
    }
    raw.push_str("-- Could NOT find NCCL (missing: NCCL_LIBRARIES NCCL_INCLUDE_DIRS)\n");
    raw.push_str("CMake Error at CMakeLists.txt:94 (find_package):\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected >= 0.80 compression on 40-line CMake configure log, got {:.4} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("-- Could NOT find NCCL (missing: NCCL_LIBRARIES NCCL_INCLUDE_DIRS)")
    );
    assert!(
        chunk
            .compacted_text
            .contains("CMake Error at CMakeLists.txt:94 (find_package):")
    );
    Ok(())
}

#[test]
fn protects_could_not_find_lines_even_without_fatal_context_or_cmake_error()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });
    let mut raw = String::new();
    for idx in 1..=10 {
        let _ = writeln!(raw, "-- Found Package{idx}: /usr/lib/libpkg{idx}.so");
    }
    raw.push_str("-- Could NOT find NCCL (missing: NCCL_LIBRARIES)\n");
    raw.push_str("-- Could NOT find NCCL (missing: NCCL_LIBRARIES)\n");
    raw.push_str("-- Could NOT find NCCL (missing: NCCL_LIBRARIES)\n");
    raw.push_str("-- Performing Test HAS_AVX512 - Failed\n");
    raw.push_str("-- Looking for custom_missing.h - not found\n");
    for idx in 11..=20 {
        let _ = writeln!(raw, "-- Looking for header_{idx}.h - found");
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("-- Could NOT find NCCL (missing: NCCL_LIBRARIES)")
    );
    assert!(
        chunk
            .compacted_text
            .contains("-- Performing Test HAS_AVX512 - Failed")
    );
    assert!(
        chunk
            .compacted_text
            .contains("-- Looking for custom_missing.h - not found")
    );
    Ok(())
}
