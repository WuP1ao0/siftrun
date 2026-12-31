use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_v20a_nccl_xla_tf_and_wandb_startup_chatter_above_80pct_preserving_alerts_and_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let nccl_msgs = [
        "Bootstrap : Using eth0:10.0.0.1<0>",
        "NET/Plugin : No plugin found (libnccl-net.so), using internal implementation",
        "NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB [RO]; OOB eth0:10.0.0.1<0>",
        "Using network IB",
        "comm 0x55a1 rank 0 nranks 8 cudaDev 0 nvmlDev 0 busId 10000 commId 0x9ab1 - Init START",
        "Setting affinity for GPU 0 to ffff,0000ffff",
        "Channel 00/16 : 0 1 2 3 4 5 6 7",
        "Trees [0] 1/-1/-1->0->-1 [1] 1/-1/-1->0->-1",
        "Connected all rings",
        "Connected all trees",
        "threadThresholds 8/8/64 | 64/8/64 | 512 | 512",
        "512 coll channels, 512 p2p channels, 32 p2p channels per peer",
        "comm 0x55a1 rank 0 nranks 8 cudaDev 0 busId 10000 - Init COMPLETE",
    ];
    let tf_msgs = [
        "2026-04-12 14:22:11.101234: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on.",
        "2026-04-12 14:22:11.124567: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized with AVX2",
        "2026-04-12 14:22:11.201111: I external/local_xla/xla/stream_executor/cuda/cuda_executor.cc:901] successful NUMA node read from SysFS had negative value (-1)",
        "2026-04-12 14:22:11.234567: I external/local_xla/xla/service/service.cc:168] XLA service 0x7f8a1234 initialized for platform CUDA",
        "2026-04-12 14:22:11.312345: I external/local_xla/xla/service/service.cc:176]   StreamExecutor device (0): NVIDIA A100-SXM4-80GB",
        "2026-04-12 14:22:11.356789: I tensorflow/compiler/mlir/mlir_graph_optimization_pass.cc:388] MLIR V1 optimization pass is not enabled",
        "I0412 14:22:11.400000 12345 pjrt_client.cc:112] TfrtGpuClient created with 8 devices",
        "I0412 14:22:11.410000 12345 xla_bridge.py:867] Unable to initialize backend 'rocm': NOT_FOUND",
        "I0412 14:22:11.420000 12345 xla_bridge.py:867] Unable to initialize backend 'tpu': INTERNAL",
    ];
    let wandb_msgs = [
        "wandb: Currently logged in as: researcher (ml-lab). Use `wandb login --relogin` to force relogin",
        "wandb: Tracking run with wandb version 0.17.5",
        "wandb: Run data is saved locally in /workspace/wandb/run-20260412_142211-abc123",
        "wandb: Run `wandb offline` to turn off syncing.",
        "wandb: Syncing run exp-llama3-lora-seed42",
        "wandb: View project at https://wandb.ai/ml-lab/paper-repro",
        "wandb: View run at https://wandb.ai/ml-lab/paper-repro/runs/abc123",
        "wandb: Waiting for W&B process to finish... (success).",
        "wandb: Synced 5 W&B file(s), 0 media file(s), 0 artifact file(s) and 0 other file(s)",
        "wandb: Find logs at: ./wandb/run-20260412_142211-abc123/logs",
    ];

    let mut raw = String::new();
    for (idx, msg) in nccl_msgs.iter().enumerate() {
        let _ = writeln!(raw, "gpu01:12345:12345 [{}] NCCL INFO {msg}", idx % 8);
    }
    for msg in tf_msgs {
        let _ = writeln!(raw, "{msg}");
    }
    for msg in wandb_msgs {
        let _ = writeln!(raw, "{msg}");
    }
    raw.push_str("wandb: Run summary:\n");
    raw.push_str("wandb: val/acc 0.9185\n");
    raw.push_str("gpu01:12345:12345 [0] NCCL WARN Cuda failure 'out of memory'\n");
    raw.push_str(
        "gpu01:12345:12345 [0] NCCL ERROR remote process exited or there was a network error\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected v20a compression_ratio >= 0.80, got {:.6} ({} -> {})",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("gpu01:12345:12345 [0] NCCL WARN Cuda failure 'out of memory'")
    );
    assert!(chunk.compacted_text.contains(
        "gpu01:12345:12345 [0] NCCL ERROR remote process exited or there was a network error"
    ));
    assert!(chunk.compacted_text.contains("wandb: Run summary:"));
    assert!(chunk.compacted_text.contains("wandb: val/acc 0.9185"));

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc")
        .ok_or("missing val/acc metric from wandb Run summary")?;
    assert!(approx_eq(
        val_acc.value_f64.ok_or("finite val/acc")?,
        0.9185,
        1e-6
    ));
    Ok(())
}

#[test]
fn preserves_tf_errors_abseil_check_failed_and_wandb_errors_without_folding()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });
    let mut raw = String::new();
    for idx in 0..6 {
        let _ = writeln!(
            raw,
            "2026-04-12 14:22:11.{idx:06}: I tensorflow/core/util/port.cc:153] startup step {idx}"
        );
    }
    raw.push_str(
        "2026-04-12 14:22:12.000001: E tensorflow/core/common_runtime/gpu/gpu_device.cc:198] CUDA init error\n",
    );
    raw.push_str(
        "F0101 12:00:00.000000 12345 pjrt_client.cc:412] Check failed: device_count > 0\n",
    );
    raw.push_str("wandb: ERROR Unable to upload checkpoint metadata\n");
    for idx in 0..6 {
        let _ = writeln!(raw, "wandb: Syncing run exp-seed-{idx}");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains(
        "2026-04-12 14:22:12.000001: E tensorflow/core/common_runtime/gpu/gpu_device.cc:198] CUDA init error"
    ));
    assert!(chunk.compacted_text.contains(
        "F0101 12:00:00.000000 12345 pjrt_client.cc:412] Check failed: device_count > 0"
    ));
    assert!(
        chunk
            .compacted_text
            .contains("wandb: ERROR Unable to upload checkpoint metadata")
    );
    Ok(())
}

#[test]
fn extracts_optuna_trial_and_best_values_without_hyperparameter_dict_hijack()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "[I 2026-12-31 12:00:00,123] Trial 14 finished with value: 0.9142 and parameters: {'lr': 0.001, 'wd': 0.01}. Best is trial 12 with value: 0.9275.\n",
        "[I 2026-12-31 12:00:01,456] Trial 15 finished with value: -1.25e-3 and parameters: {'dropout': 0.2, 'layers': 6}. Best is trial 15 with value: -1.25e-3.\n",
        "Trial 16 finished with value: 0.885 and parameters: {'batch_size': 32}.\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    assert_eq!(chunk.extracted_metrics.len(), 5);
    for forbidden in ["lr", "wd", "dropout", "layers", "batch_size"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected hyperparameter hijack metric: {forbidden}"
        );
    }

    let t14_val = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trial_value" && m.step == Some(14))
        .ok_or("missing trial 14 trial_value")?;
    assert!(approx_eq(
        t14_val.value_f64.ok_or("finite t14 trial_value")?,
        0.9142,
        1e-6
    ));

    let t14_best = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "best_value" && m.step == Some(14))
        .ok_or("missing trial 14 best_value")?;
    assert!(approx_eq(
        t14_best.value_f64.ok_or("finite t14 best_value")?,
        0.9275,
        1e-6
    ));

    let t15_val = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trial_value" && m.step == Some(15))
        .ok_or("missing trial 15 trial_value")?;
    assert!(approx_eq(
        t15_val.value_f64.ok_or("finite t15 trial_value")?,
        -1.25e-3,
        1e-9
    ));

    let t15_best = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "best_value" && m.step == Some(15))
        .ok_or("missing trial 15 best_value")?;
    assert!(approx_eq(
        t15_best.value_f64.ok_or("finite t15 best_value")?,
        -1.25e-3,
        1e-9
    ));

    let t16_val = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trial_value" && m.step == Some(16))
        .ok_or("missing trial 16 trial_value")?;
    assert!(approx_eq(
        t16_val.value_f64.ok_or("finite t16 trial_value")?,
        0.885,
        1e-6
    ));
    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "best_value" && m.step == Some(16))
    );
    Ok(())
}

#[test]
fn rejects_pid_zero_killed_and_aborted_prose_while_detecting_real_shell_signals() {
    let processor = DeterministicLogProcessor::new();

    for benign in [
        "0 aborted tasks and 0 killed workers\n",
        "0 killed processes, 0 aborted jobs\n",
        "bash: 0 killed\n",
        "bash: 000 killed\n",
        "bash: worker1 killed\n",
        "sh: 0 aborted\n",
        "task 0: 0 killed\n",
    ] {
        let chunk = processor.process_chunk(LogStream::Stdout, benign.as_bytes());
        assert!(
            !chunk.has_fatal_trace,
            "unexpected fatal false positive for benign line: {benign:?}"
        );
    }

    for fatal in [
        "run_train.sh: line 42: 18492 Killed   python train.py\n",
        "bash: pid=4512 Aborted\n",
        "pid=4512 Aborted\n",
        "task: 18492 Killed\n",
        "Out of memory: Killed process 12345 (python)\n",
    ] {
        let chunk = processor.process_chunk(LogStream::Stderr, fatal.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "missed real fatal signal line: {fatal:?}"
        );
    }
}
