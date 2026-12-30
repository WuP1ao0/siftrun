use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_namespaced_metrics_across_kv_jsonl_and_tables_with_special_floats()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "[rank0]: [2026-12-30 11:00:01,100] [INFO] Epoch 1/3 | Step 100 | train/loss: 1.4235 | val/acc@1: 72.40% | eval/top@5: 91.25% | eval/top5@k=0.88 | lr: 3e-4\n",
        "[rank0]: Epoch 2/3 | Step 250 | train/loss: NaN | val/ppl=inf | val/margin=-inf\n",
        "{\"step\": 300, \"epoch\": 3, \"train/loss\": 0.512, \"val/acc@1\": \"84.50%\", \"eval/top@5\": \"NaN\", \"SeqNum\": 42, \"queue\": 4, \"e\": 1}\n",
        "| step | epoch | train/loss | val/acc@1 | eval/top@5 |\n",
        "| --- | --- | --- | --- | --- |\n",
        "| 400 | 4 | 0.312 | 88.20% | 96.4% |\n",
        "| 450 | 4 | NaN | inf | -inf |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let kv_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing kv train/loss")?;
    assert!(approx_eq(kv_loss.value_f64.ok_or("finite")?, 1.4235, 1e-6));
    assert!(!kv_loss.is_anomaly);

    let kv_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing kv val/acc@1")?;
    assert_eq!(kv_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(kv_acc.value_f64.ok_or("finite")?, 72.4, 1e-6));

    let kv_top5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/top@5" && m.step == Some(100))
        .ok_or("missing kv eval/top@5")?;
    assert_eq!(kv_top5.unit.as_deref(), Some("%"));
    assert!(approx_eq(kv_top5.value_f64.ok_or("finite")?, 91.25, 1e-6));

    let kv_top5k = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/top5@k" && m.step == Some(100))
        .ok_or("missing kv eval/top5@k")?;
    assert!(approx_eq(kv_top5k.value_f64.ok_or("finite")?, 0.88, 1e-6));

    let kv_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(250) && m.epoch == Some(2))
        .ok_or("missing kv NaN train/loss")?;
    assert_eq!(kv_nan.value_f64, None);
    assert_eq!(kv_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(kv_nan.is_anomaly);

    let kv_inf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/ppl" && m.step == Some(250))
        .ok_or("missing kv inf val/ppl")?;
    assert_eq!(kv_inf.special_value, Some(MetricSpecialValue::PosInf));
    assert!(kv_inf.is_anomaly);

    let kv_ninf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/margin" && m.step == Some(250))
        .ok_or("missing kv -inf val/margin")?;
    assert_eq!(kv_ninf.special_value, Some(MetricSpecialValue::NegInf));
    assert!(kv_ninf.is_anomaly);

    let json_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(300) && m.epoch == Some(3))
        .ok_or("missing json train/loss")?;
    assert!(approx_eq(json_loss.value_f64.ok_or("finite")?, 0.512, 1e-6));

    let json_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(300))
        .ok_or("missing json val/acc@1")?;
    assert_eq!(json_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(json_acc.value_f64.ok_or("finite")?, 84.5, 1e-6));

    let json_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/top@5" && m.step == Some(300))
        .ok_or("missing json eval/top@5 NaN")?;
    assert_eq!(json_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(json_nan.is_anomaly);

    let tbl_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(400) && m.epoch == Some(4))
        .ok_or("missing table val/acc@1")?;
    assert_eq!(tbl_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(tbl_acc.value_f64.ok_or("finite")?, 88.2, 1e-6));

    let tbl_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train/loss" && m.step == Some(450) && m.epoch == Some(4))
        .ok_or("missing table NaN train/loss")?;
    assert_eq!(tbl_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(tbl_nan.is_anomaly);

    let tbl_inf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc@1" && m.step == Some(450))
        .ok_or("missing table inf val/acc@1")?;
    assert_eq!(tbl_inf.special_value, Some(MetricSpecialValue::PosInf));
    assert!(tbl_inf.is_anomaly);

    let tbl_ninf = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval/top@5" && m.step == Some(450))
        .ok_or("missing table -inf eval/top@5")?;
    assert_eq!(tbl_ninf.special_value, Some(MetricSpecialValue::NegInf));
    assert!(tbl_ninf.is_anomaly);

    for forbidden in ["seqnum", "queue", "e"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected forbidden metric {forbidden}"
        );
    }
    assert_eq!(chunk.extracted_metrics.len(), 17);
    Ok(())
}

#[test]
fn rejects_system_debug_noise_urls_file_paths_and_ssh_targets() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "INFO Downloading https://huggingface.co:443/org/repo and http://127.0.0.1:8080/api\n",
        "INFO Source /workspace/models/train.py:214 and crates/train/src/main.rs:91:5:\n",
        "INFO SSH target alice@example.com:443 and root@gpu-node-07:29500\n",
        "[rank0]: prefetch batch 10 took 1.2ms queue=4 SeqNum=42 StepId=984122.0 e=1 rank=0 local_rank=0 world_size=8 gpu=0 node=7 jobid=984122 slurm_job_id=984122 slurm_procid=0 fd=12 errno=11 exitcode=-9\n",
        "Epoch 1/3 | Step 100 | ok\n",
        "Epoch 1/3 | Step 100 | train/loss: 0.742\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.extracted_metrics.len(), 1);
    let loss = chunk
        .extracted_metrics
        .first()
        .ok_or("expected train/loss")?;
    assert_eq!(loss.name, "train/loss");
    assert_eq!(loss.step, Some(100));
    assert_eq!(loss.epoch, Some(1));
    assert!(approx_eq(loss.value_f64.ok_or("finite")?, 0.742, 1e-6));
    Ok(())
}

#[test]
fn matches_shadow_ood_ddp_log_with_zero_forbidden_fps_and_preserves_all_fatal_signals()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut stdout_raw = String::new();
    for i in 0..400 {
        let _ = write!(
            stdout_raw,
            "\x1b[32mEpoch 0: {}%|{:20}| {i}/400 [00:01<00:01, train_loss_step=1.{:03}]\x1b[0m\r",
            i / 4,
            "#".repeat(i % 20),
            400 - i
        );
    }
    stdout_raw.push('\n');
    stdout_raw.push_str(
        "[rank0]: [2026-12-30 11:00:01,100] [INFO] Epoch 1/3 | Step 100 | train/loss: 1.4235 | val/acc@1: 72.40% | lr: 3e-4\n",
    );
    stdout_raw
        .push_str("{'loss': 0.9124, 'grad_norm': 1.25, 'learning_rate': 2.5e-05, 'epoch': 1.5}\n");
    stdout_raw.push_str(
        "{'eval_loss': 0.8412, 'eval_f1': 0.8834, 'eval_accuracy': 0.912, 'epoch': 2.0}\n",
    );
    stdout_raw.push_str("[rank0]: Epoch 2/3 | Step 250 | train/loss: NaN | grad_norm: inf\n");
    stdout_raw
        .push_str("{\"step\": 300, \"epoch\": 3, \"eval_bleu\": 34.72, \"eval_ppl\": 12.85}\n");
    for step in 0..3000 {
        let _ = writeln!(
            stdout_raw,
            "[rank0]: prefetch batch {step} took 1.2ms queue=4"
        );
    }

    let stdout_chunk = processor.process_chunk(LogStream::Stdout, stdout_raw.as_bytes());
    let stdout_stats = CompressionStats::from_totals(
        stdout_chunk.raw_bytes as u64,
        stdout_chunk.compacted_bytes as u64,
        stdout_chunk.has_fatal_trace,
    );
    assert!(!stdout_chunk.has_fatal_trace);
    assert!(stdout_stats.compression_ratio >= 0.95);

    let mut stderr_raw = Vec::new();
    stderr_raw.extend_from_slice(b"raw binary header \xff\xfe\xfd end\n");
    stderr_raw.extend_from_slice(
        b"[rank0]:[E ProcessGroupNCCL.cpp:1289] [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=42, OpType=ALLREDUCE) ran for 1800000 milliseconds\n",
    );
    stderr_raw.extend_from_slice(
        b"slurmstepd: error: *** JOB 984122 ON gpu-node-07 CANCELLED AT 2026-12-30T11:10:00 DUE TO TIME LIMIT ***\n",
    );
    stderr_raw.extend_from_slice(
        b"slurmstepd: error: Detected 1 oom_kill event in StepId=984122.0. Some of the step tasks have been OOM Killed.\n",
    );
    stderr_raw.extend_from_slice(b"RuntimeError: NCCL communicator was aborted on rank 0.\n");

    let stderr_chunk = processor.process_chunk(LogStream::Stderr, &stderr_raw);
    assert!(stderr_chunk.has_fatal_trace);
    assert!(stderr_chunk.extracted_metrics.is_empty());
    assert!(
        stderr_chunk
            .compacted_text
            .contains("Watchdog caught collective operation timeout")
    );
    assert!(stderr_chunk.compacted_text.contains("DUE TO TIME LIMIT"));
    assert!(stderr_chunk.compacted_text.contains("oom_kill"));
    assert!(
        stderr_chunk
            .compacted_text
            .contains("RuntimeError: NCCL communicator")
    );

    let all_metrics = &stdout_chunk.extracted_metrics;
    assert_eq!(all_metrics.len(), 13);
    let forbidden = [
        "e",
        "seqnum",
        "stepid",
        "queue",
        "pid",
        "rank",
        "world_size",
        "job",
        "jobid",
    ];
    for name in forbidden {
        assert!(
            !all_metrics.iter().any(|m| m.name == name),
            "forbidden FP metric found: {name}"
        );
    }

    assert!(all_metrics.iter().any(|m| {
        m.name == "train/loss"
            && m.step == Some(100)
            && m.epoch == Some(1)
            && m.value_f64.is_some_and(|v| approx_eq(v, 1.4235, 1e-6))
    }));
    assert!(all_metrics.iter().any(|m| {
        m.name == "val/acc@1"
            && m.step == Some(100)
            && m.epoch == Some(1)
            && m.value_f64.is_some_and(|v| approx_eq(v, 72.4, 1e-6))
    }));
    assert!(all_metrics.iter().any(|m| {
        m.name == "train/loss"
            && m.step == Some(250)
            && m.epoch == Some(2)
            && m.special_value == Some(MetricSpecialValue::Nan)
            && m.is_anomaly
    }));
    assert!(all_metrics.iter().any(|m| {
        m.name == "grad_norm"
            && m.step == Some(250)
            && m.epoch == Some(2)
            && m.special_value == Some(MetricSpecialValue::PosInf)
            && m.is_anomaly
    }));

    let chunk_split_raw = concat!(
        "ueue=4\n",
        "Epoch 0: 42%|########            | 168/400 [00:01<00:01, train_loss_step=1.232]\n",
        "Epoch 1/3: 100%|██████████| 100/100 [00:10<00:00, 10.0it/s, loss=0.412]\n"
    );
    let split_chunk = processor.process_chunk(LogStream::Stdout, chunk_split_raw.as_bytes());
    assert_eq!(split_chunk.extracted_metrics.len(), 1);
    let settled = split_chunk
        .extracted_metrics
        .first()
        .ok_or("expected settled 100% progress bar loss")?;
    assert_eq!(settled.name, "loss");
    assert!(approx_eq(settled.value_f64.ok_or("finite")?, 0.412, 1e-6));
    Ok(())
}

#[test]
fn detects_nccl_slurm_oom_and_torchrun_child_failed_diagnostics_and_protects_context()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for idx in 1..=1200 {
        let _ = writeln!(raw, "[rank0] step heartbeat {idx}/1200 ok");
    }
    raw.push_str("context line before nccl failure\n");
    raw.push_str(
        "[rank0]:[E ProcessGroupNCCL.cpp:1289] Watchdog caught collective operation timeout\n",
    );
    raw.push_str("context line after nccl failure\n");
    for idx in 1..=600 {
        let _ = writeln!(raw, "[rank1] cleanup wait tick {idx}/600");
    }
    raw.push_str("torch.distributed.elastic.multiprocessing.errors.ChildFailedError:\n");
    raw.push_str("============================================================\n");
    raw.push_str("train.py FAILED\n");
    raw.push_str("  rank      : 0 (local_rank: 0)\n");
    raw.push_str("  exitcode  : -9 (pid: 41234)\n");
    raw.push_str("  traceback : Signal 9 (SIGKILL) received by PID 41234\n");

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.90,
        "expected >= 0.90 compaction ratio, got {}",
        stats.compression_ratio
    );
    assert!(
        chunk
            .compacted_text
            .contains("context line before nccl failure")
    );
    assert!(
        chunk
            .compacted_text
            .contains("Watchdog caught collective operation timeout")
    );
    assert!(
        chunk
            .compacted_text
            .contains("context line after nccl failure")
    );
    assert!(chunk.compacted_text.contains("ChildFailedError:"));
    assert!(chunk.compacted_text.contains("SIGKILL"));
    assert!(chunk.extracted_metrics.is_empty());

    let fatal_samples = [
        "kernel: python invoked oom-killer: gfp_mask=0x140cca",
        "Killed",
        "bash: line 1: 41234 Killed                  python train.py",
        "srun: error: gpu-node-07: task 0: Out Of Memory",
        "slurmstepd: error: *** JOB 984122 CANCELLED AT 2026-12-30T11:10:00 DUE TO TIME LIMIT ***",
        "Process terminated with SIGSEGV",
        "Bus error (core dumped)",
        "ERROR torch.distributed.elastic.multiprocessing.api: failed (exitcode: -9) local_rank: 0 (pid: 41234)",
    ];
    for sample in fatal_samples {
        let res = processor.process_chunk(LogStream::Stderr, sample.as_bytes());
        assert!(
            res.has_fatal_trace,
            "expected has_fatal_trace=true for sample: {sample}"
        );
    }

    let benign_samples = [
        "2026-12-30 11:00:00 INFO Using NCCL backend version 2.20.5",
        "2026-12-30 11:00:01 INFO torch.distributed.elastic.agent.server.api: Starting worker group",
        "2026-12-30 11:00:02 INFO Epoch 1/3 | Step 10 | train/loss: 1.25",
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
