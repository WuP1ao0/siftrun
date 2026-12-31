use std::error::Error;
use std::time::{Duration, Instant};

use siftrun_core::{LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_coco_yolo_iou_range_metrics_without_095_corruption() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "mAP@0.5:0.95: 0.412\n",
        "AP@0.50:0.95 = 42.3\n",
        "mAP@0.50:0.95: 51.4%\n",
        "AR@0.5:0.95 = 0.628\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected: [(&str, f64, Option<&str>); 4] = [
        ("map@0.5:0.95", 0.412, None),
        ("ap@0.50:0.95", 42.3, None),
        ("map@0.50:0.95", 51.4, Some("%")),
        ("ar@0.5:0.95", 0.628, None),
    ];

    for (name, exp_val, exp_unit) in expected {
        let found = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing IoU range metric {name}"))?;
        assert!(
            approx_eq(found.value_f64.ok_or("finite")?, exp_val, 1e-6),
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

    for corrupted in ["map@0.5", "ap@0.50", "map@0.50", "ar@0.5"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == corrupted),
            "unexpected corrupted 0.95 metric key emitted: {corrupted}"
        );
    }
    assert_eq!(chunk.extracted_metrics.len(), 4);

    let multi_raw = concat!(
        "Epoch 10: mAP@0.5: 0.682, mAP@0.5:0.95: 0.412, AP@0.50:0.95 = 42.3, AR@0.5:0.95=0.628\n",
        "val/mAP@50:95: 0.519, mAP@0.5:0.95=0.415\n",
    );
    let multi_chunk = processor.process_chunk(LogStream::Stdout, multi_raw.as_bytes());
    assert!(!multi_chunk.has_fatal_trace);

    let multi_expected: [(&str, Option<i64>, f64); 6] = [
        ("map@0.5", Some(10), 0.682),
        ("map@0.5:0.95", Some(10), 0.412),
        ("ap@0.50:0.95", Some(10), 42.3),
        ("ar@0.5:0.95", Some(10), 0.628),
        ("val/map@50:95", None, 0.519),
        ("map@0.5:0.95", None, 0.415),
    ];
    for (name, exp_epoch, exp_val) in multi_expected {
        let found = multi_chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name && m.epoch == exp_epoch)
            .ok_or_else(|| format!("missing multi-kv metric {name} epoch {exp_epoch:?}"))?;
        assert!(approx_eq(found.value_f64.ok_or("finite")?, exp_val, 1e-6));
    }

    let antifp_raw = concat!(
        "12:34:56 INFO training started\n",
        "http://10.0.0.1:8080/api\n",
        "user@host:22\n",
        "root@10.0.0.1:22\n",
        "alice@node.cluster:8080\n",
        "foo:bar: 1.0\n",
        "map@0.5:0.95:0.05: 1.0\n",
        "a@0.5:0.95:foo\n",
    );
    let antifp_chunk = processor.process_chunk(LogStream::Stdout, antifp_raw.as_bytes());
    assert!(!antifp_chunk.has_fatal_trace);
    assert!(
        antifp_chunk.extracted_metrics.is_empty(),
        "expected zero anti-FP metrics, got {:?}",
        antifp_chunk.extracted_metrics
    );

    Ok(())
}

#[test]
fn suppresses_hf_trainer_startup_banner_while_preserving_real_and_peft_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "03/15/2026 12:00:00 - INFO - transformers.trainer - ***** Running training *****\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Num examples = 52,002\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Num Epochs = 3\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Instantaneous batch size per device = 4\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Total train batch size (w. parallel, distributed & accumulation) = 32\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Gradient Accumulation steps = 8\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Total optimization steps = 4,875\n",
        "03/15/2026 12:00:00 - INFO - transformers.trainer -   Number of trainable parameters = 6,815,744\n",
        "[INFO|trainer.py:2104] 2026-03-15 12:00:01,123 >>   Num examples = 52,002\n",
        "  Num examples = 52,002\n",
        "  Num Epochs = 3\n",
        "  Instantaneous batch size per device = 4\n",
        "  Total train batch size (w. parallel, distributed & accumulation) = 32\n",
        "  Gradient Accumulation steps = 8\n",
        "  Total optimization steps = 4,875\n",
        "  Number of trainable parameters = 6,815,744\n",
        "Num examples = 52,002, loss = 0.412\n",
        "{'eval_f1': 0.894, 'loss': 0.351}\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    for forbidden in [
        "examples",
        "steps",
        "parameters",
        "batch_size",
        "size",
        "num_examples",
        "num_epochs",
        "gradient_accumulation_steps",
        "total_optimization_steps",
        "trainable_parameters",
    ] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "HF Trainer startup banner leaked forbidden metric: {forbidden}"
        );
    }

    let kv_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.412, 1e-6)))
        .ok_or("missing real kv loss 0.412")?;
    assert_eq!(kv_loss.epoch, None);

    let eval_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval_f1")
        .ok_or("missing real eval_f1")?;
    assert!(approx_eq(eval_f1.value_f64.ok_or("finite")?, 0.894, 1e-6));
    assert_eq!(eval_f1.epoch, None);

    let dict_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.351, 1e-6)))
        .ok_or("missing real dict loss 0.351")?;
    assert_eq!(dict_loss.epoch, None);

    let peft_raw =
        "trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.0622\n";
    let peft_chunk = processor.process_chunk(LogStream::Stdout, peft_raw.as_bytes());
    assert!(!peft_chunk.has_fatal_trace);

    let trainable_params = peft_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trainable_params")
        .ok_or("missing PEFT trainable_params")?;
    assert!(approx_eq(
        trainable_params.value_f64.ok_or("finite")?,
        4_194_304.0,
        1e-6
    ));

    let all_params = peft_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "all_params")
        .ok_or("missing PEFT all_params")?;
    assert!(approx_eq(
        all_params.value_f64.ok_or("finite")?,
        6_742_609_920.0,
        1e-3
    ));

    let trainable_pct = peft_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trainable_pct")
        .ok_or("missing PEFT trainable_pct")?;
    assert!(approx_eq(
        trainable_pct.value_f64.ok_or("finite")?,
        0.0622,
        1e-9
    ));
    assert_eq!(trainable_pct.unit.as_deref(), Some("%"));

    Ok(())
}

#[test]
fn classifies_cycle_28_infra_and_runtime_fatals_without_false_positives()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let fatal_cases: [(&str, &str); 13] = [
        (
            "slurmstepd: error: *** JOB 98123 ON gpu-04 CANCELLED AT 2026-03-15T12:01:02 DUE TO PREEMPTION ***",
            "DUE TO PREEMPTION",
        ),
        (
            "JOB 98123 ON gpu-04 CANCELLED DUE TO PREEMPTION",
            "DUE TO PREEMPTION",
        ),
        (
            "srun: error: gpu-04: task 0: Exited DUE TO NODE FAILURE",
            "DUE TO NODE FAILURE",
        ),
        (
            "JOB 98123 TERMINATED DUE TO NODE FAILURE",
            "DUE TO NODE FAILURE",
        ),
        (
            "2026-03-15 12:01:02.123456 [E:onnxruntime:Default, cuda_call.cc:118 onnxruntime::CudaCall] CUDA failure 2: out of memory",
            "[E:onnxruntime:Default",
        ),
        (
            "[e:onnxruntime:Default, session.cc:42] invalid onnx graph",
            "[e:onnxruntime:Default",
        ),
        ("npm ERR! code E404", "npm ERR! code E404"),
        ("npm error code ERESOLVE", "npm error code ERESOLVE"),
        ("[rank0]: npm error: dependency tree conflict", "npm error:"),
        ("npm error! ERESOLVE", "npm error!"),
        ("npm error", "npm error"),
        (
            "wget: unable to resolve host address: Temporary failure in name resolution",
            "Temporary failure in name resolution",
        ),
        (
            "cp: cannot create regular file '/mnt/ro/ckpt.pt': Read-only file system",
            "Read-only file system",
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
            "expected has_fatal_trace=true for line: {fatal_line}"
        );
        assert!(
            chunk.compacted_text.contains(needle),
            "expected fatal needle '{needle}' preserved in compacted content for line: {fatal_line}"
        );
    }

    let benign_lines = concat!(
        "0 errors\n",
        "read-only mode enabled\n",
        "name resolution cached\n",
        "[I:onnxruntime:Default] session ready\n",
        "[W:onnxruntime:Default] falling back to CPUExecutionProvider\n",
        "preemption policy configured\n",
        "node failure monitor initialized\n",
        "npm error_count=0\n",
        "npm error_handler loaded\n",
        "INFO observed npm error telemetry 0\n",
    );
    let benign_chunk = processor.process_chunk(LogStream::Stdout, benign_lines.as_bytes());
    assert!(
        !benign_chunk.has_fatal_trace,
        "unexpected fatal classification on benign lines"
    );

    Ok(())
}

#[test]
fn cycle_28_parsers_remain_linear_on_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str(&"map@0.5:0.95:0.05: ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO [e:onnxruntime ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO due to ".repeat(2048));
    raw.push('\n');
    raw.push_str(&"INFO assertion ".repeat(2048));
    raw.push('\n');

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    assert!(!chunk.has_fatal_trace);
    assert!(chunk.extracted_metrics.is_empty());
    assert!(
        elapsed < Duration::from_secs(2),
        "adversarial Cycle 28 inputs took too long: {:?}",
        elapsed
    );

    Ok(())
}
