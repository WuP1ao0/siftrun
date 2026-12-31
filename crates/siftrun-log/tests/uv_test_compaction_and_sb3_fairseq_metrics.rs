use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_v12a_uv_wheel_pytest_and_cargo_test_chatter_above_85_percent()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let pkgs = [
        "torch==2.4.0",
        "transformers==4.44.2",
        "accelerate==0.33.0",
        "datasets==2.21.0",
        "einops==0.8.0",
        "timm==1.0.8",
        "safetensors==0.4.4",
        "tokenizers==0.19.1",
        "hydra-core==1.3.2",
        "omegaconf==2.3.0",
        "scipy==1.14.1",
        "scikit-learn==1.5.1",
        "numpy==1.26.4",
        "pandas==2.2.2",
        "pyyaml==6.0.2",
        "tqdm==4.66.5",
        "wandb==0.17.7",
        "peft==0.12.0",
        "bitsandbytes==0.43.3",
        "triton==3.0.0",
        "ninja==1.11.1",
        "packaging==24.1",
        "filelock==3.15.4",
        "fsspec==2024.6.1",
        "huggingface-hub==0.24.6",
        "pillow==10.4.0",
        "protobuf==5.27.3",
        "regex==2024.7.24",
    ];
    let wheels = [
        "flash-attn",
        "causal-conv1d",
        "mamba-ssm",
        "apex",
        "xformers",
        "deepspeed",
        "fused-dense",
        "rotary-emb",
    ];
    let pytest_cases = [
        "tests/test_attention.py::test_flash_forward",
        "tests/test_attention.py::test_causal_mask",
        "tests/test_norm.py::test_rms_norm_bf16",
        "tests/test_norm.py::test_layer_norm_grad",
        "tests/test_mlp.py::test_swiglu_parity",
        "tests/test_mlp.py::test_gated_projection",
        "tests/test_tokenizer.py::test_special_tokens",
        "tests/test_tokenizer.py::test_batch_padding",
        "tests/test_dataset.py::test_pack_sequences",
        "tests/test_dataset.py::test_shard_resume",
        "tests/test_optim.py::test_adamw_fused",
        "tests/test_optim.py::test_cosine_warmup",
        "tests/test_sched.py::test_linear_decay",
        "tests/test_ckpt.py::test_safetensors_roundtrip",
        "tests/test_ckpt.py::test_ema_weights",
        "tests/test_eval.py::test_perplexity_mask",
        "tests/test_eval.py::test_rouge_score",
        "tests/test_eval.py::test_bleu_corpus",
        "tests/test_quant.py::test_int8_linear",
        "tests/test_quant.py::test_nf4_dequant",
        "tests/test_lora.py::test_merge_adapters",
        "tests/test_lora.py::test_rank_scaling",
        "tests/test_fsdp.py::test_param_shard",
        "tests/test_fsdp.py::test_grad_clip",
        "tests/test_rope.py::test_ntk_scaling",
        "tests/test_rope.py::test_yarn_interp",
    ];
    let rust_tests = [
        "attention::tests::flash_kernel_parity",
        "norm::tests::rms_eps_stability",
        "mlp::tests::swiglu_shape_check",
        "rope::tests::cos_sin_cache_bounds",
        "kv_cache::tests::paged_eviction_order",
        "sampler::tests::top_p_nucleus_cut",
        "tokenizer::tests::bpe_merge_ranks",
        "quant::tests::q4_k_dequant_accuracy",
        "loader::tests::mmap_header_align",
        "scheduler::tests::continuous_batch_prefill",
        "metrics::tests::f1_zero_division_guard",
        "checkpoint::tests::atomic_rename_guard",
    ];

    let mut raw = String::new();
    for pkg in pkgs {
        let _ = writeln!(raw, " + {pkg}");
    }
    for wheel in wheels {
        let _ = writeln!(
            raw,
            "  Building wheel for {wheel} (pyproject.toml): started"
        );
        let _ = writeln!(
            raw,
            "  Building wheel for {wheel} (pyproject.toml): finished with status 'done'"
        );
        let _ = writeln!(
            raw,
            "  Created wheel for {wheel}: filename={wheel}-1.0.0-cp311-linux_x86_64.whl size=42012"
        );
        let _ = writeln!(
            raw,
            "  Stored in directory: /root/.cache/pip/wheels/ab/cd/ef/{wheel}"
        );
    }
    for (idx, tc) in pytest_cases.iter().enumerate() {
        let pct = ((idx + 1) * 100) / (pytest_cases.len() + 1);
        let _ = writeln!(raw, "{tc} PASSED [{pct:3}%]");
    }
    for rt in rust_tests {
        let _ = writeln!(raw, "test {rt} ... ok");
    }
    raw.push_str("FAILED tests/test_rope.py::test_rotary_emb - assert 0.42 == 0.85\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.85,
        "expected >= 0.85 compression on v12a chatter, got {} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("FAILED tests/test_rope.py::test_rotary_emb - assert 0.42 == 0.85")
    );
    Ok(())
}

#[test]
fn preserves_unified_diffs_pytest_assertions_and_cargo_test_failures() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "+ def compute_logits(x):\n",
        "-     return x * scale_old\n",
        "+     return x * scale_new\n",
        "- assert prev == expected\n",
        "+ assert curr == expected\n",
        "E       assert 0.421 == 0.85\n",
        "test attention::tests::flash_kernel_parity ... FAILED\n",
        "FAILED tests/test_rope.py::test_rotary_emb\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    for expected in [
        "+ def compute_logits(x):",
        "-     return x * scale_old",
        "+     return x * scale_new",
        "- assert prev == expected",
        "+ assert curr == expected",
        "E       assert 0.421 == 0.85",
        "test attention::tests::flash_kernel_parity ... FAILED",
        "FAILED tests/test_rope.py::test_rotary_emb",
    ] {
        assert!(
            chunk.compacted_text.contains(expected),
            "expected preserved line: {expected}"
        );
    }
    Ok(())
}

#[test]
fn extracts_100_percent_tqdm_postfix_without_epoch_pipe_kv_hijack() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 2:  50%|##########          | 1250/2500 [00:01<00:01, cur_loss=0.8749]\r",
        "Epoch 2: 100%|####################| 2500/2500 [00:02<00:00, val_acc=91.42%]\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.extracted_metrics.len(), 1);

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc")
        .ok_or("missing val_acc metric")?;
    assert_eq!(val_acc.epoch, Some(2));
    assert_eq!(val_acc.step, None);
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(val_acc.value_f64.ok_or("finite")?, 91.42, 1e-6));
    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "epoch_2" || m.name == "cur_loss")
    );
    Ok(())
}

#[test]
fn extracts_sb3_hierarchical_table_and_fairseq_pipe_space_metrics_together()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "---------------------------------\n",
        "| rollout/           |          |\n",
        "|    ep_len_mean     | 200      |\n",
        "|    ep_rew_mean     | 185.4    |\n",
        "| time/              |          |\n",
        "|    fps             | 412      |\n",
        "|    total_timesteps | 50000    |\n",
        "| train/             |          |\n",
        "|    approx_kl       | 0.0124   |\n",
        "|    loss            | 0.482    |\n",
        "|    value_loss      | 1.23     |\n",
        "---------------------------------\n",
        "| eval/              |          |\n",
        "|    mean_reward     | 210.5    |\n",
        "---------------------------------\n",
        "2026-01-01 12:00:00 | INFO | valid | epoch 003 | valid on 'valid' subset | loss 4.123 | nll_loss 3.851 | ppl 14.42 | bleu 34.81\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let sb3_expected = [
        ("rollout/ep_len_mean", 200.0),
        ("rollout/ep_rew_mean", 185.4),
        ("time/fps", 412.0),
        ("time/total_timesteps", 50000.0),
        ("train/approx_kl", 0.0124),
        ("train/loss", 0.482),
        ("train/value_loss", 1.23),
        ("eval/mean_reward", 210.5),
    ];
    for (name, val) in sb3_expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing SB3 metric: {name}"))?;
        assert_eq!(metric.epoch, None);
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }

    let fairseq_expected = [
        ("loss", 4.123),
        ("nll_loss", 3.851),
        ("ppl", 14.42),
        ("bleu", 34.81),
    ];
    for (name, val) in fairseq_expected {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing fairseq metric: {name}"))?;
        assert_eq!(metric.epoch, Some(3));
        assert_eq!(metric.step, None);
        assert!(approx_eq(metric.value_f64.ok_or("finite")?, val, 1e-6));
    }

    for forbidden in ["info", "valid", "rollout", "time", "train", "eval"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected FP metric: {forbidden}"
        );
    }

    assert_eq!(
        chunk.extracted_metrics.len(),
        sb3_expected.len() + fairseq_expected.len()
    );
    Ok(())
}

#[test]
fn handles_fairseq_training_coords_timestampless_lines_anomalies_and_negative_prose()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "2026-01-01 12:00:00 | INFO | train_inner | epoch 001 | num_updates 500 | loss 5.123 | lr 5e-4 | gnorm 1.25 | wps 12450.5 | ups 3.21 | bsz 128\n",
        "INFO | valid | epoch 004 | loss 3.21 | ppl NaN\n",
        "2026-01-01 12:00:05 | INFO | cluster | hosts 4 | gpus 32 | ports 8080\n",
        "alpha | beta 42 | gamma 99 | delta 100\n",
        "INFO | note | loss 2.50 | single uncoordinated prose line\n",
        "RuntimeError: boom | epoch 005 | loss 9.99 | ppl 88.8\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());

    let train_expected = [
        ("loss", 5.123),
        ("lr", 5e-4),
        ("gnorm", 1.25),
        ("wps", 12450.5),
        ("ups", 3.21),
        ("bsz", 128.0),
    ];
    for (name, val) in train_expected {
        let m = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name && m.epoch == Some(1) && m.step == Some(500))
            .ok_or_else(|| format!("missing fairseq train metric: {name}"))?;
        assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
    }

    let valid_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(4))
        .ok_or("missing timestampless fairseq loss")?;
    assert!(approx_eq(valid_loss.value_f64.ok_or("finite")?, 3.21, 1e-6));

    let valid_ppl = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "ppl" && m.epoch == Some(4))
        .ok_or("missing timestampless fairseq NaN ppl")?;
    assert_eq!(valid_ppl.special_value, Some(MetricSpecialValue::Nan));
    assert!(valid_ppl.is_anomaly);

    assert_eq!(chunk.extracted_metrics.len(), train_expected.len() + 2);
    Ok(())
}
