mod ansi;
mod compact;
mod diagnostic;
pub mod external_runs;
mod metrics;
pub mod missing_module;

use siftrun_core::{LogProcessor, LogStream, ProcessedLogChunk};

pub use crate::ansi::{collapse_carriage_returns, strip_ansi_sequences};
pub use crate::compact::CompactionConfig;
pub use crate::external_runs::{
    DefaultExternalRunReader, ExternalMetricSeries, ExternalRunFormat, ExternalRunParseResult,
    ExternalRunStatus, MAX_EXTERNAL_SERIES, MAX_HYPERPARAM_VALUE_BYTES, MAX_HYPERPARAMS,
    MAX_RECORD_BYTES, MAX_TFEVENTS_FILES, MAX_TOTAL_BYTES, MAX_WANDB_CONFIG_BYTES,
    MAX_WANDB_OUTPUT_LOG_TAIL_BYTES, MAX_WANDB_SUMMARY_BYTES, crc32c,
    external_run_parse_result_to_summary, masked_crc32c, parse_tfevents_bytes, read_tfevents_path,
    read_wandb_offline_dir,
};
pub use crate::metrics::extract_metrics;
pub use crate::missing_module::{
    MAX_MISSING_MODULE_FINDINGS, MissingModuleFinding, extract_missing_modules,
    is_python_stdlib_module, is_safe_pip_package_name, map_python_module_to_pypi,
};

pub const CRATE_NAME: &str = "siftrun-log";

#[derive(Debug, Clone, Default)]
pub struct DeterministicLogProcessor {
    config: CompactionConfig,
}

impl DeterministicLogProcessor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: CompactionConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &CompactionConfig {
        &self.config
    }
}

impl LogProcessor for DeterministicLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk {
        let raw_bytes = raw.len();
        let decoded = String::from_utf8_lossy(raw);
        let normalized_lines = ansi::split_and_normalize_lines(&decoded);
        let raw_line_count = normalized_lines.len();
        let extracted_metrics = metrics::extract_metrics_from_slices(&normalized_lines);
        let compacted = compact::compact_lines(&normalized_lines, &self.config);
        let compacted_bytes = compacted.text.len();

        ProcessedLogChunk {
            stream,
            compacted_text: compacted.text,
            raw_bytes,
            compacted_bytes,
            raw_line_count,
            compacted_line_count: compacted.line_count,
            has_fatal_trace: compacted.has_fatal_trace,
            extracted_metrics,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::fmt::Write as _;

    use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};

    use super::*;

    fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
        (actual - expected).abs() <= tol
    }

    #[test]
    fn strips_ansi_and_collapses_carriage_return_progress_bars() -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let raw = concat!(
            "\x1b]0;PyTorch Training\x07",
            "\x1b[36mEpoch 1/3:   0%|          | 0/100 [00:00<?, ?it/s]\x1b[0m\r",
            "\x1b[33mEpoch 1/3:  50%|█████     | 50/100 [00:05<00:05, 10.0it/s, loss=1.500]\x1b[0m\r",
            "\x1b[32mEpoch 1/3: 100%|██████████| 100/100 [00:10<00:00, 10.0it/s, loss=0.412, acc=89.5%]\x1b[0m\x1b[K\n",
            "\x1b]8;;https://example.com\x1b\\Epoch 3/3 completed\x1b]8;;\x1b\\\r\n"
        );

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert_eq!(chunk.stream, LogStream::Stdout);
        assert_eq!(chunk.raw_bytes, raw.len());
        assert_eq!(chunk.raw_line_count, 2);
        assert_eq!(chunk.compacted_line_count, 2);
        assert_eq!(chunk.compacted_bytes, chunk.compacted_text.len());
        assert!(!chunk.has_fatal_trace);
        assert!(!chunk.compacted_text.contains('\x1b'));
        assert!(!chunk.compacted_text.contains('\r'));
        assert!(!chunk.compacted_text.contains(" 0/100"));
        assert!(!chunk.compacted_text.contains("50/100"));
        assert!(chunk.compacted_text.contains("100/100"));
        assert!(chunk.compacted_text.contains("Epoch 3/3 completed"));
        assert_eq!(chunk.extracted_metrics.len(), 2);

        let loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss")
            .ok_or("expected loss metric from final settled progress bar")?;
        assert_eq!(loss.epoch, Some(1));
        assert!(approx_eq(loss.value_f64.ok_or("finite loss")?, 0.412, 1e-6));

        let acc = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "acc")
            .ok_or("expected acc metric from final settled progress bar")?;
        assert_eq!(acc.unit.as_deref(), Some("%"));
        assert!(approx_eq(acc.value_f64.ok_or("finite acc")?, 89.5, 1e-6));
        Ok(())
    }

    #[test]
    fn folds_repetitive_lines_above_70_percent_while_preserving_cuda_oom_traceback()
    -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let mut raw = String::new();
        for step in 1..=2000 {
            let loss = 2.5 - (step as f64) * 0.0005;
            let _ = writeln!(
                raw,
                "2026-12-30 10:00:{:02} INFO Epoch 1/3 | step={} | loss={:.4} acc=0.412 lr=1e-4",
                step % 60,
                step,
                loss
            );
        }
        raw.push_str("Traceback (most recent call last):\n");
        raw.push_str("  File \"/workspace/train.py\", line 214, in train_step\n");
        raw.push_str("    logits = model(batch)\n");
        raw.push_str("  File \"/workspace/model.py\", line 88, in forward\n");
        raw.push_str("    return self.attn(x)\n");
        raw.push_str(
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB\n",
        );

        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert_eq!(chunk.stream, LogStream::Stderr);
        assert_eq!(chunk.raw_bytes, raw.len());
        assert_eq!(chunk.raw_line_count, 2006);
        assert_eq!(chunk.compacted_bytes, chunk.compacted_text.len());
        assert!(chunk.has_fatal_trace);

        let stats = CompressionStats::from_totals(
            chunk.raw_bytes as u64,
            chunk.compacted_bytes as u64,
            chunk.has_fatal_trace,
        );
        assert!(
            stats.compression_ratio >= 0.70,
            "expected compression_ratio >= 0.70, got {}",
            stats.compression_ratio
        );
        assert!(chunk.compacted_text.contains("[repeated "));
        assert!(
            chunk
                .compacted_text
                .contains("Traceback (most recent call last):")
        );
        assert!(
            chunk
                .compacted_text
                .contains("File \"/workspace/train.py\", line 214, in train_step")
        );
        assert!(
            chunk
                .compacted_text
                .contains("File \"/workspace/model.py\", line 88, in forward")
        );
        assert!(chunk.compacted_text.contains(
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB"
        ));

        let step50_loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(50))
            .ok_or("expected step 50 loss metric before folding")?;
        assert_eq!(step50_loss.epoch, Some(1));
        assert!(approx_eq(
            step50_loss.value_f64.ok_or("finite step 50 loss")?,
            2.475,
            1e-6
        ));
        Ok(())
    }

    #[test]
    fn extracts_json_kv_and_table_metrics_within_tolerance() -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let raw = concat!(
            "{\"step\": 100, \"epoch\": 1, \"loss\": 0.42, \"acc\": 91.5, \"eval_f1\": 0.912}\n",
            "{\"step\": 120, \"metrics\": {\"train_loss\": 0.38, \"learning_rate\": 1.2e-4}}\n",
            "epoch=2 step=50 loss=0.412 acc: 89.5% lr=1.2e-4\n",
            "| epoch | train_loss | val_acc |\n",
            "| --- | --- | --- |\n",
            "| 3 | 0.251 | 92.4% |\n",
            "| 4 | 0.198 | 94.1% |\n"
        );

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert!(!chunk.has_fatal_trace);

        let m_json_loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(100))
            .ok_or("missing json loss")?;
        assert_eq!(m_json_loss.epoch, Some(1));
        assert!(approx_eq(
            m_json_loss.value_f64.ok_or("finite")?,
            0.42,
            1e-6
        ));

        let m_json_f1 = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "eval_f1" && m.step == Some(100))
            .ok_or("missing json eval_f1")?;
        assert!(approx_eq(m_json_f1.value_f64.ok_or("finite")?, 0.912, 1e-6));

        let m_nested_lr = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "learning_rate" && m.step == Some(120))
            .ok_or("missing nested json learning_rate")?;
        assert!(approx_eq(
            m_nested_lr.value_f64.ok_or("finite")?,
            1.2e-4,
            1e-9
        ));

        let m_kv_acc = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "acc" && m.step == Some(50) && m.epoch == Some(2))
            .ok_or("missing kv acc")?;
        assert_eq!(m_kv_acc.unit.as_deref(), Some("%"));
        assert!(approx_eq(m_kv_acc.value_f64.ok_or("finite")?, 89.5, 1e-6));

        let m_kv_lr = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "lr" && m.step == Some(50))
            .ok_or("missing kv lr")?;
        assert!(approx_eq(m_kv_lr.value_f64.ok_or("finite")?, 1.2e-4, 1e-9));

        let m_tbl_loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "train_loss" && m.epoch == Some(3))
            .ok_or("missing table train_loss epoch 3")?;
        assert_eq!(m_tbl_loss.step, None);
        assert!(approx_eq(
            m_tbl_loss.value_f64.ok_or("finite")?,
            0.251,
            1e-6
        ));

        let m_tbl_acc = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "val_acc" && m.epoch == Some(4))
            .ok_or("missing table val_acc epoch 4")?;
        assert_eq!(m_tbl_acc.unit.as_deref(), Some("%"));
        assert!(approx_eq(m_tbl_acc.value_f64.ok_or("finite")?, 94.1, 1e-6));

        assert_eq!(chunk.extracted_metrics.len(), 12);
        assert!(
            !chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == "step" || m.name == "epoch")
        );
        Ok(())
    }

    #[test]
    fn detects_nan_and_infinity_as_special_anomaly_metrics() -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let raw = concat!(
            "| step | epoch | loss | grad_norm | score |\n",
            "| --- | --- | --- | --- | --- |\n",
            "| 200 | 2 | NaN | inf | -Infinity |\n",
            "WARNING: NaN detected during backward pass\n",
            "{\"step\": 201, \"epoch\": 2, \"loss\": NaN, \"grad_norm\": +Infinity, \"delta\": -inf}\n",
            "step=202 epoch=2 loss=nan grad_norm=+inf margin=-inf\n"
        );

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert!(chunk.compacted_text.contains("NaN detected"));
        assert_eq!(chunk.extracted_metrics.len(), 9);

        let tbl_loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(200))
            .ok_or("missing table NaN loss")?;
        assert_eq!(tbl_loss.epoch, Some(2));
        assert_eq!(tbl_loss.value_f64, None);
        assert_eq!(tbl_loss.special_value, Some(MetricSpecialValue::Nan));
        assert!(tbl_loss.is_anomaly);

        let tbl_grad = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "grad_norm" && m.step == Some(200))
            .ok_or("missing table pos_inf grad_norm")?;
        assert_eq!(tbl_grad.value_f64, None);
        assert_eq!(tbl_grad.special_value, Some(MetricSpecialValue::PosInf));
        assert!(tbl_grad.is_anomaly);

        let tbl_score = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "score" && m.step == Some(200))
            .ok_or("missing table neg_inf score")?;
        assert_eq!(tbl_score.value_f64, None);
        assert_eq!(tbl_score.special_value, Some(MetricSpecialValue::NegInf));
        assert!(tbl_score.is_anomaly);

        let json_loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(201))
            .ok_or("missing json NaN loss")?;
        assert_eq!(json_loss.special_value, Some(MetricSpecialValue::Nan));
        assert!(json_loss.is_anomaly);

        let json_grad = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "grad_norm" && m.step == Some(201))
            .ok_or("missing json +Infinity grad_norm")?;
        assert_eq!(json_grad.special_value, Some(MetricSpecialValue::PosInf));
        assert!(json_grad.is_anomaly);

        let json_delta = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "delta" && m.step == Some(201))
            .ok_or("missing json -inf delta")?;
        assert_eq!(json_delta.special_value, Some(MetricSpecialValue::NegInf));
        assert!(json_delta.is_anomaly);

        let kv_margin = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "margin" && m.step == Some(202))
            .ok_or("missing kv -inf margin")?;
        assert_eq!(kv_margin.special_value, Some(MetricSpecialValue::NegInf));
        assert!(kv_margin.is_anomaly);
        Ok(())
    }

    #[test]
    fn handles_invalid_utf8_bytes_lossily_without_panicking() -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0xFF, 0xFE, 0x80, 0x81]);
        raw.extend_from_slice(b" \x1b[31mstep=10 loss=1.25\x1b[0m\n");
        raw.extend_from_slice(&[0xF0, 0x28, 0x8C, 0x28]);
        raw.extend_from_slice(b"\x1b[truncated");

        let chunk = processor.process_chunk(LogStream::Stderr, &raw);
        assert_eq!(chunk.raw_bytes, raw.len());
        assert_eq!(chunk.raw_line_count, 2);
        assert_eq!(chunk.compacted_bytes, chunk.compacted_text.len());
        assert!(chunk.compacted_text.contains('\u{FFFD}'));
        assert!(!chunk.compacted_text.contains('\x1b'));

        let loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(10))
            .ok_or("expected loss metric even with invalid utf8 prefix")?;
        assert!(approx_eq(loss.value_f64.ok_or("finite")?, 1.25, 1e-6));
        Ok(())
    }

    #[test]
    fn folds_interleaved_alternating_blocks_and_handles_empty_input() -> Result<(), Box<dyn Error>>
    {
        let processor = DeterministicLogProcessor::new();
        let empty = processor.process_chunk(LogStream::Stdout, b"");
        assert_eq!(empty.raw_bytes, 0);
        assert_eq!(empty.compacted_bytes, 0);
        assert_eq!(empty.raw_line_count, 0);
        assert_eq!(empty.compacted_line_count, 0);
        assert!(!empty.has_fatal_trace);
        assert!(empty.extracted_metrics.is_empty());

        let mut interleaved = String::new();
        for idx in 1..=300 {
            let _ = writeln!(
                interleaved,
                "[INFO] loader worker 0 fetched batch {idx}/300"
            );
            let _ = writeln!(
                interleaved,
                "[DEBUG] step={idx} forward=12.4ms backward=24.1ms loss={:.4}",
                1.0 / (idx as f64)
            );
        }
        interleaved.push_str("Epoch 3/3 completed\n");

        let chunk = processor.process_chunk(LogStream::Stdout, interleaved.as_bytes());
        let stats = CompressionStats::from_totals(
            chunk.raw_bytes as u64,
            chunk.compacted_bytes as u64,
            chunk.has_fatal_trace,
        );
        assert!(stats.compression_ratio >= 0.90);
        assert!(chunk.compacted_text.contains("Epoch 3/3 completed"));
        assert!(chunk.compacted_text.contains("[repeated "));
        assert!(!chunk.has_fatal_trace);
        assert_eq!(chunk.extracted_metrics.len(), 900);
        let loss_count = chunk
            .extracted_metrics
            .iter()
            .filter(|m| m.name == "loss" && m.unit.is_none())
            .count();
        let forward_count = chunk
            .extracted_metrics
            .iter()
            .filter(|m| {
                m.name == "forward"
                    && m.unit.as_deref() == Some("ms")
                    && m.value_f64.is_some_and(|v| approx_eq(v, 12.4, 1e-6))
            })
            .count();
        let backward_count = chunk
            .extracted_metrics
            .iter()
            .filter(|m| {
                m.name == "backward"
                    && m.unit.as_deref() == Some("ms")
                    && m.value_f64.is_some_and(|v| approx_eq(v, 24.1, 1e-6))
            })
            .count();
        assert_eq!(loss_count, 300);
        assert_eq!(forward_count, 300);
        assert_eq!(backward_count, 300);
        Ok(())
    }

    #[test]
    fn extracts_hf_trainer_python_dict_and_ignores_urls_and_file_line_colons()
    -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let raw = concat!(
            "INFO Downloading from https://huggingface.co:443/model\n",
            "  File \"/app/train.py:128\", pid=9981, rank=0, device=cuda:0\n",
            "{'loss': 0.512, 'grad_norm': 0.88, 'learning_rate': 5e-5, 'epoch': 1.0, 'step': 25}\n"
        );

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert_eq!(chunk.extracted_metrics.len(), 3);

        let loss = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "loss")
            .ok_or("missing python dict loss")?;
        assert_eq!(loss.step, Some(25));
        assert_eq!(loss.epoch, Some(1));
        assert!(approx_eq(loss.value_f64.ok_or("finite")?, 0.512, 1e-6));

        let lr = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == "learning_rate")
            .ok_or("missing python dict learning_rate")?;
        assert!(approx_eq(lr.value_f64.ok_or("finite")?, 5e-5, 1e-9));
        Ok(())
    }

    #[test]
    fn handles_two_megabyte_stress_log_with_high_compaction_and_preserves_rust_panic()
    -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let mut raw = String::with_capacity(2_200_000);
        for step in 1..=25_000 {
            let _ = writeln!(
                raw,
                "2026-12-30 12:00:{:02} INFO [worker-{}] step={} epoch=1 loss={:.4} throughput=42.5it/s",
                step % 60,
                step % 4,
                step,
                1.5 + (step % 100) as f64 * 0.001
            );
        }
        raw.push_str(
            "thread 'worker' panicked at crates/train/src/main.rs:91:5:\nindex out of bounds\n",
        );
        assert!(raw.len() >= 2_000_000);

        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(chunk.has_fatal_trace);
        assert!(chunk.compacted_text.contains("panicked at"));
        assert!(chunk.compacted_text.contains("index out of bounds"));

        let stats = CompressionStats::from_totals(
            chunk.raw_bytes as u64,
            chunk.compacted_bytes as u64,
            chunk.has_fatal_trace,
        );
        assert!(
            stats.compression_ratio >= 0.95,
            "expected >= 0.95 compression on 2MB repetitive log, got {}",
            stats.compression_ratio
        );
        Ok(())
    }

    #[test]
    fn flags_exploding_loss_and_associates_epoch_banners_with_kv_and_json()
    -> Result<(), Box<dyn Error>> {
        let processor = DeterministicLogProcessor::new();
        let raw = concat!(
            "Epoch 2/5\n",
            "step=10 loss=0.45 meta={\"tag\": \"warm\"}\n",
            "{\"step\": 20, \"loss\": 1.5e9}\n"
        );

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert_eq!(chunk.extracted_metrics.len(), 2);

        let normal = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.step == Some(10))
            .ok_or("missing step 10 loss")?;
        assert_eq!(normal.epoch, Some(2));
        assert!(!normal.is_anomaly);
        assert!(approx_eq(normal.value_f64.ok_or("finite")?, 0.45, 1e-6));

        let exploding = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.step == Some(20))
            .ok_or("missing step 20 exploding loss")?;
        assert_eq!(exploding.epoch, Some(2));
        assert!(exploding.is_anomaly);
        assert!(approx_eq(exploding.value_f64.ok_or("finite")?, 1.5e9, 1.0));
        Ok(())
    }
}
