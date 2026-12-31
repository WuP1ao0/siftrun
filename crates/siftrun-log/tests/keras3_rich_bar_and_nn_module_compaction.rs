use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_keras3_and_rich_unicode_progress_bars_above_80_percent_and_keeps_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("Epoch 1/5\n");
    for step in 1..=19 {
        let cur = step * 50;
        let filled = "━".repeat(step);
        let pad = " ".repeat(20 - step);
        let sec = step / 2;
        let acc = 0.80 + (step as f64) * 0.0055;
        let loss = 0.44 - (step as f64) * 0.0100;
        let _ = writeln!(
            raw,
            "{cur}/1000 {filled}{pad} {sec}s 10ms/step - accuracy: {acc:.4} - loss: {loss:.4}"
        );
    }
    let final_line = "1000/1000 ━━━━━━━━━━━━━━━━━━━━ 10s 10ms/step - accuracy: 0.9124 - loss: 0.2415 - val_accuracy: 0.8932 - val_loss: 0.3102";
    raw.push_str(final_line);
    raw.push('\n');

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(!chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.80,
        "expected V25-B Keras 3 compression_ratio >= 0.80, got {:.4} ({} -> {} bytes)\n{}",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes,
        chunk.compacted_text
    );
    assert!(chunk.compacted_text.contains("[repeated 17x]"));
    assert!(chunk.compacted_text.contains(final_line));

    let last_accuracy = chunk
        .extracted_metrics
        .iter()
        .rev()
        .find(|m| m.name == "accuracy")
        .ok_or("missing accuracy metric")?;
    assert!(approx_eq(
        last_accuracy.value_f64.ok_or("finite accuracy")?,
        0.9124,
        1e-6
    ));

    let last_loss = chunk
        .extracted_metrics
        .iter()
        .rev()
        .find(|m| m.name == "loss")
        .ok_or("missing loss metric")?;
    assert!(approx_eq(
        last_loss.value_f64.ok_or("finite loss")?,
        0.2415,
        1e-6
    ));

    let val_accuracy = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_accuracy")
        .ok_or("missing val_accuracy metric")?;
    assert!(approx_eq(
        val_accuracy.value_f64.ok_or("finite val_accuracy")?,
        0.8932,
        1e-6
    ));

    let val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing val_loss metric")?;
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val_loss")?,
        0.3102,
        1e-6
    ));

    let mut rich_raw = String::new();
    for step in 1..=20 {
        let pct = step * 5;
        let tip = if step % 2 == 0 { "╺" } else { "╸" };
        let filled = "━".repeat(step);
        let unfilled = "─".repeat(20 - step);
        let _ = writeln!(
            rich_raw,
            "Training {filled}{tip}{unfilled} {pct:3}% 0:00:{step:02}"
        );
    }

    let rich_chunk = processor.process_chunk(LogStream::Stdout, rich_raw.as_bytes());
    let rich_stats = CompressionStats::from_totals(
        rich_chunk.raw_bytes as u64,
        rich_chunk.compacted_bytes as u64,
        rich_chunk.has_fatal_trace,
    );
    assert!(!rich_chunk.has_fatal_trace);
    assert_eq!(rich_chunk.compacted_line_count, 3);
    assert!(rich_chunk.compacted_text.contains("[repeated 18x]"));
    assert!(
        rich_stats.compression_ratio >= 0.85,
        "expected Rich bar compression_ratio >= 0.85, got {:.4}",
        rich_stats.compression_ratio
    );
    Ok(())
}

#[test]
fn compacts_pytorch_nn_module_dump_above_82_percent_and_preserves_fatal_and_code_parens()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("LlamaForCausalLM(\n");
    raw.push_str("  (model): LlamaModel(\n");
    raw.push_str("    (embed_tokens): Embedding(128256, 4096)\n");
    raw.push_str("    (layers): ModuleList(\n");
    for layer in 0..4 {
        let _ = writeln!(raw, "      ({layer}): LlamaDecoderLayer(");
        raw.push_str("        (self_attn): LlamaSdpaAttention(\n");
        raw.push_str(
            "          (q_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        raw.push_str(
            "          (k_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
        );
        raw.push_str(
            "          (v_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
        );
        raw.push_str(
            "          (o_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        raw.push_str("          (rotary_emb): LlamaRotaryEmbedding()\n");
        raw.push_str("        )\n");
        raw.push_str("        (mlp): LlamaMLP(\n");
        raw.push_str(
            "          (gate_proj): Linear(in_features=4096, out_features=14336, bias=False)\n",
        );
        raw.push_str(
            "          (up_proj): Linear(in_features=4096, out_features=14336, bias=False)\n",
        );
        raw.push_str(
            "          (down_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        raw.push_str("          (act_fn): SiLU()\n");
        raw.push_str("        )\n");
        raw.push_str("        (input_layernorm): LlamaRMSNorm((4096,), eps=1e-05)\n");
        raw.push_str("        (post_attention_layernorm): LlamaRMSNorm((4096,), eps=1e-05)\n");
        raw.push_str("      )\n");
    }
    raw.push_str("    )\n");
    raw.push_str("    (norm): LlamaRMSNorm((4096,), eps=1e-05)\n");
    raw.push_str("  )\n");
    raw.push_str("  (lm_head): Linear(in_features=4096, out_features=128256, bias=False)\n");
    raw.push_str(")\n");
    let fatal_line =
        "RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x4096 and 2048x4096)";
    raw.push_str(fatal_line);
    raw.push('\n');

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.82,
        "expected V25-C nn.Module compression_ratio >= 0.82, got {:.4} ({} -> {} bytes)\n{}",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes,
        chunk.compacted_text
    );
    assert!(chunk.compacted_text.contains("LlamaForCausalLM("));
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(chunk.compacted_text.contains(fatal_line));

    let code_snippet = concat!(
        "def build_batch(x, y):\n",
        "    return (\n",
        "        x + 1,\n",
        "    )\n",
        "    print(\n",
        "        y + 2,\n",
        "    )\n"
    );
    let snippet_chunk = processor.process_chunk(LogStream::Stdout, code_snippet.as_bytes());
    assert!(!snippet_chunk.has_fatal_trace);
    assert!(!snippet_chunk.compacted_text.contains("[repeated "));
    assert_eq!(snippet_chunk.compacted_line_count, 7);
    assert_eq!(snippet_chunk.compacted_text, code_snippet.trim_end());
    Ok(())
}

#[test]
fn never_folds_indented_nn_module_lines_containing_errors_or_anomalies()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "CustomModel(\n",
        "  (layer0): Linear(in_features=64, out_features=64, bias=True)\n",
        "  (layer1): Linear(in_features=64, out_features=64, bias=True)\n",
        "  (layer2): Linear(in_features=64, out_features=64, bias=True)\n",
        "  (err): RuntimeError(failed)\n",
        "  (loss): Linear(nan)\n",
        "  (grad): Norm(inf)\n",
        "  (layer3): Linear(in_features=64, out_features=64, bias=True)\n",
        "  (layer4): Linear(in_features=64, out_features=64, bias=True)\n",
        "  (layer5): Linear(in_features=64, out_features=64, bias=True)\n",
        ")\n"
    );

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.compacted_text.contains("CustomModel("));
    assert!(
        chunk
            .compacted_text
            .contains("  (err): RuntimeError(failed)")
    );
    assert!(chunk.compacted_text.contains("  (loss): Linear(nan)"));
    assert!(chunk.compacted_text.contains("  (grad): Norm(inf)"));
    Ok(())
}
