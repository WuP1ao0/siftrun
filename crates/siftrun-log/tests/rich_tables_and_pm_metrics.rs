use std::error::Error;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_rich_unicode_horizontal_tables_across_box_styles() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "╭───────┬──────────┬─────────┬─────────╮\n",
        "│ Epoch │ Val Loss │ Val Acc │ Latency │\n",
        "├───────┼──────────┼─────────┼─────────┤\n",
        "│ 5     │ 0.3120   │ 91.40%  │ 12.4ms  │\n",
        "╰───────┴──────────┴─────────┴─────────╯\n",
        "│ 99    │ 9.9999   │ 10.00%  │ 99.9ms  │\n",
        "\n",
        "╔══════╦═══════════╦═══════════╗\n",
        "║ Step ║ PSNR (dB) ║ F1 (macro)║\n",
        "╠══════╬═══════════╬═══════════╣\n",
        "║ 250  ║ 32.85     ║ 0.904     ║\n",
        "╚══════╩═══════════╩═══════════╝\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.epoch == Some(99)),
        "closing bottom border must clear active table state"
    );

    let val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(5))
        .ok_or("missing rich val_loss")?;
    assert_eq!(val_loss.unit, None);
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val_loss")?,
        0.3120,
        1e-6
    ));

    let val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(5))
        .ok_or("missing rich val_acc")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("finite val_acc")?,
        91.40,
        1e-6
    ));

    let latency = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.epoch == Some(5))
        .ok_or("missing rich latency")?;
    assert_eq!(latency.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        latency.value_f64.ok_or("finite latency")?,
        12.4,
        1e-6
    ));

    let psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(250))
        .ok_or("missing double-box psnr")?;
    assert_eq!(psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr.value_f64.ok_or("finite psnr")?, 32.85, 1e-6));

    let f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "f1_macro" && m.step == Some(250))
        .ok_or("missing double-box f1_macro")?;
    assert_eq!(f1.unit, None);
    assert!(approx_eq(f1.value_f64.ok_or("finite f1")?, 0.904, 1e-6));

    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}

#[test]
fn extracts_pytorch_lightning_vertical_metric_tables_and_unbordered_variants()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 7/10\n",
        "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓\n",
        "┃        Test metric        ┃       DataLoader 0        ┃\n",
        "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩\n",
        "│         test/acc          │          0.9142           │\n",
        "│         test/loss         │          0.2418           │\n",
        "│       test/acc_pct (%)    │          91.42            │\n",
        "│         epoch             │          7                │\n",
        "│         test/grad_norm    │          NaN              │\n",
        "└───────────────────────────┴───────────────────────────┘\n",
        "Validate metric │ DataLoader 0\n",
        "────────────────┼─────────────\n",
        "val/loss        │ 0.231\n",
        "val/f1          │ 0.892 ± 0.005\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.compacted_text.contains("Test metric"),
        "unicode table header should be preserved when table contains NaN row"
    );

    let test_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/acc")
        .ok_or("missing lightning test/acc")?;
    assert_eq!(test_acc.epoch, Some(7));
    assert_eq!(test_acc.step, None);
    assert!(approx_eq(
        test_acc.value_f64.ok_or("finite test/acc")?,
        0.9142,
        1e-6
    ));

    let test_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/loss")
        .ok_or("missing lightning test/loss")?;
    assert_eq!(test_loss.epoch, Some(7));
    assert!(approx_eq(
        test_loss.value_f64.ok_or("finite test/loss")?,
        0.2418,
        1e-6
    ));

    let test_acc_pct = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/acc_pct")
        .ok_or("missing lightning test/acc_pct")?;
    assert_eq!(test_acc_pct.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        test_acc_pct.value_f64.ok_or("finite test/acc_pct")?,
        91.42,
        1e-6
    ));

    let grad_nan = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/grad_norm")
        .ok_or("missing lightning NaN test/grad_norm")?;
    assert_eq!(grad_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(grad_nan.is_anomaly);

    let val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/loss")
        .ok_or("missing validate metric val/loss")?;
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val/loss")?,
        0.231,
        1e-6
    ));

    let val_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/f1")
        .ok_or("missing validate metric val/f1")?;
    assert!(approx_eq(
        val_f1.value_f64.ok_or("finite val/f1")?,
        0.892,
        1e-6
    ));

    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "epoch"),
        "epoch row inside vertical metric table must not emit metric named epoch"
    );
    assert_eq!(chunk.extracted_metrics.len(), 6);
    Ok(())
}

#[test]
fn rejects_non_metric_two_column_config_and_layer_tables_with_zero_false_positives()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "╭────────────────┬─────────╮\n",
        "│ Hyperparameter │ Value   │\n",
        "├────────────────┼─────────┤\n",
        "│ optimizer      │ adamw   │\n",
        "│ lr             │ 0.001   │\n",
        "│ batch_size     │ 32      │\n",
        "╰────────────────┴─────────╯\n",
        "╭────────────────┬─────────╮\n",
        "│ Config         │ Value   │\n",
        "├────────────────┼─────────┤\n",
        "│ weight_decay   │ 0.01    │\n",
        "│ dropout        │ 0.1     │\n",
        "╰────────────────┴─────────╯\n",
        "┏━━━━━━━━┳━━━━━━━━┓\n",
        "┃ Layer  ┃ Params ┃\n",
        "┡━━━━━━━━╇━━━━━━━━┩\n",
        "│ conv1  │ 64     │\n",
        "│ fc     │ 1024   │\n",
        "└────────┴────────┘\n",
        "| Name | Value |\n",
        "| --- | --- |\n",
        "| hidden_dim | 768 |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.extracted_metrics.is_empty(),
        "expected zero false positives from non-metric 2-col tables, got {:?}",
        chunk.extracted_metrics
    );
    Ok(())
}

#[test]
fn extracts_plus_minus_confidence_intervals_in_kv_json_and_tables() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "top1_acc = 88.42 ± 0.31%, macro_f1 = 0.891 +/- 0.004, bleu = 34.6 +- 0.2\n",
        "compact_acc=88.42±0.31% compact_lat=12.4ms±0.5ms tight_right=90.1± 0.4% tight_left=90.2 ±0.3%\n",
        "both_units = 91.50% ± 0.20%, neg_corr = -0.842 ± 0.015, sci_err = 1.2e-3 ± 2e-4\n",
        "{\"step\": 10, \"json_acc\": \"89.50 ± 0.20%\", \"json_f1\": \"0.885 +/- 0.006\", \"label\": \"1234\"}\n",
        "| Epoch | Mean Acc (%) | Macro F1 |\n",
        "| --- | --- | --- |\n",
        "| 10 | 89.10 ± 0.25 | 0.875 +/- 0.01 |\n",
        "\n",
        "╭──────┬──────────────┬───────────╮\n",
        "│ Step │ Latency (ms) │ PSNR (dB) │\n",
        "├──────┼──────────────┼───────────┤\n",
        "│ 50   │ 14.2 ± 0.3   │ 31.8 +- 0.2 │\n",
        "╰──────┴──────────────┴───────────╯\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let top1_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "top1_acc")
        .ok_or("missing top1_acc")?;
    assert_eq!(top1_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        top1_acc.value_f64.ok_or("finite top1_acc")?,
        88.42,
        1e-6
    ));

    let macro_f1_kv = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "macro_f1" && m.epoch.is_none())
        .ok_or("missing kv macro_f1")?;
    assert_eq!(macro_f1_kv.unit, None);
    assert!(approx_eq(
        macro_f1_kv.value_f64.ok_or("finite macro_f1")?,
        0.891,
        1e-6
    ));

    let bleu = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "bleu")
        .ok_or("missing bleu")?;
    assert_eq!(bleu.unit, None);
    assert!(approx_eq(bleu.value_f64.ok_or("finite bleu")?, 34.6, 1e-6));

    let compact_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "compact_acc")
        .ok_or("missing compact_acc")?;
    assert_eq!(compact_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        compact_acc.value_f64.ok_or("finite compact_acc")?,
        88.42,
        1e-6
    ));

    let compact_lat = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "compact_lat")
        .ok_or("missing compact_lat")?;
    assert_eq!(compact_lat.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        compact_lat.value_f64.ok_or("finite compact_lat")?,
        12.4,
        1e-6
    ));

    let tight_right = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "tight_right")
        .ok_or("missing tight_right")?;
    assert_eq!(tight_right.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        tight_right.value_f64.ok_or("finite tight_right")?,
        90.1,
        1e-6
    ));

    let tight_left = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "tight_left")
        .ok_or("missing tight_left")?;
    assert_eq!(tight_left.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        tight_left.value_f64.ok_or("finite tight_left")?,
        90.2,
        1e-6
    ));

    let both_units = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "both_units")
        .ok_or("missing both_units")?;
    assert_eq!(both_units.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        both_units.value_f64.ok_or("finite both_units")?,
        91.50,
        1e-6
    ));

    let neg_corr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "neg_corr")
        .ok_or("missing neg_corr")?;
    assert!(approx_eq(
        neg_corr.value_f64.ok_or("finite neg_corr")?,
        -0.842,
        1e-6
    ));

    let sci_err = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "sci_err")
        .ok_or("missing sci_err")?;
    assert!(approx_eq(
        sci_err.value_f64.ok_or("finite sci_err")?,
        1.2e-3,
        1e-9
    ));

    let json_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "json_acc" && m.step == Some(10))
        .ok_or("missing json_acc")?;
    assert_eq!(json_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        json_acc.value_f64.ok_or("finite json_acc")?,
        89.50,
        1e-6
    ));

    let json_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "json_f1" && m.step == Some(10))
        .ok_or("missing json_f1")?;
    assert_eq!(json_f1.unit, None);
    assert!(approx_eq(
        json_f1.value_f64.ok_or("finite json_f1")?,
        0.885,
        1e-6
    ));
    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "label"));

    let table_pm_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "mean_acc" && m.epoch == Some(10))
        .ok_or("missing table mean_acc")?;
    assert_eq!(table_pm_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        table_pm_acc.value_f64.ok_or("finite table mean_acc")?,
        89.10,
        1e-6
    ));

    let table_pm_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "macro_f1" && m.epoch == Some(10))
        .ok_or("missing table macro_f1")?;
    assert_eq!(table_pm_f1.unit, None);
    assert!(approx_eq(
        table_pm_f1.value_f64.ok_or("finite table macro_f1")?,
        0.875,
        1e-6
    ));

    let rich_pm_lat = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(50))
        .ok_or("missing unicode table latency")?;
    assert_eq!(rich_pm_lat.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        rich_pm_lat.value_f64.ok_or("finite rich_pm_lat")?,
        14.2,
        1e-6
    ));

    let rich_pm_psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(50))
        .ok_or("missing unicode table psnr")?;
    assert_eq!(rich_pm_psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(
        rich_pm_psnr.value_f64.ok_or("finite rich_pm_psnr")?,
        31.8,
        1e-6
    ));

    assert_eq!(chunk.extracted_metrics.len(), 16);
    Ok(())
}

#[test]
fn rejects_malformed_plus_minus_tokens_cleanly() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "| Epoch | Acc (%) | Loss | Score |\n",
        "| --- | --- | --- | --- |\n",
        "| 1 | 88.42 ± abc | 0.5 ± -0.1 | 0.9 ± 0.1 extra |\n",
        "| 2 | 88.42 ± | 0.5foo ± 0.1 | 0.9 +- 0.1 +- 0.2 |\n",
        "bad_compact=88.42±abc bad_neg=88.42±-0.3 bad_trail=88.42±0.3extra bad_dangling=88.42±\n",
        "{\"acc\": \"88.42 ± abc\", \"loss\": \"0.5 +/- -0.1\"}\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.extracted_metrics.is_empty(),
        "malformed plus-minus tokens must be rejected, got {:?}",
        chunk.extracted_metrics
    );
    Ok(())
}

#[test]
fn handles_ansi_rich_tables_spaced_units_and_protects_unicode_table_header_on_nan()
-> Result<(), Box<dyn Error>> {
    use std::fmt::Write as _;

    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("\x1b[1m╭───────┬──────────┬─────────╮\x1b[0m\n");
    raw.push_str("\x1b[1m│ Epoch │ Val Loss │ Val Acc │\x1b[0m\n");
    raw.push_str("\x1b[1m├───────┼──────────┼─────────┤\x1b[0m\n");
    for ep in 1..=30 {
        let _ = writeln!(
            raw,
            "│ {:<5} │ {:.4}   │ {:.2}%  │",
            ep,
            1.0 / (ep as f64),
            60.0 + (ep as f64)
        );
    }
    raw.push_str("│ 31    │ NaN      │ 90.00%  │\n");
    raw.push_str("╰───────┴──────────┴─────────╯\n");
    raw.push_str("psnr = 31.45 ± 0.12 dB, top1_acc = 88.42 ± 0.31 %, power = 210 ± 5 W\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(!chunk.compacted_text.contains('\x1b'));
    assert!(
        chunk
            .compacted_text
            .contains("│ Epoch │ Val Loss │ Val Acc │")
    );
    assert!(
        chunk
            .compacted_text
            .contains("│ 31    │ NaN      │ 90.00%  │")
    );

    let ep31_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(31))
        .ok_or("missing epoch 31 NaN val_loss")?;
    assert_eq!(ep31_loss.special_value, Some(MetricSpecialValue::Nan));
    assert!(ep31_loss.is_anomaly);

    let psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr")
        .ok_or("missing spaced dB psnr")?;
    assert_eq!(psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr.value_f64.ok_or("finite psnr")?, 31.45, 1e-6));

    let top1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "top1_acc")
        .ok_or("missing spaced % top1_acc")?;
    assert_eq!(top1.unit.as_deref(), Some("%"));
    assert!(approx_eq(top1.value_f64.ok_or("finite top1")?, 88.42, 1e-6));

    let power = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "power")
        .ok_or("missing spaced W power")?;
    assert_eq!(power.unit.as_deref(), Some("W"));
    assert!(approx_eq(
        power.value_f64.ok_or("finite power")?,
        210.0,
        1e-6
    ));
    Ok(())
}
