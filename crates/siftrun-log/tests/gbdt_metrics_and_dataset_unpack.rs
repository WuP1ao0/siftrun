use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_xgboost_lightgbm_and_catboost_tab_delimited_metrics_with_exact_steps()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "[50]\ttrain-rmse:0.41230\tvalidation_0-rmse:0.45120\tvalidation_0-auc:0.91420\n",
        "[100]\ttraining's auc: 0.9501\tvalid_0's binary_logloss: 0.2841\tvalid_0's auc: 0.9312\n",
        "100:\tlearn: 0.31245\ttest: 0.34120\tbest: 0.33890 (95)\ttotal: 4.2s\tremaining: 1.8s\n",
        "[150]\tValid 1's Multi Logloss: 0.5120\tvalid_1's ndcg@5: 0.8750\n",
        "200:\tlearn: nan\ttest: 0.29810\tbest: 0.29810 (200)\ttotal: 9.4s\tremaining: 0.0s\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected_finite = [
        ("train-rmse", Some(50), None, 0.41230),
        ("validation_0-rmse", Some(50), None, 0.45120),
        ("validation_0-auc", Some(50), None, 0.91420),
        ("training/auc", Some(100), None, 0.9501),
        ("valid_0/binary_logloss", Some(100), None, 0.2841),
        ("valid_0/auc", Some(100), None, 0.9312),
        ("learn", Some(100), None, 0.31245),
        ("test", Some(100), None, 0.34120),
        ("best", Some(100), None, 0.33890),
        ("valid_1/multi_logloss", Some(150), None, 0.5120),
        ("valid_1/ndcg@5", Some(150), None, 0.8750),
        ("test", Some(200), None, 0.29810),
        ("best", Some(200), None, 0.29810),
    ];

    for (name, step, epoch, val) in expected_finite {
        let metric = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name && m.step == step)
            .ok_or_else(|| format!("missing GBDT metric {name} at step {step:?}"))?;
        assert_eq!(metric.epoch, epoch, "epoch mismatch for {name}");
        assert!(
            approx_eq(metric.value_f64.ok_or("finite value")?, val, 1e-6),
            "value mismatch for {name}: {:?}",
            metric.value_f64
        );
    }

    let nan_learn = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "learn" && m.step == Some(200))
        .ok_or("missing CatBoost NaN learn metric")?;
    assert_eq!(nan_learn.special_value, Some(MetricSpecialValue::Nan));
    assert!(nan_learn.is_anomaly);

    for forbidden in ["total", "remaining"] {
        assert!(
            !chunk.extracted_metrics.iter().any(|m| m.name == forbidden),
            "unexpected CatBoost wall-clock timer false positive: {forbidden}"
        );
    }

    assert_eq!(chunk.extracted_metrics.len(), expected_finite.len() + 1);
    Ok(())
}

#[test]
fn inherits_banner_epoch_on_gbdt_lines_and_falls_through_on_non_gbdt_tab_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 3/10\n",
        "[25]\ttrain-rmse:0.5120\n",
        "[50]\tnon_metric_text\tinvalid: abc\n",
        "10:\tstatus: ok\n",
        "Epoch: [2][500/1281]\tLoss 1.1234 (1.2450)\tAcc@1 71.40 (69.80)\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());

    let xgb = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train-rmse" && m.step == Some(25))
        .ok_or("missing train-rmse with banner epoch")?;
    assert_eq!(xgb.epoch, Some(3));
    assert!(approx_eq(xgb.value_f64.ok_or("finite")?, 0.5120, 1e-6));

    let img_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(500))
        .ok_or("missing ImageNet average meter loss")?;
    assert_eq!(img_loss.epoch, Some(2));

    let img_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.step == Some(500))
        .ok_or("missing ImageNet average meter acc@1")?;
    assert_eq!(img_acc.epoch, Some(2));

    assert_eq!(chunk.extracted_metrics.len(), 3);
    Ok(())
}

#[test]
fn compacts_fifty_five_line_wget_unzip_tar_log_above_85_percent_and_preserves_archive_fatal()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for idx in 0..18 {
        let kb = idx * 50;
        let pct = (idx + 1) * 5;
        let _ = writeln!(
            raw,
            "{kb:>6}K .......... .......... .......... .......... .......... {pct:>2}% 14.2M 4s"
        );
    }
    for idx in 0..18 {
        if idx % 2 == 0 {
            let _ = writeln!(raw, "  inflating: dataset/train/image_{idx:04}.jpg");
        } else {
            let _ = writeln!(raw, " extracting: dataset/train/label_{idx:04}.json");
        }
    }
    for idx in 0..18 {
        let _ = writeln!(raw, "x dataset/shards/shard_{idx:04}.tar.parquet");
    }
    raw.push_str("tar: Error is not recoverable: exiting now\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert_eq!(chunk.raw_line_count, 55);
    assert!(chunk.has_fatal_trace);

    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(
        stats.compression_ratio >= 0.85,
        "expected >= 0.85 compression on 55-line dataset unpack log, got {:.4} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("tar: Error is not recoverable: exiting now")
    );
    Ok(())
}

#[test]
fn detects_all_archive_fatal_variants_and_preserves_them_in_compacted_output()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let fatal_lines = [
        "tar: Error is not recoverable: exiting now",
        "gzip: stdin: unexpected end of file",
        "unzip: cannot find zipfile directory in one of train.zip",
        "tar: corrupt archive while reading header",
    ];

    for fatal in fatal_lines {
        let mut raw = String::new();
        for idx in 0..20 {
            let _ = writeln!(raw, "  inflating: dataset/item_{idx:03}.bin");
        }
        let _ = writeln!(raw, "{fatal}");

        let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for archive fatal: {fatal}"
        );
        assert!(
            chunk.compacted_text.contains(fatal),
            "expected archive fatal preserved in compacted output: {fatal}"
        );
    }
    Ok(())
}
