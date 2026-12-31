use std::error::Error;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use siftrun_core::{CompressionStats, LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn dedups_100k_identical_alternating_uncoordinated_lines_to_exact_two_metrics_fast()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let line =
        "2026-12-30 10:00:00 INFO [worker-0] dataloader steady latency=1.2ms cache_hit=0.99\n";
    let mut raw = String::with_capacity(line.len() * 100_000);
    for _ in 0..100_000 {
        raw.push_str(line);
    }

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.raw_line_count, 100_000);
    assert_eq!(chunk.extracted_metrics.len(), 2);

    let latency = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency")
        .ok_or("missing latency metric")?;
    assert_eq!(latency.step, None);
    assert_eq!(latency.epoch, None);
    assert_eq!(latency.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        latency.value_f64.ok_or("finite latency")?,
        1.2,
        1e-6
    ));

    let cache_hit = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "cache_hit")
        .ok_or("missing cache_hit metric")?;
    assert_eq!(cache_hit.step, None);
    assert_eq!(cache_hit.epoch, None);
    assert_eq!(cache_hit.unit, None);
    assert!(approx_eq(
        cache_hit.value_f64.ok_or("finite cache_hit")?,
        0.99,
        1e-6
    ));

    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(
        stats.compression_ratio >= 0.999,
        "expected >= 0.999 compression ratio on 100k identical lines, got {}",
        stats.compression_ratio
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "100k identical alternating lines took too long in debug mode: {:?}",
        elapsed
    );
    Ok(())
}

#[test]
fn dedups_100k_non_identical_alternating_uncoordinated_lines_to_exact_two_metrics()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::with_capacity(9_000_000);
    for idx in 0..100_000 {
        let _ = writeln!(
            raw,
            "2026-12-30 10:00:{:02} INFO [worker-{}] tick={idx} latency=1.2ms cache_hit=0.99",
            idx % 60,
            idx % 4
        );
    }

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.raw_line_count, 100_000);
    assert_eq!(chunk.extracted_metrics.len(), 2);

    let latency = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency")
        .ok_or("missing latency metric")?;
    assert_eq!(latency.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        latency.value_f64.ok_or("finite latency")?,
        1.2,
        1e-6
    ));

    let cache_hit = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "cache_hit")
        .ok_or("missing cache_hit metric")?;
    assert!(approx_eq(
        cache_hit.value_f64.ok_or("finite cache_hit")?,
        0.99,
        1e-6
    ));
    assert!(
        elapsed < Duration::from_secs(5),
        "100k non-identical alternating lines took too long in debug mode: {:?}",
        elapsed
    );
    Ok(())
}

#[test]
fn preserves_all_uncoordinated_value_oscillations_units_and_special_anomalies()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "latency=1.2ms cache_hit=0.99\n",
        "latency=1.2ms cache_hit=0.99\n",
        "latency=1.5ms cache_hit=0.99\n",
        "latency=1.2ms cache_hit=0.99\n",
        "latency=1.2s cache_hit=0.99\n",
        "loss=1.5\n",
        "loss=NaN\n",
        "loss=1.5\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let latencies: Vec<(f64, Option<&str>)> = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "latency")
        .map(|m| (m.value_f64.unwrap_or(-1.0), m.unit.as_deref()))
        .collect();
    assert_eq!(latencies.len(), 4);
    assert!(approx_eq(latencies[0].0, 1.2, 1e-6));
    assert_eq!(latencies[0].1, Some("ms"));
    assert!(approx_eq(latencies[1].0, 1.5, 1e-6));
    assert_eq!(latencies[1].1, Some("ms"));
    assert!(approx_eq(latencies[2].0, 1.2, 1e-6));
    assert_eq!(latencies[2].1, Some("ms"));
    assert!(approx_eq(latencies[3].0, 1.2, 1e-6));
    assert_eq!(latencies[3].1, Some("s"));

    let cache_hits: Vec<_> = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "cache_hit")
        .collect();
    assert_eq!(cache_hits.len(), 1);

    let losses: Vec<_> = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "loss")
        .collect();
    assert_eq!(losses.len(), 3);
    assert!(approx_eq(
        losses[0].value_f64.ok_or("first loss")?,
        1.5,
        1e-6
    ));
    assert_eq!(losses[1].special_value, Some(MetricSpecialValue::Nan));
    assert!(losses[1].is_anomaly);
    assert!(approx_eq(
        losses[2].value_f64.ok_or("third loss")?,
        1.5,
        1e-6
    ));

    let same_line_osc = "latency=1.2ms latency=1.5ms\nlatency=1.2ms latency=1.5ms\n";
    let osc_chunk = processor.process_chunk(LogStream::Stdout, same_line_osc.as_bytes());
    let osc_vals: Vec<f64> = osc_chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "latency")
        .filter_map(|m| m.value_f64)
        .collect();
    assert_eq!(osc_vals.len(), 4);
    assert!(approx_eq(osc_vals[0], 1.2, 1e-6));
    assert!(approx_eq(osc_vals[1], 1.5, 1e-6));
    assert!(approx_eq(osc_vals[2], 1.2, 1e-6));
    assert!(approx_eq(osc_vals[3], 1.5, 1e-6));
    Ok(())
}

#[test]
fn preserves_coordinated_constant_metrics_and_repeated_epoch_banners() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    for step in 1..=200 {
        let _ = writeln!(raw, "step={step} latency=1.2ms cache_hit=0.99");
    }
    raw.push_str("Epoch 2/5\n");
    raw.push_str("Epoch 2/5\n");
    raw.push_str("loss=0.45\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let latency_count = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "latency" && m.step.is_some())
        .count();
    let cache_hit_count = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "cache_hit" && m.step.is_some())
        .count();
    assert_eq!(latency_count, 200);
    assert_eq!(cache_hit_count, 200);

    let banner_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing loss after repeated epoch banner")?;
    assert_eq!(banner_loss.epoch, Some(2));
    assert!(approx_eq(
        banner_loss.value_f64.ok_or("finite loss")?,
        0.45,
        1e-6
    ));
    Ok(())
}

#[test]
fn preserves_active_table_header_state_across_consecutive_identical_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "| step | loss | acc |\n",
        "| --- | --- | --- |\n",
        "| 1 | 0.50 | 88.0% |\n",
        "| 1 | 0.50 | 88.0% |\n",
        "| 2 | 0.40 | 91.5% |\n",
        "\n",
        "| latency | cache_hit |\n",
        "| --- | --- |\n",
        "| 1.2ms | 0.99 |\n",
        "| 1.2ms | 0.99 |\n",
        "| 1.5ms | 0.99 |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let step1_loss = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "loss" && m.step == Some(1))
        .count();
    let step2_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(2))
        .ok_or("missing step 2 table loss")?;
    let step2_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc" && m.step == Some(2))
        .ok_or("missing step 2 table acc")?;
    assert_eq!(step1_loss, 1);
    assert!(approx_eq(step2_loss.value_f64.ok_or("finite")?, 0.40, 1e-6));
    assert!(approx_eq(step2_acc.value_f64.ok_or("finite")?, 91.5, 1e-6));
    assert_eq!(step2_acc.unit.as_deref(), Some("%"));

    let latencies: Vec<f64> = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "latency")
        .filter_map(|m| m.value_f64)
        .collect();
    assert_eq!(latencies.len(), 2);
    assert!(approx_eq(latencies[0], 1.2, 1e-6));
    assert!(approx_eq(latencies[1], 1.5, 1e-6));

    let cache_hits = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "cache_hit")
        .count();
    assert_eq!(cache_hits, 1);
    Ok(())
}

#[test]
fn does_not_falsely_fast_skip_second_line_after_chunk_head_filtered_line()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = "ueue=4\nueue=4\n";
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert_eq!(chunk.extracted_metrics.len(), 1);
    let metric = chunk
        .extracted_metrics
        .first()
        .ok_or("expected second-line metric after chunk-head filter")?;
    assert_eq!(metric.name, "ueue");
    assert!(approx_eq(metric.value_f64.ok_or("finite")?, 4.0, 1e-6));
    Ok(())
}
