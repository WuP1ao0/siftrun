use std::error::Error;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_shadow_v3_scientific_metrics_and_filters_heartbeat_ticks() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("\x1b]8;;https://wandb.ai/org/proj/runs/1\x1b\\View run\x1b]8;;\x1b\\\n");
    raw.push_str(
        "Epoch 1/5 | Step 100 | delta_loss=-1.2e-3 | pearson_r=-0.842 | psnr=31.45dB | rouge-l=0.412\n",
    );
    raw.push_str("Epoch 2/5 | Step 200 | val/bleu@4: 38.91\n");
    for tick in 0..500 {
        let _ = writeln!(
            raw,
            "[2026-12-30 17:00:{:02},{:03}] [rank0] heartbeat tick={tick} mem_mb=12400",
            (tick / 25) % 60,
            tick % 1000
        );
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(!chunk.compacted_text.contains('\x1b'));
    assert!(!chunk.compacted_text.contains("https://wandb.ai"));
    assert!(chunk.compacted_text.contains("View run"));

    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(
        stats.compression_ratio >= 0.99,
        "expected >= 0.99 compression ratio, got {}",
        stats.compression_ratio
    );

    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "tick"),
        "heartbeat tick key must be filtered"
    );

    let psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing psnr metric")?;
    assert_eq!(psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr.value_f64.ok_or("finite psnr")?, 31.45, 1e-6));

    let delta_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "delta_loss" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing delta_loss metric")?;
    assert_eq!(delta_loss.unit, None);
    assert!(approx_eq(
        delta_loss.value_f64.ok_or("finite delta_loss")?,
        -1.2e-3,
        1e-9
    ));

    let pearson = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "pearson_r" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing pearson_r metric")?;
    assert!(approx_eq(
        pearson.value_f64.ok_or("finite pearson_r")?,
        -0.842,
        1e-6
    ));

    let rouge = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "rouge-l" && m.step == Some(100) && m.epoch == Some(1))
        .ok_or("missing rouge-l metric")?;
    assert!(approx_eq(
        rouge.value_f64.ok_or("finite rouge-l")?,
        0.412,
        1e-6
    ));

    let bleu = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/bleu@4" && m.step == Some(200) && m.epoch == Some(2))
        .ok_or("missing val/bleu@4 metric")?;
    assert!(approx_eq(
        bleu.value_f64.ok_or("finite val/bleu@4")?,
        38.91,
        1e-6
    ));

    let mem_mb_count = chunk
        .extracted_metrics
        .iter()
        .filter(|m| m.name == "mem_mb")
        .count();
    assert_eq!(mem_mb_count, 1);
    assert_eq!(chunk.extracted_metrics.len(), 6);
    Ok(())
}

#[test]
fn supports_full_scientific_unit_catalog_across_kv_json_and_tables() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "step=10 psnr=31.45dB latency=12.4ms jitter=450us overhead=85ns duration=2.5s\n",
        "step=10 cache=512KB checkpoint=128MB vram=18.5GB page=16KiB buf=256MiB peak_mem=24GiB\n",
        "step=10 speed=45.2fps rate=42.5it/s ingest=128samples/s throughput=1420tok/s decode=2048tokens/s\n",
        "step=10 refresh=60Hz audio_sr=44.1kHz gpu_clk=1800MHz cpu_clk=3.6GHz power=350W acc=94.5%\n",
        "{\"step\": 20, \"psnr\": \"32.10dB\", \"latency\": \"9.5ms\", \"acc\": \"95.0%\", \"label\": \"1234\"}\n",
        "| step | psnr | latency | vram |\n",
        "| --- | --- | --- | --- |\n",
        "| 30 | 33.40dB | 8.2ms | 19.2GB |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let expected_kv: [(&str, f64, &str); 22] = [
        ("psnr", 31.45, "dB"),
        ("latency", 12.4, "ms"),
        ("jitter", 450.0, "us"),
        ("overhead", 85.0, "ns"),
        ("duration", 2.5, "s"),
        ("cache", 512.0, "KB"),
        ("checkpoint", 128.0, "MB"),
        ("vram", 18.5, "GB"),
        ("page", 16.0, "KiB"),
        ("buf", 256.0, "MiB"),
        ("peak_mem", 24.0, "GiB"),
        ("speed", 45.2, "fps"),
        ("rate", 42.5, "it/s"),
        ("ingest", 128.0, "samples/s"),
        ("throughput", 1420.0, "tok/s"),
        ("decode", 2048.0, "tokens/s"),
        ("refresh", 60.0, "Hz"),
        ("audio_sr", 44.1, "kHz"),
        ("gpu_clk", 1800.0, "MHz"),
        ("cpu_clk", 3.6, "GHz"),
        ("power", 350.0, "W"),
        ("acc", 94.5, "%"),
    ];

    for (name, exp_val, exp_unit) in expected_kv {
        let found = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name && m.step == Some(10))
            .ok_or_else(|| format!("missing kv metric {name}"))?;
        assert_eq!(found.unit.as_deref(), Some(exp_unit));
        assert!(approx_eq(found.value_f64.ok_or("finite")?, exp_val, 1e-6));
    }

    let json_psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(20))
        .ok_or("missing json psnr")?;
    assert_eq!(json_psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(json_psnr.value_f64.ok_or("finite")?, 32.10, 1e-6));

    let json_latency = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(20))
        .ok_or("missing json latency")?;
    assert_eq!(json_latency.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        json_latency.value_f64.ok_or("finite")?,
        9.5,
        1e-6
    ));

    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "label"),
        "unitless json string should remain ignored"
    );

    let tbl_psnr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(30))
        .ok_or("missing table psnr")?;
    assert_eq!(tbl_psnr.unit.as_deref(), Some("dB"));
    assert!(approx_eq(tbl_psnr.value_f64.ok_or("finite")?, 33.40, 1e-6));

    let tbl_vram = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "vram" && m.step == Some(30))
        .ok_or("missing table vram")?;
    assert_eq!(tbl_vram.unit.as_deref(), Some("GB"));
    assert!(approx_eq(tbl_vram.value_f64.ok_or("finite")?, 19.2, 1e-6));

    assert_eq!(chunk.extracted_metrics.len(), 28);
    Ok(())
}

#[test]
fn rejects_non_unit_tokens_hex_versions_and_heartbeat_noise() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "commit=12ab34 sha=12db mask=0x140cca tag=123abc ver=2.20.5 broken=1.5e ratio=1/100\n",
        "heartbeat tick=0 tick=123 tick=999 rank=0 device=cuda:0\n",
        "{\"tick\": 456, \"commit\": \"12ab34\", \"ver\": \"2.20.5\"}\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.extracted_metrics.is_empty(),
        "expected zero extracted metrics, got {:?}",
        chunk.extracted_metrics
    );
    Ok(())
}

#[test]
fn processes_five_megabyte_noisy_log_fast_with_high_compaction() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::with_capacity(5_600_000);
    raw.push_str(
        "Epoch 1/3 | Step 100 | delta_loss=-1.2e-3 | psnr=31.45dB | rouge-l=0.412 | latency=12.4ms\n",
    );
    for idx in 0..60_000 {
        if idx % 2 == 0 {
            raw.push_str(
                "2026-12-30 17:00:00 INFO [worker-0] dataloader prefetch stream ok rank=0 device=cuda:0\n",
            );
        } else {
            let _ = writeln!(
                raw,
                "2026-12-30 17:00:{:02} INFO [worker-{}] heartbeat tick={idx} rank=0 device=cuda:0 batch={idx}",
                idx % 60,
                idx % 4
            );
        }
    }
    raw.push_str("Epoch 3/3 completed\n");
    assert!(raw.len() >= 5_000_000);

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );
    assert!(!chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.99,
        "expected >= 0.99 compression on 5MB noisy log, got {}",
        stats.compression_ratio
    );
    assert!(chunk.compacted_text.contains("Epoch 3/3 completed"));
    assert!(!chunk.extracted_metrics.iter().any(|m| m.name == "tick"));
    assert_eq!(chunk.extracted_metrics.len(), 4);
    assert!(
        elapsed < Duration::from_secs(5),
        "5MB noisy log took too long in debug mode: {:?}",
        elapsed
    );
    Ok(())
}

#[test]
fn handles_consecutive_identical_lines_and_c1_csi_backspace_stripping() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();
    raw.push_str("\u{009B}31mred\u{009B}0m ab\x08c\x00\x07\n");
    for _ in 0..500 {
        raw.push_str("2026-12-30 17:00:00 INFO [worker-0] waiting on barrier\n");
    }
    raw.push_str("plain progress\rfinal settled line\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(chunk.raw_line_count, 502);
    assert!(chunk.compacted_text.contains("red ac"));
    assert!(chunk.compacted_text.contains("[repeated 499x]"));
    assert!(chunk.compacted_text.contains("final settled line"));
    assert!(!chunk.compacted_text.contains("plain progress"));
    assert!(!chunk.compacted_text.contains('\u{009B}'));
    assert!(!chunk.compacted_text.contains('\x08'));
    assert!(!chunk.compacted_text.contains('\x00'));
    assert!(!chunk.compacted_text.contains('\x07'));
    Ok(())
}
