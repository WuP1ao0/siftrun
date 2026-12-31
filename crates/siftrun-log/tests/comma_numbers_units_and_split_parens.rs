use std::error::Error;
use std::time::{Duration, Instant};

use siftrun_core::{LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_peft_thousands_commas_and_trailing_percent_keys_without_corruption()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "trainable params: 4,194,304 || all params: 7,245,926,400 || trainable%: 0.0579\n",
        "Throughput: 1,234.5 samples/s\n",
        "sparsity%: 45.2, total_tokens=12,345\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let trainable_params = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trainable_params")
        .ok_or("missing trainable_params")?;
    assert!(approx_eq(
        trainable_params.value_f64.ok_or("finite")?,
        4_194_304.0,
        1e-6
    ));
    assert_eq!(trainable_params.unit, None);

    let all_params = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "all_params")
        .ok_or("missing all_params")?;
    assert!(approx_eq(
        all_params.value_f64.ok_or("finite")?,
        7_245_926_400.0,
        1e-3
    ));
    assert_eq!(all_params.unit, None);

    let trainable_pct = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trainable_pct")
        .ok_or("missing trainable_pct")?;
    assert!(approx_eq(
        trainable_pct.value_f64.ok_or("finite")?,
        0.0579,
        1e-9
    ));
    assert_eq!(trainable_pct.unit.as_deref(), Some("%"));

    let throughput = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "throughput")
        .ok_or("missing throughput")?;
    assert!(approx_eq(
        throughput.value_f64.ok_or("finite")?,
        1_234.5,
        1e-6
    ));
    assert_eq!(throughput.unit.as_deref(), Some("samples/s"));

    let sparsity_pct = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "sparsity_pct")
        .ok_or("missing sparsity_pct")?;
    assert!(approx_eq(
        sparsity_pct.value_f64.ok_or("finite")?,
        45.2,
        1e-6
    ));
    assert_eq!(sparsity_pct.unit.as_deref(), Some("%"));

    let total_tokens = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "total_tokens")
        .ok_or("missing total_tokens")?;
    assert!(approx_eq(
        total_tokens.value_f64.ok_or("finite")?,
        12_345.0,
        1e-6
    ));

    assert_eq!(chunk.extracted_metrics.len(), 6);
    Ok(())
}

#[test]
fn guards_comma_boundaries_and_rejects_malformed_groups_and_numeric_percent_keys()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "loss=0.41, acc=89.2\n",
        "a=1,2\n",
        "x=1,2345\n",
        "pair_bad=1,2\n",
        "four_digit_bad=1,2345\n",
        "100%: 50\n",
        "50%: 25\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing loss")?;
    assert!(approx_eq(loss.value_f64.ok_or("finite")?, 0.41, 1e-9));

    let acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc")
        .ok_or("missing acc")?;
    assert!(approx_eq(acc.value_f64.ok_or("finite")?, 89.2, 1e-9));

    let pair_bad = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "pair_bad")
        .ok_or("missing pair_bad")?;
    assert!(approx_eq(pair_bad.value_f64.ok_or("finite")?, 1.0, 1e-9));

    let four_digit_bad = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "four_digit_bad")
        .ok_or("missing four_digit_bad")?;
    assert!(approx_eq(
        four_digit_bad.value_f64.ok_or("finite")?,
        1.0,
        1e-9
    ));

    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name.contains("100")
                || m.name.contains("50")
                || m.name == "a"
                || m.name == "x")
    );
    assert_eq!(chunk.extracted_metrics.len(), 4);
    Ok(())
}

#[test]
fn extracts_space_separated_scientific_units_with_strict_case_and_key_eating_guards()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Peak VRAM: 18.42 GB | Throughput: 1,234.5 samples/s | Latency: 12.4 ms | Bandwidth: 840.2 GB/s | Compute: 312.5 TFLOPS\n",
        "eval_loss: 0.250, s: 0.5\n",
        "eval_loss_nocomma: 0.250 s=0.5\n",
        "val_loss: 0.250, score: 0.91\n",
        "duration: 4.5 s, power: 350 W, count: 10 S, width: 10 w\n",
        "jitter: 450 \u{00B5}s, overhead: 85 ns, storage: 2.5 TB, mem_gib: 24 GiB, decode: 2,048 tokens/s\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let expected_units: [(&str, f64, Option<&str>); 16] = [
        ("peak_vram", 18.42, Some("GB")),
        ("throughput", 1_234.5, Some("samples/s")),
        ("latency", 12.4, Some("ms")),
        ("bandwidth", 840.2, Some("GB/s")),
        ("compute", 312.5, Some("TFLOPS")),
        ("eval_loss", 0.250, None),
        ("eval_loss_nocomma", 0.250, None),
        ("val_loss", 0.250, None),
        ("score", 0.91, None),
        ("duration", 4.5, Some("s")),
        ("power", 350.0, Some("W")),
        ("count", 10.0, None),
        ("width", 10.0, None),
        ("jitter", 450.0, Some("us")),
        ("overhead", 85.0, Some("ns")),
        ("decode", 2_048.0, Some("tokens/s")),
    ];

    for (name, exp_val, exp_unit) in expected_units {
        let found = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing metric {name}"))?;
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

    let storage = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "storage")
        .ok_or("missing storage")?;
    assert!(approx_eq(storage.value_f64.ok_or("finite")?, 2.5, 1e-6));
    assert_eq!(storage.unit.as_deref(), Some("TB"));

    let mem_gib = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "mem_gib")
        .ok_or("missing mem_gib")?;
    assert!(approx_eq(mem_gib.value_f64.ok_or("finite")?, 24.0, 1e-6));
    assert_eq!(mem_gib.unit.as_deref(), Some("GiB"));

    assert_eq!(chunk.extracted_metrics.len(), 18);
    Ok(())
}

#[test]
fn extracts_split_scoped_parenthesized_metric_groups_without_unprefixed_duplicates()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = "Epoch 5: train (loss: 0.312, acc: 89.2%), val (loss: 0.401, acc: 85.4%)\n";

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert_eq!(
        chunk.extracted_metrics.len(),
        4,
        "expected exactly 4 split-scoped metrics, got {:?}",
        chunk.extracted_metrics
    );

    let expected: [(&str, f64, Option<&str>); 4] = [
        ("train/loss", 0.312, None),
        ("train/acc", 89.2, Some("%")),
        ("val/loss", 0.401, None),
        ("val/acc", 85.4, Some("%")),
    ];

    for (name, exp_val, exp_unit) in expected {
        let found = chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing split metric {name}"))?;
        assert_eq!(found.epoch, Some(5));
        assert!(approx_eq(found.value_f64.ok_or("finite")?, exp_val, 1e-6));
        assert_eq!(found.unit.as_deref(), exp_unit);
    }

    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "loss" || m.name == "acc"),
        "bare unprefixed loss/acc duplicates must not be emitted"
    );
    Ok(())
}

#[test]
fn preserves_imagenet_mnist_tensor_wrappers_and_avoids_double_prefixing()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch: [3][100/500]\tLoss 1.23 (0.98)\tAcc@1 76.50 (74.20)\n",
        "Test set: Average loss: 0.0412, Accuracy: 9842/10000 (98.42%)\n",
        "Step 20: loss = tensor(0.34, device='cuda:0')\n",
        "Epoch 7: test (test/f1: 0.88, test_bleu: 34.1), pretrain (pre_loss: 0.99)\n",
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let avg_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing ImageNet AverageMeter loss")?;
    assert!(approx_eq(avg_loss.value_f64.ok_or("finite")?, 1.23, 1e-6));

    let mnist_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "accuracy")
        .ok_or("missing MNIST accuracy")?;
    assert!(approx_eq(mnist_acc.value_f64.ok_or("finite")?, 98.42, 1e-6));
    assert_eq!(mnist_acc.unit.as_deref(), Some("%"));

    let tensor_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(20))
        .ok_or("missing unwrapped tensor loss")?;
    assert!(approx_eq(
        tensor_loss.value_f64.ok_or("finite")?,
        0.34,
        1e-6
    ));

    let test_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test/f1" && m.epoch == Some(7))
        .ok_or("missing test/f1 without double prefix")?;
    assert!(approx_eq(test_f1.value_f64.ok_or("finite")?, 0.88, 1e-6));

    let test_bleu = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "test_bleu" && m.epoch == Some(7))
        .ok_or("missing test_bleu without double prefix")?;
    assert!(approx_eq(test_bleu.value_f64.ok_or("finite")?, 34.1, 1e-6));

    let pre_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "pre_loss" && m.epoch == Some(7))
        .ok_or("missing pre_loss from non-split pretrain(...)")?;
    assert!(approx_eq(pre_loss.value_f64.ok_or("finite")?, 0.99, 1e-6));
    assert!(
        !chunk
            .extracted_metrics
            .iter()
            .any(|m| m.name == "train/pre_loss"),
        "pretrain must not be split-matched as train"
    );
    Ok(())
}

#[test]
fn split_paren_scanner_is_linear_on_adversarial_unclosed_parens() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = "train ( ".repeat(4096);
    raw.push_str(")\n");

    let start = Instant::now();
    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let elapsed = start.elapsed();

    assert!(!chunk.has_fatal_trace);
    assert!(chunk.extracted_metrics.is_empty());
    assert!(
        elapsed < Duration::from_secs(2),
        "adversarial unclosed split parens took too long: {:?}",
        elapsed
    );
    Ok(())
}
