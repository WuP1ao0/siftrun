use std::error::Error;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_pytorch_imagenet_progress_meter_train_and_test_lines() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch: [2][500/1281]\tTime  0.312 ( 0.318)\tLoss 1.1234e+00 (1.2450e+00)\tAcc@1  71.40 ( 69.80)\tAcc@5  90.20 ( 89.10)\n",
        "Test: [100/100]\tLoss 8.5120e-01 (8.9100e-01)\tAcc@1  76.25 ( 75.90)\tAcc@5  93.10 ( 92.85)\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "time"),
        "Time meter should be filtered by IGNORED_KEYS"
    );
    assert_eq!(chunk.extracted_metrics.len(), 6);

    let train_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing train loss")?;
    assert!(approx_eq(
        train_loss.value_f64.ok_or("finite train loss")?,
        1.1234,
        1e-6
    ));
    assert!(!train_loss.is_anomaly);

    let train_acc1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing train acc@1")?;
    assert!(approx_eq(
        train_acc1.value_f64.ok_or("finite train acc@1")?,
        71.40,
        1e-6
    ));

    let train_acc5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@5" && m.step == Some(500) && m.epoch == Some(2))
        .ok_or("missing train acc@5")?;
    assert!(approx_eq(
        train_acc5.value_f64.ok_or("finite train acc@5")?,
        90.20,
        1e-6
    ));

    let test_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(100) && m.epoch.is_none())
        .ok_or("missing test loss")?;
    assert!(approx_eq(
        test_loss.value_f64.ok_or("finite test loss")?,
        0.8512,
        1e-6
    ));

    let test_acc1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.step == Some(100) && m.epoch.is_none())
        .ok_or("missing test acc@1")?;
    assert!(approx_eq(
        test_acc1.value_f64.ok_or("finite test acc@1")?,
        76.25,
        1e-6
    ));

    let test_acc5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@5" && m.step == Some(100) && m.epoch.is_none())
        .ok_or("missing test acc@5")?;
    assert!(approx_eq(
        test_acc5.value_f64.ok_or("finite test acc@5")?,
        93.10,
        1e-6
    ));
    Ok(())
}

#[test]
fn extracts_imagenet_variants_data_prec_space_separated_and_anomalies() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch: [ 3/90][  50/1281] Data  0.001 ( 0.002) Loss 0.9410 (1.0200) Prec@1 74.10% (73.50%) Prec@5 91.80% (91.20%)\n",
        "Val: [20/40] Loss NaN (nan) Grad_Norm inf (+inf) Margin -inf (-Infinity)\n",
        "Eval [5/10] Loss 2.5e7 (1.2e6)\n",
        "Epoch [4] Loss 0.612 (0.640)\n",
        "Train: [12/100] Acc@1 81.25 (79.00)\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());

    let data = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "data" && m.step == Some(50) && m.epoch == Some(3))
        .ok_or("missing data meter")?;
    assert!(approx_eq(data.value_f64.ok_or("finite data")?, 0.001, 1e-6));

    let prec1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "prec@1" && m.step == Some(50) && m.epoch == Some(3))
        .ok_or("missing prec@1")?;
    assert_eq!(prec1.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        prec1.value_f64.ok_or("finite prec@1")?,
        74.10,
        1e-6
    ));

    let prec5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "prec@5" && m.step == Some(50) && m.epoch == Some(3))
        .ok_or("missing prec@5")?;
    assert_eq!(prec5.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        prec5.value_f64.ok_or("finite prec@5")?,
        91.80,
        1e-6
    ));

    let nan_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(20))
        .ok_or("missing NaN loss")?;
    assert_eq!(nan_loss.special_value, Some(MetricSpecialValue::Nan));
    assert!(nan_loss.is_anomaly);

    let inf_grad = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(20))
        .ok_or("missing inf grad_norm")?;
    assert_eq!(inf_grad.special_value, Some(MetricSpecialValue::PosInf));
    assert!(inf_grad.is_anomaly);

    let neg_inf_margin = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "margin" && m.step == Some(20))
        .ok_or("missing -inf margin")?;
    assert_eq!(
        neg_inf_margin.special_value,
        Some(MetricSpecialValue::NegInf)
    );
    assert!(neg_inf_margin.is_anomaly);

    let exploding = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(5))
        .ok_or("missing exploding eval loss")?;
    assert!(exploding.is_anomaly);
    assert!(approx_eq(
        exploding.value_f64.ok_or("finite exploding")?,
        2.5e7,
        1.0
    ));

    let single_ep = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(4) && m.step.is_none())
        .ok_or("missing single-bracket epoch loss")?;
    assert!(approx_eq(
        single_ep.value_f64.ok_or("finite single epoch")?,
        0.612,
        1e-6
    ));

    let train_step = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.step == Some(12))
        .ok_or("missing train bracket step acc@1")?;
    assert!(approx_eq(
        train_step.value_f64.ok_or("finite train acc@1")?,
        81.25,
        1e-6
    ));

    assert_eq!(chunk.extracted_metrics.len(), 10);
    Ok(())
}

#[test]
fn rejects_prose_and_error_lines_with_zero_average_meter_false_positives()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 2 finished in 3 seconds (cached)\n",
        "ValueError: expected sequence of length 512 at dim 1 (got 256)\n",
        "ValueError: expected length 512 (got 256)\n",
        "ValueError: expected length 512 (256)\n",
        "FileNotFoundError: missing shard 1 (2)\n",
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB (GPU 0; 23.69 GiB total capacity)\n",
        "INFO loading checkpoint epoch 2 (resume)\n",
        "Epoch 0: 42%|########            | 168/400 [00:01<00:01] Loss 1.5 (1.6)\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(
        chunk.extracted_metrics.is_empty(),
        "expected zero false positives, got {:?}",
        chunk.extracted_metrics
    );
    Ok(())
}

#[test]
fn extracts_ascii_bordered_tables_with_parenthesized_units_and_qualifiers()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "+-------+------------+--------+---------+\n",
        "| Epoch | Loss (CE)  | Val F1 | Acc (%) |\n",
        "+-------+------------+--------+---------+\n",
        "| 3     | 0.4125     | 0.8910 | 88.40   |\n",
        "+-------+------------+--------+---------+\n",
        "Table 1 complete.\n",
        "| 99 | 1.0000 | 0.5000 | 50.00 |\n",
        "\n",
        "+------+--------------+-----------+------------+\n",
        "| Step | Latency (ms) | PSNR (dB) | F1 (macro) |\n",
        "+======+==============+===========+============+\n",
        "| 100  | 12.4         | 31.45     | 0.881      |\n",
        "+------+--------------+-----------+------------+\n",
        "| 200  | 1.2s         | NaN       | 0.902      |\n",
        "+------+--------------+-----------+------------+\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.epoch == Some(99)),
        "non-table line must clear active_table_headers"
    );

    let loss_ce = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss_ce" && m.epoch == Some(3))
        .ok_or("missing bordered table loss_ce")?;
    assert_eq!(loss_ce.step, None);
    assert_eq!(loss_ce.unit, None);
    assert!(approx_eq(
        loss_ce.value_f64.ok_or("finite loss_ce")?,
        0.4125,
        1e-6
    ));

    let val_f1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_f1" && m.epoch == Some(3))
        .ok_or("missing bordered table val_f1")?;
    assert_eq!(val_f1.unit, None);
    assert!(approx_eq(
        val_f1.value_f64.ok_or("finite val_f1")?,
        0.8910,
        1e-6
    ));

    let acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc" && m.epoch == Some(3))
        .ok_or("missing bordered table acc")?;
    assert_eq!(acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(acc.value_f64.ok_or("finite acc")?, 88.40, 1e-6));

    let lat_100 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(100))
        .ok_or("missing step 100 latency")?;
    assert_eq!(lat_100.unit.as_deref(), Some("ms"));
    assert!(approx_eq(
        lat_100.value_f64.ok_or("finite lat_100")?,
        12.4,
        1e-6
    ));

    let psnr_100 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(100))
        .ok_or("missing step 100 psnr")?;
    assert_eq!(psnr_100.unit.as_deref(), Some("dB"));
    assert!(approx_eq(
        psnr_100.value_f64.ok_or("finite psnr_100")?,
        31.45,
        1e-6
    ));

    let f1_macro_100 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "f1_macro" && m.step == Some(100))
        .ok_or("missing step 100 f1_macro")?;
    assert_eq!(f1_macro_100.unit, None);
    assert!(approx_eq(
        f1_macro_100.value_f64.ok_or("finite f1_macro")?,
        0.881,
        1e-6
    ));

    let lat_200 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(200))
        .ok_or("missing step 200 latency")?;
    assert_eq!(lat_200.unit.as_deref(), Some("s"));
    assert!(approx_eq(
        lat_200.value_f64.ok_or("finite lat_200")?,
        1.2,
        1e-6
    ));

    let psnr_200 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(200))
        .ok_or("missing step 200 NaN psnr")?;
    assert_eq!(psnr_200.special_value, Some(MetricSpecialValue::Nan));
    assert!(psnr_200.is_anomaly);
    assert_eq!(psnr_200.unit, None);

    assert_eq!(chunk.extracted_metrics.len(), 9);
    Ok(())
}

#[test]
fn preserves_psql_and_markdown_tables_plus_banner_epoch_for_test_average_meter()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 5/10\n",
        "Test: [10/10]\tLoss 0.301 (0.350)\tAcc@1 89.20 (88.50)\n",
        "+-------+-----------+\n",
        "| Step  | Loss (KL) |\n",
        "|-------+-----------|\n",
        "| 40    | 0.115     |\n",
        "+-------+-----------+\n",
        "\n",
        "| epoch | train_loss | val_acc (%) |\n",
        "| --- | --- | --- |\n",
        "| 6 | 0.210 | 93.4 |\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let test_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(10))
        .ok_or("missing test loss with banner epoch")?;
    assert_eq!(test_loss.epoch, Some(5));
    assert!(approx_eq(
        test_loss.value_f64.ok_or("finite test loss")?,
        0.301,
        1e-6
    ));

    let kl = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss_kl" && m.step == Some(40))
        .ok_or("missing psql table loss_kl")?;
    assert_eq!(kl.epoch, Some(5));
    assert!(approx_eq(kl.value_f64.ok_or("finite kl")?, 0.115, 1e-6));

    let md_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_loss" && m.epoch == Some(6))
        .ok_or("missing markdown train_loss")?;
    assert!(approx_eq(
        md_loss.value_f64.ok_or("finite md_loss")?,
        0.210,
        1e-6
    ));

    let md_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(6))
        .ok_or("missing markdown val_acc")?;
    assert_eq!(md_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        md_acc.value_f64.ok_or("finite md_acc")?,
        93.4,
        1e-6
    ));

    assert_eq!(chunk.extracted_metrics.len(), 5);
    Ok(())
}
