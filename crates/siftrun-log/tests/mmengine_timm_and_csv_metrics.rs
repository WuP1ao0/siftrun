use std::error::Error;

use siftrun_core::{LogProcessor, LogStream, MetricSpecialValue};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_mmengine_train_val_and_variant_coordinates() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "01/15 12:34:56 - mmengine - INFO - Epoch(train) [3][500/1281]  lr: 1.0000e-04  loss: 0.4125  loss_cls: 0.2100\n",
        "03/15 12:35:00 - mmengine - INFO - Epoch(val) [3][100/100]  coco/bbox_mAP: 0.4120  coco/segm_mAP: 0.3710\n",
        "epoch(eval_det) [ 4/12 ][ 20/40 ]  val_loss: 0.3125\n",
        "Epoch(test) [5][10/10]  Loss 0.2500 (0.2800)  Acc@1 91.50 (90.80)\n",
        "Epoch(train) [7]\n",
        "post_loss: 0.1234\n",
        "Epoch(123) [9][1/2]  invalid_stage_loss: 0.5000\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let train_lr = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lr" && m.epoch == Some(3) && m.step == Some(500))
        .ok_or("missing mmengine train lr")?;
    assert!(approx_eq(train_lr.value_f64.ok_or("finite")?, 1e-4, 1e-9));

    let train_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(3) && m.step == Some(500))
        .ok_or("missing mmengine train loss")?;
    assert!(approx_eq(
        train_loss.value_f64.ok_or("finite")?,
        0.4125,
        1e-6
    ));

    let train_loss_cls = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss_cls" && m.epoch == Some(3) && m.step == Some(500))
        .ok_or("missing mmengine train loss_cls")?;
    assert!(approx_eq(
        train_loss_cls.value_f64.ok_or("finite")?,
        0.2100,
        1e-6
    ));

    let bbox_map = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/bbox_map" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing mmengine val coco/bbox_map")?;
    assert!(approx_eq(bbox_map.value_f64.ok_or("finite")?, 0.4120, 1e-6));

    let segm_map = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "coco/segm_map" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing mmengine val coco/segm_map")?;
    assert!(approx_eq(segm_map.value_f64.ok_or("finite")?, 0.3710, 1e-6));

    let eval_det_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(4) && m.step == Some(20))
        .ok_or("missing mmengine eval_det val_loss")?;
    assert!(approx_eq(
        eval_det_loss.value_f64.ok_or("finite")?,
        0.3125,
        1e-6
    ));

    let avg_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(5) && m.step == Some(10))
        .ok_or("missing mmengine average meter loss")?;
    assert!(approx_eq(avg_loss.value_f64.ok_or("finite")?, 0.2500, 1e-6));

    let avg_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.epoch == Some(5) && m.step == Some(10))
        .ok_or("missing mmengine average meter acc@1")?;
    assert!(approx_eq(avg_acc.value_f64.ok_or("finite")?, 91.50, 1e-6));

    let banner_post = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "post_loss")
        .ok_or("missing post_loss after mmengine banner")?;
    assert_eq!(banner_post.epoch, Some(7));
    assert_eq!(banner_post.step, None);
    assert!(approx_eq(
        banner_post.value_f64.ok_or("finite")?,
        0.1234,
        1e-6
    ));

    let invalid_stage = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "invalid_stage_loss")
        .ok_or("missing invalid_stage_loss")?;
    assert_eq!(invalid_stage.epoch, Some(7));
    assert_eq!(invalid_stage.step, None);

    assert_eq!(chunk.extracted_metrics.len(), 10);
    Ok(())
}

#[test]
fn extracts_timm_coordinates_without_train_fp_and_handles_spaced_test_brackets()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Train: 4 [ 250/1000 (25%)]  Loss: 0.9123 (1.0200)  LR: 5.000e-04\n",
        "2026-03-15 12:00:00 INFO train: 5 [  50/1000 (  5%)]  Time: 0.120 (0.130)  Loss: 0.8012 (0.8500)  LR: 2.500e-04\n",
        "Test: [ 100/100]  Loss: 0.7200 (0.7500)  Acc@1: 79.40 (78.80)\n",
        "Test: [ 200/200 (100%)]  Loss: 0.6800 (0.7100)\n",
        "Train: 6 [ 10/100 (10%)]  Loss 0.6500 (0.7000)\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "train"),
        "timm Train: <epoch> [...] must never emit a train metric FP, got {:?}",
        chunk.extracted_metrics
    );
    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.name == "time"),
        "Time should remain filtered"
    );

    let loss_4 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing timm epoch 4 loss")?;
    assert!(approx_eq(loss_4.value_f64.ok_or("finite")?, 0.9123, 1e-6));

    let lr_4 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lr" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing timm epoch 4 lr")?;
    assert!(approx_eq(lr_4.value_f64.ok_or("finite")?, 5e-4, 1e-9));

    let loss_5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(5) && m.step == Some(50))
        .ok_or("missing timm epoch 5 loss")?;
    assert!(approx_eq(loss_5.value_f64.ok_or("finite")?, 0.8012, 1e-6));

    let lr_5 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "lr" && m.epoch == Some(5) && m.step == Some(50))
        .ok_or("missing timm epoch 5 lr")?;
    assert!(approx_eq(lr_5.value_f64.ok_or("finite")?, 2.5e-4, 1e-9));

    let test_loss_100 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(100) && m.epoch.is_none())
        .ok_or("missing spaced Test: [ 100/100] loss")?;
    assert!(approx_eq(
        test_loss_100.value_f64.ok_or("finite")?,
        0.7200,
        1e-6
    ));

    let test_acc_100 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc@1" && m.step == Some(100) && m.epoch.is_none())
        .ok_or("missing spaced Test: [ 100/100] acc@1")?;
    assert!(approx_eq(
        test_acc_100.value_f64.ok_or("finite")?,
        79.40,
        1e-6
    ));

    let test_loss_200 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(200) && m.epoch.is_none())
        .ok_or("missing Test: [ 200/200 (100%)] loss")?;
    assert!(approx_eq(
        test_loss_200.value_f64.ok_or("finite")?,
        0.6800,
        1e-6
    ));

    let avg_loss_6 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(6) && m.step == Some(10))
        .ok_or("missing timm average meter loss")?;
    assert!(approx_eq(
        avg_loss_6.value_f64.ok_or("finite")?,
        0.6500,
        1e-6
    ));

    assert_eq!(chunk.extracted_metrics.len(), 8);

    let plain_kv = "step=10 train=0.45 val=0.50\n";
    let plain_chunk = processor.process_chunk(LogStream::Stdout, plain_kv.as_bytes());
    let plain_train = plain_chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train" && m.step == Some(10))
        .ok_or("expected non-timm train=0.45 to remain extractable")?;
    assert!(approx_eq(
        plain_train.value_f64.ok_or("finite")?,
        0.45,
        1e-6
    ));
    Ok(())
}

#[test]
fn extracts_strict_header_driven_csv_stdout_tables_and_resets_on_non_csv()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "epoch,step,train_loss,val_loss,val_acc\n",
        "1,100,0.6120,0.5210,82.4\n",
        "2,200,0.4120,0.3450,89.6\n",
        "2,200,0.4120,0.3450,89.6\n",
        "Training finished cleanly.\n",
        "3,300,0.3000,0.2500,91.0\n",
        "\n",
        "Epoch 5/10\n",
        "step,latency (ms),val_acc (%),psnr (dB),grad_norm\n",
        "10,12.4,88.5,31.45,NaN\n",
        "20,1.2s,90.2,inf,-inf\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    assert!(
        !chunk.extracted_metrics.iter().any(|m| m.epoch == Some(3)),
        "trailing numeric row after non-CSV line must not be extracted"
    );

    let t1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_loss" && m.epoch == Some(1) && m.step == Some(100))
        .ok_or("missing csv row 1 train_loss")?;
    assert!(approx_eq(t1.value_f64.ok_or("finite")?, 0.6120, 1e-6));

    let v1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(1) && m.step == Some(100))
        .ok_or("missing csv row 1 val_loss")?;
    assert!(approx_eq(v1.value_f64.ok_or("finite")?, 0.5210, 1e-6));

    let a1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(1) && m.step == Some(100))
        .ok_or("missing csv row 1 val_acc")?;
    assert!(approx_eq(a1.value_f64.ok_or("finite")?, 82.4, 1e-6));

    let t2 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_loss" && m.epoch == Some(2) && m.step == Some(200))
        .ok_or("missing csv row 2 train_loss")?;
    assert!(approx_eq(t2.value_f64.ok_or("finite")?, 0.4120, 1e-6));

    let a2 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(2) && m.step == Some(200))
        .ok_or("missing csv row 2 val_acc")?;
    assert!(approx_eq(a2.value_f64.ok_or("finite")?, 89.6, 1e-6));

    let lat_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(10))
        .ok_or("missing csv latency step 10")?;
    assert_eq!(lat_10.epoch, Some(5));
    assert_eq!(lat_10.unit.as_deref(), Some("ms"));
    assert!(approx_eq(lat_10.value_f64.ok_or("finite")?, 12.4, 1e-6));

    let acc_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.step == Some(10))
        .ok_or("missing csv val_acc step 10")?;
    assert_eq!(acc_10.epoch, Some(5));
    assert_eq!(acc_10.unit.as_deref(), Some("%"));
    assert!(approx_eq(acc_10.value_f64.ok_or("finite")?, 88.5, 1e-6));

    let psnr_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(10))
        .ok_or("missing csv psnr step 10")?;
    assert_eq!(psnr_10.unit.as_deref(), Some("dB"));
    assert!(approx_eq(psnr_10.value_f64.ok_or("finite")?, 31.45, 1e-6));

    let gn_10 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(10))
        .ok_or("missing csv nan grad_norm step 10")?;
    assert_eq!(gn_10.special_value, Some(MetricSpecialValue::Nan));
    assert!(gn_10.is_anomaly);

    let lat_20 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "latency" && m.step == Some(20))
        .ok_or("missing csv latency step 20")?;
    assert_eq!(lat_20.unit.as_deref(), Some("s"));
    assert!(approx_eq(lat_20.value_f64.ok_or("finite")?, 1.2, 1e-6));

    let psnr_20 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "psnr" && m.step == Some(20))
        .ok_or("missing csv inf psnr step 20")?;
    assert_eq!(psnr_20.special_value, Some(MetricSpecialValue::PosInf));
    assert!(psnr_20.is_anomaly);

    let gn_20 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm" && m.step == Some(20))
        .ok_or("missing csv -inf grad_norm step 20")?;
    assert_eq!(gn_20.special_value, Some(MetricSpecialValue::NegInf));
    assert!(gn_20.is_anomaly);

    assert_eq!(chunk.extracted_metrics.len(), 14);
    Ok(())
}

#[test]
fn rejects_comma_prose_random_words_and_malformed_csv_with_zero_false_positives()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "alpha, beta, gamma\n",
        "1.0, 2.0, 3.0\n",
        "foo,bar,baz\n",
        "10,20,30\n",
        "hello, world\n",
        "4, 5\n",
        "epoch,step\n",
        "1,100\n",
        "id,rank,seed\n",
        "1,0,42\n",
        "train loss, val acc\n",
        "0.5, 90.0\n",
        "epoch,step,train_loss\n",
        "1,100,not_numeric\n",
        "2,200,0.45\n",
        "epoch,step,train_loss\n",
        "\n",
        "3,300,0.35\n",
        "epoch,step,train_loss\n",
        "{\"note\": \"reset\"}\n",
        "4,400,0.25\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);
    assert!(
        chunk.extracted_metrics.is_empty(),
        "expected zero false positives from non-CSV prose/malformed rows, got {:?}",
        chunk.extracted_metrics
    );
    Ok(())
}
