use std::error::Error;

use siftrun_log::extract_metrics;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn extracts_torchdiffeq_space_separated_multiword_pipe_metrics_with_steps()
-> Result<(), Box<dyn Error>> {
    let lines: Vec<String> = [
        "Iter 0020 | Total Loss 0.621753",
        "Iter 0040 | Train Loss 0.412 | Val Acc 0.912",
        "Step 100 | Grad Norm 1.25",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let metrics = extract_metrics(&lines);
    let expected: [(&str, f64, i64); 4] = [
        ("total_loss", 0.621753, 20),
        ("train_loss", 0.412, 40),
        ("val_acc", 0.912, 40),
        ("grad_norm", 1.25, 100),
    ];

    assert_eq!(metrics.len(), expected.len(), "got: {metrics:?}");
    for (name, value, step) in expected {
        let metric = metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing torchdiffeq metric {name}"))?;
        assert_eq!(metric.step, Some(step), "unexpected step for {name}");
        assert_eq!(metric.epoch, None, "unexpected epoch for {name}");
        assert!(approx_eq(
            metric.value_f64.ok_or("finite value")?,
            value,
            1e-9
        ));
    }
    Ok(())
}

#[test]
fn rejects_torchdiffeq_non_metric_pipe_segments_and_forbidden_leads() -> Result<(), Box<dyn Error>>
{
    let lines: Vec<String> = [
        "Iter 0020 | Total Time 4.2",
        "Iter 0020 | Batch Size 32",
        "Iter 0020 | Total Items 100",
        "INFO Total Loss 0.5 | Val Acc 0.9",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let metrics = extract_metrics(&lines);
    assert!(
        metrics.is_empty(),
        "unexpected anti-FP metrics: {metrics:?}"
    );
    for forbidden in [
        "total_time",
        "batch_size",
        "total_items",
        "info_total_loss",
        "info_val_acc",
    ] {
        assert!(
            !metrics.iter().any(|m| m.name == forbidden),
            "unexpected false positive {forbidden}"
        );
    }
    Ok(())
}

#[test]
fn rejects_prose_verbs_articles_log_levels_and_invalid_step_coordinates()
-> Result<(), Box<dyn Error>> {
    let cases = [
        "step 10: checking loss 0.5",
        "step 10: INFO train loss 2.3",
        "step 10: batch size 32, total time 4.2",
        "step 10: computing loss 0.5, evaluating acc 0.9",
        "step 10: logging loss 0.5, updating norm 1.2",
        "step 10: the loss 0.5",
        "step 10: with loss 0.5, at loss 0.5",
        "step 10: reached accuracy 0.95",
        "step -5: train loss 1.2",
        "step 10.5: train loss 1.2",
        "Iter 0020 | Checking Loss 0.5",
        "Iter 0020 | The Loss 0.5",
        "Iter 0020 | INFO Total Loss 0.5",
        "Iter 0020 | WARNING Train Loss 0.5",
        "Iter 0020 | ERROR Val Acc 0.9",
        "Iter 0020 | DEBUG Grad Norm 1.0",
        "Iter 0020 | Val Checking Loss 0.5",
    ];

    for line in cases {
        let metrics = extract_metrics(&[line.to_owned()]);
        assert!(
            metrics.is_empty(),
            "expected zero metrics for `{line}`, got: {metrics:?}"
        );
    }
    Ok(())
}

#[test]
fn accepts_allowlisted_three_word_space_multiword_metrics() -> Result<(), Box<dyn Error>> {
    let lines: Vec<String> = [
        "Iter 0020 | Val Total Loss 0.5",
        "Iter 0020 | Train Grad Norm 1.2",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let metrics = extract_metrics(&lines);
    let expected: [(&str, f64, i64); 2] =
        [("val_total_loss", 0.5, 20), ("train_grad_norm", 1.2, 20)];
    assert_eq!(metrics.len(), expected.len(), "got: {metrics:?}");
    for (name, value, step) in expected {
        let metric = metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing allowlisted metric {name}"))?;
        assert_eq!(metric.step, Some(step));
        assert!(approx_eq(
            metric.value_f64.ok_or("finite value")?,
            value,
            1e-9
        ));
    }
    Ok(())
}

#[test]
fn ignores_nanogpt_prepare_stdout_and_keeps_training_metrics() -> Result<(), Box<dyn Error>> {
    let prepare_lines: Vec<String> = [
        "length of dataset in characters: 1,115,394",
        "all the unique characters: ",
        " !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        "vocab size: 65",
        "train has 1,003,854 tokens",
        "val has 111,540 tokens",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let prepare_metrics = extract_metrics(&prepare_lines);
    assert!(
        prepare_metrics.is_empty(),
        "prepare.py should emit zero metrics, got: {prepare_metrics:?}"
    );

    let training_lines: Vec<String> =
        vec!["step 10: train loss 2.3456, val loss 2.4567".to_owned()];
    let training_metrics = extract_metrics(&training_lines);
    let train_loss = training_metrics
        .iter()
        .find(|m| m.name == "train_loss")
        .ok_or_else(|| format!("missing nanoGPT train_loss: {training_metrics:?}"))?;
    let val_loss = training_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing nanoGPT val_loss")?;
    assert!(approx_eq(
        train_loss.value_f64.ok_or("finite train_loss")?,
        2.3456,
        1e-9
    ));
    assert!(approx_eq(
        val_loss.value_f64.ok_or("finite val_loss")?,
        2.4567,
        1e-9
    ));
    assert_eq!(train_loss.step, Some(10));
    assert_eq!(val_loss.step, Some(10));
    Ok(())
}
