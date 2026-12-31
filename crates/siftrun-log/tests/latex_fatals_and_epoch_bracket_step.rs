use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{LogProcessor, LogStream};
use siftrun_log::{CompactionConfig, DeterministicLogProcessor};

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn classifies_all_latex_fatal_families_and_protects_tex_line_pointer_continuations()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    let fatal_samples = [
        "! Undefined control sequence.\nl.42 \\badmacro{x}\n",
        "! Emergency stop.\n<*> main.tex\n",
        "! Missing $ inserted.\nl.108\n",
        "! Extra }, or forgotten $.\n  \\end{equation}\n",
        "! Misplaced alignment tab character &.\nl.77 a & b & c \\\\\n",
        "! Runaway argument?\n<argument> \\textbf{unclosed\n",
        "! File ended while scanning use of \\foo.\n<recently read> \\foo\n",
        "! Too many }'s.\nl.215 \\alpha}}\n",
        "! LaTeX Error: File 'foo.sty' not found.\nl.5 \\usepackage{foo}\n",
        "! Package hyperref Error: Wrong driver.\nl.19 \\hypersetup{colorlinks}\n",
    ];

    for sample in fatal_samples {
        let mut raw = String::new();
        for idx in 1..=6 {
            let _ = writeln!(raw, "INFO pdflatex pass 1 step {idx} building page {idx}");
        }
        raw.push_str(sample);
        for idx in 1..=6 {
            let _ = writeln!(raw, "INFO teardown cleanup item {idx} complete");
        }

        let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
        assert!(
            chunk.has_fatal_trace,
            "expected has_fatal_trace=true for sample: {sample:?}"
        );
        for expected_line in sample.lines() {
            assert!(
                chunk.compacted_text.contains(expected_line),
                "expected protected line {expected_line:?} in compacted output:\n{}",
                chunk.compacted_text
            );
        }
        assert!(
            chunk.compacted_text.contains("[repeated "),
            "expected repetitive teardown lines to fold for sample: {sample:?}"
        );
        assert!(
            !chunk
                .compacted_text
                .contains("INFO teardown cleanup item 3 complete"),
            "teardown line must not be protected by TeX continuation:\n{}",
            chunk.compacted_text
        );
    }

    Ok(())
}

#[test]
fn rejects_benign_exclamation_lines_and_bounds_tex_continuation_at_four_lines()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::with_config(CompactionConfig {
        context_before_fatal: 0,
        context_after_fatal: 0,
        ..CompactionConfig::default()
    });

    for benign in [
        "! ready\n",
        "! ready to train\n",
        "loss improved!\n",
        "! Package hyperref Info: Hyper figures ON\n",
        "l.42 \\badmacro{x}\n",
    ] {
        let chunk = processor.process_chunk(LogStream::Stdout, benign.as_bytes());
        assert!(
            !chunk.has_fatal_trace,
            "expected has_fatal_trace=false for benign line: {benign:?}"
        );
    }

    let mut bounded_raw = String::from("! Undefined control sequence.\n");
    for idx in 1..=8 {
        let _ = writeln!(bounded_raw, "  tex context detail line {idx}");
    }
    let bounded_chunk = processor.process_chunk(LogStream::Stderr, bounded_raw.as_bytes());
    assert!(bounded_chunk.has_fatal_trace);
    for idx in 1..=4 {
        let expected = format!("  tex context detail line {idx}");
        assert!(
            bounded_chunk.compacted_text.contains(&expected),
            "expected bounded TeX context line {idx} to remain protected"
        );
    }
    assert!(
        bounded_chunk.compacted_text.contains("[repeated "),
        "lines past the 4-line TeX continuation cap must be foldable"
    );

    let mut blank_reset_raw = String::from("! Undefined control sequence.\nl.42 \\badmacro{x}\n\n");
    for idx in 1..=6 {
        let _ = writeln!(blank_reset_raw, "  indented post blank line {idx}");
    }
    let blank_chunk = processor.process_chunk(LogStream::Stderr, blank_reset_raw.as_bytes());
    assert!(blank_chunk.has_fatal_trace);
    assert!(blank_chunk.compacted_text.contains("l.42 \\badmacro{x}"));
    assert!(
        blank_chunk.compacted_text.contains("[repeated "),
        "blank line must reset TeX continuation before subsequent indented lines"
    );

    Ok(())
}

#[test]
fn extracts_epoch_bracket_step_coordinates_and_preserves_regression_guards()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "Epoch 3 [100/500]: loss=0.4123 (0.4510) | acc1=78.40% (76.20%)\n",
        "Epoch 4/10 [250/500]: val_loss=0.3105 | val_acc=84.10%\n",
        "epoch: 5 / 10 [ 300 / 500 ]: train_loss=0.2200\n",
        "Epoch 6[400/500] eval_loss=0.1900\n",
        "Epoch 7 [120/500], Step [55/200]: override_loss=0.3300\n",
        "Epoch [3/10], Step [50/200]: pytorch_loss=0.5000\n",
        "Epoch [3/10]: epoch_only_loss=0.6000\n",
        "Epoch: [2][500/1281]\tLoss 1.23 (1.45)\n",
        "Epoch(train) [8][600/1281] mm_loss: 0.7100\n"
    );

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!chunk.has_fatal_trace);

    let v22_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing Epoch 3 [100/500] loss")?;
    assert!(approx_eq(
        v22_loss.value_f64.ok_or("finite v22_loss")?,
        0.4123,
        1e-6
    ));

    let v22_acc1 = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc1" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing Epoch 3 [100/500] acc1")?;
    assert_eq!(v22_acc1.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        v22_acc1.value_f64.ok_or("finite v22_acc1")?,
        78.40,
        1e-6
    ));

    let v22_val_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing Epoch 4/10 [250/500] val_loss")?;
    assert!(approx_eq(
        v22_val_loss.value_f64.ok_or("finite v22_val_loss")?,
        0.3105,
        1e-6
    ));

    let v22_val_acc = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing Epoch 4/10 [250/500] val_acc")?;
    assert_eq!(v22_val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        v22_val_acc.value_f64.ok_or("finite v22_val_acc")?,
        84.10,
        1e-6
    ));

    let spaced = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "train_loss" && m.epoch == Some(5) && m.step == Some(300))
        .ok_or("missing spaced Epoch: 5 / 10 [ 300 / 500 ] train_loss")?;
    assert!(approx_eq(
        spaced.value_f64.ok_or("finite train_loss")?,
        0.2200,
        1e-6
    ));

    let compact = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "eval_loss" && m.epoch == Some(6) && m.step == Some(400))
        .ok_or("missing Epoch 6[400/500] eval_loss")?;
    assert!(approx_eq(
        compact.value_f64.ok_or("finite eval_loss")?,
        0.1900,
        1e-6
    ));

    let explicit_step = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "override_loss")
        .ok_or("missing override_loss")?;
    assert_eq!(explicit_step.epoch, Some(7));
    assert_eq!(explicit_step.step, Some(55));

    let pytorch = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "pytorch_loss")
        .ok_or("missing pytorch_loss")?;
    assert_eq!(pytorch.epoch, Some(3));
    assert_eq!(pytorch.step, Some(50));

    let epoch_only = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "epoch_only_loss")
        .ok_or("missing epoch_only_loss")?;
    assert_eq!(epoch_only.epoch, Some(3));
    assert_eq!(epoch_only.step, None);

    let imagenet = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(2) && m.step == Some(500))
        .ok_or("missing ImageNet Epoch: [2][500/1281] Loss")?;
    assert!(approx_eq(
        imagenet.value_f64.ok_or("finite imagenet loss")?,
        1.23,
        1e-6
    ));

    let mmengine = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "mm_loss")
        .ok_or("missing MMEngine mm_loss")?;
    assert_eq!(mmengine.epoch, Some(8));
    assert_eq!(mmengine.step, Some(600));

    let standalone = processor.process_chunk(LogStream::Stdout, b"INFO [1/2] loss=0.5\n");
    assert!(!standalone.has_fatal_trace);
    let standalone_loss = standalone
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing standalone INFO [1/2] loss")?;
    assert_eq!(standalone_loss.epoch, None);
    assert_eq!(standalone_loss.step, None);
    assert!(approx_eq(
        standalone_loss.value_f64.ok_or("finite standalone loss")?,
        0.5,
        1e-6
    ));

    let non_adjacent =
        processor.process_chunk(LogStream::Stdout, b"Epoch 3 done [1/2] loss=0.75\n");
    let non_adjacent_loss = non_adjacent
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing non-adjacent Epoch 3 done [1/2] loss")?;
    assert_eq!(non_adjacent_loss.epoch, Some(3));
    assert_eq!(non_adjacent_loss.step, None);

    Ok(())
}
