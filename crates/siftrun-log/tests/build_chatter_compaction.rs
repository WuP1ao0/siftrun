use std::error::Error;
use std::fmt::Write as _;

use siftrun_core::{CompressionStats, LogProcessor, LogStream};
use siftrun_log::DeterministicLogProcessor;

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

#[test]
fn compacts_v10a_build_and_package_chatter_above_90_percent() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let libs = [
        "libssl3",
        "libcurl4",
        "libopenblas0",
        "liblapack3",
        "libgomp1",
        "libnuma1",
        "libnccl2",
        "libnccl-dev",
        "libibverbs1",
        "librdmacm1",
        "libhwloc15",
        "libpmix2",
        "libopenmpi3",
        "libjpeg-turbo8",
        "libpng16-16",
        "libtiff5",
        "libwebp7",
        "libffi8",
        "libsqlite3-0",
        "zlib1g",
    ];
    let mods = [
        "flash_fwd_hdim32",
        "flash_fwd_hdim64",
        "flash_fwd_hdim96",
        "flash_fwd_hdim128",
        "flash_fwd_hdim160",
        "flash_fwd_hdim192",
        "flash_fwd_hdim224",
        "flash_fwd_hdim256",
        "flash_bwd_hdim32",
        "flash_bwd_hdim64",
        "flash_bwd_hdim96",
        "flash_bwd_hdim128",
        "flash_bwd_hdim160",
        "flash_bwd_hdim192",
        "flash_bwd_hdim224",
        "flash_bwd_hdim256",
        "rotary_kernel",
        "rmsnorm_kernel",
        "swiglu_kernel",
        "paged_attn_v1",
        "paged_attn_v2",
        "quant_awq",
        "quant_gptq",
        "quant_fp8",
        "moe_align",
        "moe_topk",
        "fused_adamw",
        "cross_entropy_cuda",
        "layernorm_cuda",
        "softmax_cuda",
    ];
    let crates = [
        "proc-macro2",
        "unicode-ident",
        "quote",
        "syn",
        "serde",
        "serde_json",
        "tokio",
        "bytes",
        "mio",
        "socket2",
        "libc",
        "memchr",
        "aho-corasick",
        "regex-syntax",
        "regex",
        "rayon",
        "crossbeam-utils",
        "num-traits",
        "half",
        "candle-core",
        "safetensors",
        "tokenizers",
    ];

    let mut raw = String::new();
    for lib in libs {
        let _ = writeln!(raw, "Selecting previously unselected package {lib}:amd64.");
        let _ = writeln!(raw, "Unpacking {lib}:amd64 (2.4.1-1ubuntu2) ...");
        let _ = writeln!(raw, "Setting up {lib}:amd64 (2.4.1-1ubuntu2) ...");
    }
    for (idx, module) in mods.iter().enumerate() {
        let pct = ((idx + 1) * 100) / mods.len();
        let _ = writeln!(
            raw,
            "[{pct:3}%] Building CXX object csrc/CMakeFiles/ext.dir/{module}.cu.o"
        );
    }
    for (idx, crate_name) in crates.iter().enumerate() {
        let _ = writeln!(raw, "   Compiling {crate_name} v0.{}.0", idx + 1);
    }
    for p in (10..=100).step_by(10) {
        let _ = writeln!(
            raw,
            "Receiving objects: {p:3}% ({}/1000), {:.2} MiB | 14.20 MiB/s",
            p * 10,
            (p as f64) * 0.4
        );
    }
    for p in (10..=100).step_by(10) {
        let _ = writeln!(raw, "Resolving deltas: {p:3}% ({}/500)", p * 5);
    }
    raw.push_str("Build complete: extension_ready=1\n");

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(!chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.90,
        "expected >= 0.90 compression on v10a build chatter, got {} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    assert!(
        chunk
            .compacted_text
            .contains("Build complete: extension_ready=1")
    );
    Ok(())
}

#[test]
fn compacts_full_mixed_apt_cmake_ninja_cargo_extract_git_workload_above_90_percent()
-> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for i in 1..=20 {
        let _ = writeln!(
            raw,
            "Get:{i} http://archive.ubuntu.com/ubuntu jammy/main amd64 libcuda-pkg-{i} amd64 12.1.{i}-1ubuntu2 [{} kB]",
            1200 + i * 37
        );
    }
    for i in 1..=20 {
        let _ = writeln!(
            raw,
            "Selecting previously unselected package libcuda-pkg-{i}:amd64."
        );
        let _ = writeln!(
            raw,
            "Preparing to unpack .../libcuda-pkg-{i}_12.1.{i}-1ubuntu2_amd64.deb ..."
        );
        let _ = writeln!(
            raw,
            "Unpacking libcuda-pkg-{i}:amd64 (12.1.{i}-1ubuntu2) ..."
        );
    }
    for i in 1..=20 {
        let _ = writeln!(
            raw,
            "Setting up libcuda-pkg-{i}:amd64 (12.1.{i}-1ubuntu2) ..."
        );
    }

    for i in 1..=6 {
        let _ = writeln!(raw, "Scanning dependencies of target flash_kernel_{i}");
    }
    for i in 1..=12 {
        let pct = i * 4;
        let _ = writeln!(
            raw,
            "[{pct:3}%] Building CXX object csrc/CMakeFiles/ext.dir/cxx_unit_{i}.cpp.o"
        );
    }
    for i in 1..=14 {
        let _ = writeln!(
            raw,
            "[{i}/50] Building CUDA object csrc/CMakeFiles/ext.dir/cuda_kernel_{i}.cu.o"
        );
    }
    for i in 1..=4 {
        let pct = 92 + i * 2;
        let _ = writeln!(
            raw,
            "[{pct:3}%] Linking CXX shared library libflash_ext_{i}.so"
        );
    }

    for i in 1..=8 {
        let _ = writeln!(raw, "  Downloaded dep_crate_{i} v1.{i}.0");
    }
    for i in 1..=8 {
        let _ = writeln!(raw, "   Compiling dep_crate_{i} v1.{i}.0");
    }
    for i in 1..=8 {
        let _ = writeln!(
            raw,
            "    Checking workspace_mod_{i} v0.{i}.0 (/workspace/mod_{i})"
        );
    }

    for i in 1..=15 {
        let _ = writeln!(
            raw,
            "Extracting conda-pkg-{i}-2.3.{i}-py311_cuda12.1.conda: 100%"
        );
    }

    for p in (10..=100).step_by(10) {
        let _ = writeln!(
            raw,
            "Receiving objects: {p:3}% ({}/1000), {:.2} MiB | 18.50 MiB/s",
            p * 10,
            (p as f64) * 0.5
        );
    }
    for p in (10..=100).step_by(10) {
        let _ = writeln!(raw, "Resolving deltas: {p:3}% ({}/500)", p * 5);
    }

    let chunk = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        chunk.raw_bytes as u64,
        chunk.compacted_bytes as u64,
        chunk.has_fatal_trace,
    );

    assert!(!chunk.has_fatal_trace);
    assert!(
        stats.compression_ratio >= 0.90,
        "expected >= 0.90 compression on mixed build workload, got {} ({} -> {} bytes)",
        stats.compression_ratio,
        chunk.raw_bytes,
        chunk.compacted_bytes
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    Ok(())
}

#[test]
fn preserves_embedded_and_trailing_fatal_build_and_apt_errors_intact() -> Result<(), Box<dyn Error>>
{
    let processor = DeterministicLogProcessor::new();
    let mut raw = String::new();

    for i in 1..=20 {
        let _ = writeln!(
            raw,
            "Get:{i} http://archive.ubuntu.com/ubuntu jammy/main amd64 libfoo-{i} amd64 1.0.{i} [500 kB]"
        );
    }
    raw.push_str("E: Unable to locate package libfoo-dev\n");
    for i in 1..=20 {
        let _ = writeln!(
            raw,
            "Selecting previously unselected package libbar-{i}:amd64."
        );
        let _ = writeln!(raw, "Unpacking libbar-{i}:amd64 (1.2.{i}-1) ...");
        let _ = writeln!(raw, "Setting up libbar-{i}:amd64 (1.2.{i}-1) ...");
    }
    for i in 1..=25 {
        let _ = writeln!(
            raw,
            "[{i}/50] Building CUDA object csrc/CMakeFiles/ext.dir/attn_{i}.cu.o"
        );
    }
    raw.push_str("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined\n");
    raw.push_str("ninja: build stopped: subcommand failed.\n");
    for i in 1..=15 {
        let _ = writeln!(raw, "   Compiling helper_{i} v0.{i}.0");
    }

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(
        chunk
            .compacted_text
            .contains("E: Unable to locate package libfoo-dev")
    );
    assert!(
        chunk
            .compacted_text
            .contains("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined")
    );
    assert!(
        chunk
            .compacted_text
            .contains("ninja: build stopped: subcommand failed.")
    );
    assert!(chunk.compacted_text.contains("[repeated "));
    Ok(())
}

#[test]
fn leaves_training_metrics_warnings_and_tracebacks_unaffected() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let raw = concat!(
        "step=1 loss=2.1\n",
        "step=2 loss=1.85\n",
        "/workspace/train.py:42: UserWarning: custom lr schedule override\n",
        "Traceback (most recent call last):\n",
        "  File \"/workspace/train.py\", line 99, in main\n",
        "    loss.backward()\n",
        "RuntimeError: expected scalar type Half but found Float\n"
    );

    let chunk = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    assert!(chunk.has_fatal_trace);
    assert!(chunk.compacted_text.contains("step=1 loss=2.1"));
    assert!(chunk.compacted_text.contains("step=2 loss=1.85"));
    assert!(
        chunk
            .compacted_text
            .contains("/workspace/train.py:42: UserWarning: custom lr schedule override")
    );
    assert!(
        chunk
            .compacted_text
            .contains("RuntimeError: expected scalar type Half but found Float")
    );

    let step1_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(1))
        .ok_or("missing step 1 loss")?;
    assert!(approx_eq(step1_loss.value_f64.ok_or("finite")?, 2.1, 1e-6));

    let step2_loss = chunk
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.step == Some(2))
        .ok_or("missing step 2 loss")?;
    assert!(approx_eq(step2_loss.value_f64.ok_or("finite")?, 1.85, 1e-6));
    Ok(())
}
