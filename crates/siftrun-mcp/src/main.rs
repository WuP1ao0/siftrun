use std::ffi::OsString;
use std::process::ExitCode;
use std::time::Duration;

use siftrun_mcp::McpAppError;
use siftrun_mcp::cli::{
    CliAction, parse_cli_args, resolve_auditor_overrides, resolve_config_arg,
    resolve_workspace_arg, usage_text, version_text,
};
use siftrun_mcp::config::load_workspace_with_overrides;
use siftrun_mcp::install::{HomePaths, run_doctor, run_install, run_uninstall};
use siftrun_mcp::runtime::bootstrap_runtime;
use siftrun_mcp::transport::serve_stdio;

const RUNTIME_SHUTDOWN_GRACE: Duration = Duration::from_millis(200);

fn run(args: impl IntoIterator<Item = OsString>) -> Result<(), McpAppError> {
    let options = match parse_cli_args(args)? {
        CliAction::Help => {
            eprintln!("{}", usage_text());
            return Ok(());
        }
        CliAction::Version => {
            eprintln!("{}", version_text());
            return Ok(());
        }
        CliAction::Install(opts) => {
            let current_exe = std::env::current_exe()?;
            let paths = HomePaths::from_env();
            for line in run_install(&current_exe, &paths, &opts)? {
                eprintln!("{line}");
            }
            return Ok(());
        }
        CliAction::Uninstall(opts) => {
            let paths = HomePaths::from_env();
            for line in run_uninstall(&paths, &opts)? {
                eprintln!("{line}");
            }
            return Ok(());
        }
        CliAction::Doctor(opts) => {
            let current_exe = std::env::current_exe()?;
            let paths = HomePaths::from_env();
            for line in run_doctor(&current_exe, &paths, &opts)? {
                eprintln!("{line}");
            }
            return Ok(());
        }
        CliAction::Serve(opts) => opts,
    };

    let auditor_overrides = resolve_auditor_overrides(&options)?;
    let workspace_root = resolve_workspace_arg(options.workspace)?;
    let explicit_config = resolve_config_arg(options.config);
    let loaded = load_workspace_with_overrides(
        &workspace_root,
        explicit_config.as_deref(),
        &auditor_overrides,
    )?;
    let bootstrapped = bootstrap_runtime(loaded)?;

    if !bootstrapped.recovered_orphans.is_empty() {
        eprintln!(
            "siftrun-mcp recovered {} stale running experiment(s) as orphaned",
            bootstrapped.recovered_orphans.len()
        );
    }

    let tokio_runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let serve_result = tokio_runtime.block_on(serve_stdio(bootstrapped.runtime));
    tokio_runtime.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    serve_result
}

fn main() -> ExitCode {
    match run(std::env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("siftrun-mcp fatal: {err}");
            ExitCode::FAILURE
        }
    }
}
