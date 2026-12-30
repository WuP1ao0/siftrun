use std::ffi::OsString;
use std::path::PathBuf;

use crate::{CRATE_NAME, CRATE_VERSION, McpAppError};

pub const ENV_SIFTRUN_WORKSPACE: &str = "SIFTRUN_WORKSPACE";
pub const ENV_SIFTRUN_CONFIG: &str = "SIFTRUN_CONFIG";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Serve(CliOptions),
    Help,
    Version,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliOptions {
    pub workspace: Option<PathBuf>,
    pub config: Option<PathBuf>,
}

pub fn usage_text() -> String {
    format!(
        "{CRATE_NAME} {CRATE_VERSION}\n\
         Usage: {CRATE_NAME} [OPTIONS]\n\n\
         Options:\n\
         \x20 -w, --workspace <PATH>  Workspace root directory (or env {ENV_SIFTRUN_WORKSPACE})\n\
         \x20 -c, --config <PATH>     Path to versioned siftrun.toml (or env {ENV_SIFTRUN_CONFIG})\n\
         \x20 -h, --help              Print help to stderr and exit\n\
         \x20 -V, --version           Print version to stderr and exit"
    )
}

pub fn version_text() -> String {
    format!("{CRATE_NAME} {CRATE_VERSION}")
}

pub fn parse_cli_args<I>(args: I) -> Result<CliAction, McpAppError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut opts = CliOptions::default();

    while let Some(arg) = iter.next() {
        let Some(text) = arg.to_str() else {
            return Err(McpAppError::Cli(
                "unexpected non-UTF-8 positional argument".to_owned(),
            ));
        };
        match text {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-V" | "--version" => return Ok(CliAction::Version),
            "-w" | "--workspace" => {
                let value = iter.next().ok_or_else(|| {
                    McpAppError::Cli(format!("missing value for argument '{text}'"))
                })?;
                if value.is_empty() {
                    return Err(McpAppError::Cli(format!(
                        "empty value for argument '{text}'"
                    )));
                }
                opts.workspace = Some(PathBuf::from(value));
            }
            "-c" | "--config" => {
                let value = iter.next().ok_or_else(|| {
                    McpAppError::Cli(format!("missing value for argument '{text}'"))
                })?;
                if value.is_empty() {
                    return Err(McpAppError::Cli(format!(
                        "empty value for argument '{text}'"
                    )));
                }
                opts.config = Some(PathBuf::from(value));
            }
            other => {
                if let Some(rest) = other.strip_prefix("--workspace=") {
                    if rest.is_empty() {
                        return Err(McpAppError::Cli(
                            "empty value for argument '--workspace='".to_owned(),
                        ));
                    }
                    opts.workspace = Some(PathBuf::from(rest));
                } else if let Some(rest) = other.strip_prefix("--config=") {
                    if rest.is_empty() {
                        return Err(McpAppError::Cli(
                            "empty value for argument '--config='".to_owned(),
                        ));
                    }
                    opts.config = Some(PathBuf::from(rest));
                } else {
                    return Err(McpAppError::Cli(format!(
                        "unrecognized argument '{other}' (run with --help for usage)"
                    )));
                }
            }
        }
    }

    Ok(CliAction::Serve(opts))
}

pub fn resolve_workspace_arg(cli_workspace: Option<PathBuf>) -> Result<PathBuf, McpAppError> {
    if let Some(path) = cli_workspace {
        return Ok(path);
    }
    if let Some(env_path) = std::env::var_os(ENV_SIFTRUN_WORKSPACE)
        && !env_path.is_empty()
    {
        return Ok(PathBuf::from(env_path));
    }
    Ok(std::env::current_dir()?)
}

pub fn resolve_config_arg(cli_config: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = cli_config {
        return Some(path);
    }
    std::env::var_os(ENV_SIFTRUN_CONFIG)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn parse_cli_supports_workspace_config_help_and_version() -> Result<(), Box<dyn Error>> {
        let action = parse_cli_args([
            OsString::from("--workspace"),
            OsString::from("/tmp/ws"),
            OsString::from("--config=/tmp/ws/custom.toml"),
        ])?;
        assert_eq!(
            action,
            CliAction::Serve(CliOptions {
                workspace: Some(PathBuf::from("/tmp/ws")),
                config: Some(PathBuf::from("/tmp/ws/custom.toml")),
            })
        );

        assert_eq!(parse_cli_args([OsString::from("-h")])?, CliAction::Help);
        assert_eq!(
            parse_cli_args([OsString::from("--version")])?,
            CliAction::Version
        );
        assert!(parse_cli_args([OsString::from("--unknown")]).is_err());
        assert!(parse_cli_args([OsString::from("--workspace")]).is_err());
        assert!(parse_cli_args([OsString::from("--config=")]).is_err());
        Ok(())
    }
}
