use std::ffi::OsString;
use std::path::PathBuf;

use crate::{CRATE_NAME, CRATE_VERSION, McpAppError};

pub const ENV_SIFTRUN_WORKSPACE: &str = "SIFTRUN_WORKSPACE";
pub const ENV_SIFTRUN_CONFIG: &str = "SIFTRUN_CONFIG";
pub const ENV_SIFTRUN_AUDITOR_KIND: &str = "SIFTRUN_AUDITOR_KIND";
pub const ENV_SIFTRUN_AUDITOR_BIN: &str = "SIFTRUN_AUDITOR_BIN";
pub const ENV_SIFTRUN_AUDITOR_DIR: &str = "SIFTRUN_AUDITOR_DIR";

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
    pub auditor_kind: Option<String>,
    pub auditor_bin: Option<PathBuf>,
    pub auditor_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuditorLayerOverrides {
    pub kind: Option<String>,
    pub executable: Option<PathBuf>,
    pub dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuditorOverrides {
    pub cli: AuditorLayerOverrides,
    pub env: AuditorLayerOverrides,
}

pub fn usage_text() -> String {
    format!(
        "{CRATE_NAME} {CRATE_VERSION}\n\
         Usage: {CRATE_NAME} [OPTIONS]\n\n\
         Options:\n\
         \x20 -w, --workspace <PATH>            Workspace root directory (or env {ENV_SIFTRUN_WORKSPACE})\n\
         \x20 -c, --config <PATH>               Path to versioned siftrun.toml (or env {ENV_SIFTRUN_CONFIG})\n\
         \x20     --auditor-kind <noop|manusift> External auditor kind (or env {ENV_SIFTRUN_AUDITOR_KIND})\n\
         \x20     --auditor-bin <PATH>          Override auditor executable path (or env {ENV_SIFTRUN_AUDITOR_BIN})\n\
         \x20     --auditor-dir <PATH>          External ManuSift repo directory (or env {ENV_SIFTRUN_AUDITOR_DIR})\n\
         \x20 -h, --help                        Print help to stderr and exit\n\
         \x20 -V, --version                     Print version to stderr and exit"
    )
}

pub fn version_text() -> String {
    format!("{CRATE_NAME} {CRATE_VERSION}")
}

fn require_next_path(
    iter: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> Result<PathBuf, McpAppError> {
    let value = iter
        .next()
        .ok_or_else(|| McpAppError::Cli(format!("missing value for argument '{flag}'")))?;
    if value.is_empty() {
        return Err(McpAppError::Cli(format!(
            "empty value for argument '{flag}'"
        )));
    }
    Ok(PathBuf::from(value))
}

fn require_next_utf8(
    iter: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> Result<String, McpAppError> {
    let value = iter
        .next()
        .ok_or_else(|| McpAppError::Cli(format!("missing value for argument '{flag}'")))?;
    if value.is_empty() {
        return Err(McpAppError::Cli(format!(
            "empty value for argument '{flag}'"
        )));
    }
    value
        .into_string()
        .map_err(|_| McpAppError::Cli(format!("non-UTF-8 value for argument '{flag}'")))
}

fn require_inline_value<'a>(rest: &'a str, flag: &str) -> Result<&'a str, McpAppError> {
    if rest.is_empty() {
        return Err(McpAppError::Cli(format!(
            "empty value for argument '{flag}'"
        )));
    }
    Ok(rest)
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
                opts.workspace = Some(require_next_path(&mut iter, text)?);
            }
            "-c" | "--config" => {
                opts.config = Some(require_next_path(&mut iter, text)?);
            }
            "--auditor-kind" => {
                opts.auditor_kind = Some(require_next_utf8(&mut iter, text)?);
            }
            "--auditor-bin" => {
                opts.auditor_bin = Some(require_next_path(&mut iter, text)?);
            }
            "--auditor-dir" => {
                opts.auditor_dir = Some(require_next_path(&mut iter, text)?);
            }
            other => {
                if let Some(rest) = other.strip_prefix("--workspace=") {
                    opts.workspace =
                        Some(PathBuf::from(require_inline_value(rest, "--workspace=")?));
                } else if let Some(rest) = other.strip_prefix("--config=") {
                    opts.config = Some(PathBuf::from(require_inline_value(rest, "--config=")?));
                } else if let Some(rest) = other.strip_prefix("--auditor-kind=") {
                    opts.auditor_kind =
                        Some(require_inline_value(rest, "--auditor-kind=")?.to_owned());
                } else if let Some(rest) = other.strip_prefix("--auditor-bin=") {
                    opts.auditor_bin =
                        Some(PathBuf::from(require_inline_value(rest, "--auditor-bin=")?));
                } else if let Some(rest) = other.strip_prefix("--auditor-dir=") {
                    opts.auditor_dir =
                        Some(PathBuf::from(require_inline_value(rest, "--auditor-dir=")?));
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

pub fn resolve_auditor_overrides(
    cli_options: &CliOptions,
) -> Result<AuditorOverrides, McpAppError> {
    resolve_auditor_overrides_with_env(cli_options, |key| std::env::var_os(key))
}

pub fn resolve_auditor_overrides_with_env<F>(
    cli_options: &CliOptions,
    mut env_get: F,
) -> Result<AuditorOverrides, McpAppError>
where
    F: FnMut(&str) -> Option<OsString>,
{
    let env_kind = match env_get(ENV_SIFTRUN_AUDITOR_KIND) {
        Some(raw) if !raw.is_empty() => {
            let text = raw.into_string().map_err(|_| {
                McpAppError::Config(format!("{ENV_SIFTRUN_AUDITOR_KIND} must be valid UTF-8"))
            })?;
            Some(text)
        }
        _ => None,
    };
    let env_bin = env_get(ENV_SIFTRUN_AUDITOR_BIN)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let env_dir = env_get(ENV_SIFTRUN_AUDITOR_DIR)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);

    Ok(AuditorOverrides {
        cli: AuditorLayerOverrides {
            kind: cli_options.auditor_kind.clone(),
            executable: cli_options.auditor_bin.clone(),
            dir: cli_options.auditor_dir.clone(),
        },
        env: AuditorLayerOverrides {
            kind: env_kind,
            executable: env_bin,
            dir: env_dir,
        },
    })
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
                auditor_kind: None,
                auditor_bin: None,
                auditor_dir: None,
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

    #[test]
    fn parse_cli_supports_auditor_flags_in_both_forms() -> Result<(), Box<dyn Error>> {
        let separated = parse_cli_args([
            OsString::from("--auditor-kind"),
            OsString::from("manusift"),
            OsString::from("--auditor-bin"),
            OsString::from("/opt/python"),
            OsString::from("--auditor-dir"),
            OsString::from("/opt/ManuSift"),
        ])?;
        assert_eq!(
            separated,
            CliAction::Serve(CliOptions {
                workspace: None,
                config: None,
                auditor_kind: Some("manusift".to_owned()),
                auditor_bin: Some(PathBuf::from("/opt/python")),
                auditor_dir: Some(PathBuf::from("/opt/ManuSift")),
            })
        );

        let inline = parse_cli_args([
            OsString::from("--auditor-kind=noop"),
            OsString::from("--auditor-bin=/usr/bin/python3"),
            OsString::from("--auditor-dir=/srv/manusift"),
        ])?;
        assert_eq!(
            inline,
            CliAction::Serve(CliOptions {
                workspace: None,
                config: None,
                auditor_kind: Some("noop".to_owned()),
                auditor_bin: Some(PathBuf::from("/usr/bin/python3")),
                auditor_dir: Some(PathBuf::from("/srv/manusift")),
            })
        );

        assert!(parse_cli_args([OsString::from("--auditor-kind")]).is_err());
        assert!(parse_cli_args([OsString::from("--auditor-kind=")]).is_err());
        assert!(parse_cli_args([OsString::from("--auditor-bin")]).is_err());
        assert!(parse_cli_args([OsString::from("--auditor-bin=")]).is_err());
        assert!(parse_cli_args([OsString::from("--auditor-dir")]).is_err());
        assert!(parse_cli_args([OsString::from("--auditor-dir=")]).is_err());

        let usage = usage_text();
        assert!(usage.contains("--auditor-kind"));
        assert!(usage.contains("--auditor-bin"));
        assert!(usage.contains("--auditor-dir"));
        assert!(usage.contains(ENV_SIFTRUN_AUDITOR_KIND));
        assert!(usage.contains(ENV_SIFTRUN_AUDITOR_BIN));
        assert!(usage.contains(ENV_SIFTRUN_AUDITOR_DIR));
        Ok(())
    }

    #[test]
    fn resolve_auditor_overrides_captures_cli_and_env_layers() -> Result<(), Box<dyn Error>> {
        let cli = CliOptions {
            workspace: None,
            config: None,
            auditor_kind: Some("manusift".to_owned()),
            auditor_bin: None,
            auditor_dir: Some(PathBuf::from("/cli/ms")),
        };
        let overrides = resolve_auditor_overrides_with_env(&cli, |key| match key {
            ENV_SIFTRUN_AUDITOR_KIND => Some(OsString::from("noop")),
            ENV_SIFTRUN_AUDITOR_BIN => Some(OsString::from("/env/python")),
            ENV_SIFTRUN_AUDITOR_DIR => Some(OsString::from("")),
            _ => None,
        })?;
        assert_eq!(overrides.cli.kind.as_deref(), Some("manusift"));
        assert_eq!(overrides.cli.executable, None);
        assert_eq!(overrides.cli.dir, Some(PathBuf::from("/cli/ms")));
        assert_eq!(overrides.env.kind.as_deref(), Some("noop"));
        assert_eq!(overrides.env.executable, Some(PathBuf::from("/env/python")));
        assert_eq!(overrides.env.dir, None);
        Ok(())
    }
}
