use std::collections::BTreeMap;

use siftrun_core::{CoreError, validate_env_map, validate_relative_path};

pub fn posix_shell_quote(arg: &str) -> Result<String, CoreError> {
    if arg.contains('\0') {
        return Err(CoreError::InvalidInput(
            "shell argument must not contain NUL byte".to_owned(),
        ));
    }
    if arg.is_empty() {
        return Ok("''".to_owned());
    }
    let mut quoted = String::with_capacity(arg.len().saturating_add(2));
    quoted.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(ch);
        }
    }
    quoted.push('\'');
    Ok(quoted)
}

pub fn is_valid_posix_env_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn build_remote_exec_command(
    remote_workdir: &str,
    cwd_rel: &str,
    env: &BTreeMap<String, String>,
    command: &[String],
) -> Result<String, CoreError> {
    let base_dir = remote_workdir.trim();
    if base_dir.is_empty() {
        return Err(CoreError::InvalidInput(
            "remote_workdir must not be empty".to_owned(),
        ));
    }
    if base_dir.contains('\0') {
        return Err(CoreError::InvalidInput(
            "remote_workdir must not contain NUL byte".to_owned(),
        ));
    }
    if command.is_empty() || command[0].trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "command must contain a non-empty executable".to_owned(),
        ));
    }

    let normalized_cwd = validate_relative_path(cwd_rel)?;
    validate_env_map(env)?;

    let effective_dir = if normalized_cwd == "." {
        base_dir.to_owned()
    } else if base_dir == "/" {
        format!("/{normalized_cwd}")
    } else {
        format!("{}/{}", base_dir.trim_end_matches('/'), normalized_cwd)
    };

    let mut script = String::new();
    script.push_str("cd -- ");
    script.push_str(&posix_shell_quote(&effective_dir)?);

    if !env.is_empty() {
        script.push_str(" && export");
        for (key, value) in env {
            if !is_valid_posix_env_key(key) {
                return Err(CoreError::InvalidInput(format!(
                    "invalid POSIX environment variable key: {key}"
                )));
            }
            script.push(' ');
            script.push_str(key);
            script.push('=');
            script.push_str(&posix_shell_quote(value)?);
        }
    }

    script.push_str(" && exec --");
    for arg in command {
        script.push(' ');
        script.push_str(&posix_shell_quote(arg)?);
    }

    Ok(script)
}
