use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::constants::{CONFIG_SCHEMA_VERSION, DEFAULT_TIMEOUT_SECS, MAX_SLURM_EXTRA_ARGS};
use crate::error::CoreError;
use crate::ids::{WorkspaceId, validate_relative_path, validate_timeout_secs};

const FORBIDDEN_SBATCH_FLAGS: &[&str] = &[
    "--uid",
    "--gid",
    "--export",
    "--export-file",
    "--wrap",
    "--chdir",
    "-d",
    "--get-user-env",
    "sudo",
];

const FORBIDDEN_SBATCH_LONG_FLAGS: &[&str] = &[
    "--uid",
    "--gid",
    "--export",
    "--export-file",
    "--wrap",
    "--chdir",
    "--get-user-env",
];

fn default_ssh_port() -> u16 {
    22
}

fn default_db_rel_path() -> String {
    ".siftrun/state.sqlite3".to_owned()
}

fn default_artifacts_rel_dir() -> String {
    ".siftrun/artifacts".to_owned()
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

pub(crate) fn is_shell_metachar(ch: char) -> bool {
    matches!(
        ch,
        ';' | '&'
            | '|'
            | '$'
            | '`'
            | '('
            | ')'
            | '<'
            | '>'
            | '\''
            | '"'
            | '\\'
            | '*'
            | '?'
            | '['
            | ']'
            | '{'
            | '}'
            | '!'
            | '~'
            | '#'
    )
}

fn validate_safe_token(field: &str, value: &str) -> Result<(), CoreError> {
    if value.is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    if value.starts_with('-') {
        return Err(CoreError::InvalidInput(format!(
            "{field} must not start with '-'"
        )));
    }
    if value
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_shell_metachar(ch))
    {
        return Err(CoreError::InvalidInput(format!(
            "{field} contains forbidden characters"
        )));
    }
    Ok(())
}

fn validate_remote_workdir(profile_name: &str, workdir: &str) -> Result<(), CoreError> {
    if workdir.is_empty()
        || workdir.starts_with('-')
        || workdir
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace() || (is_shell_metachar(ch) && ch != '~'))
    {
        return Err(CoreError::InvalidInput(format!(
            "slurm profile '{profile_name}' has invalid remote_workdir"
        )));
    }
    Ok(())
}

fn validate_sbatch_arg(profile_name: &str, arg: &str) -> Result<(), CoreError> {
    if arg.is_empty() || arg == "-" || arg == "--" {
        return Err(CoreError::InvalidInput(format!(
            "slurm profile '{profile_name}' extra_sbatch_args entry is invalid"
        )));
    }
    if arg
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_shell_metachar(ch))
    {
        return Err(CoreError::InvalidInput(format!(
            "slurm profile '{profile_name}' extra_sbatch_args entry contains forbidden characters"
        )));
    }
    if arg.starts_with('-') && !arg.starts_with("--") && arg[1..].contains('D') {
        return Err(CoreError::InvalidInput(format!(
            "slurm profile '{profile_name}' forbids sbatch argument '{arg}'"
        )));
    }
    let lower = arg.to_ascii_lowercase();
    for forbidden in FORBIDDEN_SBATCH_FLAGS {
        if lower == *forbidden
            || (lower.starts_with(forbidden)
                && lower.as_bytes().get(forbidden.len()) == Some(&b'='))
        {
            return Err(CoreError::InvalidInput(format!(
                "slurm profile '{profile_name}' forbids sbatch argument '{arg}'"
            )));
        }
    }
    if lower.starts_with("--") {
        let flag_name = lower
            .split_once('=')
            .map_or(lower.as_str(), |(name, _)| name);
        if flag_name.len() >= 3
            && FORBIDDEN_SBATCH_LONG_FLAGS
                .iter()
                .any(|forbidden| forbidden.starts_with(flag_name))
        {
            return Err(CoreError::InvalidInput(format!(
                "slurm profile '{profile_name}' forbids abbreviated sbatch argument '{arg}'"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SshProfileConfig {
    pub host: String,
    #[serde(default = "default_ssh_port")]
    pub port: u16,
    pub user: String,
    pub key_path: PathBuf,
    pub known_hosts_path: PathBuf,
    pub remote_workdir: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SlurmProfileConfig {
    #[serde(flatten)]
    pub ssh: SshProfileConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qos: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_time_limit_mins: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_sbatch_args: Vec<String>,
}

impl SlurmProfileConfig {
    pub fn validate(&self, name: &str) -> Result<(), CoreError> {
        validate_safe_token("slurm profile name", name)?;
        if self.ssh.port == 0 {
            return Err(CoreError::InvalidInput(format!(
                "slurm profile '{name}' port must be greater than zero"
            )));
        }
        validate_safe_token("slurm profile host", &self.ssh.host)?;
        validate_safe_token("slurm profile user", &self.ssh.user)?;
        validate_remote_workdir(name, &self.ssh.remote_workdir)?;
        if let Some(partition) = &self.partition {
            validate_safe_token("slurm partition", partition)?;
        }
        if let Some(qos) = &self.qos {
            validate_safe_token("slurm qos", qos)?;
        }
        if let Some(account) = &self.account {
            validate_safe_token("slurm account", account)?;
        }
        if self.default_time_limit_mins == Some(0) {
            return Err(CoreError::InvalidInput(format!(
                "slurm profile '{name}' default_time_limit_mins must be greater than zero"
            )));
        }
        if self.extra_sbatch_args.len() > MAX_SLURM_EXTRA_ARGS {
            return Err(CoreError::InvalidInput(format!(
                "slurm profile '{name}' extra_sbatch_args count {} exceeds limit {MAX_SLURM_EXTRA_ARGS}",
                self.extra_sbatch_args.len()
            )));
        }
        for arg in &self.extra_sbatch_args {
            validate_sbatch_arg(name, arg)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceConfig {
    pub config_version: u32,
    pub workspace_id: WorkspaceId,
    #[serde(default = "default_db_rel_path")]
    pub db_rel_path: String,
    #[serde(default = "default_artifacts_rel_dir")]
    pub artifacts_rel_dir: String,
    #[serde(default = "default_timeout_secs")]
    pub default_timeout_secs: u64,
    #[serde(default)]
    pub require_audit: bool,
    #[serde(default)]
    pub ssh_profiles: BTreeMap<String, SshProfileConfig>,
    #[serde(default)]
    pub slurm_profiles: BTreeMap<String, SlurmProfileConfig>,
}

impl WorkspaceConfig {
    pub fn default_for_workspace(workspace_id: WorkspaceId) -> Self {
        Self {
            config_version: CONFIG_SCHEMA_VERSION,
            workspace_id,
            db_rel_path: default_db_rel_path(),
            artifacts_rel_dir: default_artifacts_rel_dir(),
            default_timeout_secs: DEFAULT_TIMEOUT_SECS,
            require_audit: false,
            ssh_profiles: BTreeMap::new(),
            slurm_profiles: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.config_version != 1 && self.config_version != CONFIG_SCHEMA_VERSION {
            return Err(CoreError::InvalidInput(format!(
                "unsupported config_version {}, expected 1 or {CONFIG_SCHEMA_VERSION}",
                self.config_version
            )));
        }
        validate_relative_path(&self.db_rel_path)?;
        validate_relative_path(&self.artifacts_rel_dir)?;
        validate_timeout_secs(self.default_timeout_secs)?;
        for (name, profile) in &self.ssh_profiles {
            if name.trim().is_empty()
                || profile.host.trim().is_empty()
                || profile.user.trim().is_empty()
                || profile.port == 0
                || profile.remote_workdir.trim().is_empty()
            {
                return Err(CoreError::InvalidInput(format!(
                    "invalid ssh profile configuration: {name}"
                )));
            }
        }
        for (name, profile) in &self.slurm_profiles {
            profile.validate(name)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{SlurmProfileConfig, SshProfileConfig, WorkspaceConfig};
    use crate::constants::{CONFIG_SCHEMA_VERSION, MAX_SLURM_EXTRA_ARGS};
    use crate::error::ErrorCode;
    use crate::ids::WorkspaceId;

    fn sample_ssh() -> SshProfileConfig {
        SshProfileConfig {
            host: "login.cluster.edu".to_owned(),
            port: 22,
            user: "researcher".to_owned(),
            key_path: PathBuf::from("/keys/id_ed25519"),
            known_hosts_path: PathBuf::from("/keys/known_hosts"),
            remote_workdir: "/scratch/lab".to_owned(),
        }
    }

    fn sample_slurm() -> SlurmProfileConfig {
        SlurmProfileConfig {
            ssh: sample_ssh(),
            partition: Some("gpu".to_owned()),
            qos: Some("normal".to_owned()),
            account: Some("lab_ai".to_owned()),
            default_time_limit_mins: Some(120),
            extra_sbatch_args: vec!["--gres=gpu:1".to_owned(), "--mem=64G".to_owned()],
        }
    }

    #[test]
    fn config_v1_and_v2_are_accepted_and_out_of_range_versions_rejected()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(CONFIG_SCHEMA_VERSION, 2);
        let ws = WorkspaceId::new("lab_cfg")?;
        let mut cfg = WorkspaceConfig::default_for_workspace(ws);
        assert_eq!(cfg.config_version, 2);
        cfg.validate()?;

        cfg.config_version = 1;
        cfg.validate()?;

        for invalid_ver in [0, 3, 99] {
            cfg.config_version = invalid_ver;
            assert_eq!(
                cfg.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput)
            );
        }

        let legacy_v1_json = r#"{"config_version":1,"workspace_id":"lab_cfg"}"#;
        let parsed_v1: WorkspaceConfig = serde_json::from_str(legacy_v1_json)?;
        parsed_v1.validate()?;
        assert!(parsed_v1.slurm_profiles.is_empty());
        Ok(())
    }

    #[test]
    fn slurm_profile_round_trips_and_validates_fields() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("slurm_ws")?);
        cfg.slurm_profiles.insert("h100".to_owned(), sample_slurm());
        cfg.validate()?;

        let json = serde_json::to_string(&cfg)?;
        assert!(json.contains("\"host\":\"login.cluster.edu\""));
        assert!(json.contains("\"partition\":\"gpu\""));
        let round_trip: WorkspaceConfig = serde_json::from_str(&json)?;
        assert_eq!(round_trip, cfg);

        let minimal_json = r#"{
            "host": "login.cluster.edu",
            "user": "researcher",
            "key_path": "/keys/id_ed25519",
            "known_hosts_path": "/keys/known_hosts",
            "remote_workdir": "/scratch/lab"
        }"#;
        let minimal: SlurmProfileConfig = serde_json::from_str(minimal_json)?;
        assert_eq!(minimal.ssh.port, 22);
        assert_eq!(minimal.partition, None);
        assert!(minimal.extra_sbatch_args.is_empty());
        minimal.validate("cluster_a")?;
        Ok(())
    }

    #[test]
    fn slurm_profile_rejects_invalid_names_ssh_fields_and_optional_fields() {
        let valid = sample_slurm();
        assert!(valid.validate("gpu_cluster_01").is_ok());

        for bad_name in ["", " ", "-lead", "a b", "a;b", "a\nb", "a$b"] {
            assert_eq!(
                valid.validate(bad_name).err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected rejection for profile name: {bad_name:?}"
            );
        }

        let mut bad_ssh_cases = vec![valid.clone(); 14];
        bad_ssh_cases[0].ssh.host = String::new();
        bad_ssh_cases[1].ssh.host = "bad host".to_owned();
        bad_ssh_cases[2].ssh.host = "-oProxyCommand=id".to_owned();
        bad_ssh_cases[3].ssh.user = String::new();
        bad_ssh_cases[4].ssh.user = "alice\nbob".to_owned();
        bad_ssh_cases[5].ssh.port = 0;
        bad_ssh_cases[6].ssh.remote_workdir = "   ".to_owned();
        bad_ssh_cases[7].ssh.remote_workdir = "/scratch/bad dir".to_owned();
        bad_ssh_cases[8].ssh.remote_workdir = "/scratch/lab;id".to_owned();
        bad_ssh_cases[9].ssh.remote_workdir = "/scratch/$(id)".to_owned();
        bad_ssh_cases[10].ssh.remote_workdir = "/scratch/`id`".to_owned();
        bad_ssh_cases[11].ssh.remote_workdir = "-rf".to_owned();
        bad_ssh_cases[12].ssh.remote_workdir = "/scratch/lab|sh".to_owned();
        bad_ssh_cases[13].ssh.remote_workdir = "/scratch/lab\\sub".to_owned();
        for case in bad_ssh_cases {
            assert_eq!(
                case.validate("h100").err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput)
            );
        }

        let mut tilde_workdir = valid.clone();
        tilde_workdir.ssh.remote_workdir = "~/work/exp_01".to_owned();
        assert!(tilde_workdir.validate("h100").is_ok());

        for bad_token in ["", "-p", "gpu 1", "gpu;id", "gpu\n"] {
            let mut p1 = valid.clone();
            p1.partition = Some(bad_token.to_owned());
            assert!(p1.validate("h100").is_err());

            let mut p2 = valid.clone();
            p2.qos = Some(bad_token.to_owned());
            assert!(p2.validate("h100").is_err());

            let mut p3 = valid.clone();
            p3.account = Some(bad_token.to_owned());
            assert!(p3.validate("h100").is_err());
        }

        let mut zero_time = valid.clone();
        zero_time.default_time_limit_mins = Some(0);
        assert_eq!(
            zero_time.validate("h100").err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut too_many_args = valid;
        too_many_args.extra_sbatch_args = (0..=MAX_SLURM_EXTRA_ARGS)
            .map(|idx| format!("--comment=c{idx}"))
            .collect();
        assert_eq!(
            too_many_args.validate("h100").err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    #[test]
    fn slurm_profile_rejects_forbidden_sbatch_flags_and_injection() {
        let base = sample_slurm();
        let forbidden_args = [
            "",
            "-",
            "--",
            "--mem=64G;id",
            "--mem=64G\n",
            "--mem 64G",
            "--mem=$(id)",
            "--uid",
            "--UID",
            "--uid=0",
            "--UID=root",
            "--ui=0",
            "--gid",
            "--gid=0",
            "--gi=0",
            "--export",
            "--export=ALL",
            "--Export=NONE",
            "--ex=/etc",
            "--exp=ALL",
            "--export-file",
            "--export-file=/etc/shadow",
            "--Export-File=/etc/shadow",
            "--export-f=/etc/shadow",
            "--wrap",
            "--wrap=hostname",
            "--wr=id",
            "--wra=id",
            "--chdir",
            "--chdir=/tmp",
            "--ch=/etc",
            "--chd=/etc",
            "--ChD=/etc",
            "-D",
            "-d",
            "-D=/tmp",
            "-D/tmp",
            "-vD/etc",
            "-kD",
            "--get-user-env",
            "--get-user-env=30L",
            "--get-u",
            "--get",
            "sudo",
            "SUDO",
        ];
        for bad_arg in forbidden_args {
            let mut profile = base.clone();
            profile.extra_sbatch_args = vec![bad_arg.to_owned()];
            assert_eq!(
                profile.validate("h100").err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected rejection for extra_sbatch_arg: {bad_arg:?}"
            );
        }

        let mut allowed = base;
        allowed.extra_sbatch_args = vec![
            "--gres=gpu:a100:2".to_owned(),
            "--cpus-per-task=8".to_owned(),
            "--dependency=afterok:12345".to_owned(),
            "--exclusive".to_owned(),
            "--exclude=node01".to_owned(),
            "--constraint=a100".to_owned(),
            "--gpus=2".to_owned(),
            "--mem=64G".to_owned(),
        ];
        assert!(allowed.validate("h100").is_ok());
    }

    #[test]
    fn slurm_profile_rejects_remote_workdir_injection_and_bundled_or_abbreviated_sbatch_bypasses() {
        let base = sample_slurm();
        for bad_workdir in [
            "/scratch/lab;id",
            "/scratch/$(id)",
            "/scratch/`id`",
            "/scratch/lab|sh",
            "/scratch/lab&id",
            "-rf",
        ] {
            let mut profile = base.clone();
            profile.ssh.remote_workdir = bad_workdir.to_owned();
            assert_eq!(
                profile.validate("h100").err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected rejection for remote_workdir: {bad_workdir:?}"
            );
        }

        for bypass_arg in [
            "-vD/etc",
            "-kD",
            "-D/etc",
            "--export-file=/etc/shadow",
            "--export-file",
            "--chd=/etc",
            "--ch=/etc",
            "--ex=/etc",
            "--exp=ALL",
            "--wr=id",
            "--get-u",
            "--ui=0",
            "--gi=0",
        ] {
            let mut profile = base.clone();
            profile.extra_sbatch_args = vec![bypass_arg.to_owned()];
            assert_eq!(
                profile.validate("h100").err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected rejection for sbatch bypass arg: {bypass_arg:?}"
            );
        }
    }
}
