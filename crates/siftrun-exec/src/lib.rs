pub mod gpu;
pub mod local;
pub mod path_guard;
pub mod posix;
#[cfg(feature = "ssh")]
pub mod ssh;

pub const CRATE_NAME: &str = "siftrun-exec";

#[cfg(feature = "ssh")]
pub const SSH_FEATURE_ENABLED: bool = true;

pub use gpu::{
    CommandGpuProbe, DEFAULT_GPU_PROBE_TIMEOUT_MS, MAX_GPU_PROBE_STDERR_BYTES, NO_GPU_SOURCE,
    NVIDIA_SMI_QUERY_ARGS, NVIDIA_SMI_SOURCE, ProbeCommand, ROCM_SMI_QUERY_ARGS, ROCM_SMI_SOURCE,
    parse_nvidia_smi_csv, parse_rocm_smi_csv,
};
pub use local::{LocalExecutor, describe_crash_exit_code};
pub use path_guard::{resolve_local_program, resolve_workspace_cwd, strip_windows_verbatim_prefix};
pub use posix::{build_remote_exec_command, is_valid_posix_env_key, posix_shell_quote};
#[cfg(feature = "ssh")]
pub use ssh::{
    HostKeyDecision, HostKeyVerifier, KnownHostsFileVerifier, SshExecutor, validate_ssh_profile,
};
