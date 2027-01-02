pub mod container;
pub mod gpu;
pub mod local;
pub mod path_guard;
pub mod posix;
pub mod slurm;
#[cfg(feature = "ssh")]
pub mod ssh;

pub const CRATE_NAME: &str = "siftrun-exec";

#[cfg(feature = "ssh")]
pub const SSH_FEATURE_ENABLED: bool = true;

pub use container::{
    ContainerExecutor, DEFAULT_APPTAINER_BIN, DEFAULT_DOCKER_BIN, DEFAULT_DOCKER_KILL_TIMEOUT,
    DOCKER_KILL_OUTPUT_LIMIT_BYTES, build_apptainer_env_vars, build_apptainer_exec_args,
    build_docker_run_args, docker_container_name, parse_proc_self_status_uid_gid,
    validate_apptainer_bind_host_path, validate_cuda_visible_devices,
};
pub use gpu::{
    CommandGpuProbe, DEFAULT_GPU_PROBE_TIMEOUT_MS, MAX_GPU_PROBE_STDERR_BYTES, NO_GPU_SOURCE,
    NVIDIA_SMI_QUERY_ARGS, NVIDIA_SMI_SOURCE, ProbeCommand, ROCM_SMI_QUERY_ARGS, ROCM_SMI_SOURCE,
    parse_nvidia_smi_csv, parse_rocm_smi_csv,
};
pub use local::{LocalExecutor, describe_crash_exit_code};
pub use path_guard::{resolve_local_program, resolve_workspace_cwd, strip_windows_verbatim_prefix};
pub use posix::{build_remote_exec_command, is_valid_posix_env_key, posix_shell_quote};
pub use slurm::{
    DEFAULT_SLURM_CANCEL_TIMEOUT, DEFAULT_SLURM_LOG_CHUNK_BYTES, DEFAULT_SLURM_POLL_INITIAL,
    DEFAULT_SLURM_POLL_MAX, DEFAULT_SLURM_RPC_TIMEOUT, MAX_SLURM_RPC_BYTES, RemoteCmdOutput,
    SlurmCommandRunner, SlurmExecutor, SlurmJobState, SlurmSacctResult,
    build_atomic_write_script_command, build_sacct_command, build_sbatch_command,
    build_sbatch_script, build_scancel_command, build_squeue_command, build_tail_chunk_command,
    build_write_jobid_command, map_slurm_state_to_outcome, parse_sacct_result, parse_sbatch_job_id,
    parse_squeue_state,
};
#[cfg(feature = "ssh")]
pub use ssh::{
    HostKeyDecision, HostKeyVerifier, KnownHostsFileVerifier, SshExecutor, SshRemoteCommandRunner,
    validate_ssh_profile,
};
