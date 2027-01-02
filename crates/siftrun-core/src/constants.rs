pub const ENVELOPE_VERSION: u32 = 1;
pub const SQLITE_SCHEMA_VERSION: u32 = 4;
pub const AUDIT_SUMMARY_SCHEMA_VERSION: u32 = 1;
pub const CONFIG_SCHEMA_VERSION: u32 = 2;

pub const MAX_ENVELOPE_BYTES: usize = 4096;
pub const MAX_ENVELOPE_FALLBACK_BYTES: usize = 512;
pub const MAX_AUDIT_FINDINGS_INLINE: usize = 16;

pub const MAX_ID_LEN: usize = 128;
pub const MAX_ARTIFACT_REF_LEN: usize = 256;
pub const MAX_NAME_LEN: usize = 128;
pub const MAX_ENV_ENTRIES: usize = 32;
pub const MAX_ENV_ENTRY_BYTES: usize = 1024;
pub const MAX_REASON_LEN: usize = 256;
pub const DEFAULT_TIMEOUT_SECS: u64 = 1800;
pub const MAX_TIMEOUT_SECS: u64 = 86400;
pub const MAX_WAIT_SECS: u64 = 60;
pub const SAFE_RPC_WAIT_SECS: u64 = 45;
pub const DEFAULT_RECENT_LIMIT: u32 = 5;
pub const MAX_RECENT_LIMIT: u32 = 20;
pub const DEFAULT_LOG_LIMIT: u32 = 20;
pub const MAX_LOG_LIMIT: u32 = 100;

pub const MAX_WORKSPACE_WALK_ENTRIES: usize = 20_000;
pub const MAX_WORKSPACE_WALK_DEPTH: usize = 8;
pub const MAX_SNAPSHOT_FILE_BYTES: usize = 512 * 1024;
pub const MAX_ARTIFACT_DELTA_ENTRIES: usize = 128;
pub const MAX_ARTIFACT_EXCERPT_BYTES: usize = 64 * 1024;
pub const MAX_REPRO_BRIEF_BYTES: usize = 800;

pub const MAX_GPU_PROBE_BYTES: usize = 64 * 1024;
pub const MAX_GIT_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_EXTERNAL_RUN_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_HYPERPARAMS_COUNT: usize = 32;
pub const MAX_HYPERPARAM_VALUE_BYTES: usize = 64;
pub const GPU_LEASE_TTL_MS: i64 = 120_000;

pub const MAX_INSTALL_STDOUT_BYTES: usize = 65_536;
pub const MAX_PAPER_ARCHIVE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_PAPER_CHUNK_EXCERPT_BYTES: usize = 512;
pub const MAX_PAPER_SECTION_BYTES: usize = 3_072;
pub const MAX_PAPER_INPUT_DEPTH: usize = 8;
pub const MAX_ASSET_COPY_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_BOOTSTRAP_TIMEOUT_SECS: u64 = 900;
pub const DEFAULT_PREFETCH_TIMEOUT_SECS: u64 = 1_800;
pub const MAX_CONTAINER_MOUNTS: usize = 16;
pub const MAX_PAPER_CLAIMS_PER_DOC: usize = 256;
pub const MAX_SLURM_EXTRA_ARGS: usize = 16;
