pub mod cli;
pub mod config;
pub mod install;
pub mod runtime;
pub mod schema;
pub mod server;
pub mod transport;

use siftrun_core::CoreError;

pub const CRATE_NAME: &str = "siftrun-mcp";
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, thiserror::Error)]
pub enum McpAppError {
    #[error("cli argument error: {0}")]
    Cli(String),
    #[error("config error: {0}")]
    Config(String),
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("schema generation error: {0}")]
    Schema(String),
    #[error("mcp transport error: {0}")]
    Transport(String),
}
