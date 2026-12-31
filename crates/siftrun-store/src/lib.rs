mod error;
mod fts;
mod migration;
mod store;

pub const CRATE_NAME: &str = "siftrun-store";

pub use fts::{escape_fts5_query, extract_search_terms};
pub use store::SqliteExperimentStore;
