use siftrun_core::CoreError;

#[derive(Debug, thiserror::Error)]
pub(crate) enum StoreError {
    #[error("sqlite operation failed ({context}): {source}")]
    Sqlite {
        context: &'static str,
        #[source]
        source: rusqlite::Error,
    },
    #[error("json codec failed ({context}): {source}")]
    Json {
        context: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("sqlite connection mutex poisoned")]
    LockPoisoned,
    #[error("integer conversion failed for {field}: {value}")]
    IntegerRange { field: &'static str, value: String },
    #[error("corrupted stored value for {field}: {detail}")]
    CorruptedRow { field: &'static str, detail: String },
}

impl From<StoreError> for CoreError {
    fn from(value: StoreError) -> Self {
        Self::StorageFailure(value.to_string())
    }
}

pub(crate) fn sqlite_err(context: &'static str, source: rusqlite::Error) -> CoreError {
    StoreError::Sqlite { context, source }.into()
}

pub(crate) fn json_err(context: &'static str, source: serde_json::Error) -> CoreError {
    StoreError::Json { context, source }.into()
}

pub(crate) fn lock_poisoned_err() -> CoreError {
    StoreError::LockPoisoned.into()
}

pub(crate) fn corrupted_row(field: &'static str, detail: impl Into<String>) -> CoreError {
    StoreError::CorruptedRow {
        field,
        detail: detail.into(),
    }
    .into()
}

pub(crate) fn u64_to_i64(field: &'static str, value: u64) -> Result<i64, CoreError> {
    i64::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}

pub(crate) fn usize_to_i64(field: &'static str, value: usize) -> Result<i64, CoreError> {
    i64::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}

pub(crate) fn u32_to_i64(value: u32) -> i64 {
    i64::from(value)
}

pub(crate) fn i64_to_u64(field: &'static str, value: i64) -> Result<u64, CoreError> {
    u64::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}

pub(crate) fn i64_to_usize(field: &'static str, value: i64) -> Result<usize, CoreError> {
    usize::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}

pub(crate) fn i64_to_u32(field: &'static str, value: i64) -> Result<u32, CoreError> {
    u32::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}

pub(crate) fn i64_to_i32(field: &'static str, value: i64) -> Result<i32, CoreError> {
    i32::try_from(value).map_err(|_| {
        StoreError::IntegerRange {
            field,
            value: value.to_string(),
        }
        .into()
    })
}
