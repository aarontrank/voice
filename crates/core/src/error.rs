//! Typed errors. `core` never prints and never exits; the CLI maps these onto
//! the exit codes in §3.

use std::fmt;
use std::path::PathBuf;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error, PathBuf),
    Db(String),
    Json(serde_json::Error),
    NoSuchProfile(String),
    ProfileExists(String),
    /// Stored vectors were built by a different feature registry (§4). The data
    /// is intact; it just has to be recomputed from the archive.
    SchemaMismatch { stored: u64, current: u64 },
    /// Derived data no longer matches what it was made from. Says what to rebuild.
    Stale(String),
    /// Profile is below the scoring floor (D11): a diagnostic is possible, a
    /// score is not.
    BelowScoringFloor { docs: usize, words: u64 },
    Unsupported(String),
    Corrupt(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e, p) => write!(f, "{}: {e}", p.display()),
            Error::Db(s) => write!(f, "database error: {s}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::NoSuchProfile(n) => {
                write!(f, "no profile named '{n}' (create it with --create {n})")
            }
            Error::ProfileExists(n) => write!(f, "profile '{n}' already exists"),
            Error::SchemaMismatch { stored, current } => write!(
                f,
                "stored vectors use feature schema {stored:x}, this build uses {current:x}; \
                 run --rebuild to recompute them from the archive"
            ),
            Error::Stale(s) => write!(f, "{s}"),
            Error::BelowScoringFloor { docs, words } => write!(
                f,
                "profile holds {docs} documents / {words} words, below the scoring floor of \
                 10 documents / 15000 words; a calibrated score is not defined here"
            ),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::Corrupt(s) => write!(f, "corrupt data: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Db(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Wraps an io error with the path that caused it. Bare io errors ("No such
/// file or directory") are useless in a tool that touches hundreds of files.
pub fn io<T>(r: std::io::Result<T>, path: &std::path::Path) -> Result<T> {
    r.map_err(|e| Error::Io(e, path.to_path_buf()))
}
