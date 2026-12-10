use std::fmt;

/// Errors surfaced across the SDK boundary.
#[derive(Debug)]
pub enum VocomError {
    /// Planned for a later phase; see SPEC.md §6 phasing.
    NotImplemented(&'static str),
    Config(String),
    Engine(String),
    Audio(String),
    /// An engine call was aborted via its [`crate::CancelToken`].
    Cancelled,
}

impl fmt::Display for VocomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VocomError::NotImplemented(what) => {
                write!(f, "not implemented yet ({what}); see SPEC.md phasing")
            }
            VocomError::Config(s) => write!(f, "config error: {s}"),
            VocomError::Engine(s) => write!(f, "engine error: {s}"),
            VocomError::Audio(s) => write!(f, "audio error: {s}"),
            VocomError::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for VocomError {}

pub type Result<T> = std::result::Result<T, VocomError>;
