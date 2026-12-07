//! voice_analyzer core.
//!
//! Everything interesting lives here; the CLI is a thin shell over it (§13.6).
//! This crate never prints and never exits — it returns typed errors.

pub mod advice;
pub mod background;
pub mod batch;
pub mod bundle;
pub mod calibrate;
pub mod date;
pub mod error;
pub mod evaluate;
pub mod normalize;
pub mod segment;
pub mod tagger;

pub use error::{Error, Result};
pub mod doc;
pub mod exemplars;
pub mod extract;
pub mod features;
pub mod idiolect;
pub mod ingest;
pub mod parsed_cache;
pub mod phrases;
pub mod profile;
pub mod rng;
pub mod score;
pub mod store;
pub mod verbatim;
// The self-test exercises the whole pipeline, so it needs the embedded assets.
// A build without them (the generators themselves) does not compile it.
#[cfg(all(feature = "embedded-model", feature = "embedded-background"))]
pub mod selftest;
