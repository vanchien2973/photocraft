//! Local AI helpers for PhotoCraft: a ComfyUI client and image scoring.
//!
//! This crate knows nothing about documents; `photocraft-engine-ai` adapts it to commands.

pub mod comfy;
pub mod config;
pub mod error;

pub use comfy::ComfyClient;
pub use config::AiConfig;
pub use error::AiError;
