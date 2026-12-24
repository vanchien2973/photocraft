//! Local AI helpers for PhotoCraft: a ComfyUI client and image scoring.
//!
//! This crate knows nothing about documents; `photocraft-engine-ai` adapts it to commands.
//! It is empty on wasm32.
#![cfg(not(target_arch = "wasm32"))]

pub mod backend;
pub mod comfy;
pub mod config;
pub mod error;

pub use backend::{AiBackend, InpaintParams};
pub use comfy::ComfyClient;
pub use config::AiConfig;
pub use error::AiError;
