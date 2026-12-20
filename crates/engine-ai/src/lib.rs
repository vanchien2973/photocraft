//! The PhotoCraft engine's local AI commands, built on `photocraft-engine-core` and
//! `photocraft-ai`. It is empty on wasm32.
//!
//! Apps call [`init`] once at start-up so `ai.toml` in the settings folder is read.
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod backend;

pub use backend::{backend, init, max_work_side, set_backend};
