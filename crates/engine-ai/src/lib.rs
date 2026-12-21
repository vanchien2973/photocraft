//! The PhotoCraft engine's local AI commands, built on `photocraft-engine-core` and
//! `photocraft-ai`. It is empty on wasm32.
//!
//! Apps call [`init`] once at start-up so `ai.toml` in the settings folder is read. [`install`]
//! installs core's commands and this crate's, and [`session`] makes a session after it. Apps use
//! `photocraft-engine`, which installs every engine crate.
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod backend;
mod cmds;
mod install;
mod png_io;
mod upscale;

pub use backend::{backend, init, max_work_side, set_backend};
pub use install::{command_tables, install, register, session};
