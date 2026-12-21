//! This crate's command table and hooks, and the install for a process that uses this crate and
//! core (this crate's own tests). `photocraft_engine::install()` installs them with every other
//! engine crate's.

use std::sync::OnceLock;

use photocraft_engine_core::registry::{self, Install, Table};
use photocraft_engine_core::{Result, Session};

const TABLES: &[Table] = &[("ai_cmds", crate::cmds::specs), ("ai_upscale_cmds", crate::upscale::specs)];

/// This crate's command tables.
pub fn command_tables() -> &'static [Table] {
    TABLES
}

/// This crate's pipeline hooks: none.
pub fn register(_install: &mut Install) {}

/// Install core's commands and this crate's for the process. Later calls return the first call's
/// result.
pub fn install() -> Result<()> {
    static INSTALLED: OnceLock<Result<()>> = OnceLock::new();
    INSTALLED
        .get_or_init(|| {
            let mut install = Install::default();
            install.commands.extend_from_slice(photocraft_engine_core::command_tables());
            install.commands.extend_from_slice(TABLES);
            photocraft_engine_core::register(&mut install);
            register(&mut install);
            registry::install(install)
        })
        .clone()
}

/// A session with core's commands and this crate's installed.
pub fn session() -> Session {
    // A conflicting install reports itself at the session's first command.
    let _ = install();
    Session::new()
}
