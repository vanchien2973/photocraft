//! The process-wide AI backend and the settings the commands need from `ai.toml`.

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use photocraft_ai::{AiBackend, AiConfig, AiError, ComfyClient};

static BACKEND: RwLock<Option<Arc<dyn AiBackend>>> = RwLock::new(None);
/// `max_work_side` of the loaded config; 0 until [`init`] runs.
static MAX_WORK_SIDE: AtomicU32 = AtomicU32::new(0);

/// Stands in when the configuration is unusable, so every AI command says why instead of running
/// with settings the user did not choose.
struct Misconfigured(String);

impl AiBackend for Misconfigured {
    fn remove_object(&self, _: &[u8], _: &[u8], _: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        Err(AiError::Config(self.0.clone()))
    }

    fn upscale(&self, _: &[u8], _: &str, _: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        Err(AiError::Config(self.0.clone()))
    }
}

fn comfy(config: Result<AiConfig, AiError>) -> Arc<dyn AiBackend> {
    match config.and_then(|c| ComfyClient::new(&c)) {
        Ok(client) => Arc::new(client),
        Err(AiError::Config(why)) => Arc::new(Misconfigured(why)),
        Err(e) => Arc::new(Misconfigured(e.to_string())),
    }
}

/// Read `ai.toml` in `config_dir` and use the ComfyUI it describes; without the file (or the
/// folder), the defaults.
pub fn init(config_dir: Option<&Path>) {
    let file = config_dir.map(|dir| dir.join("ai.toml"));
    let config = match file {
        // Only a file that is certainly absent means "use the defaults".
        Some(file) if !matches!(file.try_exists(), Ok(false)) => AiConfig::load(&file),
        _ => Ok(AiConfig::default()),
    };
    let side = config.as_ref().map_or(0, |c| c.comfy.max_work_side);
    MAX_WORK_SIDE.store(side, Ordering::Relaxed);
    set_backend(comfy(config));
}

/// Replace the backend (tests use a fake one).
pub fn set_backend(backend: Arc<dyn AiBackend>) {
    *BACKEND.write().unwrap_or_else(PoisonError::into_inner) = Some(backend);
}

/// The backend the commands run on: a default ComfyUI client unless [`init`] or [`set_backend`]
/// chose one.
pub fn backend() -> Arc<dyn AiBackend> {
    if let Some(backend) = BACKEND.read().unwrap_or_else(PoisonError::into_inner).clone() {
        return backend;
    }
    BACKEND.write().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(|| comfy(Ok(AiConfig::default()))).clone()
}

/// Longest side, in pixels, of the image sent to the backend.
pub fn max_work_side() -> u32 {
    match MAX_WORK_SIDE.load(Ordering::Relaxed) {
        0 => AiConfig::default().comfy.max_work_side,
        side => side,
    }
}
