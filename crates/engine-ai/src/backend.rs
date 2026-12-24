//! The process-wide AI backend and the settings the commands need from `ai.toml`.

use std::path::Path;
use std::sync::{Arc, PoisonError, RwLock};

use photocraft_ai::config::ComfyConfig;
use photocraft_ai::{AiBackend, AiConfig, AiError, ComfyClient, InpaintParams};

static BACKEND: RwLock<Option<Arc<dyn AiBackend>>> = RwLock::new(None);
/// The loaded config's settings; `None` until [`init`] reads a usable one.
static SETTINGS: RwLock<Option<Settings>> = RwLock::new(None);

/// What the commands read from `[comfy]` in `ai.toml`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub max_work_side: u32,
    pub inpaint_checkpoint: String,
    pub inpaint_negative: String,
    pub inpaint_work_side: u32,
    pub upscale_model_2x: String,
    pub upscale_model_4x: String,
    pub upscale_max_megapixels_2x: f64,
    pub upscale_max_megapixels_4x: f64,
}

impl Settings {
    fn of(c: &ComfyConfig) -> Self {
        Self {
            max_work_side: c.max_work_side,
            inpaint_checkpoint: c.inpaint_checkpoint.clone(),
            inpaint_negative: c.inpaint_negative.clone(),
            inpaint_work_side: c.inpaint_work_side,
            upscale_model_2x: c.upscale_model_2x.clone(),
            upscale_model_4x: c.upscale_model_4x.clone(),
            upscale_max_megapixels_2x: c.upscale_max_megapixels_2x,
            upscale_max_megapixels_4x: c.upscale_max_megapixels_4x,
        }
    }
}

/// The settings in force: the loaded ones, else the defaults.
pub(crate) fn settings() -> Settings {
    match SETTINGS.read().unwrap_or_else(PoisonError::into_inner).clone() {
        Some(settings) => settings,
        None => Settings::of(&ComfyConfig::default()),
    }
}

/// Stands in when the configuration is unusable, so every AI command says why instead of running
/// with settings the user did not choose.
struct Misconfigured(String);

impl AiBackend for Misconfigured {
    fn remove_object(&self, _: &[u8], _: &[u8], _: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        Err(AiError::Config(self.0.clone()))
    }

    fn inpaint(&self, _: &[u8], _: &[u8], _: &InpaintParams, _: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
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
    *SETTINGS.write().unwrap_or_else(PoisonError::into_inner) = config.as_ref().ok().map(|c| Settings::of(&c.comfy));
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
    settings().max_work_side
}
