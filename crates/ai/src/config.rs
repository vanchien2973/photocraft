//! `ai.toml`: where ComfyUI is and which workflows and models to use.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::AiError;

/// Settings for the ComfyUI backend (`[comfy]` in `ai.toml`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComfyConfig {
    /// Base URL of ComfyUI. Only loopback hosts are accepted unless `allow_remote` is set.
    pub endpoint: String,
    /// Allow an endpoint on another machine, which sends images off this one.
    pub allow_remote: bool,
    /// Longest side, in pixels, of the image sent to be worked on.
    pub max_work_side: u32,
    /// Time allowed for one request, in seconds.
    pub timeout_secs: u64,
    /// Inpaint workflow (ComfyUI "Export (API)" JSON); `None` uses the built-in one. A relative
    /// path is read from the folder of `ai.toml`.
    pub inpaint_workflow: Option<String>,
    /// Checkpoint file (in ComfyUI's `models/checkpoints`) for inpainting.
    pub inpaint_checkpoint: String,
    /// What inpainting keeps out of the picture unless the call says otherwise.
    pub inpaint_negative: String,
    /// Longest side, in pixels, of the image sent to be inpainted; smaller areas are enlarged to it.
    pub inpaint_work_side: u32,
    /// Object-removal (LaMa) workflow file; `None` uses the built-in one. A relative path is
    /// read from the folder of `ai.toml`.
    pub remove_workflow: Option<String>,
    /// Upscale workflow (ComfyUI "Export (API)" JSON); `None` uses the built-in one. A relative
    /// path is read from the folder of `ai.toml`.
    pub upscale_workflow: Option<String>,
    /// Model file (in ComfyUI's `models/upscale_models`) for a 2x upscale.
    pub upscale_model_2x: String,
    /// Model file for a 4x upscale.
    pub upscale_model_4x: String,
    /// Time allowed for one upscale, in seconds; it takes longer than the other calls.
    pub upscale_timeout_secs: u64,
    /// Largest picture, in megapixels, that a 2x upscale may be given.
    pub upscale_max_megapixels_2x: f64,
    /// Largest picture, in megapixels, that a 4x upscale may be given.
    pub upscale_max_megapixels_4x: f64,
}

impl Default for ComfyConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8188".into(),
            allow_remote: false,
            max_work_side: 768,
            timeout_secs: 300,
            inpaint_workflow: None,
            inpaint_checkpoint: "sd-v1-5-inpainting.ckpt".into(),
            inpaint_negative: "blurry, lowres, deformed, watermark, text".into(),
            inpaint_work_side: 512,
            remove_workflow: None,
            upscale_workflow: None,
            upscale_model_2x: "RealESRGAN_x2plus.pth".into(),
            upscale_model_4x: "RealESRGAN_x4plus.pth".into(),
            upscale_timeout_secs: 900,
            upscale_max_megapixels_2x: 2.0,
            upscale_max_megapixels_4x: 1.0,
        }
    }
}

/// The whole `ai.toml`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct AiConfig {
    pub comfy: ComfyConfig,
    /// Folder of the `ai.toml` this was loaded from; relative paths in it start here.
    #[serde(skip)]
    pub config_dir: Option<PathBuf>,
}

impl AiConfig {
    /// Read and parse an `ai.toml` file, remembering its folder.
    pub fn load(path: &Path) -> Result<Self, AiError> {
        let fail = |e: std::io::Error| AiError::Config(format!("không đọc được {}: {e}", path.display()));
        // Absolute, so a later change of the current directory does not move relative paths.
        let path = std::path::absolute(path).map_err(fail)?;
        let text = std::fs::read_to_string(&path).map_err(fail)?;
        let mut cfg = Self::from_toml(&text)?;
        cfg.config_dir = path.parent().map(Path::to_path_buf);
        Ok(cfg)
    }

    /// Parse `ai.toml` text; missing keys take their defaults.
    pub fn from_toml(text: &str) -> Result<Self, AiError> {
        let cfg: Self = toml::from_str(text).map_err(|e| AiError::Config(e.to_string()))?;
        cfg.comfy.validate()?;
        Ok(cfg)
    }
}

impl ComfyConfig {
    /// Request timeout as a `Duration`.
    pub fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs)
    }

    /// Upscale time limit as a `Duration`.
    pub fn upscale_timeout(&self) -> Duration {
        Duration::from_secs(self.upscale_timeout_secs)
    }

    /// Reject endpoints that would send images off this machine, unless `allow_remote` is set.
    pub fn validate(&self) -> Result<(), AiError> {
        for (key, value) in [("upscale_max_megapixels_2x", self.upscale_max_megapixels_2x), ("upscale_max_megapixels_4x", self.upscale_max_megapixels_4x)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(AiError::Config(format!("{key} phải là số dương: {value}")));
            }
        }
        // Below 64 px the model has next to nothing to work on; above 2048 it runs out of memory.
        if !(64..=2048).contains(&self.inpaint_work_side) {
            return Err(AiError::Config(format!("inpaint_work_side phải từ 64 đến 2048: {}", self.inpaint_work_side)));
        }
        let rest = self
            .endpoint
            .strip_prefix("http://")
            .ok_or_else(|| AiError::Config(format!("endpoint phải bắt đầu bằng http://: {}", self.endpoint)))?;
        // `http://127.0.0.1:80@evil.com` reaches evil.com: everything before '@' is user info.
        if self.endpoint.contains('@') {
            return Err(AiError::Config(format!("endpoint không được chứa '@': {}", self.endpoint)));
        }
        let authority = rest.split('/').next().unwrap_or("");
        let host = match authority.strip_prefix('[') {
            Some(v6) => v6.split(']').next().unwrap_or(""),
            None => authority.split(':').next().unwrap_or(""),
        };
        if self.allow_remote || matches!(host, "127.0.0.1" | "localhost" | "::1") {
            Ok(())
        } else {
            Err(AiError::Config(format!(
                "endpoint chỉ được là máy này (127.0.0.1 hoặc localhost), không phải {host:?}"
            )))
        }
    }
}
