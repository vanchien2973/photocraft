//! `ai.toml`: where ComfyUI is and which workflows and models to use.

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
    /// Inpaint workflow (ComfyUI "Export (API)" JSON).
    pub inpaint_workflow: String,
    /// Object-removal (LaMa) workflow.
    pub remove_workflow: String,
    /// Upscale workflow (ComfyUI "Export (API)" JSON).
    pub upscale_workflow: String,
    /// Default upscale model file name.
    pub upscale_model: String,
}

impl Default for ComfyConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8188".into(),
            allow_remote: false,
            max_work_side: 768,
            timeout_secs: 300,
            inpaint_workflow: "workflows/inpaint_sd15_api.json".into(),
            remove_workflow: "workflows/remove_lama_api.json".into(),
            upscale_workflow: "workflows/upscale_api.json".into(),
            upscale_model: "RealESRGAN_x4plus.pth".into(),
        }
    }
}

/// The whole `ai.toml`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct AiConfig {
    pub comfy: ComfyConfig,
}

impl AiConfig {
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

    /// Reject endpoints that would send images off this machine, unless `allow_remote` is set.
    pub fn validate(&self) -> Result<(), AiError> {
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
