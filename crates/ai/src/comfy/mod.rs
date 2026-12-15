//! Blocking client for a local ComfyUI server.

pub mod workflow;

use ureq::Agent;

use crate::config::ComfyConfig;
use crate::AiError;

/// Talks to ComfyUI over HTTP on this machine.
pub struct ComfyClient {
    base: String,
    agent: Agent,
}

impl ComfyClient {
    /// Build a client from the config; fails if the endpoint is not loopback.
    pub fn new(cfg: &ComfyConfig) -> Result<Self, AiError> {
        cfg.validate()?;
        let agent: Agent = Agent::config_builder()
            .timeout_global(Some(cfg.timeout()))
            .build()
            .into();
        Ok(Self { base: cfg.endpoint.trim_end_matches('/').to_string(), agent })
    }

    /// `GET /system_stats`: succeeds when ComfyUI is up.
    pub fn health(&self) -> Result<(), AiError> {
        let url = format!("{}/system_stats", self.base);
        match self.agent.get(&url).call() {
            Ok(_) => Ok(()),
            Err(ureq::Error::StatusCode(status)) => {
                Err(AiError::Status { endpoint: self.base.clone(), status })
            }
            Err(e) => Err(AiError::Unreachable { endpoint: self.base.clone(), reason: e.to_string() }),
        }
    }
}
