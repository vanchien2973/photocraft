//! Blocking client for a local ComfyUI server.

pub mod workflow;

use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use ureq::http::Response;
use ureq::{Agent, Body};

use crate::config::AiConfig;
use crate::{AiBackend, AiError, InpaintParams};
use workflow::Var;

/// The LaMa workflow used when `ai.toml` names none.
const REMOVE_WORKFLOW: &str = include_str!("../../workflows/remove_lama_api.json");
/// The inpaint workflow used when `ai.toml` names none.
const INPAINT_WORKFLOW: &str = include_str!("../../workflows/inpaint_sd15_api.json");
/// The upscale workflow used when `ai.toml` names none.
const UPSCALE_WORKFLOW: &str = include_str!("../../workflows/upscale_api.json");
/// ComfyUI input subfolder for uploads, so they stay apart from the user's own inputs.
const UPLOAD_FOLDER: &str = "photocraft";
/// Time between two `/history` polls.
const POLL: Duration = Duration::from_millis(500);
/// Largest image ComfyUI may send back.
const MAX_IMAGE_BYTES: u64 = 256 * 1024 * 1024;

/// One image a finished job points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef {
    pub filename: String,
    pub subfolder: String,
    /// ComfyUI folder: `output`, or `temp` for `PreviewImage`.
    pub kind: String,
}

/// Talks to ComfyUI over HTTP on this machine.
pub struct ComfyClient {
    base: String,
    agent: Agent,
    timeout: Duration,
    upscale_timeout: Duration,
    client_id: String,
    /// `None`: the built-in workflow.
    remove_workflow: Option<PathBuf>,
    /// `None`: the built-in workflow.
    inpaint_workflow: Option<PathBuf>,
    /// `None`: the built-in workflow.
    upscale_workflow: Option<PathBuf>,
}

impl ComfyClient {
    /// Build a client from the config; fails if the endpoint is not loopback.
    pub fn new(config: &AiConfig) -> Result<Self, AiError> {
        let cfg = &config.comfy;
        cfg.validate()?;
        let agent: Agent = Agent::config_builder()
            .timeout_global(Some(cfg.timeout()))
            .build()
            .into();
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        Ok(Self {
            base: cfg.endpoint.trim_end_matches('/').to_string(),
            agent,
            timeout: cfg.timeout(),
            upscale_timeout: cfg.upscale_timeout(),
            client_id: format!("photocraft-{:x}-{nanos:x}", std::process::id()),
            remove_workflow: workflow_path(cfg.remove_workflow.as_deref(), config),
            inpaint_workflow: workflow_path(cfg.inpaint_workflow.as_deref(), config),
            upscale_workflow: workflow_path(cfg.upscale_workflow.as_deref(), config),
        })
    }

    /// `GET /system_stats`: succeeds when ComfyUI is up.
    pub fn health(&self) -> Result<(), AiError> {
        let url = format!("{}/system_stats", self.base);
        self.agent.get(&url).call().map(|_| ()).map_err(|e| self.error(e))
    }

    /// The workflow in `file`, or the built-in `builtin` (called `what`) when there is no file.
    fn template(file: Option<&PathBuf>, builtin: &str, what: &str) -> Result<Value, AiError> {
        let (name, text) = match file {
            Some(path) => {
                let name = path.display().to_string();
                let text = std::fs::read_to_string(path).map_err(|e| AiError::Workflow(format!("không đọc được {name}: {e}")))?;
                (name, text.into())
            }
            None => (what.to_string(), std::borrow::Cow::from(builtin)),
        };
        serde_json::from_str(&text).map_err(|e| AiError::Workflow(format!("{name} không phải JSON: {e}")))
    }

    fn remove_template(&self) -> Result<Value, AiError> {
        Self::template(self.remove_workflow.as_ref(), REMOVE_WORKFLOW, "workflow LaMa có sẵn")
    }

    fn inpaint_template(&self) -> Result<Value, AiError> {
        Self::template(self.inpaint_workflow.as_ref(), INPAINT_WORKFLOW, "workflow inpaint có sẵn")
    }

    fn upscale_template(&self) -> Result<Value, AiError> {
        Self::template(self.upscale_workflow.as_ref(), UPSCALE_WORKFLOW, "workflow upscale có sẵn")
    }

    /// `POST /upload/image`: store a PNG as `photocraft/<name>`, replacing what was there;
    /// returns the name a `LoadImage` node takes. `name` is a plain file name.
    ///
    /// Two jobs uploading the same name at once would read each other's files, so run one at
    /// a time.
    pub fn upload(&self, png: &[u8], name: &str, deadline: Instant) -> Result<String, AiError> {
        // The client id holds the start time, so image data cannot plausibly contain it.
        let boundary = format!("----{}", self.client_id);
        let mut body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n\
             Content-Type: image/png\r\n\r\n"
        )
        .into_bytes();
        body.extend_from_slice(png);
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n\
                 --{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n{UPLOAD_FOLDER}\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        let resp = self
            .agent
            .post(&format!("{}/upload/image", self.base))
            .config()
            .timeout_global(Some(self.left(deadline)?))
            .build()
            .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
            .send(&body[..])
            .map_err(|e| self.error(e))?;
        let v = self.json(resp)?;
        let stored = v["name"].as_str().ok_or_else(|| AiError::Reply("tải ảnh lên không trả tên file".into()))?;
        Ok(match v["subfolder"].as_str() {
            Some(folder) if !folder.is_empty() => format!("{folder}/{stored}"),
            _ => stored.to_string(),
        })
    }

    /// `POST /prompt`: queue a filled workflow; returns its prompt id.
    pub fn queue(&self, workflow: &Value, deadline: Instant) -> Result<String, AiError> {
        let body = serde_json::json!({ "prompt": workflow, "client_id": self.client_id }).to_string();
        let resp = self
            .agent
            .post(&format!("{}/prompt", self.base))
            .config()
            // The 400 body says which node is wrong, so read it instead of failing on the status.
            .http_status_as_error(false)
            .timeout_global(Some(self.left(deadline)?))
            .build()
            .header("Content-Type", "application/json")
            .send(body.as_str())
            .map_err(|e| self.error(e))?;
        let status = resp.status().as_u16();
        if status >= 400 {
            let detail = self.json(resp).ok().filter(|v| status == 400 && v.is_object());
            return Err(match detail {
                Some(v) => AiError::Rejected(format!(
                    "{} node_errors: {}",
                    v["error"]["message"].as_str().unwrap_or(""),
                    v["node_errors"]
                )),
                None => AiError::Status { endpoint: self.base.clone(), status },
            });
        }
        let v = self.json(resp)?;
        v["prompt_id"].as_str().map(str::to_string).ok_or_else(|| AiError::Reply("không có prompt_id".into()))
    }

    /// Poll `GET /history/{id}` every 500 ms until the job has images, fails, or `deadline`
    /// passes. `cancel` is asked before every poll; ComfyUI itself keeps running the job.
    pub fn wait(&self, prompt_id: &str, deadline: Instant, cancel: &dyn Fn() -> bool) -> Result<Vec<ImageRef>, AiError> {
        let url = format!("{}/history/{}", self.base, encode(prompt_id));
        loop {
            if cancel() {
                return Err(AiError::Cancelled);
            }
            let left = self.left(deadline)?;
            let resp = self.agent.get(&url).config().timeout_global(Some(left)).build().call().map_err(|e| self.error(e))?;
            if let Some(job) = self.json(resp)?.get(prompt_id) {
                if job["status"]["status_str"] == "error" {
                    return Err(AiError::Failed(failure_messages(job)));
                }
                let images = images(job);
                if !images.is_empty() {
                    return Ok(images);
                }
                if job["status"]["completed"] == true {
                    return Err(AiError::Reply("workflow chạy xong nhưng không có ảnh".into()));
                }
            }
            std::thread::sleep(POLL.min(deadline.saturating_duration_since(Instant::now())));
        }
    }

    /// `GET /view`: the bytes of one result image.
    pub fn download(&self, image: &ImageRef) -> Result<Vec<u8>, AiError> {
        let url = format!(
            "{}/view?filename={}&subfolder={}&type={}",
            self.base,
            encode(&image.filename),
            encode(&image.subfolder),
            encode(&image.kind)
        );
        let mut resp = self.agent.get(&url).call().map_err(|e| self.error(e))?;
        resp.body_mut().with_config().limit(MAX_IMAGE_BYTES).read_to_vec().map_err(|e| self.error(e))
    }

    /// Time left before `deadline`; `Timeout` once it has passed.
    fn left(&self, deadline: Instant) -> Result<Duration, AiError> {
        Some(deadline.saturating_duration_since(Instant::now()))
            .filter(|left| !left.is_zero())
            .ok_or(AiError::Timeout { secs: self.timeout.as_secs() })
    }

    fn json(&self, mut resp: Response<Body>) -> Result<Value, AiError> {
        let text = resp.body_mut().read_to_string().map_err(|e| self.error(e))?;
        serde_json::from_str(&text).map_err(|e| AiError::Reply(format!("không phải JSON: {e}")))
    }

    fn error(&self, e: ureq::Error) -> AiError {
        match e {
            ureq::Error::StatusCode(status) => AiError::Status { endpoint: self.base.clone(), status },
            ureq::Error::Timeout(_) => AiError::Timeout { secs: self.timeout.as_secs() },
            e => AiError::Unreachable { endpoint: self.base.clone(), reason: e.to_string() },
        }
    }
}

impl AiBackend for ComfyClient {
    /// Run the `remove_workflow` (LaMa). The whole run shares one `timeout_secs` deadline.
    fn remove_object(&self, image_png: &[u8], mask_png: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        if cancel() {
            return Err(AiError::Cancelled);
        }
        let deadline = Instant::now() + self.timeout;
        let template = self.remove_template()?;
        let image = self.upload(image_png, "image.png", deadline)?;
        let mask = self.upload(mask_png, "mask.png", deadline)?;
        let filled = workflow::fill(&template, &[("IMAGE", Var::Text(image)), ("MASK", Var::Text(mask))])?;
        let prompt_id = self.queue(&filled, deadline)?;
        let results = self.wait(&prompt_id, deadline, cancel)?;
        let first = results.first().ok_or_else(|| AiError::Reply("workflow chạy xong nhưng không có ảnh".into()))?;
        self.download(first)
    }

    /// Run the `inpaint_workflow`. The whole run shares one `timeout_secs` deadline.
    fn inpaint(&self, image_png: &[u8], mask_png: &[u8], params: &InpaintParams, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        if cancel() {
            return Err(AiError::Cancelled);
        }
        let deadline = Instant::now() + self.timeout;
        let template = self.inpaint_template()?;
        let image = self.upload(image_png, "inpaint_image.png", deadline)?;
        let mask = self.upload(mask_png, "inpaint_mask.png", deadline)?;
        let vars = [
            ("IMAGE", Var::Text(image)),
            ("MASK", Var::Text(mask)),
            ("CHECKPOINT", Var::Text(params.checkpoint.clone())),
            ("PROMPT", Var::Text(params.prompt.clone())),
            ("NEGATIVE", Var::Text(params.negative.clone())),
            ("SEED", Var::Int(params.seed)),
        ];
        let prompt_id = self.queue(&workflow::fill(&template, &vars)?, deadline)?;
        let results = self.wait(&prompt_id, deadline, cancel)?;
        let first = results.first().ok_or_else(|| AiError::Reply("workflow chạy xong nhưng không có ảnh".into()))?;
        self.download(first)
    }

    /// Run the `upscale_workflow` with `model`. The whole run shares one `upscale_timeout_secs`
    /// deadline.
    fn upscale(&self, image_png: &[u8], model: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        if cancel() {
            return Err(AiError::Cancelled);
        }
        let deadline = Instant::now() + self.upscale_timeout;
        let template = self.upscale_template()?;
        let run = || {
            let image = self.upload(image_png, "upscale.png", deadline)?;
            let filled = workflow::fill(&template, &[("IMAGE", Var::Text(image)), ("UPSCALE_MODEL", Var::Text(model.to_string()))])?;
            let prompt_id = self.queue(&filled, deadline)?;
            let results = self.wait(&prompt_id, deadline, cancel)?;
            let first = results.first().ok_or_else(|| AiError::Reply("workflow chạy xong nhưng không có ảnh".into()))?;
            self.download(first)
        };
        // The calls report `timeout_secs`; this run was allowed `upscale_timeout_secs`.
        run().map_err(|e| match e {
            AiError::Timeout { .. } => AiError::Timeout { secs: self.upscale_timeout.as_secs() },
            e => e,
        })
    }
}

/// Where a workflow file named in `ai.toml` is: a relative path starts in the folder of
/// `ai.toml`, and `join` keeps an absolute path as it is.
fn workflow_path(file: Option<&str>, config: &AiConfig) -> Option<PathBuf> {
    file.map(|file| match &config.config_dir {
        Some(dir) => dir.join(file),
        None => PathBuf::from(file),
    })
}

/// What a failed job said: the exception of each `execution_error`, else the raw messages.
fn failure_messages(job: &Value) -> String {
    let messages = &job["status"]["messages"];
    let errors: Vec<String> = messages
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m[0] == "execution_error")
        .map(|m| {
            format!(
                "{}: {}",
                m[1]["node_type"].as_str().unwrap_or("?"),
                m[1]["exception_message"].as_str().unwrap_or("?").trim()
            )
        })
        .collect();
    if errors.is_empty() { messages.to_string() } else { errors.join("; ") }
}

/// Every image in the `outputs` of a history entry.
fn images(job: &Value) -> Vec<ImageRef> {
    job["outputs"]
        .as_object()
        .into_iter()
        .flat_map(|outputs| outputs.values())
        .filter_map(|o| o["images"].as_array())
        .flatten()
        .filter_map(|i| {
            Some(ImageRef {
                filename: i["filename"].as_str()?.to_string(),
                subfolder: i["subfolder"].as_str().unwrap_or("").to_string(),
                kind: i["type"].as_str().unwrap_or("output").to_string(),
            })
        })
        .collect()
}

/// Percent-encode a query or path component.
fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                char::from(b).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}
