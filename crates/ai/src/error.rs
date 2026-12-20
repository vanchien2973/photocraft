//! Errors for the AI crate. Messages are written for people and agents to read.

/// Everything that can go wrong in this crate; nothing here panics.
#[derive(Debug, thiserror::Error)]
pub enum AiError {
    /// ComfyUI did not answer.
    #[error("Không kết nối được ComfyUI ở {endpoint}. Hãy chạy ComfyUI (start-comfyui.bat). ({reason})")]
    Unreachable { endpoint: String, reason: String },
    /// ComfyUI answered with an error status.
    #[error("ComfyUI trả về lỗi HTTP {status} ở {endpoint}")]
    Status { endpoint: String, status: u16 },
    /// The configuration is unusable.
    #[error("Cấu hình AI không hợp lệ: {0}")]
    Config(String),
    /// A workflow file does not match what the caller supplied.
    #[error("Workflow ComfyUI không hợp lệ: {0}")]
    Workflow(String),
}
