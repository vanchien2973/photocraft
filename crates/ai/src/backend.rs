//! What the engine asks of the AI side, so commands can be tested without ComfyUI.

use crate::AiError;

/// What an [`AiBackend::inpaint`] call draws, and with which model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InpaintParams {
    /// Checkpoint file, in ComfyUI's `models/checkpoints`.
    pub checkpoint: String,
    /// What to draw; may be empty.
    pub prompt: String,
    /// What to keep out of the picture.
    pub negative: String,
    /// The same seed and input give the same picture.
    pub seed: u64,
}

/// An AI backend. Its calls block; run them off the UI thread.
pub trait AiBackend: Send + Sync {
    /// Remove what `mask_png` (grayscale, white = remove) marks from `image_png`; returns a PNG.
    ///
    /// `cancel` is asked while waiting; once it says true the call returns
    /// [`AiError::Cancelled`].
    fn remove_object(&self, image_png: &[u8], mask_png: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;

    /// Draw what `params` says where `mask_png` (grayscale, white = redraw) marks `image_png`;
    /// returns a PNG of the same size. Its unmarked part may differ from the input too, so take
    /// only the marked part. `cancel` works as for [`AiBackend::remove_object`].
    fn inpaint(&self, image_png: &[u8], mask_png: &[u8], params: &InpaintParams, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;

    /// Enlarge `image_png` with the upscale model file `model`; returns a PNG whose size is the
    /// model's factor times the input's. `cancel` works as for [`AiBackend::remove_object`].
    fn upscale(&self, image_png: &[u8], model: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;
}
