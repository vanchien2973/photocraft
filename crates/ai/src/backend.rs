//! What the engine asks of the AI side, so commands can be tested without ComfyUI.

use crate::AiError;

/// An AI backend. Its calls block; run them off the UI thread.
pub trait AiBackend: Send + Sync {
    /// Remove what `mask_png` (grayscale, white = remove) marks from `image_png`; returns a PNG.
    ///
    /// `cancel` is asked while waiting; once it says true the call returns
    /// [`AiError::Cancelled`].
    fn remove_object(&self, image_png: &[u8], mask_png: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;

    /// Enlarge `image_png` with the upscale model file `model`; returns a PNG whose size is the
    /// model's factor times the input's. `cancel` works as for [`AiBackend::remove_object`].
    fn upscale(&self, image_png: &[u8], model: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;
}
