//! What the engine asks of the AI side, so commands can be tested without ComfyUI.

use crate::AiError;

/// An AI backend. Its calls block; run them off the UI thread.
pub trait AiBackend: Send + Sync {
    /// Remove what `mask_png` (grayscale, white = remove) marks from `image_png`; returns a PNG.
    ///
    /// `cancel` is asked while waiting; once it says true the call returns
    /// [`AiError::Cancelled`].
    fn remove_object(&self, image_png: &[u8], mask_png: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>;
}
