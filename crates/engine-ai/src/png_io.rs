//! The 8-bit PNGs exchanged with the backend.

use photocraft_engine_core::{EngineError, Result};

/// Most pixels accepted in a result image.
pub(crate) const MAX_PIXELS: u64 = 1 << 26;

fn err(e: impl std::fmt::Display) -> EngineError {
    EngineError::Other(format!("PNG: {e}"))
}

/// Encode `w * h` pixels of `color` (8 bits per sample).
pub(crate) fn encode(w: u32, h: u32, color: png::ColorType, data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(err)?;
    writer.write_image_data(data).map_err(err)?;
    writer.finish().map_err(err)?;
    Ok(out)
}

/// Decode a PNG to width, height and `width * height * 3` RGB bytes.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(err)?;
    let (w, h) = (reader.info().width, reader.info().height);
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(err(format!("the result is too large ({w} x {h})")));
    }
    let size = reader.output_buffer_size().ok_or_else(|| err("the result is too large"))?;
    let mut buf = vec![0; size];
    let info = reader.next_frame(&mut buf).map_err(err)?;
    let px = buf.get(..info.buffer_size()).ok_or_else(|| err("short image"))?;
    let channels = info.color_type.samples();
    let rgb = px
        .chunks_exact(channels)
        .flat_map(|p| {
            let gray = p.first().copied().unwrap_or(0);
            if channels < 3 { [gray; 3] } else { [gray, p.get(1).copied().unwrap_or(0), p.get(2).copied().unwrap_or(0)] }
        })
        .collect();
    Ok((w as usize, h as usize, rgb))
}
