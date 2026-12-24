//! `ai.upscale`: enlarge the picture, or its selected part, into a new document.

use std::sync::Arc;

use photocraft_ai::AiBackend;
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_compose::{MAX_RENDER_PIXELS, composite_to_surface};
use photocraft_doc::{Document, Layer, LayerContent};
use photocraft_engine_core::commands::CommandSpec;
use photocraft_engine_core::jobs::{self, JobCtx};
use photocraft_engine_core::{EngineError, Result, Session};
use photocraft_geom::{Rect, Size};
use photocraft_raster::{Surface, from_rgba_into};
use serde_json::{Value, json};

const CMD: &str = "ai.upscale";
const LABEL: &str = "AI Upscale";

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![photocraft_engine_core::command_spec!(
        "ai.upscale",
        "AI Upscale…",
        ["Image"],
        None,
        r#"{"scale":2|4=2,"area":"auto|selection|document"="auto" (auto: the selection's bounds, or the whole picture without a selection)} → {"document":index,"name","width","height","scale","model"} (a background job; opens the enlarged picture as a new, unsaved document and leaves this one alone. Transparency is not kept: the layers are flattened onto white. The new document is always RGB, 8 bits per channel, also from a CMYK or 16-bit one. An area over the megapixel limit for the scale in ai.toml is refused: select a smaller part, or use scale 2)"#,
        enabled,
        run
    )]
}

fn enabled(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.layers.is_empty() {
        return Err("the document has no layers".into());
    }
    Ok(())
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn scale_param(p: &Value) -> Result<u32> {
    match p.get("scale") {
        None | Some(Value::Null) => Ok(2),
        Some(v) => match v.as_u64() {
            Some(2) => Ok(2),
            Some(4) => Ok(4),
            _ => Err(bad("`scale` must be 2 or 4")),
        },
    }
}

/// The part of the picture to enlarge: `area` of "selection", "document", or "auto" (the
/// selection's bounds when there is a selection on the canvas, else the whole picture).
fn area_param(p: &Value, doc: &Document) -> Result<Rect> {
    let canvas = doc.bounds();
    let selected = doc.selection.as_ref().map_or(Rect::EMPTY, |m| m.content_bounds().intersect(&canvas));
    match p.get("area") {
        None | Some(Value::Null) => Ok(if selected.is_empty() { canvas } else { selected }),
        Some(v) => match v.as_str() {
            Some("auto") => Ok(if selected.is_empty() { canvas } else { selected }),
            Some("document") => Ok(canvas),
            Some("selection") if selected.is_empty() => Err(bad("`area` \"selection\" needs a selection on the canvas")),
            Some("selection") => Ok(selected),
            _ => Err(bad("`area` must be \"auto\", \"selection\" or \"document\"")),
        },
    }
}

/// Refuse an area the settings or the renderer cannot take, before any work starts.
fn check_size(area: Rect, scale: u32, max_megapixels: f64, other: Option<(u32, f64)>) -> Result<()> {
    let pixels = u64::from(area.width()) * u64::from(area.height());
    let megapixels = pixels as f64 / 1e6;
    if megapixels > max_megapixels {
        let hint = match other {
            Some((other_scale, other_max)) if megapixels <= other_max => format!(" or use scale {other_scale}, which takes up to {other_max} MP"),
            _ => String::new(),
        };
        return Err(EngineError::Other(format!(
            "the area is {megapixels:.2} MP, over the {max_megapixels} MP a {scale}x upscale is allowed (upscale_max_megapixels_{scale}x in ai.toml). \
             Select a smaller part and use `area` \"selection\"{hint}"
        )));
    }
    let output = pixels.saturating_mul(u64::from(scale) * u64::from(scale));
    if pixels > MAX_RENDER_PIXELS || output > crate::png_io::MAX_PIXELS {
        return Err(EngineError::Other(format!(
            "a {scale}x upscale of {megapixels:.2} MP would be {:.1} MP, more than the {:.1} MP that can be handled; select a smaller area",
            output as f64 / 1e6,
            crate::png_io::MAX_PIXELS as f64 / 1e6
        )));
    }
    Ok(())
}

/// What one run works on.
struct Request {
    doc: Arc<Document>,
    area: Rect,
    scale: u32,
    model: String,
    name: String,
    backend: Arc<dyn AiBackend>,
}

/// The enlarged picture: RGB bytes, `width * height * 3` of them.
struct Upscaled {
    name: String,
    width: u32,
    height: u32,
    scale: u32,
    model: String,
    rgb: Vec<u8>,
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let scale = scale_param(p)?;
    let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let area = area_param(p, &doc)?;
    let settings = crate::backend::settings();
    let (max, other) = match scale {
        2 => (settings.upscale_max_megapixels_2x, (4, settings.upscale_max_megapixels_4x)),
        _ => (settings.upscale_max_megapixels_4x, (2, settings.upscale_max_megapixels_2x)),
    };
    check_size(area, scale, max, Some(other))?;
    let model = if scale == 2 { settings.upscale_model_2x } else { settings.upscale_model_4x };
    let name = format!("{} @{scale}x", doc.name);
    let request = Request { doc, area, scale, model, name, backend: crate::backend() };
    // The job reads the document it captured, so editing the document meanwhile is harmless.
    jobs::run(s, LABEL, false, move |ctx| upscale(&request, ctx), apply)
}

/// The job's work: flatten the area onto white, ask the backend, check what came back.
fn upscale(r: &Request, ctx: &JobCtx) -> Result<Upscaled> {
    ctx.progress(0.0, "Flattening the picture");
    let (w, h) = (r.area.width(), r.area.height());
    let flat = composite_to_surface(&r.doc, r.area, PixelFormat::RGBA8, Some([1.0; 3]));
    let mut rgba = vec![[0u8; 4]; w as usize * h as usize];
    flat.read_rgba8_into(r.area, &mut rgba);
    ctx.check()?;
    let rgb: Vec<u8> = rgba.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    drop(rgba);
    let image = crate::png_io::encode(w, h, png::ColorType::Rgb, &rgb)?;
    drop(rgb);

    ctx.progress(0.1, "Waiting for ComfyUI");
    let cancel = || ctx.cancelled();
    let answer = r.backend.upscale(&image, &r.model, &cancel).map_err(crate::cmds::backend_error)?;
    ctx.check()?;

    ctx.progress(0.9, "Reading the result");
    let (aw, ah, rgb) = crate::png_io::decode_rgb(&answer)?;
    let (ew, eh) = (w as usize * r.scale as usize, h as usize * r.scale as usize);
    if (aw, ah) != (ew, eh) {
        return Err(EngineError::Other(wrong_size(r, (w as usize, h as usize), (aw, ah))));
    }
    Ok(Upscaled { name: r.name.clone(), width: ew as u32, height: eh as u32, scale: r.scale, model: r.model.clone(), rgb })
}

/// Why a picture of `got` pixels is not the upscale of `sent` that was asked for. A whole factor
/// means `ai.toml` names a model made for another scale, so the message says which.
fn wrong_size(r: &Request, sent: (usize, usize), got: (usize, usize)) -> String {
    let (model, scale) = (&r.model, r.scale);
    let (w, h) = sent;
    let (aw, ah) = got;
    let factor = aw.checked_div(w).filter(|f| (w * f, h * f) == got);
    let returned = match factor {
        Some(f) => format!("a {f}x picture"),
        None => "a picture of another size".to_string(),
    };
    format!(
        "the model \"{model}\" returned {returned} ({aw} x {ah} px from {w} x {h} px), but it is configured for {scale}x ({} x {} px); \
         set upscale_model_{scale}x in ai.toml to a {scale}x model",
        w * scale as usize,
        h * scale as usize
    )
}

/// The job's apply step: the picture as a new RGB document, opened and made current. As
/// `image.duplicate` with `mergedOnly`: the one layer is the Background.
fn apply(s: &mut Session, done: Upscaled) -> Result<Value> {
    let mut doc = Document::new(done.name.clone(), Size { width: done.width, height: done.height }, ColorMode::Rgb, SampleType::U8);
    let format = doc.pixel_format();
    let mut values = Vec::with_capacity(done.rgb.len() / 3 * format.channels());
    for px in done.rgb.chunks(3) {
        if let &[r, g, b] = px {
            let mut encoded = [0.0f32; 8];
            let n = from_rgba_into(&format, [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0, 1.0], &mut encoded);
            values.extend(encoded.iter().take(n));
        }
    }
    let mut surface = Surface::new(format);
    surface.write_region(doc.bounds(), &values);
    surface.prune();
    let mut background = Layer::new("Background", LayerContent::Raster(surface));
    background.locks.transparency = true;
    background.locks.position = true;
    doc.layers = vec![background].into();
    let index = s.add_document(doc, None);
    if let Some(st) = s.active_mut() {
        st.history.set_current_label(LABEL);
        // Never saved: closing it asks before discarding the picture.
        st.saved_revision = 0;
    }
    Ok(json!({"document": index, "name": done.name, "width": done.width, "height": done.height, "scale": done.scale, "model": done.model}))
}
