//! `ai.generativeFill`: remove what the selection covers from the active layer, into a new layer.

use std::sync::Arc;

use photocraft_ai::{AiBackend, AiError};
use photocraft_algo::seam::resize_bilinear;
use photocraft_color::PixelFormat;
use photocraft_doc::{Document, Layer, LayerContent, LayerId};
use photocraft_engine_core::commands::CommandSpec;
use photocraft_engine_core::content_sampling::read_window_mask;
use photocraft_engine_core::jobs::{self, JobCtx};
use photocraft_engine_core::{EngineError, Result, Session, layer_place};
use photocraft_geom::Rect;
use photocraft_raster::from_rgba_into;
use serde_json::{Value, json};

const CMD: &str = "ai.generativeFill";
const LABEL: &str = "Generative Fill";
/// Surroundings always sent with the selection, in pixels, so the model sees what to continue.
const CONTEXT: i32 = 64;
const DEFAULT_EXPAND: u64 = 16;
const MAX_EXPAND: u64 = 4096;

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![photocraft_engine_core::command_spec!(
        "ai.generativeFill",
        "Generative Fill…",
        ["Edit"],
        None,
        r#"{"engine":"lama"="lama","expand":0..4096=16}"#,
        enabled,
        run
    )]
}

/// The active layer, if a fill can run on it: an unlocked pixel layer and a selection on the canvas.
fn target(s: &Session) -> std::result::Result<LayerId, String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.selection.as_ref().is_none_or(|m| m.content_bounds().intersect(&d.doc.bounds()).is_empty()) {
        return Err("make a selection around what to remove".into());
    }
    let id = d.active_layer.ok_or("no active layer")?;
    let layer = d.doc.layer(id).ok_or("no active layer")?;
    if !matches!(layer.content, LayerContent::Raster(_)) {
        return Err("the active layer is not a pixel layer".into());
    }
    let locks = d.doc.effective_locks(id);
    if locks.all || locks.pixels {
        return Err(format!("the layer \"{}\" is locked", layer.name));
    }
    // The result goes into the same group as the layer, which the group's lock keeps closed.
    let mut parent = d.doc.path_of(id).unwrap_or_default();
    parent.pop();
    let group = d.doc.locks_at(&parent);
    if group.all || group.pixels {
        return Err("the layer's group is locked".into());
    }
    Ok(id)
}

fn enabled(s: &Session) -> std::result::Result<(), String> {
    target(s).map(|_| ())
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn expand_param(p: &Value) -> Result<i32> {
    if p.get("engine").is_some_and(|v| v.as_str() != Some("lama")) {
        return Err(bad("`engine` must be \"lama\", the only engine available"));
    }
    let expand = match p.get("expand") {
        None | Some(Value::Null) => DEFAULT_EXPAND,
        Some(v) => v.as_u64().filter(|n| *n <= MAX_EXPAND).ok_or_else(|| bad(format!("`expand` must be a whole number from 0 to {MAX_EXPAND}")))?,
    };
    i32::try_from(expand).map_err(|_| bad("`expand` is too large"))
}

/// What one run works on.
struct Request {
    doc: Arc<Document>,
    layer: LayerId,
    area: Rect,
    backend: Arc<dyn AiBackend>,
    max_side: u32,
}

/// The backend's answer over `area`: RGB in 0..1 and the selection's soft coverage.
struct Filled {
    area: Rect,
    rgb: Vec<f32>,
    cover: Vec<f32>,
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let margin = expand_param(p)?.saturating_add(CONTEXT);
    let layer = target(s).map_err(EngineError::Other)?;
    let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let canvas = doc.bounds();
    let selected = doc.selection.as_ref().map_or(Rect::EMPTY, |m| m.content_bounds().intersect(&canvas));
    let area = Rect::new(
        selected.x0.saturating_sub(margin),
        selected.y0.saturating_sub(margin),
        selected.x1.saturating_add(margin),
        selected.y1.saturating_add(margin),
    )
    .intersect(&canvas);
    let request = Request { doc, layer, area, backend: crate::backend(), max_side: crate::max_work_side() };
    jobs::run(s, LABEL, true, move |ctx| fill(&request, ctx), move |s, done| apply(s, layer, done))
}

/// `(w, h)` scaled down so the longer side is at most `max_side`.
fn work_size(w: usize, h: usize, max_side: u32) -> (usize, usize) {
    let longest = w.max(h);
    let max = (max_side as usize).max(1);
    if longest <= max {
        return (w, h);
    }
    let scale = |v: usize| ((v * max + longest / 2) / longest).max(1);
    (scale(w), scale(h))
}

/// How a shrunk cell combines the pixels it covers.
#[derive(Clone, Copy)]
enum Reduce {
    /// The mean: a picture keeps its tones and does not alias.
    Average,
    /// The largest: a mask keeps a line thinner than a cell.
    Max,
}

/// Shrink `img` (`channels` per pixel, `from` wide and high) to `to`, no larger than `from`. The
/// source is split into `to` cells, each source pixel in exactly one, and each cell becomes one
/// pixel. (`photocraft_algo` has no area filter for a size that is not a whole step: its
/// `RgbImage::downsample` takes whole steps, which would halve an 800 px area to 400.)
fn shrink(img: &[f32], channels: usize, from: (usize, usize), to: (usize, usize), how: Reduce) -> Vec<f32> {
    let (w, h) = from;
    let cell = |o: usize, n: usize, full: usize| o * full / n..(o + 1) * full / n;
    let mut out = Vec::with_capacity(to.0 * to.1 * channels);
    for oy in 0..to.1 {
        for ox in 0..to.0 {
            for c in 0..channels {
                let (mut sum, mut max, mut count) = (0.0f32, f32::MIN, 0u32);
                for y in cell(oy, to.1, h) {
                    for x in cell(ox, to.0, w) {
                        let v = img.get((y * w + x) * channels + c).copied().unwrap_or(0.0);
                        sum += v;
                        max = max.max(v);
                        count += 1;
                    }
                }
                out.push(match how {
                    Reduce::Average if count > 0 => sum / count as f32,
                    Reduce::Max if count > 0 => max,
                    _ => 0.0,
                });
            }
        }
    }
    out
}

/// `img` enlarged (or kept) from `from` to `to`.
fn resized(img: Vec<f32>, channels: usize, from: (usize, usize), to: (usize, usize)) -> Vec<f32> {
    if from == to { img } else { resize_bilinear(from.0, from.1, channels, &img, to.0, to.1) }
}

pub(crate) fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub(crate) fn backend_error(e: AiError) -> EngineError {
    match e {
        AiError::Cancelled => EngineError::Cancelled,
        e => EngineError::Other(e.to_string()),
    }
}

/// The job's work: read the pixels and the selection, ask the backend, scale its answer back.
fn fill(r: &Request, ctx: &JobCtx) -> Result<Filled> {
    ctx.progress(0.0, "Reading pixels");
    let area = r.area;
    let size = (area.width() as usize, area.height() as usize);
    let surface = r.doc.layer(r.layer).and_then(Layer::surface).ok_or(EngineError::NoLayer(r.layer))?;
    let selection = r.doc.selection.as_ref().ok_or_else(|| EngineError::Other("no selection".into()))?;
    let cancel = || ctx.cancelled();
    let cover = read_window_mask(selection, area, &cancel).ok_or(EngineError::Cancelled)?;
    let mut rgba = vec![[0u8; 4]; size.0 * size.1];
    surface.read_rgba8_into(area, &mut rgba);
    ctx.check()?;

    let small = work_size(size.0, size.1, r.max_side);
    let rgb = rgba.iter().flat_map(|p| [p[0], p[1], p[2]]).map(|v| f32::from(v) / 255.0).collect();
    let rgb: Vec<f32> = rgb;
    let image: Vec<u8> = shrink(&rgb, 3, size, small, Reduce::Average).into_iter().map(byte).collect();
    let mask: Vec<u8> = shrink(&cover, 1, size, small, Reduce::Max).into_iter().map(|c| if c >= 0.5 { 255 } else { 0 }).collect();
    if !mask.contains(&255) {
        return Err(EngineError::Other("the selection is too faint or too small to fill: nothing in it is selected 50% or more".into()));
    }
    let (w, h) = (small.0 as u32, small.1 as u32);
    let image = crate::png_io::encode(w, h, png::ColorType::Rgb, &image)?;
    let mask = crate::png_io::encode(w, h, png::ColorType::Grayscale, &mask)?;
    ctx.check()?;

    ctx.progress(0.2, "Waiting for ComfyUI");
    let answer = r.backend.remove_object(&image, &mask, &cancel).map_err(backend_error)?;
    ctx.check()?;

    ctx.progress(0.9, "Placing the result");
    let (aw, ah, answer) = crate::png_io::decode_rgb(&answer)?;
    let answer = answer.into_iter().map(|v| f32::from(v) / 255.0).collect();
    Ok(Filled { area, rgb: resized(answer, 3, (aw, ah), size), cover })
}

/// The job's apply step: a new layer above the source, opaque as far as the selection is, as one
/// history step.
fn apply(s: &mut Session, source: LayerId, done: Filled) -> Result<Value> {
    let id = s.edit(LABEL, |doc, active| {
        let format = doc.layer(source).and_then(Layer::surface).ok_or(EngineError::NoLayer(source))?.format();
        let format = PixelFormat { alpha: true, ..format };
        let channels = format.channels();
        let mut pixels = vec![0.0f32; done.cover.len() * channels];
        for ((out, rgb), &cover) in pixels.chunks_mut(channels).zip(done.rgb.chunks(3)).zip(&done.cover) {
            if cover > 0.0
                && let &[r, g, b] = rgb
            {
                let mut encoded = [0.0f32; 8];
                from_rgba_into(&format, [r, g, b, cover], &mut encoded);
                for (o, e) in out.iter_mut().zip(encoded) {
                    *o = e;
                }
            }
        }
        let mut layer = Layer::raster(doc.next_layer_name(LABEL), format);
        let surface = layer.surface_mut().ok_or_else(|| EngineError::Other("not a pixel layer".into()))?;
        surface.write_region(done.area, &pixels);
        surface.prune();
        let id = layer_place::insert_new(doc, Some(source), layer, layer_place::Place::Above);
        *active = Some(id);
        Ok(id)
    })?;
    Ok(json!({"layers": [{"id": id.0}], "picked": id.0}))
}
