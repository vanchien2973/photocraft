//! `ai.generativeFill`: remove what the selection covers from the active layer, or draw something
//! else there, into new layers.

use std::sync::Arc;

use photocraft_ai::{AiBackend, AiError, InpaintParams};
use photocraft_algo::seam::resize_bilinear;
use photocraft_color::PixelFormat;
use photocraft_doc::{Document, Layer, LayerContent, LayerId};
use photocraft_engine_core::commands::CommandSpec;
use photocraft_engine_core::content_sampling::read_window_mask;
use photocraft_engine_core::jobs::{self, JobCtx};
use photocraft_engine_core::{EngineError, Result, Session, layer_place};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba_into};
use serde_json::{Value, json};

const CMD: &str = "ai.generativeFill";
const LABEL: &str = "Generative Fill";
/// Surroundings always sent with the selection, in pixels, so the model sees what to continue.
const CONTEXT: i32 = 64;
const DEFAULT_EXPAND: u64 = 16;
const MAX_EXPAND: u64 = 4096;
const MAX_VARIANTS: u64 = 4;

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![photocraft_engine_core::command_spec!(
        "ai.generativeFill",
        "Generative Fill…",
        ["Edit"],
        None,
        r#"{"prompt":string="" (what to draw into the selection; English gives better results. Without a prompt the selection is only removed and filled from its surroundings, by LaMa),"engine":"auto|lama|diffusion"="auto" (auto: diffusion with a prompt, lama without; lama takes no prompt),"negative":string? (what to keep out of the picture; default: inpaint_negative in ai.toml),"seed":int? (default: random; the same seed repeats a result),"variants":1..4=1 (diffusion only: that many results, with seed, seed + 1, …),"expand":0..4096=16 (px of surroundings sent beyond the usual 64; the filled part stays the selection)} → {"layers":[{"id","seed"?}],"picked":id,"engine"} (needs a selection and an active pixel layer; a background job. Each diffusion variant takes about 35 s on an Intel integrated GPU. One result is a new layer above the active one; several are a group "Generative Fill" with only the first shown. One undo removes them all)"#,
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
    let expand = match p.get("expand") {
        None | Some(Value::Null) => DEFAULT_EXPAND,
        Some(v) => v.as_u64().filter(|n| *n <= MAX_EXPAND).ok_or_else(|| bad(format!("`expand` must be a whole number from 0 to {MAX_EXPAND}")))?,
    };
    i32::try_from(expand).map_err(|_| bad("`expand` is too large"))
}

fn text_param<'a>(p: &'a Value, key: &str) -> Result<Option<&'a str>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_str().map(|t| Some(t.trim())).ok_or_else(|| bad(format!("`{key}` must be text"))),
    }
}

/// How the area is filled.
#[derive(Debug)]
enum Plan {
    /// Remove what is there; the picture sent is at most `max_side` long.
    Lama { max_side: u32 },
    /// Draw one variant for each of these, on a picture `work_side` long.
    Diffusion { work_side: u32, variants: Vec<InpaintParams> },
}

/// A seed nobody chose, below 2^52 so every JSON reader keeps it exact.
fn random_seed() -> u64 {
    use std::hash::BuildHasher as _;
    std::hash::RandomState::new().hash_one(0u8) >> 12
}

/// Read `engine`, `prompt`, `negative`, `seed` and `variants`. LaMa takes no prompt and always
/// gives the same picture, so asking it for either is an error, not something to ignore.
fn plan_param(p: &Value) -> Result<Plan> {
    let prompt = text_param(p, "prompt")?.unwrap_or("");
    let negative = text_param(p, "negative")?;
    let variants = match p.get("variants") {
        None | Some(Value::Null) => 1,
        Some(v) => v.as_u64().filter(|n| (1..=MAX_VARIANTS).contains(n)).ok_or_else(|| bad(format!("`variants` must be a whole number from 1 to {MAX_VARIANTS}")))?,
    };
    let seed = match p.get("seed") {
        None | Some(Value::Null) => None,
        // The last variant's seed must fit too.
        Some(v) => Some(v.as_u64().filter(|n| n.checked_add(MAX_VARIANTS).is_some()).ok_or_else(|| bad("`seed` must be a whole number, 0 or more"))?),
    };
    let diffusion = match text_param(p, "engine")? {
        None | Some("auto") => !prompt.is_empty(),
        Some("lama") if !prompt.is_empty() => return Err(bad("the \"lama\" engine only removes and takes no `prompt`; use `engine` \"diffusion\" to draw one")),
        Some("lama") => false,
        Some("diffusion") => true,
        Some(_) => return Err(bad("`engine` must be \"auto\", \"lama\" or \"diffusion\"")),
    };
    let settings = crate::backend::settings();
    if !diffusion {
        if variants > 1 {
            return Err(bad("the \"lama\" engine always gives the same result, so `variants` must be 1; give a `prompt` or use `engine` \"diffusion\" for more"));
        }
        return Ok(Plan::Lama { max_side: settings.max_work_side });
    }
    let first = seed.unwrap_or_else(random_seed);
    let negative = negative.unwrap_or(&settings.inpaint_negative);
    let variant = |i| InpaintParams {
        checkpoint: settings.inpaint_checkpoint.clone(),
        prompt: prompt.to_string(),
        negative: negative.to_string(),
        seed: first + i,
    };
    Ok(Plan::Diffusion { work_side: settings.inpaint_work_side, variants: (0..variants).map(variant).collect() })
}

/// What one run works on.
struct Request {
    doc: Arc<Document>,
    layer: LayerId,
    area: Rect,
    backend: Arc<dyn AiBackend>,
    plan: Plan,
}

/// The pixels of one new layer, and the seed that drew them (LaMa has none).
struct Filled {
    surface: Surface,
    seed: Option<u64>,
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let margin = expand_param(p)?.saturating_add(CONTEXT);
    let plan = plan_param(p)?;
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
    let request = Request { doc, layer, area, backend: crate::backend(), plan };
    let engine = match request.plan {
        Plan::Lama { .. } => "lama",
        Plan::Diffusion { .. } => "diffusion",
    };
    jobs::run(s, LABEL, true, move |ctx| fill(&request, ctx), move |s, done| apply(s, layer, engine, done))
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

/// `(w, h)` scaled up or down so the longer side is `side`, both rounded to a multiple of 8: the
/// diffusion model works on cells of 8 x 8 pixels, and ComfyUI crops a picture that is not.
fn diffusion_size(w: usize, h: usize, side: u32) -> (usize, usize) {
    let longest = w.max(h).max(1);
    let scale = |v: usize| (v * side as usize + longest * 4) / (longest * 8) * 8;
    (scale(w).max(8), scale(h).max(8))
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

/// `img` at size `to`. Each axis is shrunk by cells ([`shrink`]) or enlarged ([`resized`]): rounding
/// to a multiple of 8 can shrink one and enlarge the other.
fn fit(img: Vec<f32>, channels: usize, from: (usize, usize), to: (usize, usize), how: Reduce) -> Vec<f32> {
    let small = (from.0.min(to.0), from.1.min(to.1));
    let img = if small == from { img } else { shrink(&img, channels, from, small, how) };
    resized(img, channels, small, to)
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

/// The job's work: read the pixels and the selection, ask the backend for each variant in turn, and
/// make the layers' pixels from its answers.
fn fill(r: &Request, ctx: &JobCtx) -> Result<Vec<Filled>> {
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

    let sent = match &r.plan {
        Plan::Lama { max_side } => work_size(size.0, size.1, *max_side),
        Plan::Diffusion { work_side, .. } => diffusion_size(size.0, size.1, *work_side),
    };
    let rgb = rgba.iter().flat_map(|p| [p[0], p[1], p[2]]).map(|v| f32::from(v) / 255.0).collect();
    let rgb: Vec<f32> = rgb;
    let image: Vec<u8> = fit(rgb, 3, size, sent, Reduce::Average).into_iter().map(byte).collect();
    let mask: Vec<u8> = fit(cover.clone(), 1, size, sent, Reduce::Max).into_iter().map(|c| if c >= 0.5 { 255 } else { 0 }).collect();
    if !mask.contains(&255) {
        return Err(EngineError::Other("the selection is too faint or too small to fill: nothing in it is selected 50% or more".into()));
    }
    let (w, h) = (sent.0 as u32, sent.1 as u32);
    let image = crate::png_io::encode(w, h, png::ColorType::Rgb, &image)?;
    let mask = crate::png_io::encode(w, h, png::ColorType::Grayscale, &mask)?;
    ctx.check()?;

    let format = PixelFormat { alpha: true, ..surface.format() };
    let place = |answer: &[u8]| -> Result<Surface> {
        let (aw, ah, answer) = crate::png_io::decode_rgb(answer)?;
        let answer = answer.into_iter().map(|v| f32::from(v) / 255.0).collect();
        Ok(covered_surface(format, area, &fit(answer, 3, (aw, ah), size, Reduce::Average), &cover))
    };
    let variants = match &r.plan {
        Plan::Lama { .. } => {
            ctx.progress(0.2, "Waiting for ComfyUI");
            let answer = r.backend.remove_object(&image, &mask, &cancel).map_err(backend_error)?;
            ctx.check()?;
            ctx.progress(0.9, "Placing the result");
            return Ok(vec![Filled { surface: place(&answer)?, seed: None }]);
        }
        Plan::Diffusion { variants, .. } => variants,
    };
    let mut done = Vec::with_capacity(variants.len());
    for (i, params) in variants.iter().enumerate() {
        ctx.progress(0.1 + 0.9 * i as f32 / variants.len() as f32, &format!("Waiting for ComfyUI: variant {} of {}", i + 1, variants.len()));
        let answer = r.backend.inpaint(&image, &mask, params, &cancel).map_err(backend_error)?;
        ctx.check()?;
        done.push(Filled { surface: place(&answer)?, seed: Some(params.seed) });
    }
    Ok(done)
}

/// `rgb` (0..1, over `area`) as layer pixels, opaque as far as `cover` is and empty where it is 0:
/// what the model did outside the selection is dropped.
fn covered_surface(format: PixelFormat, area: Rect, rgb: &[f32], cover: &[f32]) -> Surface {
    let channels = format.channels();
    let mut pixels = vec![0.0f32; cover.len() * channels];
    for ((out, rgb), &cover) in pixels.chunks_mut(channels).zip(rgb.chunks(3)).zip(cover) {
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
    let mut surface = Surface::new(format);
    surface.write_region(area, &pixels);
    surface.prune();
    surface
}

/// The job's apply step, as one history step: a new layer above the source, or for several variants
/// a group of them with only the first shown.
fn apply(s: &mut Session, source: LayerId, engine: &str, done: Vec<Filled>) -> Result<Value> {
    let seeds: Vec<Option<u64>> = done.iter().map(|f| f.seed).collect();
    let ids = s.edit(LABEL, |doc, active| {
        let several = done.len() > 1;
        let single = doc.next_layer_name(LABEL);
        let mut layers = Vec::with_capacity(done.len());
        for (i, filled) in done.into_iter().enumerate() {
            let name = match filled.seed {
                Some(seed) if several => format!("Fill #{} (seed {seed})", i + 1),
                _ => single.clone(),
            };
            let mut layer = Layer::new(name, LayerContent::Raster(filled.surface));
            layer.visible = i == 0;
            layers.push(layer);
        }
        let ids: Vec<LayerId> = layers.iter().map(|l| l.id).collect();
        if several {
            // Children go bottom to top: the first variant is the top row.
            layers.reverse();
            layers = vec![Layer::group(LABEL, layers)];
        }
        for layer in layers {
            layer_place::insert_new(doc, Some(source), layer, layer_place::Place::Above);
        }
        *active = ids.first().copied();
        Ok(ids)
    })?;
    let layers: Vec<Value> = ids
        .iter()
        .zip(seeds)
        .map(|(id, seed)| match seed {
            Some(seed) => json!({"id": id.0, "seed": seed}),
            None => json!({"id": id.0}),
        })
        .collect();
    Ok(json!({"layers": layers, "picked": ids.first().map(|id| id.0), "engine": engine}))
}
