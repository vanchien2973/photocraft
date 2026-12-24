//! `ai.generativeFill` and `ai.upscale` against a fake backend.

mod diffusion;
mod upscale;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use photocraft_ai::{AiBackend, AiError, InpaintParams};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_engine_core::jobs::Started;
use photocraft_engine_core::{Session, layer_place};
use photocraft_geom::{Rect, Size};
use photocraft_raster::{Surface, from_rgba_into};
use serde_json::json;

const BLUE: [u8; 4] = [0, 0, 255, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
/// Fully selected.
const HOLE: Rect = Rect { x0: 80, y0: 80, x1: 120, y1: 120 };
/// Selected a quarter: a soft edge to the right of the hole.
const EDGE: Rect = Rect { x0: 120, y0: 80, x1: 124, y1: 120 };

enum Behaviour {
    Red,
    /// Hand the picture back as it came.
    Echo,
    Fail,
    /// Enlarge the picture by this factor, repeating pixels (what an `upscale` call should do).
    Nearest(u32),
    /// Report that the call started, wait to be cancelled, report that it saw it.
    UntilCancelled(Sender<&'static str>),
    /// `inpaint`: answer the first call, and treat the second as [`Behaviour::UntilCancelled`].
    SecondUntilCancelled(Sender<&'static str>),
    /// `inpaint`: the picture with a red square at the centre of the mask.
    CentreSquare,
}

/// What the backend was sent: RGB bytes and the grayscale mask.
struct Received {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    mask: Vec<u8>,
}

struct Fake {
    behaviour: Mutex<Behaviour>,
    received: Mutex<Vec<Received>>,
    /// The model of each `upscale` call.
    models: Mutex<Vec<String>>,
    /// What each `inpaint` call asked for.
    inpaints: Mutex<Vec<InpaintParams>>,
}

impl Fake {
    fn new(behaviour: Behaviour) -> Arc<Self> {
        Arc::new(Fake { behaviour: Mutex::new(behaviour), received: Mutex::new(Vec::new()), models: Mutex::new(Vec::new()), inpaints: Mutex::new(Vec::new()) })
    }
}

/// Report that a call started, wait to be cancelled, report that it saw it.
fn wait_for_cancel(tx: &Sender<&'static str>, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
    let _ = tx.send("started");
    let give_up = Instant::now() + Duration::from_secs(20);
    while !cancel() && Instant::now() < give_up {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = tx.send(if cancel() { "cancelled" } else { "never cancelled" });
    Err(AiError::Cancelled)
}

fn decode(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), AiError> {
    let fail = |e: png::DecodingError| AiError::Reply(e.to_string());
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes)).read_info().map_err(fail)?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| AiError::Reply("size".into()))?];
    let info = reader.next_frame(&mut buf).map_err(fail)?;
    buf.truncate(info.buffer_size());
    Ok((info.width, info.height, buf))
}

impl AiBackend for Fake {
    fn upscale(&self, image: &[u8], model: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        let (width, height, rgb) = decode(image)?;
        self.received.lock().unwrap_or_else(PoisonError::into_inner).push(Received { width, height, rgb: rgb.clone(), mask: Vec::new() });
        self.models.lock().unwrap_or_else(PoisonError::into_inner).push(model.to_string());
        match &*self.behaviour.lock().unwrap_or_else(PoisonError::into_inner) {
            Behaviour::Nearest(k) => Ok(nearest_png(width, height, &rgb, *k)),
            Behaviour::Echo => Ok(image.to_vec()),
            Behaviour::Fail => Err(AiError::Failed("the model ran out of memory".into())),
            Behaviour::UntilCancelled(tx) => wait_for_cancel(tx, cancel),
            Behaviour::Red | Behaviour::SecondUntilCancelled(_) | Behaviour::CentreSquare => Err(AiError::Failed("this fake does not upscale".into())),
        }
    }

    fn inpaint(&self, image: &[u8], mask: &[u8], params: &InpaintParams, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        let (width, height, rgb) = decode(image)?;
        let (_, _, mask) = decode(mask)?;
        self.received.lock().unwrap_or_else(PoisonError::into_inner).push(Received { width, height, rgb: rgb.clone(), mask: mask.clone() });
        let calls = {
            let mut inpaints = self.inpaints.lock().unwrap_or_else(PoisonError::into_inner);
            inpaints.push(params.clone());
            inpaints.len()
        };
        match &*self.behaviour.lock().unwrap_or_else(PoisonError::into_inner) {
            Behaviour::SecondUntilCancelled(tx) if calls == 2 => wait_for_cancel(tx, cancel),
            Behaviour::Red | Behaviour::SecondUntilCancelled(_) => Ok(red_png(width, height)),
            Behaviour::CentreSquare => Ok(centre_square_png(width, height, rgb, &mask)),
            _ => Err(AiError::Failed("this fake does not inpaint".into())),
        }
    }

    fn remove_object(&self, image: &[u8], mask: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError> {
        let (width, height, rgb) = decode(image)?;
        let (_, _, mask) = decode(mask)?;
        self.received.lock().unwrap_or_else(PoisonError::into_inner).push(Received { width, height, rgb, mask });
        match &*self.behaviour.lock().unwrap_or_else(PoisonError::into_inner) {
            Behaviour::Red => Ok(red_png(width, height)),
            Behaviour::Echo => Ok(image.to_vec()),
            Behaviour::Fail => Err(AiError::Failed("the model ran out of memory".into())),
            Behaviour::UntilCancelled(tx) => wait_for_cancel(tx, cancel),
            Behaviour::Nearest(_) | Behaviour::SecondUntilCancelled(_) | Behaviour::CentreSquare => Err(AiError::Failed("this fake does not remove objects".into())),
        }
    }
}

/// `rgb` (`w` x `h`) enlarged by `k` as a PNG, each pixel repeated `k` x `k` times.
fn nearest_png(w: u32, h: u32, rgb: &[u8], k: u32) -> Vec<u8> {
    let (w, h, k) = (w as usize, h as usize, k as usize);
    let mut data = Vec::with_capacity(w * h * k * k * 3);
    for y in 0..h * k {
        for x in 0..w * k {
            let at = ((y / k) * w + x / k) * 3;
            data.extend_from_slice(rgb.get(at..at + 3).unwrap_or(&[0, 0, 0]));
        }
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, (w * k) as u32, (h * k) as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().and_then(|mut writer| writer.write_image_data(&data)).expect("png");
    out
}

/// `rgb` with a red square a quarter as wide as the marked part of `mask`, at that part's centre.
fn centre_square_png(w: u32, h: u32, mut rgb: Vec<u8>, mask: &[u8]) -> Vec<u8> {
    let columns = w as usize;
    let marked: Vec<(usize, usize)> = mask.iter().enumerate().filter(|(_, v)| **v == 255).map(|(i, _)| (i % columns, i / columns)).collect();
    let span = |axis: fn(&(usize, usize)) -> usize| {
        let ends = marked.iter().map(axis);
        (ends.clone().min().expect("marked"), ends.max().expect("marked") + 1)
    };
    let ((x0, x1), (y0, y1)) = (span(|p| p.0), span(|p| p.1));
    let half = (x1 - x0) / 8;
    let (cx, cy) = ((x0 + x1) / 2, (y0 + y1) / 2);
    for y in cy - half..cy + half {
        for x in cx - half..cx + half {
            rgb[(y * columns + x) * 3..][..3].copy_from_slice(&[255, 0, 0]);
        }
    }
    rgb_png(w, h, &rgb)
}

fn rgb_png(w: u32, h: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().and_then(|mut writer| writer.write_image_data(data)).expect("png");
    out
}

fn red_png(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = (0..w * h).flat_map(|_| [255, 0, 0]).collect();
    encoder.write_header().and_then(|mut writer| writer.write_image_data(&data)).expect("png");
    out
}

/// The backend is process-wide, so tests take turns. `max_work_side` of 0 keeps the default.
fn with_backend(behaviour: Behaviour, max_work_side: u32) -> (Arc<Fake>, MutexGuard<'static, ()>) {
    let settings = if max_work_side == 0 { String::new() } else { format!("max_work_side = {max_work_side}\n") };
    with_settings(behaviour, &settings)
}

/// [`with_backend`] with these lines under `[comfy]` in an `ai.toml` (none: the defaults).
fn with_settings(behaviour: Behaviour, comfy_toml: &str) -> (Arc<Fake>, MutexGuard<'static, ()>) {
    static TURN: Mutex<()> = Mutex::new(());
    static FOLDERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let fake = Fake::new(behaviour);
    if comfy_toml.is_empty() {
        photocraft_engine_ai::init(None);
    } else {
        let n = FOLDERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("photocraft-engine-ai-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join("ai.toml"), format!("[comfy]\n{comfy_toml}")).expect("ai.toml");
        photocraft_engine_ai::init(Some(&dir));
        let _ = std::fs::remove_dir_all(dir);
    }
    photocraft_engine_ai::set_backend(fake.clone());
    (fake, turn)
}

fn fill(surface: &mut Surface, r: Rect, pixel: &[f32]) {
    let data: Vec<f32> = (0..r.width() * r.height()).flat_map(|_| pixel.iter().copied()).collect();
    surface.write_region(r, &data);
}

/// A `width` x `height` document of `mode` and `depth` with a pixel layer of `color` (straight
/// RGBA) active, and no selection.
fn document(width: u32, height: u32, mode: ColorMode, depth: SampleType, color: [f32; 4]) -> (Session, LayerId) {
    let mut s = photocraft_engine_ai::session();
    s.add_document(Document::new("Test", Size { width, height }, mode, depth), None);
    let id = s
        .edit("Layer", |doc, active| {
            let format = PixelFormat::new(mode, depth, true);
            let mut layer = Layer::raster("Source", format);
            let mut encoded = [0.0f32; 8];
            let n = from_rgba_into(&format, color, &mut encoded);
            fill(layer.surface_mut().expect("raster"), Rect::new(0, 0, width as i32, height as i32), &encoded[..n]);
            let id = layer_place::insert_new(doc, *active, layer, layer_place::Place::Above);
            *active = Some(id);
            Ok(id)
        })
        .expect("layer");
    (s, id)
}

/// A 200 x 200 RGB document with a blue layer.
fn blue_document() -> (Session, LayerId) {
    document(200, 200, ColorMode::Rgb, SampleType::U8, [0.0, 0.0, 1.0, 1.0])
}

fn select(s: &mut Session, areas: &[(Rect, f32)]) {
    s.edit("Select", |doc, _| {
        let mut mask = Surface::new(PixelFormat::GRAY8);
        for (r, value) in areas {
            fill(&mut mask, *r, &[*value]);
        }
        doc.selection = Some(mask);
        Ok(())
    })
    .expect("select");
}

fn select_hole_with_soft_edge(s: &mut Session) {
    select(s, &[(HOLE, 1.0), (EDGE, 0.25)]);
}

fn layer_count(s: &Session) -> usize {
    s.active().expect("document").doc.layers.len()
}

fn pixel(surface: &Surface, x: i32, y: i32) -> [u8; 4] {
    let mut px = [[0u8; 4]];
    surface.read_rgba8_into(Rect::new(x, y, x + 1, y + 1), &mut px);
    px[0]
}

/// A pixel of the whole picture as shown.
fn shown(s: &Session, x: i32, y: i32) -> [u8; 4] {
    let doc = &s.active().expect("document").doc;
    pixel(&photocraft_compose::flatten_to_surface(doc, PixelFormat::RGBA8, None), x, y)
}

fn new_layer(s: &Session, out: &serde_json::Value) -> (LayerId, Surface) {
    let id = LayerId(out["picked"].as_u64().expect("id"));
    let surface = s.active().expect("document").doc.layer(id).and_then(Layer::surface).expect("pixels").clone();
    (id, surface)
}

#[test]
fn fills_only_the_selection_into_one_new_layer_and_undoes_in_one_step() {
    let (fake, _turn) = with_backend(Behaviour::Red, 0);
    let (mut s, source) = blue_document();
    select_hole_with_soft_edge(&mut s);
    let layers = layer_count(&s);

    let out = s.execute("ai.generativeFill", json!({})).expect("fill");

    {
        let received = fake.received.lock().expect("received");
        let [sent] = &received[..] else { panic!("one call, got {}", received.len()) };
        assert_eq!((sent.width, sent.height), (200, 200));
        assert!(sent.rgb.chunks(3).all(|p| p == [0, 0, 255]), "the picture is the layer's");
        let white = sent.mask.iter().filter(|v| **v == 255).count();
        assert_eq!(white, HOLE.width() as usize * HOLE.height() as usize, "the mask is the selection at 50% or more");
        assert!(sent.mask.iter().all(|v| *v == 0 || *v == 255), "the mask is binary");
    }
    assert_eq!(layer_count(&s), layers + 1, "exactly one new layer");
    let (new, result) = new_layer(&s, &out);
    let state = s.active().expect("document");
    assert_eq!(state.active_layer, Some(new));
    let top_down: Vec<LayerId> = state.doc.layers.iter().map(|l| l.id).collect();
    assert_eq!(top_down, [source, new], "directly above the source");
    assert_eq!(pixel(&result, 100, 100), RED);
    let soft = pixel(&result, 121, 100);
    assert!(soft[0] == 255 && soft[3] > 0 && soft[3] < 255, "{soft:?}");
    assert_eq!(pixel(&result, 60, 100)[3], 0, "nothing outside the selection");
    assert_eq!(pixel(state.doc.layer(source).and_then(Layer::surface).expect("source"), 100, 100), BLUE);
    assert_eq!(shown(&s, 100, 100), RED);
    let blended = shown(&s, 121, 100);
    assert!(blended[0] > 0 && blended[2] > blended[0], "mostly blue with some red: {blended:?}");
    assert_eq!(shown(&s, 60, 100), BLUE);

    s.execute("edit.undo", json!({})).expect("undo");
    assert_eq!(layer_count(&s), layers, "one undo removes the layer");
    assert_eq!(shown(&s, 100, 100), BLUE);
}

#[test]
fn a_large_area_is_sent_scaled_down_and_comes_back_at_full_size() {
    let (fake, _turn) = with_backend(Behaviour::Red, 50);
    let (mut s, _) = blue_document();
    select_hole_with_soft_edge(&mut s);

    s.execute("ai.generativeFill", json!({})).expect("fill");

    let received = fake.received.lock().expect("received");
    assert!(matches!(&received[..], [r] if r.width.max(r.height) == 50), "one call, longest side 50");
    assert_eq!(shown(&s, 82, 82), RED);
    assert_eq!(shown(&s, 118, 118), RED);
    assert_eq!(shown(&s, 60, 100), BLUE);
}

#[test]
fn refuses_without_a_selection_a_locked_layer_a_locked_group_and_another_engine() {
    let (fake, _turn) = with_backend(Behaviour::Red, 0);
    let (mut s, id) = blue_document();
    let err = s.execute("ai.generativeFill", json!({})).expect_err("no selection").to_string();
    assert!(err.contains("selection"), "{err}");

    select_hole_with_soft_edge(&mut s);
    let err = s.execute("ai.generativeFill", json!({"engine": "other"})).expect_err("engine").to_string();
    assert!(err.contains("lama"), "{err}");

    s.edit("Lock", |doc, _| {
        doc.layer_mut(id).expect("layer").locks.pixels = true;
        Ok(())
    })
    .expect("lock");
    let layers = layer_count(&s);
    let err = s.execute("ai.generativeFill", json!({})).expect_err("locked").to_string();
    assert!(err.contains("locked"), "{err}");
    assert_eq!(layer_count(&s), layers);
    assert!(fake.received.lock().expect("received").is_empty(), "the backend is never asked");
}

#[test]
fn refuses_a_layer_inside_a_locked_group() {
    let (fake, _turn) = with_backend(Behaviour::Red, 0);
    let (mut s, _) = blue_document();
    let child = s
        .edit("Group", |doc, active| {
            let mut layer = Layer::raster("Inner", PixelFormat::RGBA8);
            fill(layer.surface_mut().expect("raster"), Rect::new(0, 0, 200, 200), &[0.0, 1.0, 0.0, 1.0]);
            let child = layer.id;
            let mut group = Layer::group("Group", vec![layer]);
            group.locks.pixels = true;
            doc.insert_above(None, group);
            *active = Some(child);
            Ok(child)
        })
        .expect("group");
    select_hole_with_soft_edge(&mut s);
    assert_eq!(s.active().expect("document").active_layer, Some(child));

    let err = s.execute("ai.generativeFill", json!({})).expect_err("locked group").to_string();

    assert!(err.contains("locked"), "{err}");
    assert!(fake.received.lock().expect("received").is_empty());
}

#[test]
fn a_backend_error_is_reported_and_changes_nothing() {
    let (_, _turn) = with_backend(Behaviour::Fail, 0);
    let (mut s, _) = blue_document();
    select_hole_with_soft_edge(&mut s);
    let before = s.active().expect("document").doc.clone();

    let err = s.execute("ai.generativeFill", json!({})).expect_err("fails").to_string();

    assert!(err.contains("ran out of memory"), "{err}");
    assert!(Arc::ptr_eq(&before, &s.active().expect("document").doc));
}

#[test]
fn cancelling_the_job_stops_the_backend_and_leaves_the_document() {
    let (tx, rx): (Sender<&'static str>, Receiver<&'static str>) = channel();
    let (_, _turn) = with_backend(Behaviour::UntilCancelled(tx), 0);
    let (mut s, _) = blue_document();
    select_hole_with_soft_edge(&mut s);
    let before = s.active().expect("document").doc.clone();

    let Started::Job(job) = s.start("ai.generativeFill", json!({})).expect("start") else {
        panic!("runs in the background");
    };
    let wait = Duration::from_secs(20);
    assert_eq!(rx.recv_timeout(wait), Ok("started"));
    assert!(s.cancel_job(job));
    assert_eq!(rx.recv_timeout(wait), Ok("cancelled"));
    s.poll_jobs();
    assert!(Arc::ptr_eq(&before, &s.active().expect("document").doc));
}

/// 16-bit and CMYK documents: the result layer takes the document's own format, and what the
/// backend hands back shows through. The colour a round trip costs is printed (`--nocapture`).
#[test]
fn other_colour_modes_keep_their_format_and_show_the_result() {
    let skin = [0.8, 0.5, 0.3, 1.0];
    for (mode, depth) in [(ColorMode::Rgb, SampleType::U16), (ColorMode::Cmyk, SampleType::U8)] {
        let (_, _turn) = with_backend(Behaviour::Echo, 0);
        let (mut s, source) = document(200, 200, mode, depth, skin);
        select_hole_with_soft_edge(&mut s);
        let before = shown(&s, 100, 100);
        s.execute("ai.generativeFill", json!({})).expect("echo");
        let after = shown(&s, 100, 100);
        eprintln!("{mode:?}/{depth:?}: shown before {before:?}, after the backend returned the picture unchanged {after:?}");
        for c in 0..4 {
            assert!(before[c].abs_diff(after[c]) <= 1, "{mode:?}/{depth:?}: channel {c} moved from {before:?} to {after:?}");
        }

        photocraft_engine_ai::set_backend(Fake::new(Behaviour::Red));
        s.execute("edit.undo", json!({})).expect("undo");
        let out = s.execute("ai.generativeFill", json!({})).expect("red");
        let (_, result) = new_layer(&s, &out);
        let source_format = s.active().expect("document").doc.layer(source).and_then(Layer::surface).expect("source").format();
        assert_eq!(result.format(), PixelFormat { alpha: true, ..source_format }, "{mode:?}/{depth:?}");
        let red = shown(&s, 100, 100);
        eprintln!("{mode:?}/{depth:?}: shown after a red result {red:?}");
        assert!(red[0] > 150 && red[1] < 90 && red[2] < 90, "{mode:?}/{depth:?}: red shows as {red:?}");
        assert_eq!(shown(&s, 60, 100), before, "outside the selection nothing moves");
    }
}

/// The mask is shrunk by the largest value of each cell: a line one pixel thick across 3000
/// pixels (scaled to 768) must still be there in every column, or the model would leave it.
/// With `expand` 5 the line falls between two samples of a bilinear shrink, which would drop it.
#[test]
fn a_one_pixel_mask_line_survives_shrinking_a_3000_pixel_area() {
    let (fake, _turn) = with_backend(Behaviour::Red, 768);
    let (mut s, _) = document(3000, 200, ColorMode::Rgb, SampleType::U8, [0.0, 0.0, 1.0, 1.0]);
    select(&mut s, &[(Rect::new(0, 100, 3000, 101), 1.0)]);

    s.execute("ai.generativeFill", json!({"expand": 5})).expect("fill");

    let received = fake.received.lock().expect("received");
    let [sent] = &received[..] else { panic!("one call, got {}", received.len()) };
    assert_eq!(sent.width, 768, "scaled to the work size");
    let columns = sent.width as usize;
    for x in 0..columns {
        let white = sent.mask.iter().skip(x).step_by(columns).filter(|v| **v == 255).count();
        assert_eq!(white, 1, "column {x} keeps the line");
    }
    assert_eq!(shown(&s, 1500, 100), RED, "the line at full size is filled");
    assert_eq!(shown(&s, 1500, 60), BLUE);
}

/// The picture is shrunk by the mean of each cell. Columns of white, black, black repeat every
/// three pixels and the area is shrunk by exactly three, so every cell must come out a third white.
/// Picking one pixel per cell would give pure white or black.
#[test]
fn the_picture_is_averaged_not_sampled_when_shrunk() {
    let (fake, _turn) = with_backend(Behaviour::Red, 66);
    let (mut s, _) = document(198, 198, ColorMode::Rgb, SampleType::U8, [0.0, 0.0, 0.0, 1.0]);
    s.edit("Stripes", |doc, active| {
        let id = active.expect("layer");
        let surface = doc.layer_mut(id).and_then(Layer::surface_mut).expect("pixels");
        for x in (0..198).step_by(3) {
            fill(surface, Rect::new(x, 0, x + 1, 198), &[1.0, 1.0, 1.0, 1.0]);
        }
        Ok(())
    })
    .expect("stripes");
    select(&mut s, &[(HOLE, 1.0)]);

    s.execute("ai.generativeFill", json!({})).expect("fill");

    let received = fake.received.lock().expect("received");
    let [sent] = &received[..] else { panic!("one call, got {}", received.len()) };
    assert_eq!((sent.width, sent.height), (66, 66));
    assert!(sent.rgb.iter().all(|v| (84..=86).contains(v)), "a third of 255 everywhere");
}
