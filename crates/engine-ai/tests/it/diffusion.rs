//! `ai.generativeFill` with the diffusion engine, against a fake backend.

use photocraft_ai::config::ComfyConfig;

use super::*;

fn inpaints(fake: &Fake) -> Vec<InpaintParams> {
    fake.inpaints.lock().expect("inpaints").clone()
}

/// A `width` x `height` blue document with `hole` selected.
fn blue_with_hole(width: u32, height: u32, hole: Rect) -> Session {
    let (mut s, _) = document(width, height, ColorMode::Rgb, SampleType::U8, [0.0, 0.0, 1.0, 1.0]);
    select(&mut s, &[(hole, 1.0)]);
    s
}

#[test]
fn a_prompt_picks_diffusion_and_no_prompt_picks_lama() {
    let (fake, _turn) = with_settings(Behaviour::Red, "inpaint_checkpoint = \"mine.ckpt\"\n");
    let mut s = blue_with_hole(200, 200, HOLE);
    let mut run = |params: serde_json::Value| {
        let out = s.execute("ai.generativeFill", params).expect("fill");
        s.execute("edit.undo", json!({})).expect("undo");
        out
    };

    for params in [json!({}), json!({"prompt": "  "}), json!({"engine": "lama"})] {
        let out = run(params.clone());
        assert_eq!(out["engine"], "lama", "{params}");
        assert!(out["layers"][0].get("seed").is_none(), "LaMa has no seed: {out}");
    }
    assert!(inpaints(&fake).is_empty());

    let out = run(json!({"prompt": "a red door", "seed": 5}));
    assert_eq!((&out["engine"], &out["layers"][0]["seed"]), (&json!("diffusion"), &json!(5)));
    run(json!({"prompt": "a red door", "negative": "people"}));
    run(json!({"engine": "diffusion"}));

    let sent = inpaints(&fake);
    let defaults = ComfyConfig::default().inpaint_negative;
    let asked: Vec<_> = sent.iter().map(|p| (p.checkpoint.as_str(), p.prompt.as_str(), p.negative.as_str())).collect();
    assert_eq!(asked, [("mine.ckpt", "a red door", defaults.as_str()), ("mine.ckpt", "a red door", "people"), ("mine.ckpt", "", defaults.as_str())]);
    assert_eq!(sent[0].seed, 5);
    assert_ne!(sent[1].seed, sent[2].seed, "a seed nobody gave is a new one each time");
}

/// The model works on cells of 8 x 8 pixels at the size it was trained for, so small areas are
/// enlarged to it and large ones shrunk.
#[test]
fn small_and_large_areas_are_sent_at_the_work_size_in_multiples_of_eight() {
    for (width, height) in [(100, 61), (2000, 1301)] {
        let (fake, _turn) = with_backend(Behaviour::Red, 0);
        let mut s = blue_with_hole(width, height, Rect::new(20, 20, width as i32 - 20, height as i32 - 20));

        s.execute("ai.generativeFill", json!({"prompt": "a door"})).expect("fill");

        let received = fake.received.lock().expect("received");
        let [sent] = &received[..] else { panic!("one call, got {}", received.len()) };
        assert_eq!(sent.width.max(sent.height), 512, "{width} x {height}");
        assert!(sent.width % 8 == 0 && sent.height % 8 == 0, "{width} x {height} sent as {} x {}", sent.width, sent.height);
        let expected = f64::from(height) / f64::from(width) * 512.0;
        assert!((f64::from(sent.height) - expected).abs() <= 4.0, "{width} x {height} keeps its shape: {} x {}", sent.width, sent.height);
        assert!(sent.rgb.chunks(3).all(|p| p == [0, 0, 255]), "no cell is left empty by the scaling");
        assert_eq!(sent.mask.len(), sent.width as usize * sent.height as usize);
        assert!(sent.mask.contains(&255) && sent.mask.contains(&0) && sent.mask.iter().all(|v| *v == 0 || *v == 255));
    }
}

/// The fake draws a red square at the centre of the mask it got; in the new layer it must be at the
/// centre of the selection, to within one pixel of the picture that was sent.
#[test]
fn the_result_lands_where_the_selection_is() {
    for (size, hole) in [((100, 61), Rect::new(15, 10, 55, 40)), ((2000, 1301), Rect::new(301, 205, 1101, 705))] {
        let (fake, _turn) = with_backend(Behaviour::CentreSquare, 0);
        let mut s = blue_with_hole(size.0, size.1, hole);

        let out = s.execute("ai.generativeFill", json!({"prompt": "a red square"})).expect("fill");

        let (_, layer) = new_layer(&s, &out);
        let canvas = Rect::new(0, 0, size.0 as i32, size.1 as i32);
        let mut px = vec![[0u8; 4]; size.0 as usize * size.1 as usize];
        layer.read_rgba8_into(canvas, &mut px);
        let red: Vec<(f64, f64)> = px
            .iter()
            .enumerate()
            .filter(|(_, p)| p[3] > 0 && p[0] > 127)
            .map(|(i, _)| ((i % size.0 as usize) as f64 + 0.5, (i / size.0 as usize) as f64 + 0.5))
            .collect();
        assert!(!red.is_empty(), "{size:?}: the square is in the layer");
        let n = red.len() as f64;
        let centre = (red.iter().map(|p| p.0).sum::<f64>() / n, red.iter().map(|p| p.1).sum::<f64>() / n);
        let wanted = (f64::from(hole.x0 + hole.x1) / 2.0, f64::from(hole.y0 + hole.y1) / 2.0);
        // The area is at most as wide as the picture, so this is no smaller than one sent pixel.
        let sent = fake.received.lock().expect("received")[0].width;
        let tolerance = (f64::from(size.0) / f64::from(sent)).max(1.0);
        eprintln!("{size:?}: square at {centre:?}, selection centre {wanted:?}, tolerance {tolerance:.2}");
        assert!((centre.0 - wanted.0).abs() <= tolerance && (centre.1 - wanted.1).abs() <= tolerance, "{size:?}: {centre:?} is not at {wanted:?}");
        assert_eq!(pixel(&layer, hole.x0 - 1, hole.y0 + 5)[3], 0, "nothing outside the selection");
    }
}

#[test]
fn several_variants_are_one_group_with_the_first_shown_and_one_undo_removes_them() {
    let (fake, _turn) = with_backend(Behaviour::Red, 0);
    let mut s = blue_with_hole(200, 200, HOLE);
    let before = layer_count(&s);

    let out = s.execute("ai.generativeFill", json!({"prompt": "a door", "variants": 3, "seed": 7})).expect("fill");

    assert_eq!(inpaints(&fake).iter().map(|p| p.seed).collect::<Vec<_>>(), [7, 8, 9]);
    let ids: Vec<LayerId> = out["layers"].as_array().expect("layers").iter().map(|l| LayerId(l["id"].as_u64().expect("id"))).collect();
    let seeds: Vec<_> = out["layers"].as_array().expect("layers").iter().map(|l| l["seed"].as_u64()).collect();
    assert_eq!(seeds, [Some(7), Some(8), Some(9)]);
    assert_eq!(out["picked"], out["layers"][0]["id"]);
    {
        let state = s.active().expect("document");
        assert_eq!(layer_count(&s), before + 1, "one new top-level row");
        let group = state.doc.layers.last().expect("group");
        assert_eq!(group.name, "Generative Fill");
        let children = group.children().expect("a group");
        // Bottom to top, so the first variant comes last.
        let rows: Vec<_> = children.iter().rev().map(|l| (l.id, l.name.as_str(), l.visible)).collect();
        assert_eq!(rows, [(ids[0], "Fill #1 (seed 7)", true), (ids[1], "Fill #2 (seed 8)", false), (ids[2], "Fill #3 (seed 9)", false)]);
        assert_eq!(state.active_layer, Some(ids[0]));
    }
    assert_eq!(shown(&s, 100, 100), RED);

    s.execute("edit.undo", json!({})).expect("undo");
    assert_eq!(layer_count(&s), before, "one undo removes the group");
    assert_eq!(shown(&s, 100, 100), BLUE);
}

#[test]
fn cancelling_during_the_second_variant_leaves_the_document_as_it_was() {
    let (tx, rx): (Sender<&'static str>, Receiver<&'static str>) = channel();
    let (fake, _turn) = with_backend(Behaviour::SecondUntilCancelled(tx), 0);
    let mut s = blue_with_hole(200, 200, HOLE);
    let before = s.active().expect("document").doc.clone();

    let Started::Job(job) = s.start("ai.generativeFill", json!({"prompt": "a door", "variants": 3})).expect("start") else {
        panic!("runs in the background");
    };
    let wait = Duration::from_secs(20);
    assert_eq!(rx.recv_timeout(wait), Ok("started"));
    assert!(s.cancel_job(job));
    assert_eq!(rx.recv_timeout(wait), Ok("cancelled"));
    s.poll_jobs();

    assert!(Arc::ptr_eq(&before, &s.active().expect("document").doc), "the finished first variant is dropped too");
    assert_eq!(inpaints(&fake).len(), 2, "the third variant is never asked for");
}

#[test]
fn what_an_engine_cannot_do_is_refused_before_the_backend_is_asked() {
    let (fake, _turn) = with_backend(Behaviour::Red, 0);
    let mut s = blue_with_hole(200, 200, HOLE);
    for (params, names) in [
        (json!({"engine": "lama", "variants": 2}), "variants"),
        (json!({"variants": 2}), "prompt"),
        (json!({"engine": "lama", "prompt": "a door"}), "prompt"),
        (json!({"prompt": "a door", "variants": 5}), "variants"),
        (json!({"prompt": "a door", "variants": 0}), "variants"),
        (json!({"prompt": "a door", "seed": -1}), "seed"),
        (json!({"prompt": "a door", "seed": u64::MAX, "variants": 2}), "seed"),
        (json!({"prompt": 3}), "prompt"),
    ] {
        let err = s.execute("ai.generativeFill", params.clone()).expect_err("refused").to_string();
        assert!(err.contains(names), "{params}: {err}");
    }
    assert!(fake.received.lock().expect("received").is_empty());
}
