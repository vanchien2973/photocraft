//! `ai.upscale` against a fake backend that enlarges by repeating pixels.

use super::*;

/// A 200 x 200 document, blue on the left half and red on the right.
fn two_colour_document() -> Session {
    let (mut s, id) = blue_document();
    s.edit("Right half", |doc, _| {
        let surface = doc.layer_mut(id).and_then(Layer::surface_mut).expect("pixels");
        fill(surface, Rect::new(100, 0, 200, 200), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .expect("paint");
    s
}

fn documents(s: &Session) -> usize {
    s.documents().len()
}

fn size_of(s: &Session) -> (u32, u32) {
    let doc = &s.active().expect("document").doc;
    (doc.size.width, doc.size.height)
}

#[test]
fn opens_the_enlarged_picture_as_a_new_document_and_leaves_the_source_alone() {
    let (fake, _turn) = with_backend(Behaviour::Nearest(2), 0);
    let mut s = two_colour_document();
    let source = s.active().expect("document").doc.clone();

    let out = s.execute("ai.upscale", json!({})).expect("upscale");

    assert_eq!(documents(&s), 2);
    assert_eq!(s.active_index(), Some(1), "the new document is the open one");
    assert_eq!(size_of(&s), (400, 400));
    let created = s.active().expect("document");
    assert_eq!(created.doc.name, "Test @2x");
    assert_eq!(created.doc.mode, ColorMode::Rgb);
    assert_eq!(created.doc.layers.len(), 1);
    assert_eq!(created.saved_revision, 0, "never saved");
    assert_eq!(out, json!({"document": 1, "name": "Test @2x", "width": 400, "height": 400, "scale": 2, "model": "RealESRGAN_x2plus.pth"}));
    assert_eq!(*fake.models.lock().expect("models"), ["RealESRGAN_x2plus.pth"]);
    assert_eq!(shown(&s, 100, 200), BLUE);
    assert_eq!(shown(&s, 300, 200), RED);
    assert!(Arc::ptr_eq(&source, &s.documents()[0].doc), "the source document is the one it was");
}

#[test]
fn scale_four_uses_the_four_times_model() {
    let (fake, _turn) = with_backend(Behaviour::Nearest(4), 0);
    let mut s = two_colour_document();

    let out = s.execute("ai.upscale", json!({"scale": 4})).expect("upscale");

    assert_eq!(size_of(&s), (800, 800));
    assert_eq!(out["model"], "RealESRGAN_x4plus.pth");
    assert_eq!(*fake.models.lock().expect("models"), ["RealESRGAN_x4plus.pth"]);
}

#[test]
fn a_selection_enlarges_only_its_bounds_unless_the_whole_document_is_asked_for() {
    let (fake, _turn) = with_backend(Behaviour::Nearest(2), 0);
    let mut s = two_colour_document();
    select(&mut s, &[(Rect::new(90, 20, 130, 60), 1.0)]);

    s.execute("ai.upscale", json!({})).expect("auto");
    assert_eq!(size_of(&s), (80, 80), "auto: the selection's bounds, twice");
    assert_eq!(shown(&s, 10, 40), BLUE, "the left part of the area is blue");
    assert_eq!(shown(&s, 70, 40), RED, "the right part is red");
    s.execute("file.close", json!({})).expect("close");

    s.execute("ai.upscale", json!({"area": "document"})).expect("document");
    assert_eq!(size_of(&s), (400, 400));
    s.execute("file.close", json!({})).expect("close");

    let sent: Vec<_> = fake.received.lock().expect("received").iter().map(|r| (r.width, r.height)).collect();
    assert_eq!(sent, [(40, 40), (200, 200)]);

    let (mut empty, _) = (two_colour_document(), ());
    let err = empty.execute("ai.upscale", json!({"area": "selection"})).expect_err("no selection").to_string();
    assert!(err.contains("selection"), "{err}");
}

#[test]
fn an_area_over_the_limit_is_refused_with_its_size_and_a_hint_and_the_backend_is_not_asked() {
    // 200 x 200 is 0.04 MP.
    let (fake, _turn) = with_settings(Behaviour::Nearest(2), "upscale_max_megapixels_2x = 0.03\nupscale_max_megapixels_4x = 0.01\n");
    let mut s = two_colour_document();

    let err = s.execute("ai.upscale", json!({})).expect_err("over the 2x limit").to_string();
    assert!(err.contains("0.04 MP") && err.contains("0.03 MP") && err.contains("selection"), "{err}");
    let err = s.execute("ai.upscale", json!({"scale": 4})).expect_err("over the 4x limit").to_string();
    assert!(err.contains("0.04 MP") && err.contains("0.01 MP") && err.contains("4x"), "{err}");

    select(&mut s, &[(Rect::new(0, 0, 50, 50), 1.0)]);
    s.execute("ai.upscale", json!({})).expect("a small selection fits");

    assert_eq!(fake.received.lock().expect("received").len(), 1, "only the last call reached the backend");
    assert_eq!(documents(&s), 2, "the refused calls opened nothing");
}

#[test]
fn a_four_times_area_that_fits_two_times_is_told_to_use_scale_two() {
    let (_, _turn) = with_settings(Behaviour::Nearest(2), "upscale_max_megapixels_2x = 0.5\nupscale_max_megapixels_4x = 0.01\n");
    let mut s = two_colour_document();
    let err = s.execute("ai.upscale", json!({"scale": 4})).expect_err("over the 4x limit").to_string();
    assert!(err.contains("scale 2"), "{err}");
}

#[test]
fn a_picture_of_the_wrong_size_is_an_error_and_no_document_is_opened() {
    // The backend hands the picture back as it came: a 1x "upscale".
    let (_, _turn) = with_backend(Behaviour::Echo, 0);
    let mut s = two_colour_document();

    let err = s.execute("ai.upscale", json!({})).expect_err("wrong size").to_string();

    assert!(err.contains("200 x 200") && err.contains("400 x 400"), "{err}");
    assert_eq!(documents(&s), 1);
}

#[test]
fn a_model_made_for_another_scale_is_named_with_both_scales() {
    let (_, _turn) = with_backend(Behaviour::Nearest(4), 0);
    let mut s = two_colour_document();

    let err = s.execute("ai.upscale", json!({"scale": 2})).expect_err("a 4x model for 2x").to_string();

    assert!(err.contains("RealESRGAN_x2plus.pth") && err.contains("a 4x picture") && err.contains("configured for 2x"), "{err}");
    assert_eq!(documents(&s), 1);
}

#[test]
fn a_backend_error_is_reported_and_no_document_is_opened() {
    let (_, _turn) = with_backend(Behaviour::Fail, 0);
    let mut s = two_colour_document();
    let err = s.execute("ai.upscale", json!({})).expect_err("fails").to_string();
    assert!(err.contains("ran out of memory"), "{err}");
    assert_eq!(documents(&s), 1);
}

#[test]
fn cancelling_the_job_opens_no_document() {
    let (tx, rx): (Sender<&'static str>, Receiver<&'static str>) = channel();
    let (_, _turn) = with_backend(Behaviour::UntilCancelled(tx), 0);
    let mut s = two_colour_document();

    let Started::Job(job) = s.start("ai.upscale", json!({})).expect("start") else {
        panic!("runs in the background");
    };
    let wait = Duration::from_secs(20);
    assert_eq!(rx.recv_timeout(wait), Ok("started"));
    assert!(s.cancel_job(job));
    assert_eq!(rx.recv_timeout(wait), Ok("cancelled"));
    s.poll_jobs();

    assert_eq!(documents(&s), 1, "no new document");
    assert_eq!(s.active_index(), Some(0));
}

/// A CMYK document comes out as an RGB one that shows the colour the CMYK one showed.
#[test]
fn a_cmyk_document_gives_an_rgb_one_of_the_same_colour() {
    let (_, _turn) = with_backend(Behaviour::Nearest(2), 0);
    let (mut s, _) = document(200, 200, ColorMode::Cmyk, SampleType::U8, [0.8, 0.5, 0.3, 1.0]);
    let before = shown(&s, 100, 100);

    s.execute("ai.upscale", json!({})).expect("upscale");

    let after = shown(&s, 200, 200);
    eprintln!("CMYK shown {before:?}, the RGB document shows {after:?}");
    assert_eq!(s.active().expect("document").doc.mode, ColorMode::Rgb);
    for c in 0..4 {
        assert!(before[c].abs_diff(after[c]) <= 1, "channel {c}: {before:?} became {after:?}");
    }
}
