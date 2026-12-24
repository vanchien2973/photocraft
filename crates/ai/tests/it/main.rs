//! Integration tests for `photocraft-ai`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use photocraft_ai::comfy::ImageRef;
use photocraft_ai::comfy::workflow::{Var, fill};
use photocraft_ai::{AiBackend, AiConfig, AiError, ComfyClient, InpaintParams};

/// Serve one canned HTTP response on a loopback port; returns the endpoint.
fn serve_once(response: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let _ = s.write_all(response.as_bytes());
        }
    });
    format!("http://127.0.0.1:{port}")
}

fn client(endpoint: String) -> ComfyClient {
    let mut cfg = AiConfig::default();
    cfg.comfy.endpoint = endpoint;
    cfg.comfy.timeout_secs = 5;
    ComfyClient::new(&cfg).expect("client")
}

#[test]
fn health_ok_when_server_answers() {
    let c = client(serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"));
    assert!(c.health().is_ok());
}

#[test]
fn health_reports_http_error_status() {
    let c = client(serve_once("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"));
    assert!(matches!(c.health(), Err(AiError::Status { status: 500, .. })));
}

#[test]
fn health_reports_unreachable_when_nothing_listens() {
    let port = TcpListener::bind("127.0.0.1:0").expect("bind").local_addr().expect("addr").port();
    let c = client(format!("http://127.0.0.1:{port}"));
    assert!(matches!(c.health(), Err(AiError::Unreachable { .. })));
}

#[test]
fn config_rejects_non_loopback_endpoint() {
    let err = AiConfig::from_toml("[comfy]\nendpoint = \"http://example.com:8188\"\n");
    assert!(matches!(err, Err(AiError::Config(_))));
    assert!(AiConfig::from_toml("[comfy]\nendpoint = \"http://localhost:9000\"\n").is_ok());
}

#[test]
fn config_missing_keys_take_defaults() {
    let cfg = AiConfig::from_toml("[comfy]\ntimeout_secs = 5\n").expect("parse");
    assert_eq!(cfg.comfy.timeout_secs, 5);
    assert_eq!(cfg.comfy.endpoint, AiConfig::default().comfy.endpoint);
}

fn sample() -> serde_json::Value {
    serde_json::json!({
        "1": {"inputs": {"image": "{{IMAGE}}"}},
        "2": {"inputs": {"mask": "{{MASK}}", "seed": "{{SEED}}", "text": "a photo of {{PROMPT}}, sharp"}},
        "3": {"inputs": {"scale": "{{SCALE}}", "link": ["2", 0]}}
    })
}

fn all_vars() -> Vec<(&'static str, Var)> {
    vec![
        ("IMAGE", Var::Text("in.png".into())),
        ("MASK", Var::Text("mask.png".into())),
        ("PROMPT", Var::Text("a cat".into())),
        ("SEED", Var::Int(42)),
        ("SCALE", Var::Int(2)),
    ]
}

#[test]
fn workflow_fill_leaves_no_placeholder_and_numbers_are_numbers() {
    let out = fill(&sample(), &all_vars()).expect("fill");
    assert!(!out.to_string().contains("{{"));
    assert!(out["2"]["inputs"]["seed"].is_u64());
    assert!(out["3"]["inputs"]["scale"].is_u64());
    assert_eq!(out["2"]["inputs"]["text"], "a photo of a cat, sharp");
}

#[test]
fn workflow_fill_rejects_unused_variable() {
    let mut vars = all_vars();
    vars.push(("NEGATIVE", Var::Text("blur".into())));
    assert!(matches!(fill(&sample(), &vars), Err(AiError::Workflow(_))));
}

#[test]
fn workflow_fill_rejects_unfilled_placeholder() {
    let vars: Vec<_> = all_vars().into_iter().filter(|(n, _)| *n != "MASK").collect();
    assert!(matches!(fill(&sample(), &vars), Err(AiError::Workflow(_))));
}

#[test]
fn workflow_fill_does_not_modify_its_input() {
    let wf = sample();
    let _ = fill(&wf, &all_vars()).expect("fill");
    assert_eq!(wf, sample());
}

/// A prompt is free text: braces in it are not placeholders.
#[test]
fn workflow_fill_leaves_braces_in_a_value_alone() {
    let mut vars = all_vars();
    vars[2] = ("PROMPT", Var::Text("{{MASK}} {{cat|dog}".into()));
    let out = fill(&sample(), &vars).expect("fill");
    assert_eq!(out["2"]["inputs"]["text"], "a photo of {{MASK}} {{cat|dog}, sharp");
}

#[test]
fn config_rejects_userinfo_trick() {
    for endpoint in ["http://127.0.0.1:80@example.com", "http://localhost@example.com:8188", "http://user@127.0.0.1:8188"] {
        let err = AiConfig::from_toml(&format!("[comfy]\nendpoint = \"{endpoint}\"\n"));
        assert!(matches!(err, Err(AiError::Config(_))), "{endpoint}: {err:?}");
    }
}

#[test]
fn config_allows_remote_endpoint_only_when_asked() {
    let remote = "[comfy]\nendpoint = \"http://192.168.1.20:8188\"\n";
    assert!(matches!(AiConfig::from_toml(remote), Err(AiError::Config(_))));
    assert!(AiConfig::from_toml(&format!("{remote}allow_remote = true\n")).is_ok());
    let trick = "[comfy]\nendpoint = \"http://127.0.0.1@example.com\"\nallow_remote = true\n";
    assert!(matches!(AiConfig::from_toml(trick), Err(AiError::Config(_))));
}

#[test]
fn config_reads_the_workflow_and_size_keys() {
    let cfg = AiConfig::from_toml("[comfy]\nremove_workflow = \"r.json\"\nmax_work_side = 512\n").expect("parse");
    assert_eq!(cfg.comfy.remove_workflow.as_deref(), Some("r.json"));
    assert_eq!(cfg.comfy.max_work_side, 512);
    assert!(!cfg.comfy.allow_remote);
}

#[test]
fn config_reads_the_upscale_keys_and_checks_the_limits() {
    let cfg = AiConfig::from_toml(
        "[comfy]\nupscale_model_2x = \"a.pth\"\nupscale_model_4x = \"b.pth\"\nupscale_timeout_secs = 60\n\
         upscale_max_megapixels_2x = 3.5\nupscale_max_megapixels_4x = 0.5\nupscale_workflow = \"u.json\"\n",
    )
    .expect("parse");
    let c = &cfg.comfy;
    assert_eq!((c.upscale_model_2x.as_str(), c.upscale_model_4x.as_str(), c.upscale_timeout_secs), ("a.pth", "b.pth", 60));
    assert_eq!((c.upscale_max_megapixels_2x, c.upscale_max_megapixels_4x), (3.5, 0.5));
    assert_eq!(c.upscale_workflow.as_deref(), Some("u.json"));
    let d = AiConfig::default().comfy;
    assert!(d.upscale_workflow.is_none() && d.inpaint_workflow.is_none(), "built-in unless named");
    assert!(d.upscale_timeout_secs > d.timeout_secs, "an upscale gets longer than the other calls");
    for bad in ["0", "-1.0", "nan"] {
        let err = AiConfig::from_toml(&format!("[comfy]\nupscale_max_megapixels_4x = {bad}\n"));
        assert!(matches!(err, Err(AiError::Config(_))), "{bad}: {err:?}");
    }
    let old = AiConfig::from_toml("[comfy]\nupscale_model = \"x.pth\"\n");
    assert!(matches!(old, Err(AiError::Config(_))), "the single-model key is gone");
}

#[test]
fn config_reads_the_inpaint_keys_and_checks_the_size() {
    let cfg = AiConfig::from_toml(
        "[comfy]\ninpaint_workflow = \"i.json\"\ninpaint_checkpoint = \"c.safetensors\"\ninpaint_negative = \"\"\ninpaint_work_side = 768\n",
    )
    .expect("parse")
    .comfy;
    assert_eq!((cfg.inpaint_workflow.as_deref(), cfg.inpaint_checkpoint.as_str()), (Some("i.json"), "c.safetensors"));
    assert_eq!((cfg.inpaint_negative.as_str(), cfg.inpaint_work_side), ("", 768));
    for bad in ["0", "63", "4096"] {
        let err = AiConfig::from_toml(&format!("[comfy]\ninpaint_work_side = {bad}\n"));
        assert!(matches!(err, Err(AiError::Config(_))), "{bad}: {err:?}");
    }
}

#[test]
fn upscale_workflow_takes_image_and_model() {
    let wf = serde_json::from_str(include_str!("../../workflows/upscale_api.json")).expect("json");
    let vars = [("IMAGE", Var::Text("in.png".into())), ("UPSCALE_MODEL", Var::Text("m.pth".into()))];
    let out = fill(&wf, &vars).expect("fill");
    assert!(!out.to_string().contains("{{"));
}

#[test]
fn remove_lama_workflow_takes_image_and_mask() {
    let wf = serde_json::from_str(include_str!("../../workflows/remove_lama_api.json")).expect("json");
    let vars = [("IMAGE", Var::Text("in.png".into())), ("MASK", Var::Text("mask.png".into()))];
    let out = fill(&wf, &vars).expect("fill");
    assert!(!out.to_string().contains("{{"));
}

/// One request the fake ComfyUI received.
struct Seen {
    line: String,
    body: Vec<u8>,
}

impl Seen {
    fn contains(&self, needle: &[u8]) -> bool {
        self.body.windows(needle.len()).any(|w| w == needle)
    }
}

fn read_request(s: &mut TcpStream) -> Option<Seen> {
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    let head_end = loop {
        let n = s.read(&mut buf).ok().filter(|n| *n > 0)?;
        data.extend_from_slice(&buf[..n]);
        if let Some(i) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&data[..head_end]).to_ascii_lowercase();
    let len: usize = head.lines().find_map(|l| l.strip_prefix("content-length:")?.trim().parse().ok()).unwrap_or(0);
    while data.len() < head_end + len {
        let n = s.read(&mut buf).ok().filter(|n| *n > 0)?;
        data.extend_from_slice(&buf[..n]);
    }
    let line = String::from_utf8_lossy(&data[..head_end]).lines().next()?.to_string();
    Some(Seen { line, body: data[head_end..].to_vec() })
}

/// What the fake answers: `history` in turn, repeating the last one.
struct Script {
    prompt: (u16, &'static str),
    history: Vec<&'static str>,
}

const QUEUED: (u16, &str) = (200, r#"{"prompt_id":"job-1","number":1}"#);
const DONE: &str = r#"{"job-1":{"outputs":{"76":{"images":[{"filename":"out 1.png","subfolder":"","type":"temp"}]}},"status":{"status_str":"success","completed":true,"messages":[]}}}"#;
const RESULT: &[u8] = b"\x89PNG-fake-result";

/// Serve upload, prompt, history and view by path on a loopback port.
fn fake_comfy(script: Script) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    std::thread::spawn(move || {
        let (mut uploads, mut polls) = (0, 0);
        for mut s in listener.incoming().flatten() {
            let Some(req) = read_request(&mut s) else { continue };
            let (status, body) = if req.line.starts_with("POST /upload/image ") {
                uploads += 1;
                (200, format!(r#"{{"name":"stored-{uploads}.png","subfolder":"photocraft","type":"input"}}"#).into_bytes())
            } else if req.line.starts_with("POST /prompt ") {
                (script.prompt.0, script.prompt.1.as_bytes().to_vec())
            } else if req.line.starts_with("GET /history/job-1 ") {
                let body = script.history[polls.min(script.history.len() - 1)];
                polls += 1;
                (200, body.as_bytes().to_vec())
            } else if req.line.starts_with("GET /view?filename=out%201.png&subfolder=&type=temp ") {
                (200, RESULT.to_vec())
            } else {
                (404, Vec::new())
            };
            log.lock().expect("lock").push(req);
            let head = format!("HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(head.as_bytes()).and_then(|()| s.write_all(&body));
        }
    });
    (format!("http://127.0.0.1:{port}"), seen)
}

fn soon() -> Instant {
    Instant::now() + Duration::from_secs(5)
}

#[test]
fn upload_sends_multipart_into_the_photocraft_subfolder_with_overwrite() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    client(endpoint).upload(b"PIXELS", "image.png", soon()).expect("upload");
    let seen = seen.lock().expect("lock");
    assert!(seen[0].contains(b"name=\"image\"; filename=\"image.png\""));
    assert!(seen[0].contains(b"PIXELS"));
    assert!(seen[0].contains(b"name=\"overwrite\"\r\n\r\ntrue\r\n"));
    assert!(seen[0].contains(b"name=\"subfolder\"\r\n\r\nphotocraft\r\n"));
}

#[test]
fn wait_polls_until_the_job_is_done_then_download_fetches_it() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}", DONE] });
    let c = client(endpoint);
    let images = c.wait("job-1", soon(), &|| false).expect("wait");
    assert_eq!(images, [ImageRef { filename: "out 1.png".into(), subfolder: String::new(), kind: "temp".into() }]);
    assert_eq!(c.download(&images[0]).expect("download"), RESULT);
    assert_eq!(seen.lock().expect("lock").iter().filter(|r| r.line.starts_with("GET /history/")).count(), 2);
}

#[test]
fn queue_reports_node_errors_from_a_400() {
    let reply = r#"{"error":{"message":"Prompt outputs failed validation"},"node_errors":{"73":{"errors":[{"details":"big-lama.pt not in list"}]}}}"#;
    let (endpoint, _) = fake_comfy(Script { prompt: (400, reply), history: vec!["{}"] });
    let err = client(endpoint).queue(&serde_json::json!({}), soon()).expect_err("rejected");
    assert!(matches!(&err, AiError::Rejected(m) if m.contains("big-lama.pt not in list")), "{err:?}");
}

#[test]
fn wait_reports_the_messages_of_a_failed_job() {
    let failed = r#"{"job-1":{"outputs":{},"status":{"status_str":"error","completed":false,"messages":[["execution_start",{}],["execution_error",{"node_type":"INPAINT_InpaintWithModel","exception_message":"out of memory"}]]}}}"#;
    let (endpoint, _) = fake_comfy(Script { prompt: QUEUED, history: vec![failed] });
    let err = client(endpoint).wait("job-1", soon(), &|| false).expect_err("failed");
    assert!(matches!(&err, AiError::Failed(m) if m.contains("out of memory")), "{err:?}");
}

#[test]
fn wait_gives_up_at_the_deadline() {
    let (endpoint, _) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let err = client(endpoint).wait("job-1", Instant::now() + Duration::from_millis(700), &|| false).expect_err("deadline");
    assert!(matches!(err, AiError::Timeout { .. }), "{err:?}");
}

#[test]
fn remove_object_runs_upload_prompt_history_and_view() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}", DONE] });
    assert_eq!(client(endpoint).remove_object(b"IMAGE-BYTES", b"MASK-BYTES", &|| false).expect("remove"), RESULT);

    let seen = seen.lock().expect("lock");
    let routes: Vec<_> = seen.iter().map(|r| r.line.split(['?', ' ']).nth(1).unwrap_or("")).collect();
    assert_eq!(routes, ["/upload/image", "/upload/image", "/prompt", "/history/job-1", "/history/job-1", "/view"]);
    assert!(seen[0].contains(b"filename=\"image.png\"") && seen[0].contains(b"IMAGE-BYTES"));
    assert!(seen[1].contains(b"filename=\"mask.png\"") && seen[1].contains(b"MASK-BYTES"));
    let prompt: serde_json::Value = serde_json::from_slice(&seen[2].body).expect("json");
    assert_eq!(prompt["prompt"]["72"]["inputs"]["image"], "photocraft/stored-1.png");
    assert_eq!(prompt["prompt"]["75"]["inputs"]["image"], "photocraft/stored-2.png");
    assert!(!prompt.to_string().contains("{{"));
}

#[test]
fn remove_object_stops_at_the_configured_timeout() {
    let (endpoint, _) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let mut cfg = AiConfig::default();
    cfg.comfy.endpoint = endpoint;
    cfg.comfy.timeout_secs = 1;
    let err = ComfyClient::new(&cfg).expect("client").remove_object(b"I", b"M", &|| false).expect_err("deadline");
    assert!(matches!(err, AiError::Timeout { secs: 1 }), "{err:?}");
}

#[test]
fn remove_object_names_a_missing_workflow_file() {
    let mut cfg = AiConfig::default();
    cfg.comfy.remove_workflow = Some("workflows/no-such-file.json".into());
    let err = ComfyClient::new(&cfg).expect("client").remove_object(b"I", b"M", &|| false).expect_err("no file");
    assert!(matches!(&err, AiError::Workflow(m) if m.contains("no-such-file")), "{err:?}");
}

/// Needs a running ComfyUI with `comfyui-inpaint-nodes` and `big-lama.pt`:
/// `cargo test -p photocraft-ai -- --ignored`, `PHOTOCRAFT_COMFY_ENDPOINT` to override the URL.
#[test]
#[ignore = "needs a real ComfyUI"]
fn live_comfy_removes_the_masked_object() {
    let mut cfg = AiConfig::default();
    if let Ok(endpoint) = std::env::var("PHOTOCRAFT_COMFY_ENDPOINT") {
        cfg.comfy.endpoint = endpoint;
    }
    let image = include_bytes!("../fixtures/remove_image.png");
    let out = ComfyClient::new(&cfg)
        .expect("client")
        .remove_object(image, include_bytes!("../fixtures/remove_mask.png"), &|| false)
        .expect("remove");
    // PNG signature, then the same width and height as the input.
    assert_eq!(out.get(..8), image.get(..8));
    assert_eq!(out.get(16..24), image.get(16..24));
    assert_ne!(out, image);
}

/// The only test that changes the current directory: no other test reads relative paths.
#[test]
fn remove_workflow_does_not_depend_on_the_current_directory() {
    let root = std::env::temp_dir().join(format!("photocraft-ai-test-{}", std::process::id()));
    let (config, elsewhere) = (root.join("config"), root.join("elsewhere"));
    std::fs::create_dir_all(config.join("wf")).expect("dirs");
    std::fs::create_dir_all(&elsewhere).expect("dirs");
    std::fs::write(config.join("wf/mine.json"), r#"{"900":{"inputs":{"a":"{{IMAGE}}","b":"{{MASK}}"}}}"#).expect("workflow");
    let before = std::env::current_dir().expect("cwd");
    std::env::set_current_dir(&elsewhere).expect("chdir");

    // The node ids of the workflow that reached the server.
    let queued_nodes = |toml: &str| {
        let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec![DONE] });
        std::fs::write(config.join("ai.toml"), format!("[comfy]\nendpoint = \"{endpoint}\"\n{toml}")).expect("ai.toml");
        let cfg = AiConfig::load(&config.join("ai.toml")).expect("load");
        assert_eq!(cfg.config_dir.as_deref(), Some(config.as_path()));
        ComfyClient::new(&cfg).expect("client").remove_object(b"I", b"M", &|| false).expect("remove");
        let seen = seen.lock().expect("lock");
        let prompt = seen.iter().find(|r| r.line.starts_with("POST /prompt ")).expect("queued");
        let body: serde_json::Value = serde_json::from_slice(&prompt.body).expect("json");
        body["prompt"].as_object().expect("nodes").keys().cloned().collect::<Vec<_>>()
    };
    assert!(queued_nodes("").contains(&"72".to_string()), "built-in workflow");
    assert_eq!(queued_nodes("remove_workflow = \"wf/mine.json\"\n"), ["900"], "file next to ai.toml");

    std::env::set_current_dir(before).expect("chdir back");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn upload_and_queue_send_nothing_after_the_deadline() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let c = client(endpoint);
    let past = Instant::now();
    assert!(matches!(c.upload(b"I", "image.png", past), Err(AiError::Timeout { .. })));
    assert!(matches!(c.queue(&serde_json::json!({}), past), Err(AiError::Timeout { .. })));
    assert!(seen.lock().expect("lock").is_empty());
}

#[test]
fn upload_and_queue_give_up_on_a_server_that_does_not_answer() {
    // Bound but never accepting: the connection opens and no reply comes.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let c = client(format!("http://127.0.0.1:{}", listener.local_addr().expect("addr").port()));
    let short = || Instant::now() + Duration::from_millis(300);
    let err = c.upload(b"I", "image.png", short()).expect_err("upload");
    assert!(matches!(err, AiError::Timeout { .. }), "{err:?}");
    let err = c.queue(&serde_json::json!({}), short()).expect_err("queue");
    assert!(matches!(err, AiError::Timeout { .. }), "{err:?}");
}

#[test]
fn wait_asks_cancel_before_every_poll() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let asked = std::cell::Cell::new(0);
    // Not cancelled for two polls, cancelled at the third.
    let cancel = || {
        asked.set(asked.get() + 1);
        asked.get() > 2
    };
    let err = client(endpoint).wait("job-1", soon(), &cancel).expect_err("cancelled");
    assert!(matches!(err, AiError::Cancelled), "{err:?}");
    assert_eq!(seen.lock().expect("lock").len(), 2);
}

#[test]
fn a_cancelled_removal_through_the_trait_sends_nothing() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec![DONE] });
    let backend: std::sync::Arc<dyn AiBackend> = std::sync::Arc::new(client(endpoint));
    assert!(matches!(backend.remove_object(b"I", b"M", &|| true), Err(AiError::Cancelled)));
    assert!(seen.lock().expect("lock").is_empty());
}

#[test]
fn upscale_runs_upload_prompt_history_and_view_with_the_model() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}", DONE] });
    assert_eq!(client(endpoint).upscale(b"IMAGE-BYTES", "x2.pth", &|| false).expect("upscale"), RESULT);

    let seen = seen.lock().expect("lock");
    let routes: Vec<_> = seen.iter().map(|r| r.line.split(['?', ' ']).nth(1).unwrap_or("")).collect();
    assert_eq!(routes, ["/upload/image", "/prompt", "/history/job-1", "/history/job-1", "/view"]);
    assert!(seen[0].contains(b"filename=\"upscale.png\"") && seen[0].contains(b"IMAGE-BYTES"));
    let prompt: serde_json::Value = serde_json::from_slice(&seen[1].body).expect("json");
    assert_eq!(prompt["prompt"]["1"]["inputs"]["image"], "photocraft/stored-1.png");
    assert_eq!(prompt["prompt"]["2"]["inputs"]["model_name"], "x2.pth");
    assert!(!prompt.to_string().contains("{{"));
}

fn params(seed: u64) -> InpaintParams {
    InpaintParams { checkpoint: "c.ckpt".into(), prompt: "a \"red\" door".into(), negative: "blur".into(), seed }
}

/// The built-in workflow, with a seed no `i64` holds: it must arrive as that number.
#[test]
fn inpaint_runs_the_built_in_workflow_with_the_seed_as_a_number() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}", DONE] });
    let out = client(endpoint).inpaint(b"IMAGE-BYTES", b"MASK-BYTES", &params(u64::MAX), &|| false).expect("inpaint");
    assert_eq!(out, RESULT);

    let seen = seen.lock().expect("lock");
    let routes: Vec<_> = seen.iter().map(|r| r.line.split(['?', ' ']).nth(1).unwrap_or("")).collect();
    assert_eq!(routes, ["/upload/image", "/upload/image", "/prompt", "/history/job-1", "/history/job-1", "/view"]);
    assert!(seen[0].contains(b"filename=\"inpaint_image.png\"") && seen[0].contains(b"IMAGE-BYTES"));
    assert!(seen[1].contains(b"filename=\"inpaint_mask.png\"") && seen[1].contains(b"MASK-BYTES"));
    let prompt: serde_json::Value = serde_json::from_slice(&seen[2].body).expect("json");
    let nodes = prompt["prompt"].as_object().expect("nodes");
    let inputs = |class: &str| nodes.values().filter(|n| n["class_type"] == class).map(|n| &n["inputs"]).collect::<Vec<_>>();
    assert_eq!(inputs("LoadImage")[0]["image"], "photocraft/stored-1.png");
    assert_eq!(inputs("LoadImageMask")[0]["image"], "photocraft/stored-2.png");
    assert_eq!(inputs("CheckpointLoaderSimple")[0]["ckpt_name"], "c.ckpt");
    let sampler = inputs("KSampler")[0];
    assert_eq!(sampler["seed"].as_u64(), Some(u64::MAX), "{}", sampler["seed"]);
    let text = |link: &str| &nodes[sampler[link][0].as_str().expect("link")]["inputs"]["text"];
    assert_eq!((text("positive"), text("negative")), (&"a \"red\" door".into(), &"blur".into()));
}

#[test]
fn inpaint_stops_at_the_configured_timeout_and_sends_nothing_once_cancelled() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let mut cfg = AiConfig::default();
    cfg.comfy.endpoint = endpoint;
    cfg.comfy.timeout_secs = 1;
    let client = ComfyClient::new(&cfg).expect("client");
    assert!(matches!(client.inpaint(b"I", b"M", &params(1), &|| true), Err(AiError::Cancelled)));
    assert!(seen.lock().expect("lock").is_empty());
    let err = client.inpaint(b"I", b"M", &params(1), &|| false).expect_err("deadline");
    assert!(matches!(err, AiError::Timeout { secs: 1 }), "{err:?}");
}

#[test]
fn upscale_has_its_own_deadline_and_reports_it() {
    let (endpoint, _) = fake_comfy(Script { prompt: QUEUED, history: vec!["{}"] });
    let mut cfg = AiConfig::default();
    cfg.comfy.endpoint = endpoint;
    cfg.comfy.timeout_secs = 100;
    cfg.comfy.upscale_timeout_secs = 1;
    let started = Instant::now();
    let err = ComfyClient::new(&cfg).expect("client").upscale(b"I", "m.pth", &|| false).expect_err("deadline");
    assert!(matches!(err, AiError::Timeout { secs: 1 }), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(50), "it did not wait for timeout_secs");
}

#[test]
fn upscale_reads_a_workflow_file_from_the_config_folder_and_names_a_missing_one() {
    let dir = std::env::temp_dir().join(format!("photocraft-ai-upscale-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("wf")).expect("dirs");
    std::fs::write(dir.join("wf/up.json"), r#"{"800":{"inputs":{"a":"{{IMAGE}}","b":"{{UPSCALE_MODEL}}"}}}"#).expect("workflow");
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec![DONE] });
    let mut cfg = AiConfig::default();
    cfg.comfy.endpoint = endpoint;
    cfg.config_dir = Some(dir.clone());
    cfg.comfy.upscale_workflow = Some("wf/up.json".into());
    ComfyClient::new(&cfg).expect("client").upscale(b"I", "m.pth", &|| false).expect("upscale");
    let seen = seen.lock().expect("lock");
    let prompt = seen.iter().find(|r| r.line.starts_with("POST /prompt ")).expect("queued");
    let body: serde_json::Value = serde_json::from_slice(&prompt.body).expect("json");
    assert_eq!(body["prompt"]["800"]["inputs"]["b"], "m.pth");

    cfg.comfy.upscale_workflow = Some("wf/no-such-file.json".into());
    let err = ComfyClient::new(&cfg).expect("client").upscale(b"I", "m.pth", &|| false).expect_err("no file");
    assert!(matches!(&err, AiError::Workflow(m) if m.contains("no-such-file")), "{err:?}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_cancelled_upscale_sends_nothing() {
    let (endpoint, seen) = fake_comfy(Script { prompt: QUEUED, history: vec![DONE] });
    let err = client(endpoint).upscale(b"I", "m.pth", &|| true).expect_err("cancelled");
    assert!(matches!(err, AiError::Cancelled), "{err:?}");
    assert!(seen.lock().expect("lock").is_empty());
}
