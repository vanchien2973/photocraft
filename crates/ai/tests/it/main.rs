//! Integration tests for `photocraft-ai`.

use std::io::{Read, Write};
use std::net::TcpListener;

use photocraft_ai::comfy::workflow::{Var, fill};
use photocraft_ai::{AiConfig, AiError, ComfyClient};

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
    let mut cfg = AiConfig::default().comfy;
    cfg.endpoint = endpoint;
    cfg.timeout_secs = 5;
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
    assert_eq!(cfg.comfy.remove_workflow, "r.json");
    assert_eq!(cfg.comfy.max_work_side, 512);
    assert!(!cfg.comfy.allow_remote);
}

#[test]
fn remove_lama_workflow_takes_image_and_mask() {
    let wf = serde_json::from_str(include_str!("../../workflows/remove_lama_api.json")).expect("json");
    let vars = [("IMAGE", Var::Text("in.png".into())), ("MASK", Var::Text("mask.png".into()))];
    let out = fill(&wf, &vars).expect("fill");
    assert!(!out.to_string().contains("{{"));
}
