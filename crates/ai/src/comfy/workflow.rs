//! Fill the `{{NAME}}` placeholders of a ComfyUI "Export (API)" workflow.

use serde_json::Value;

use crate::AiError;

/// A value for a placeholder.
#[derive(Debug, Clone, PartialEq)]
pub enum Var {
    /// Replaces the placeholder text; inside a longer string it is spliced in.
    Text(String),
    /// Replaces a string that is exactly the placeholder with a JSON number.
    Int(i64),
}

/// Return a copy of `workflow` with every `{{NAME}}` replaced from `vars` (names without braces).
///
/// Fails when a supplied variable never appears, when an `Int` sits inside a longer string,
/// or when any `{{` is left over, so a half-filled workflow is never sent to ComfyUI.
pub fn fill(workflow: &Value, vars: &[(&str, Var)]) -> Result<Value, AiError> {
    let mut out = workflow.clone();
    let mut used = vec![false; vars.len()];
    replace(&mut out, vars, &mut used)?;
    if let Some(i) = used.iter().position(|u| !u) {
        return Err(AiError::Workflow(format!("workflow thiếu placeholder {{{{{}}}}}", vars[i].0)));
    }
    if let Some(left) = find_left_over(&out) {
        return Err(AiError::Workflow(format!("placeholder chưa được điền: {left}")));
    }
    Ok(out)
}

fn token(name: &str) -> String {
    format!("{{{{{name}}}}}")
}

fn replace(v: &mut Value, vars: &[(&str, Var)], used: &mut [bool]) -> Result<(), AiError> {
    match v {
        Value::String(s) => {
            for (i, (name, var)) in vars.iter().enumerate() {
                let tok = token(name);
                if !s.contains(&tok) {
                    continue;
                }
                used[i] = true;
                match var {
                    Var::Text(t) => *s = s.replace(&tok, t),
                    Var::Int(n) if *s == tok => {
                        *v = Value::from(*n);
                        return Ok(());
                    }
                    Var::Int(_) => {
                        return Err(AiError::Workflow(format!(
                            "{tok} là số nên phải đứng riêng một giá trị"
                        )));
                    }
                }
            }
            Ok(())
        }
        Value::Array(a) => a.iter_mut().try_for_each(|x| replace(x, vars, used)),
        Value::Object(m) => m.values_mut().try_for_each(|x| replace(x, vars, used)),
        _ => Ok(()),
    }
}

fn find_left_over(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => s.contains("{{").then(|| s.clone()),
        Value::Array(a) => a.iter().find_map(find_left_over),
        Value::Object(m) => m.values().find_map(find_left_over),
        _ => None,
    }
}
