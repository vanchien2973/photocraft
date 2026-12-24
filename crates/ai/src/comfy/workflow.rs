//! Fill the `{{NAME}}` placeholders of a ComfyUI "Export (API)" workflow.

use serde_json::Value;

use crate::AiError;

/// A value for a placeholder.
#[derive(Debug, Clone, PartialEq)]
pub enum Var {
    /// Replaces the placeholder text; inside a longer string it is spliced in.
    Text(String),
    /// Replaces a string that is exactly the placeholder with a JSON number.
    Int(u64),
}

/// Return a copy of `workflow` with every `{{NAME}}` replaced from `vars` (names without braces).
///
/// Fails when a supplied variable never appears, when an `Int` sits inside a longer string,
/// or when the workflow has a placeholder `vars` does not name, so a half-filled workflow is never
/// sent to ComfyUI. Only the workflow's own text is searched: a value may contain `{{` (a prompt
/// is free text) and is used as it is.
pub fn fill(workflow: &Value, vars: &[(&str, Var)]) -> Result<Value, AiError> {
    let mut out = workflow.clone();
    let mut used = vec![false; vars.len()];
    replace(&mut out, vars, &mut used)?;
    if let Some(i) = used.iter().position(|u| !u) {
        return Err(AiError::Workflow(format!("workflow thiếu placeholder {{{{{}}}}}", vars[i].0)));
    }
    Ok(out)
}

fn replace(v: &mut Value, vars: &[(&str, Var)], used: &mut [bool]) -> Result<(), AiError> {
    match v {
        Value::String(s) => {
            if let Some(filled) = replace_text(s, vars, used)? {
                *v = filled;
            }
            Ok(())
        }
        Value::Array(a) => a.iter_mut().try_for_each(|x| replace(x, vars, used)),
        Value::Object(m) => m.values_mut().try_for_each(|x| replace(x, vars, used)),
        _ => Ok(()),
    }
}

/// `text` with its placeholders replaced, in one pass; `None` when it has none.
fn replace_text(text: &str, vars: &[(&str, Var)], used: &mut [bool]) -> Result<Option<Value>, AiError> {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, tail)) = rest.split_once("{{") {
        let known = tail.split_once("}}").and_then(|(name, after)| Some((vars.iter().position(|(n, _)| *n == name)?, after)));
        let Some((i, after)) = known else {
            return Err(AiError::Workflow(format!("placeholder chưa được điền: {text}")));
        };
        used[i] = true;
        out.push_str(before);
        match &vars[i].1 {
            Var::Text(t) => out.push_str(t),
            Var::Int(n) if before.is_empty() && after.is_empty() && out.is_empty() => return Ok(Some(Value::from(*n))),
            Var::Int(_) => {
                return Err(AiError::Workflow(format!("{{{{{}}}}} là số nên phải đứng riêng một giá trị", vars[i].0)));
            }
        }
        rest = after;
    }
    if rest.len() == text.len() {
        return Ok(None);
    }
    out.push_str(rest);
    Ok(Some(Value::String(out)))
}
