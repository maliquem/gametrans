use crate::config::{ApiProvider, CliTool, RoleTarget};
use crate::prompts::BuiltPrompt;
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LlmResponse {
    pub text: String,
    pub model_used: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

/// Execute a prompt against ANY configured RoleTarget (API credit OR direct headless CLI).
pub async fn invoke_role(
    client: &Client,
    target: &RoleTarget,
    prompt: &BuiltPrompt,
    max_tokens: u32,
) -> Result<LlmResponse> {
    match target {
        RoleTarget::Api {
            provider,
            model,
            api_key_env,
            base_url,
            use_context_cache,
            temperature,
            is_local,
            ..
        } => {
            let api_key = if *is_local {
                std::env::var(api_key_env).unwrap_or_else(|_| "local-no-key".into())
            } else {
                std::env::var(api_key_env).with_context(|| {
                    format!(
                        "missing environment variable '{api_key_env}' for API provider {provider:?} (model {model})"
                    )
                })?
            };
            match provider {
                ApiProvider::Gemini => {
                    call_gemini(client, &api_key, base_url.as_deref(), model, prompt, max_tokens, *temperature).await
                }
                ApiProvider::Anthropic => {
                    call_anthropic(client, &api_key, base_url.as_deref(), model, prompt, max_tokens, *use_context_cache, *temperature).await
                }
                ApiProvider::OpenAi | ApiProvider::OpenAiCompat => {
                    let url = base_url
                        .as_deref()
                        .unwrap_or("https://api.openai.com/v1");
                    call_openai_compat(client, &api_key, url, model, prompt, max_tokens, *temperature).await
                }
            }
        }
        RoleTarget::Cli {
            tool,
            model,
            command,
            extra_args,
            timeout_secs,
        } => {
            call_cli(
                *tool,
                model.as_deref(),
                command.as_deref(),
                extra_args,
                *timeout_secs,
                prompt,
            )
            .await
        }
    }
}

async fn call_gemini(
    client: &Client,
    api_key: &str,
    base_url: Option<&str>,
    model: &str,
    prompt: &BuiltPrompt,
    max_tokens: u32,
    temperature: Option<f32>,
) -> Result<LlmResponse> {
    let root = base_url
        .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
        .trim_end_matches('/');
    let url = format!("{root}/models/{model}:generateContent");

    let mut gen_cfg = json!({
        "responseMimeType": "application/json",
        "maxOutputTokens": max_tokens,
    });
    if let Some(t) = temperature {
        gen_cfg["temperature"] = json!(t);
    }

    let body = json!({
        "systemInstruction": {
            "parts": [{ "text": prompt.system_cacheable }]
        },
        "contents": [{
            "role": "user",
            "parts": [{ "text": prompt.user_prompt }]
        }],
        "generationConfig": gen_cfg
    });

    let resp = client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()
        .await
        .context("Gemini API request failed")?;
    let status = resp.status();
    let val: Value = resp.json().await.context("decoding Gemini JSON response")?;
    if !status.is_success() {
        return Err(anyhow!("Gemini API HTTP {status}: {val}"));
    }
    let text = val["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow!("Gemini API returned no text part: {val}"))?
        .to_string();
    let in_tok = val["usageMetadata"]["promptTokenCount"].as_u64();
    let out_tok = val["usageMetadata"]["candidatesTokenCount"].as_u64();

    Ok(LlmResponse {
        text,
        model_used: model.to_string(),
        input_tokens: in_tok,
        output_tokens: out_tok,
    })
}

async fn call_anthropic(
    client: &Client,
    api_key: &str,
    base_url: Option<&str>,
    model: &str,
    prompt: &BuiltPrompt,
    max_tokens: u32,
    use_cache: bool,
    temperature: Option<f32>,
) -> Result<LlmResponse> {
    let root = base_url
        .unwrap_or("https://api.anthropic.com/v1")
        .trim_end_matches('/');
    let url = format!("{root}/messages");

    let system_block = if use_cache {
        json!([{
            "type": "text",
            "text": prompt.system_cacheable,
            "cache_control": { "type": "ephemeral" }
        }])
    } else {
        json!(prompt.system_cacheable)
    };

    let mut body = json!({
        "model": model,
        "max_tokens": max_tokens,
        "system": system_block,
        "messages": [{ "role": "user", "content": prompt.user_prompt }]
    });
    if let Some(t) = temperature {
        body["temperature"] = json!(t);
    }

    let resp = client
        .post(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await
        .context("Anthropic API request failed")?;
    let status = resp.status();
    let val: Value = resp.json().await.context("decoding Anthropic JSON")?;
    if !status.is_success() {
        return Err(anyhow!("Anthropic API HTTP {status}: {val}"));
    }
    let text = val["content"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow!("Anthropic API returned no text: {val}"))?
        .to_string();
    let in_tok = val["usage"]["input_tokens"].as_u64();
    let out_tok = val["usage"]["output_tokens"].as_u64();

    Ok(LlmResponse {
        text,
        model_used: model.to_string(),
        input_tokens: in_tok,
        output_tokens: out_tok,
    })
}

async fn call_openai_compat(
    client: &Client,
    api_key: &str,
    base_url: &str,
    model: &str,
    prompt: &BuiltPrompt,
    max_tokens: u32,
    temperature: Option<f32>,
) -> Result<LlmResponse> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let mut body = json!({
        "model": model,
        "max_tokens": max_tokens,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": prompt.system_cacheable },
            { "role": "user", "content": prompt.user_prompt }
        ]
    });
    if let Some(t) = temperature {
        body["temperature"] = json!(t);
    }

    let resp = client
        .post(&url)
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("OpenAI-compatible request to {url} failed"))?;
    let status = resp.status();
    let val: Value = resp.json().await.context("decoding OpenAI-compatible JSON")?;
    if !status.is_success() {
        return Err(anyhow!("OpenAI-compatible HTTP {status}: {val}"));
    }
    let text = val["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow!("OpenAI-compatible API returned no content: {val}"))?
        .to_string();
    let in_tok = val["usage"]["prompt_tokens"].as_u64();
    let out_tok = val["usage"]["completion_tokens"].as_u64();

    Ok(LlmResponse {
        text,
        model_used: model.to_string(),
        input_tokens: in_tok,
        output_tokens: out_tok,
    })
}

/// Execute headless local CLI (`claude`, `codex`, `gemini`, `agy`, or custom) via stdin pipe.
async fn call_cli(
    tool: CliTool,
    model: Option<&str>,
    custom_cmd: Option<&str>,
    extra_args: &[String],
    timeout_secs: u64,
    prompt: &BuiltPrompt,
) -> Result<LlmResponse> {
    let bin = match (tool, custom_cmd) {
        (_, Some(c)) if !c.is_empty() => c.to_string(),
        (CliTool::Claude, _) => "claude".into(),
        (CliTool::Codex, _) => "codex".into(),
        (CliTool::Gemini, _) => "gemini".into(),
        (CliTool::Agy, _) => "agy".into(),
        (CliTool::Custom, _) => return Err(anyhow!("CliTool::Custom requires `command`")),
    };

    let mut args: Vec<String> = match tool {
        CliTool::Claude => vec!["-p".into(), "--output-format".into(), "json".into()],
        CliTool::Codex => vec!["exec".into(), "--json".into()],
        CliTool::Gemini => vec!["-p".into(), "--output-format".into(), "json".into()],
        CliTool::Agy => vec!["--headless".into()],
        CliTool::Custom => vec![],
    };
    if let Some(m) = model
        && !m.is_empty()
    {
        args.push("--model".into());
        args.push(m.to_string());
    }
    args.extend(extra_args.iter().cloned());

    let combined_prompt = format!(
        "SYSTEM INSTRUCTIONS:\n{}\n\nUSER TASK:\n{}",
        prompt.system_cacheable, prompt.user_prompt
    );

    let mut child = Command::new(&bin)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn CLI '{bin}' with args {args:?}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(combined_prompt.as_bytes()).await?;
        stdin.shutdown().await?;
    }

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
        .await
        .with_context(|| format!("CLI '{bin}' timed out after {timeout_secs}s"))??;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "CLI '{bin}' exited with {}: {}",
            output.status,
            err.trim()
        ));
    }

    let raw = String::from_utf8_lossy(&output.stdout).to_string();
    let unwrapped = unwrap_cli_envelope(&raw);

    Ok(LlmResponse {
        text: unwrapped,
        model_used: format!("cli:{bin}({})", model.unwrap_or("default")),
        input_tokens: None,
        output_tokens: None,
    })
}

/// Unwrap JSON envelopes emitted by `claude --output-format json`, `gemini`, or `codex --json`.
fn unwrap_cli_envelope(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if let Some(res) = v.get("result").and_then(|x| x.as_str()) {
            return res.to_string();
        }
        if let Some(res) = v.get("response").and_then(|x| x.as_str()) {
            return res.to_string();
        }
        if let Some(res) = v.get("text").and_then(|x| x.as_str()) {
            return res.to_string();
        }
    }
    // Codex emits NDJSON event lines; grab the last agent_message if present.
    for line in trimmed.lines().rev() {
        if let Ok(v) = serde_json::from_str::<Value>(line.trim())
            && let Some(msg) = v
                .pointer("/item/text")
                .or_else(|| v.get("result"))
                .and_then(|x| x.as_str())
        {
            return msg.to_string();
        }
    }
    trimmed.to_string()
}

/// Robustly extract the JSON payload even if wrapped in ```json fences or prose.
pub fn extract_json_payload(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }
    // Strip ```json ... ``` fences.
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after[body_start..];
        if let Some(end) = body.find("```")
            && let Ok(v) = serde_json::from_str::<Value>(body[..end].trim())
        {
            return Ok(v);
        }
    }
    // Fallback: slice outermost { ... }.
    if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}'))
        && e > s
    {
        return Ok(serde_json::from_str(&trimmed[s..=e])?);
    }
    Err(anyhow!("could not parse JSON payload from model output"))
}

/// Build a single JSONL Batch API request line for Gemini / OpenAI / Anthropic (~50% off).
pub fn build_batch_jsonl_line(
    custom_id: &str,
    provider: ApiProvider,
    model: &str,
    prompt: &BuiltPrompt,
    max_tokens: u32,
) -> Value {
    match provider {
        ApiProvider::Gemini => json!({
            "key": custom_id,
            "request": {
                "systemInstruction": { "parts": [{ "text": prompt.system_cacheable }] },
                "contents": [{ "role": "user", "parts": [{ "text": prompt.user_prompt }] }],
                "generationConfig": { "responseMimeType": "application/json", "maxOutputTokens": max_tokens }
            }
        }),
        ApiProvider::Anthropic => json!({
            "custom_id": custom_id,
            "params": {
                "model": model,
                "max_tokens": max_tokens,
                "system": [{ "type": "text", "text": prompt.system_cacheable, "cache_control": { "type": "ephemeral" } }],
                "messages": [{ "role": "user", "content": prompt.user_prompt }]
            }
        }),
        ApiProvider::OpenAi | ApiProvider::OpenAiCompat => json!({
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "max_tokens": max_tokens,
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": prompt.system_cacheable },
                    { "role": "user", "content": prompt.user_prompt }
                ]
            }
        }),
    }
}
