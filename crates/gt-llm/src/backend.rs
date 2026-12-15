use crate::config::{ApiProvider, CliTool, RoleTarget};
use crate::prompts::BuiltPrompt;
use anyhow::{Context, Result, anyhow};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::{Client, RequestBuilder, StatusCode, header::RETRY_AFTER};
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

/// A failure that would hit every request (no key, no network, quota, provider down): a batch must
/// stop on it instead of trying the next scene.
#[derive(Debug)]
pub struct ProviderUnavailable(String);

impl std::fmt::Display for ProviderUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProviderUnavailable {}

pub fn is_provider_unavailable(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<ProviderUnavailable>())
}

pub fn http_client() -> Result<Client> {
    Ok(Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(600))
        .build()?)
}

fn read_api_key(env_name: &str, is_local: bool) -> Result<String> {
    match std::env::var(env_name) {
        Ok(key) => Ok(key),
        Err(_) if is_local => Ok("local-no-key".into()),
        Err(_) => Err(ProviderUnavailable(format!("missing environment variable '{env_name}'")).into()),
    }
}

const MAX_ATTEMPTS: u32 = 4;
const MAX_WAIT: Duration = Duration::from_secs(60);

/// Send a JSON request, waiting and trying again when the provider is busy or unreachable.
/// A request that timed out is not repeated: the provider may have finished it and charged for it.
async fn send_json(request: RequestBuilder, what: &str) -> Result<Value> {
    let mut backoff = Duration::from_secs(2);
    let mut attempt = 1;
    loop {
        let this_try = request.try_clone().context("request cannot be repeated")?;
        let (reason, wait) = match this_try.send().await {
            Ok(resp) => {
                let status = resp.status();
                let wait = resp
                    .headers()
                    .get(RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()?.trim().parse().ok())
                    .map_or(backoff, Duration::from_secs);
                let body = resp.text().await.with_context(|| format!("reading the {what} response"))?;
                if status.is_success() {
                    return serde_json::from_str(&body).with_context(|| format!("decoding the {what} response"));
                }
                let reason = format!("{what} HTTP {status}: {body}");
                match status {
                    StatusCode::TOO_MANY_REQUESTS | StatusCode::REQUEST_TIMEOUT => {}
                    _ if status.is_server_error() => {}
                    StatusCode::UNAUTHORIZED
                    | StatusCode::PAYMENT_REQUIRED
                    | StatusCode::FORBIDDEN
                    | StatusCode::NOT_FOUND => return Err(ProviderUnavailable(reason).into()),
                    _ => return Err(anyhow!(reason)),
                }
                (reason, wait)
            }
            Err(err) if err.is_connect() => (format!("{what} is unreachable: {err}"), backoff),
            Err(err) => return Err(err).with_context(|| format!("{what} request failed")),
        };
        if attempt == MAX_ATTEMPTS || wait > MAX_WAIT {
            return Err(ProviderUnavailable(reason).into());
        }
        tokio::time::sleep(wait).await;
        attempt += 1;
        backoff *= 4;
    }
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
            let api_key = read_api_key(api_key_env, *is_local)?;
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

    let request = client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&body);
            let val = send_json(request, "Gemini API").await?;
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

    let request = client
        .post(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body);
            let val = send_json(request, "Anthropic API").await?;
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

    let request = client
        .post(&url)
        .bearer_auth(api_key)
        .json(&body);
            let val = send_json(request, "OpenAI-compatible").await?;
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
        // shortcut: ends only the CLI itself on timeout, use a job object if its children linger.
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| ProviderUnavailable(format!("failed to spawn CLI '{bin}' with args {args:?}: {err}")))?;

    let stdin = child.stdin.take();
    let feed = async {
        if let Some(mut stdin) = stdin {
            stdin.write_all(combined_prompt.as_bytes()).await?;
            stdin.shutdown().await?;
        }
        std::io::Result::Ok(())
    };
    let (fed, output) = tokio::time::timeout(Duration::from_secs(timeout_secs), async {
        tokio::join!(feed, child.wait_with_output())
    })
    .await
    .with_context(|| format!("CLI '{bin}' timed out after {timeout_secs}s"))?;
    let output = output?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "CLI '{bin}' exited with {}: {}",
            output.status,
            err.trim()
        ));
    }
    fed.with_context(|| format!("sending the prompt to CLI '{bin}'"))?;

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

/// Multimodal Vision OCR call (Stage 2 escalation -> Qwen VL local/API, Gemini Vision, OpenAI, Anthropic, or CLI).
pub async fn invoke_vision_ocr(
    client: &Client,
    target: &RoleTarget,
    png_bytes: &[u8],
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
) -> Result<LlmResponse> {
    let img_b64 = B64.encode(png_bytes);
    match target {
        RoleTarget::Api {
            provider,
            model,
            api_key_env,
            base_url,
            temperature,
            is_local,
            ..
        } => {
            let api_key = read_api_key(api_key_env, *is_local)?;

            match provider {
                ApiProvider::Gemini => {
                    let root = base_url
                        .as_deref()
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
                        "systemInstruction": { "parts": [{ "text": system_prompt }] },
                        "contents": [{
                            "role": "user",
                            "parts": [
                                { "text": user_prompt },
                                { "inlineData": { "mimeType": "image/png", "data": img_b64 } }
                            ]
                        }],
                        "generationConfig": gen_cfg
                    });
                    let request = client
                        .post(&url)
                        .header("x-goog-api-key", &api_key)
                        .json(&body);
            let val = send_json(request, "Gemini Vision").await?;
                    let text = val["candidates"][0]["content"]["parts"][0]["text"]
                        .as_str()
                        .ok_or_else(|| anyhow!("Gemini Vision returned no text part: {val}"))?
                        .to_string();
                    Ok(LlmResponse {
                        text,
                        model_used: model.clone(),
                        input_tokens: val["usageMetadata"]["promptTokenCount"].as_u64(),
                        output_tokens: val["usageMetadata"]["candidatesTokenCount"].as_u64(),
                    })
                }
                ApiProvider::OpenAi | ApiProvider::OpenAiCompat => {
                    let root = base_url
                        .as_deref()
                        .unwrap_or("https://api.openai.com/v1")
                        .trim_end_matches('/');
                    let url = format!("{root}/chat/completions");
                    let data_uri = format!("data:image/png;base64,{img_b64}");
                    let mut body = json!({
                        "model": model,
                        "max_tokens": max_tokens,
                        "messages": [
                            { "role": "system", "content": system_prompt },
                            {
                                "role": "user",
                                "content": [
                                    { "type": "text", "text": user_prompt },
                                    { "type": "image_url", "image_url": { "url": data_uri } }
                                ]
                            }
                        ]
                    });
                    if let Some(t) = temperature {
                        body["temperature"] = json!(t);
                    }
                    let request = client
                        .post(&url)
                        .bearer_auth(&api_key)
                        .json(&body);
            let val = send_json(request, "Vision OCR").await?;
                    let text = val["choices"][0]["message"]["content"]
                        .as_str()
                        .ok_or_else(|| anyhow!("Vision OCR returned no content: {val}"))?
                        .to_string();
                    Ok(LlmResponse {
                        text,
                        model_used: model.clone(),
                        input_tokens: val["usage"]["prompt_tokens"].as_u64(),
                        output_tokens: val["usage"]["completion_tokens"].as_u64(),
                    })
                }
                ApiProvider::Anthropic => {
                    let root = base_url
                        .as_deref()
                        .unwrap_or("https://api.anthropic.com/v1")
                        .trim_end_matches('/');
                    let url = format!("{root}/messages");
                    let body = json!({
                        "model": model,
                        "max_tokens": max_tokens,
                        "system": system_prompt,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": img_b64
                                    }
                                },
                                { "type": "text", "text": user_prompt }
                            ]
                        }]
                    });
                    let request = client
                        .post(&url)
                        .header("x-api-key", &api_key)
                        .header("anthropic-version", "2023-06-01")
                        .json(&body);
            let val = send_json(request, "Anthropic Vision").await?;
                    let text = val["content"][0]["text"]
                        .as_str()
                        .ok_or_else(|| anyhow!("Anthropic Vision returned no text: {val}"))?
                        .to_string();
                    Ok(LlmResponse {
                        text,
                        model_used: model.clone(),
                        input_tokens: val["usage"]["input_tokens"].as_u64(),
                        output_tokens: val["usage"]["output_tokens"].as_u64(),
                    })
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
            // Write PNG to temp file so headless CLI agents with file access can inspect it.
            let tmp = std::env::temp_dir().join(format!(
                "gametrans_ocr_{}.png",
                chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
            ));
            std::fs::write(&tmp, png_bytes)?;
            let prompt = BuiltPrompt {
                system_cacheable: system_prompt.to_string(),
                user_prompt: format!(
                    "{user_prompt}\n\nImage file path to inspect: {}",
                    tmp.display()
                ),
            };
            let res = call_cli(
                *tool,
                model.as_deref(),
                command.as_deref(),
                extra_args,
                *timeout_secs,
                &prompt,
            )
            .await;
            let _ = std::fs::remove_file(&tmp);
            res
        }
    }
}

#[derive(Clone, Debug)]
pub struct ImageEditResponse {
    pub image_bytes: Vec<u8>,
    pub mime_type: String,
    pub model_used: String,
    pub notes: Option<String>,
}

/// Tier 2 AI Studio / Gemini Image Editing API (Nano Banana via `GEMINI_API_KEY`).
pub async fn invoke_image_edit(
    client: &Client,
    target: &RoleTarget,
    reference_png: &[u8],
    edit_prompt: &str,
) -> Result<ImageEditResponse> {
    invoke_image_edit_with_opts(client, target, reference_png, &[], edit_prompt, None, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn invoke_image_edit_with_opts(
    client: &Client,
    target: &RoleTarget,
    reference_png: &[u8],
    extra_references: &[&[u8]],
    edit_prompt: &str,
    aspect_ratio: Option<&str>,
    image_size: Option<&str>,
) -> Result<ImageEditResponse> {
    let RoleTarget::Api {
        provider,
        model,
        api_key_env,
        base_url,
        is_local,
        ..
    } = target
    else {
        return Err(anyhow!(
            "Tier 2 invoke_image_edit requires an API RoleTarget (for Antigravity native Nano Banana, use Tier 3 MCP job queue)"
        ));
    };

    let api_key = read_api_key(api_key_env, *is_local)?;

    let img_b64 = B64.encode(reference_png);
    match provider {
        ApiProvider::Gemini => {
            let root = base_url
                .as_deref()
                .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
                .trim_end_matches('/');
            let url = format!("{root}/models/{model}:generateContent");
            let mut req_parts = vec![
                json!({ "text": edit_prompt }),
                json!({ "inlineData": { "mimeType": "image/png", "data": img_b64 } }),
            ];
            for extra in extra_references {
                req_parts.push(json!({
                    "inlineData": { "mimeType": "image/png", "data": B64.encode(extra) }
                }));
            }
            let mut gen_cfg = json!({
                "responseModalities": ["IMAGE", "TEXT"]
            });
            let mut img_cfg = serde_json::Map::new();
            if let Some(ar) = aspect_ratio.filter(|s| !s.trim().is_empty()) {
                img_cfg.insert("aspectRatio".into(), json!(ar.trim()));
            }
            if let Some(sz) = image_size.filter(|s| !s.trim().is_empty()) {
                img_cfg.insert("imageSize".into(), json!(sz.trim()));
            }
            if !img_cfg.is_empty() {
                gen_cfg["imageConfig"] = Value::Object(img_cfg);
            }
            let body = json!({
                "contents": [{
                    "role": "user",
                    "parts": req_parts
                }],
                "generationConfig": gen_cfg
            });

            let request = client
                .post(&url)
                .header("x-goog-api-key", &api_key)
                .json(&body);
            let val = send_json(request, "AI Studio Image API").await?;

            let parts = val["candidates"][0]["content"]["parts"]
                .as_array()
                .ok_or_else(|| anyhow!("AI Studio response missing parts: {val}"))?;
            let mut img_bytes: Option<(Vec<u8>, String)> = None;
            let mut notes = None;
            for part in parts {
                if let Some(txt) = part.get("text").and_then(|t| t.as_str()) {
                    notes = Some(txt.to_string());
                }
                if let Some(inline) = part.get("inlineData").or_else(|| part.get("inline_data"))
                    && let Some(data_str) = inline.get("data").and_then(|d| d.as_str())
                {
                    let mime = inline
                        .get("mimeType")
                        .or_else(|| inline.get("mime_type"))
                        .and_then(|m| m.as_str())
                        .unwrap_or("image/png")
                        .to_string();
                    let decoded = B64
                        .decode(data_str.trim())
                        .context("decoding base64 image from AI Studio")?;
                    img_bytes = Some((decoded, mime));
                }
            }
            let (bytes, mime) = img_bytes
                .ok_or_else(|| anyhow!("AI Studio response did not contain an output image: {val}"))?;
            Ok(ImageEditResponse {
                image_bytes: bytes,
                mime_type: mime,
                model_used: model.clone(),
                notes,
            })
        }
        other => Err(anyhow!(
            "direct image_edit API currently supports ApiProvider::Gemini (AI Studio Nano Banana), got {other:?}"
        )),
    }
}
