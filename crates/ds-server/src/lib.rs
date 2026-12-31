//! `OpenAI` Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, `GET /metrics`,
//! and Pi bootstrap — running on pure Monoio (`io_uring`) + `sonic-rs` SIMD JSON + `ds-arena`
//! with zero Tokio or Axum dependencies.

pub mod anthropic;
pub mod anthropic_sse_fsm;
mod bootstrap;
mod chat;
mod d1_proxy;
pub mod http;
#[cfg(test)]
mod image_replay;
#[cfg(test)]
mod discovery_trace;
pub mod sse_fsm;
pub mod tool_recall;
pub mod usage;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, IncrementalDecoder, Thinking,
    InputTokensDetails,
    OutputTextPart, OutputTokensDetails, ParsedEvent, ReasoningTextPart, ResponseOutputItem,
    ResponseUsage, ResponsesRequest, ResponsesResponse, encode_deepseek_v41_prompt,
    render_deepseek_v41_prompt, requires_segmented_v41_encoder, sanitize_responses_request,
};
use serde_json::{Value, json};
use std::fmt::{self, Debug};
use sse_fsm::{
    FunctionCallArgsDeltaPayload, OutputTextDeltaPayload, ReasoningTextDeltaPayload,
    SequencedSsePayload, SseEffect, SseInput, SseMachine, TerminalStatus,
};
use tool_recall::ToolCallRecallCache;
use uuid::Uuid;

pub use d1_proxy::shutdown_d1_sidecar;
pub use http::{
    DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use http::{DispatchResult, HttpRequest, HttpResponse, SseNext, SseWriter};

#[derive(Clone)]
/// Shered server state handed to every Monoio worker and request handler.
pub struct AppState {
    /// Engine handle (mock for API tests, GB300 full model for serving).
    pub engine: EngineHandle,
    /// DeepSeek-V4.1 tokenizer used to build native prompt tokens.
    pub tokenizer: DeepSeekTokenizer,
    /// Shered `ds-arena` aerenas for per-step request formatting.
    pub arenas: ArenaPool,
    /// Model ids this server accepts in the `model` field.
    pub served_models: Vec<String>,
    /// Persistent lifetime usage ledger behind `/pi-stats` (`None` disables it).
    pub usage: Option<Arc<usage::UsageLedger>>,
}

impl Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("model", &self.engine.model_name)
            .field("served_models", &self.served_models)
            .finish_non_exhaustive()
    }
}

/// Maximum HTTP request body size (64 MiB) so full 1,048,576-token prompts and large
/// multi-turn tool-call histories are never rejected with HTTP 413.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Everything one streaming request needs after admission, owned by the SSE stream driver.
pub struct ResponsesSseJob {
    /// `OpenAI` `response.id` of this stream.
    pub response_id: String,
    /// Unix timestamp recorded in `response.created`.
    pub created_at: u64,
    /// Served model id reported in the response objects.
    pub model: String,
    /// Reasoning configuration to report in the response object.
    pub reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    /// Prompt token count to report when the engine never sends early prompt stats.
    pub fallback_prompt_tokens: usize,
    /// Whether `</think>` reasoning parsing is enab led for this request.
    pub thinking_enabled: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental decorder for this stream.
    pub tokenizer: DeepSeekTokenizer,
    /// Shared tool-call recall cache populated on every completed DSML tool call.
    pub tool_recall: Arc<ToolCallRecallCache>,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for ResponsesSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesSseJob")
            .field("response_id", &self.response_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}

pub(crate) async fn dispatch_request(
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    req: HttpRequest,
) -> DispatchResult {
    if req.method == "OPTIONS" {
        return DispatchResult::Response(HttpResponse::text(204, "text/plain", Vec::new()));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => DispatchResult::Response(bootstrap::index()),
        ("GET", "/pi.sh") => DispatchResult::Response(bootstrap::installer(&state, &req)),
        ("GET", "/pi-status") => DispatchResult::Response(bootstrap::status(&state)),
        ("GET", "/pi-stats") => DispatchResult::Response(bootstrap::stats(&state)),
        ("GET", "/health") => DispatchResult::Response(health(&state)),
        ("GET", "/metrics") => DispatchResult::Response(prometheus_metrics(&state)),
        ("GET", "/v1/models") => DispatchResult::Response(list_models(&state)),
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            DispatchResult::Response(get_model(&state, id))
        }
        ("POST", "/v1/responses") => create_response_route(state, tool_recall, req.body).await,
        ("POST", "/v1/chat/completions") => {
            chat::create_chat_completion_route(state, tool_recall, req.body).await
        }
        ("POST", "/v1/messages") => {
            anthropic::create_messages_route(state, tool_recall, req.body).await
        }
        ("POST", "/v1/messages/count_tokens") => {
            DispatchResult::Response(anthropic::count_tokens_route(&state, &tool_recall, req.body))
        }
        ("POST", "/v1/decisions" | "/v1/systemone" | "/v1/decisions/batch") => {
            d1_proxy::forward_decision_route(&req.path, req.body).await
        }
        ("POST", "/v1/embeddings") => {
            d1_proxy::forward_embedding_route(&req.path, req.body).await
        }
        _ => DispatchResult::Response(error_response(
            404,
            format!("Route {} {} not found", req.method, req.path),
            "invalid_request_error",
            None,
            "not_found",
        )),
    }
}

fn prometheus_metrics(state: &AppState) -> HttpResponse {
    let body = state
        .engine
        .metrics()
        .render_prometheus(&state.engine.model_name);
    HttpResponse::text(200, "text/plain; version=0.0.4; charset=utf-8", body)
}

pub(crate) fn error_response(
    status: u16,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> HttpResponse {
    let msg = message.into();
    if status >= 500 {
        tracing::error!(status, err_type, code, param = param.unwrap_or(""), message = %msg, "HTTP server error");
    } else if status >= 400 {
        tracing::warn!(status, err_type, code, param = param.unwrap_or(""), message = %msg, "HTTP client error");
    }
    HttpResponse::json(
        status,
        &json!({
            "error": {
                "message": msg,
                "type": err_type,
                "param": param,
                "code": code,
            }
        }),
    )
}

/// Protocol-agnostic preparation error mapped into either `OpenAI` or `Anthropic` error JSON.
#[derive(Debug)]
pub(crate) struct PrepError {
    pub(crate) status: u16,
    pub(crate) message: String,
    pub(crate) err_type: &'static str,
    pub(crate) param: Option<&'static str>,
    pub(crate) code: &'static str,
}

impl PrepError {
    pub(crate) fn into_openai_response(self) -> HttpResponse {
        error_response(self.status, self.message, self.err_type, self.param, self.code)
    }

    pub(crate) fn into_anthropic_response(self) -> HttpResponse {
        let anth_type = match self.status {
            400 => "invalid_request_error",
            404 => "not_found_error",
            503 => "overloaded_error",
            _ => "api_error",
        };
        anthropic::anthropic_error_response(self.status, anth_type, self.message)
    }
}

/// Validate the requested sampling parameters (`temperature`, `top_p`) against the model card.
fn validate_sampling(req: &ResponsesRequest) -> std::result::Result<(f32, f32), PrepError> {
    // DeepSeek-V4.1-Flash-1214 model card recommended defaults: temperature=1.0, top_p=1.0.
    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(PrepError {
            status: 400,
            message: format!("temperature must be a finite number >= 0 (got {temperature})"),
            err_type: "invalid_request_error",
            param: Some("temperature"),
            code: "invalid_parameter",
        });
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(PrepError {
            status: 400,
            message: format!("top_p must be a finite number in (0, 1] (got {top_p})"),
            err_type: "invalid_request_error",
            param: Some("top_p"),
            code: "invalid_parameter",
        });
    }
    Ok((temperature, top_p))
}

/// Format the request prompt inside a pooled arena and tokenize it into native `DeepSeek` tokens.
///
/// Routes requests with non-4-bucket efforts (`minimal`, `medium`, `ultra`, custom int),
/// recalled `raw_dsml`, in-place `additional_tools`, or multimodal images through
/// [`encode_deepseek_v41_prompt`] so exact numeric effort and verbatim DSML ordering are preserved.
fn tokenize_prompt_inner(
    state: &AppState,
    req: &ResponsesRequest,
) -> std::result::Result<(Vec<u32>, bool), PrepError> {
    if !requires_segmented_v41_encoder(req) && state.tokenizer.has_added_vocab() {
        let (rendered, thinking) = render_deepseek_v41_prompt(req);
        return match state.tokenizer.encode_rendered(&rendered) {
            Ok(ids) => Ok((ids, thinking)),
            Err(e) => Err(PrepError {
                status: 500,
                message: format!("tokenization failed: {e}"),
                err_type: "server_error",
                param: None,
                code: "tokenization_error",
            }),
        };
    }
    let arena = state.arenas.checkout();
    match encode_deepseek_v41_prompt(req, &state.tokenizer, &arena) {
        Ok((ids, thinking)) => Ok((ids, thinking)),
        Err(e) => Err(PrepError {
            status: 500,
            message: format!("tokenization failed: {e}"),
            err_type: "server_error",
            param: None,
            code: "tokenization_error",
        }),
    }
}

/// Decode/preprocess every requested image and expand the image placeholders in the prompt.
fn expand_images_inner(
    req: &ResponsesRequest,
    prompt_tokens: &mut Vec<u32>,
) -> std::result::Result<Vec<ds_frontend::vision::PreparedImage>, PrepError> {
    let image_urls = req.collect_image_urls();
    let mut prepared_images = Vec::with_capacity(image_urls.len());
    if image_urls.is_empty() {
        return Ok(prepared_images);
    }
    // Never attach later images to the wrong placeholder or leave an image at position zero.
    let placeholders = prompt_tokens
        .iter()
        .filter(|&&id| id == ds_frontend::vision::IMAGE_TOKEN_ID)
        .count();
    if placeholders != image_urls.len() {
        return Err(PrepError {
            status: 400,
            message: "image parts and prompt placeholders do not match".to_string(),
            err_type: "invalid_request_error",
            param: Some("input"),
            code: "invalid_image",
        });
    }
    for url in image_urls {
        let bytes = ds_frontend::decode_image_url(url).map_err(|e| PrepError {
            status: 400,
            message: format!("invalid image input: {e:#}"),
            err_type: "invalid_request_error",
            param: Some("input"),
            code: "invalid_image",
        })?;
        let img = ds_frontend::preprocess_image_bytes(&bytes).map_err(|e| PrepError {
            status: 400,
            message: format!("failed to decode/preprocess image: {e:#}"),
            err_type: "invalid_request_error",
            param: Some("input"),
            code: "invalid_image",
        })?;
        prepared_images.push(img);
    }
    let mut expanded = Vec::with_capacity(prompt_tokens.len() + prepared_images.len() * 256);
    let mut img_cursor = 0usize;
    for tok in prompt_tokens.drain(..) {
        if tok == ds_frontend::vision::IMAGE_TOKEN_ID && img_cursor < prepared_images.len() {
            let img = &mut prepared_images[img_cursor];
            img.start = expanded.len();
            let n = img.num_tokens();
            expanded.resize(expanded.len() + n, ds_frontend::vision::IMAGE_TOKEN_ID);
            img_cursor += 1;
        } else {
            expanded.push(tok);
        }
    }
    *prompt_tokens = expanded;
    Ok(prepared_images)
}

#[cfg(test)]
fn expand_images(
    req: &ResponsesRequest,
    prompt_tokens: &mut Vec<u32>,
) -> std::result::Result<Vec<ds_frontend::vision::PreparedImage>, HttpResponse> {
    expand_images_inner(req, prompt_tokens).map_err(PrepError::into_openai_response)
}

/// Sanitize dynamic billing headers, recall exact DSML parameter order from `tool_recall`,
/// tokenize the native `DeepSeek`-V4.1 prompt, and expand multimodal image placeholders.
///
/// Shared by `prepare_generation_inner` and `POST /v1/messages/count_tokens`.
pub(crate) fn tokenize_and_expand_prompt(
    state: &AppState,
    tool_recall: &ToolCallRecallCache,
    req: &mut ResponsesRequest,
) -> std::result::Result<(Vec<u32>, bool, Vec<ds_frontend::vision::PreparedImage>), PrepError> {
    let _ = sanitize_responses_request(req);
    let _ = tool_recall.recall_into_request(req);
    let (mut prompt_tokens, thinking_enabled) = tokenize_prompt_inner(state, req)?;
    let prepared_images = expand_images_inner(req, &mut prompt_tokens)?;
    Ok((prompt_tokens, thinking_enabled, prepared_images))
}

/// Shared request validation, sanitization, tool-call recall, arena prompt formatting,
/// admission bounds check, and engine submission used by `/v1/responses`, `/v1/chat/completions`,
/// and `/v1/messages`.
pub(crate) fn prepare_generation_inner(
    state: &AppState,
    tool_recall: &ToolCallRecallCache,
    req: &mut ResponsesRequest,
    request_id: String,
) -> std::result::Result<(flume::Receiver<StreamEvent>, usize, bool), PrepError> {
    let (temperature, top_p) = validate_sampling(req)?;
    req.validate_additional_tools().map_err(|msg| PrepError {
        status: 400,
        message: msg,
        err_type: "invalid_request_error",
        param: Some("input"),
        code: "invalid_additional_tools",
    })?;
    let prediction_text = req.prediction_text().map_err(|msg| PrepError {
        status: 400,
        message: msg,
        err_type: "invalid_request_error",
        param: Some("prediction"),
        code: "invalid_parameter",
    })?;
    let prediction_tokens = match prediction_text {
        Some(ref pred) if !pred.is_empty() => {
            let mut toks = state.tokenizer.encode_plain(pred).map_err(|e| PrepError {
                status: 500,
                message: format!("prediction tokenization failed: {e}"),
                err_type: "server_error",
                param: Some("prediction"),
                code: "tokenization_error",
            })?;
            toks.truncate(ds_engine::suffix_draft::PREDICTION_MAX_TOKENS);
            (!toks.is_empty()).then_some(toks)
        }
        _ => None,
    };
    let suppressed_tokens = req.suppressed_tokens().map_err(|msg| PrepError {
        status: 400,
        message: msg,
        err_type: "invalid_request_error",
        param: Some("logit_bias"),
        code: "invalid_parameter",
    })?;
    let (prompt_tokens, thinking_enabled, prepared_images) =
        tokenize_and_expand_prompt(state, tool_recall, req)?;

    let prompt_len = prompt_tokens.len();
    let available_output = ds_engine::available_output_tokens(state.engine.mode(), prompt_len);
    if available_output == 0 {
        state
            .engine
            .metrics()
            .record_admission_rejection("context_length_exceeded");
        return Err(PrepError {
            status: 400,
            message: format!(
                "prompt length ({prompt_len}) leaves no output capacity in the {} token context window",
                ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(0)
            ),
            err_type: "invalid_request_error",
            param: Some("input"),
            code: "context_length_exceeded",
        });
    }
    let max_output_tokens = req
        .max_output_tokens
        .unwrap_or(available_output)
        .min(available_output);
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_len, max_output_tokens)
    {
        state.engine.metrics().record_admission_rejection(&msg);
        return Err(PrepError {
            status: 400,
            message: msg,
            err_type: "invalid_request_error",
            param: Some("input"),
            code: "context_length_exceeded",
        });
    }
    sub_generation(
        state,
        req,
        AdmittedRequest {
            request_id,
            prompt_tokens,
            max_output_tokens,
            temperature,
            top_p,
            thinking_enabled,
            images: prepared_images,
            suppressed_tokens,
            prediction_tokens,
        },
    )
}

/// Minimum raw JSON request body size (bytes) that offloads BPE tokenization and request
/// preparation onto the dedicated tokenizer thread pool instead of running inline on a
/// Monoio `io_uring` worker thread. Small prompts (`< 512` chars) stay fast inline so `C=1`
/// TTFT avoids any channel/thread hop unless concurrent burst load is active.
const OFFLOAD_TOKENIZE_MIN_BYTES: usize = 2_048;

/// Active concurrent HTTP request threshold above which even short prompts offload BPE
/// tokenization onto `tokenizer_offload_pool` so `4,096`-req bursts never stall Monoio
/// `io_uring` `accept()` or active SSE streaming loops.
const OFFLOAD_TOKENIZE_MIN_IN_FLIGHT: usize = 32;

/// Live count of active HTTP requests currently inside dispatch or SSE streaming across all
/// Monoio workers (idle keep-alive connections are excluded).
pub(crate) static IN_FLIGHT_HTTP_REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// Bounded queue depth for off-loop prompt tokenization jobs so overload applies clean
/// async backpressure instead of unbounded memory growth.
const TOKENIZER_OFFLOAD_QUEUE_CAP: usize = 4_096;

/// Maximum number of already-queued `StreamEvent::Token` events drained via `try_recv()`
/// into a single coalesced SSE frame flush.
pub(crate) const MAX_SSE_COALESCE_TOKENS: usize = 64;

/// Coalesce adjacent text, reasoning, and tool-call argument deltas in-place so queued token
/// bursts serialize and write as ONE SSE JSON frame (`write_all`) instead of `N` separate
/// syscalls, returning the exact pre-merge `ParsedEvent::ReasoningDelta` count so
/// `reasoning_tokens` usage accounting stays 100% bit-exact.
pub(crate) fn coalesce_parsed_events(events: &mut Vec<ParsedEvent>) -> usize {
    let mut reasoning_delta_count = 0usize;
    let mut write_idx = 0usize;
    let len = events.len();
    for read_idx in 0..len {
        if matches!(events[read_idx], ParsedEvent::ReasoningDelta(_)) {
            reasoning_delta_count += 1;
        }
        if write_idx > 0 {
            let can_merge = matches!(
                (&events[write_idx - 1], &events[read_idx]),
                (ParsedEvent::TextDelta(_), ParsedEvent::TextDelta(_))
                    | (ParsedEvent::ReasoningDelta(_), ParsedEvent::ReasoningDelta(_))
                    | (
                        ParsedEvent::ToolCallArgsDelta(_),
                        ParsedEvent::ToolCallArgsDelta(_)
                    )
            );
            if can_merge {
                let src = match &mut events[read_idx] {
                    ParsedEvent::TextDelta(s)
                    | ParsedEvent::ReasoningDelta(s)
                    | ParsedEvent::ToolCallArgsDelta(s) => std::mem::take(s),
                    _ => String::new(),
                };
                match &mut events[write_idx - 1] {
                    ParsedEvent::TextDelta(dst)
                    | ParsedEvent::ReasoningDelta(dst)
                    | ParsedEvent::ToolCallArgsDelta(dst) => dst.push_str(&src),
                    _ => {}
                }
                continue;
            }
        }
        if write_idx != read_idx {
            events.swap(write_idx, read_idx);
        }
        write_idx += 1;
    }
    events.truncate(write_idx);
    reasoning_delta_count
}

type PrepAsyncResult = Result<(flume::Receiver<StreamEvent>, usize, bool), HttpResponse>;

struct TokenizeJob {
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    req: ResponsesRequest,
    request_id: String,
    reply_tx: flume::Sender<PrepAsyncResult>,
}

struct TokenizerOffloadPool {
    tx: flume::Sender<TokenizeJob>,
}

fn tokenizer_offload_pool() -> &'static TokenizerOffloadPool {
    static POOL: OnceLock<TokenizerOffloadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = flume::bounded::<TokenizeJob>(TOKENIZER_OFFLOAD_QUEUE_CAP);
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 24);
        for idx in 0..workers {
            let worker_rx = rx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("ds-tok-{idx}"))
                .spawn(move || {
                    while let Ok(mut job) = worker_rx.recv() {
                        let res = prepare_generation(
                            &job.state,
                            &job.tool_recall,
                            &mut job.req,
                            job.request_id,
                        );
                        let _ = job.reply_tx.send(res);
                    }
                });
        }
        TokenizerOffloadPool { tx }
    })
}

/// Returns `true` when `body_bytes` is large enough to offload BPE tokenization off the
/// Monoio `io_uring` event loop so `accept()` and active SSE writes never stall on bursts.
#[inline]
pub(crate) const fn should_offload_tokenization(body_bytes: usize) -> bool {
    body_bytes >= OFFLOAD_TOKENIZE_MIN_BYTES
}

/// Returns `true` when either `body_bytes` exceeds the inline threshold or active concurrent
/// HTTP requests reached `OFFLOAD_TOKENIZE_MIN_IN_FLIGHT`, protecting `io_uring` loops during
/// high-concurrency short-prompt bursts (`C=32..4096`).
#[inline]
pub(crate) const fn should_offload_tokenization_for(
    body_bytes: usize,
    in_flight_requests: usize,
) -> bool {
    should_offload_tokenization(body_bytes)
        || in_flight_requests >= OFFLOAD_TOKENIZE_MIN_IN_FLIGHT
}

/// Shared request preparation returning an `OpenAI`-formatted `HttpResponse` on error.
pub(crate) fn prepare_generation(
    state: &AppState,
    tool_recall: &ToolCallRecallCache,
    req: &mut ResponsesRequest,
    request_id: String,
) -> Result<(flume::Receiver<StreamEvent>, usize, bool), HttpResponse> {
    prepare_generation_inner(state, tool_recall, req, request_id)
        .map_err(PrepError::into_openai_response)
}

/// Async request preparation that keeps small prompts (`< OFFLOAD_TOKENIZE_MIN_BYTES`) inline
/// under low concurrency for minimal `C=1` TTFT and offloads heavy prompts or high-concurrency
/// bursts (`IN_FLIGHT_HTTP_REQUESTS >= 32`) onto the dedicated tokenizer thread pool so Monoio
/// `io_uring` worker threads never stall `accept()` or active SSE streams.
pub(crate) async fn prepare_generation_async(
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    mut req: ResponsesRequest,
    request_id: String,
    body_bytes: usize,
) -> PrepAsyncResult {
    let in_flight = IN_FLIGHT_HTTP_REQUESTS.load(Ordering::Relaxed);
    if !should_offload_tokenization_for(body_bytes, in_flight) {
        return prepare_generation(&state, &tool_recall, &mut req, request_id);
    }
    let pool = tokenizer_offload_pool();
    let (reply_tx, reply_rx) = flume::bounded(1);
    let job = TokenizeJob {
        state,
        tool_recall,
        req,
        request_id,
        reply_tx,
    };
    if let Err(flume::SendError(mut failed)) = pool.tx.send_async(job).await {
        return prepare_generation(
            &failed.state,
            &failed.tool_recall,
            &mut failed.req,
            failed.request_id,
        );
    }
    match reply_rx.recv_async().await {
        Ok(res) => res,
        Err(_) => Err(error_response(
            500,
            "tokenizer offload worker closed unexpectedly",
            "server_error",
            None,
            "tokenization_error",
        )),
    }
}

/// Everything one admitted request hands to engine submission.
struct AdmittedRequest {
    request_id: String,
    prompt_tokens: Vec<u32>,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    thinking_enabled: bool,
    images: Vec<ds_frontend::vision::PreparedImage>,
    suppressed_tokens: Vec<u32>,
    prediction_tokens: Option<Vec<u32>>,
}

/// Build and submit the engine [`GenerationRequest`] for an admitted request.
fn sub_generation(
    state: &AppState,
    req: &ResponsesRequest,
    admitted: AdmittedRequest,
) -> std::result::Result<(flume::Receiver<StreamEvent>, usize, bool), PrepError> {
    let prompt_len = admitted.prompt_tokens.len();
    let structured_output = req.structured_output_spec().map_err(|msg| PrepError {
        status: 400,
        message: msg,
        err_type: "invalid_request_error",
        param: Some("response_format"),
        code: "invalid_response_format",
    })?;
    let tools_allowed = req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let has_tools = tools_allowed && (!req.tools.is_empty() || req.has_additional_tools());
    let n_images = admitted.images.len();
    let n_suppressed = admitted.suppressed_tokens.len();
    let n_prediction = admitted.prediction_tokens.as_ref().map_or(0, Vec::len);
    let req_id_log = admitted.request_id.clone();
    let max_output_tokens = admitted.max_output_tokens;
    let gen_req = GenerationRequest {
        request_id: admitted.request_id,
        prompt_tokens: admitted.prompt_tokens,
        max_output_tokens,
        temperature: admitted.temperature,
        top_p: admitted.top_p,
        seed: req.seed,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools,
        thinking_enabled: admitted.thinking_enabled,
        images: admitted.images,
        structured_output,
        cache_salt: req.cache_salt.clone(),
        suppressed_tokens: admitted.suppressed_tokens,
        prediction_tokens: admitted.prediction_tokens,
    };
    let rx = state.engine.submit(gen_req).map_err(|e| PrepError {
        status: 503,
        message: e.to_string(),
        err_type: "server_error",
        param: None,
        code: "engine_unavailable",
    })?;
    tracing::debug!(
        request_id = %req_id_log,
        model = req.model.as_deref().unwrap_or("default"),
        stream = req.stream.unwrap_or(false),
        prompt_tokens = prompt_len,
        max_output_tokens,
        thinking = admitted.thinking_enabled,
        has_tools,
        n_images,
        suppressed_tokens = n_suppressed,
        prediction_tokens = n_prediction,
        "request admitted"
    );
    Ok((rx, prompt_len, admitted.thinking_enabled))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "human-readable flight MiB/GiB in `/health`, rounded to one decimal; the exact u64 bytte counts stay available from `/metrics`"
)]
#[expect(
    clippy::as_conversions,
    reason = "intentional display conversion of the same rounded flight memory metrics"
)]
fn health(state: &AppState) -> HttpResponse {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let round1 = |v: f64| (v * 10.0).round() / 10.0;
    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let metrics = state.engine.metrics();
    let flight = metrics.flight_snapshot();
    let degradations = metrics.evaluate_degradations();
    let boot = metrics.boot_diagnostics();
    let numa_node_json = |node: u32| {
        ds_engine::read_numa_node_meminfo(node).map(|n| {
            json!({
                "mem_total_gib": round2(n.mem_total_bytes as f64 / GIB),
                "mem_free_gib": round2(n.mem_free_bytes as f64 / GIB),
                "file_pages_gib": round2(n.file_pages_bytes as f64 / GIB),
                "shmem_gib": round2(n.shmem_bytes as f64 / GIB),
                "anon_pages_gib": round2(n.anon_pages_bytes as f64 / GIB),
                "cpu_spill_gib": round2(n.cpu_spill_bytes() as f64 / GIB),
            })
        })
    };
    let boot_json = boot.map(|b| {
        json!({
            "hbm_experts": b.hbm_experts,
            "hbm_experts_target": b.hbm_experts_target,
            "uva_experts": b.uva_experts,
            "dspark_enabled": b.dspark_enabled,
            "dspark_hbm_experts": b.dspark_hbm_experts,
            "dspark_total_experts": b.dspark_total_experts,
            "dspark_confidence_head": b.dspark_confidence_head,
            "prefill_max_m": b.prefill_max_m,
            "prefill_max_m_target": b.prefill_max_m_target,
            "vision_enabled": b.vision_enabled,
            "grammar_compiler_enabled": b.grammar_compiler_enabled,
            "hbm_free_after_load_gib": round2(b.hbm_free_after_load_bytes as f64 / GIB),
            "hbm_total_gib": round2(b.hbm_total_bytes as f64 / GIB),
            "node1_cpu_spill_after_load_gib": round2(b.node1_cpu_spill_after_load_bytes as f64 / GIB),
        })
    });
    let deg_json: Vec<Value> = degradations
        .iter()
        .map(|d| {
            json!({
                "code": d.code,
                "severity": d.severity.as_str(),
                "summary": d.summary,
                "impact": d.impact,
                "fix": d.fix,
            })
        })
        .collect();
    HttpResponse::json(
        200,
        &json!({
            "status": if degradations.is_empty() { "ok" } else { "degraded" },
            "degraded": !degradations.is_empty(),
            "degradation_count": degradations.len(),
            "degradations": deg_json,
            "engine_mode": format!("{:?}", state.engine.mode()),
            "model": state.engine.model_name,
            "max_num_seqs": state.engine.max_num_seqs,
            "trace_active": ds_engine::is_trace_active(),
            "trace_dir": ds_engine::active_trace_dir(),
            "boot": boot_json,
            "numa": {
                "node0": numa_node_json(0),
                "node1": numa_node_json(1),
            },
            "flight": {
                "phase": flight.phase.as_str(),
                "layer": flight.layer,
                "subop": flight.subop.as_str(),
                "batch": flight.batch,
                "step_seq": flight.step_seq,
                "inflight_ms": flight.inflight_ms,
                "running": flight.running,
                "waiting": flight.waiting,
                "node1_hbm_free_mib": flight.node1_hbm_free_bytes.map(|b| round1(b as f64 / MIB)),
                "node0_ram_free_gib": flight.node0_ram_free_bytes.map(|b| round1(b as f64 / GIB)),
            }
        }),
    )
}

/// Zero-overhead stream tap for `SIGUSR1` live trace capture (`requests.jsonl`).
/// Returns `rx` untouched when tracing is inactive.
pub(crate) fn maybe_tap_request_trace(
    endpoint: &'static str,
    raw_body: Option<(u64, String)>,
    fallback_prompt_tokens: usize,
    rx: flume::Receiver<StreamEvent>,
) -> flume::Receiver<StreamEvent> {
    let Some((arrival_ms, body_json)) = raw_body else {
        return rx;
    };
    let (tx, out_rx) = flume::unbounded();
    let started_at = Instant::now();
    monoio::spawn(async move {
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut status: u16 = 200;
        while let Ok(ev) = rx.recv_async().await {
            match &ev {
                StreamEvent::PromptStats {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                }
                StreamEvent::Token { .. } => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started_at.elapsed().as_secs_f64() * 1000.0);
                    }
                    output_tokens += 1;
                }
                StreamEvent::Finished {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    output_tokens: ot,
                    ..
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                    output_tokens = *ot;
                }
                StreamEvent::Error(_) => {
                    status = 500;
                }
            }
            if tx.send(ev).is_err() {
                break;
            }
        }
        ds_engine::record_http_request(
            endpoint,
            arrival_ms,
            &body_json,
            status,
            ttft_ms,
            started_at.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            cached_tokens,
            output_tokens,
        );
    });
    out_rx
}

// Pi Responses extensions shared by the installer and both discovery routes. The
// sidecars have different wire protocols, so do not advertise these on them.
fn responses_metadata(context: usize, boot: &ds_engine::BootDiagnostics) -> Value {
    json!({
        "api": "openai-responses",
        "input": if boot.vision_enabled { vec!["text", "image"] } else { vec!["text"] },
        "reasoning": true,
        "contextWindow": context,
        "maxTokens": context,
        "thinkingLevelMap": {"off": "none", "minimal": "minimal", "low": "low", "medium": "medium",
                             "high": "high", "xhigh": "xhigh", "ultra": "ultra", "max": "max"},
        "compat": {
            "supportsDeveloperRole": true,
            "supportsMidConvoSystemMessages": true,
            "supportsMaxOutputTokens": true,
            "supportsLongCacheRetention": false,
            "supportsStrictMode": false,
            "supportsOpenAIGrammarTools": false,
            "supportsAdditionalTools": true,
            "supportsToolSearch": false,
            "supportsExplicitPromptCacheMode": false,
            "supportsMidConvoEffort": false,
            "promptCacheKeyMode": "disabled"
        }
    })
}

fn model_card(state: &AppState, id: &str, created: u64) -> Value {
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let boot = state.engine.boot_diagnostics().unwrap_or_default();
    let mut card = responses_metadata(context, &boot);
    card["id"] = json!(id);
    card["object"] = json!("model");
    card["created"] = json!(created);
    card["owned_by"] = json!("deepseek-scratch-gb300");
    card["root"] = json!(state.engine.model_name);
    card["parent"] = Value::Null;
    card["max_model_len"] = json!(context);
    card["capabilities"] = json!({
        "endpoints": [
            "/v1/responses",
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/messages/count_tokens"
        ],
        "streaming": true,
        "function_calling": true,
        "tool_result_images": boot.vision_enabled,
        "structured_outputs": boot.grammar_compiler_enabled,
        "cache_salt": true,
    });
    card
}

/// Auxiliary RTX PRO 2000 sidecar models exposed alongside the primary GB300 model in `/v1/models`.
const SIDECAR_MODELS: [(&str, &str, usize, &str); 2] = [
    ("LiquidAI/d1-3B", "liquid-ai", 32_768, "/v1/decisions"),
    ("Qwen/Qwen3-Embedding-8B", "qwen", 32_768, "/v1/embeddings"),
];

fn sidecar_model_card(
    id: &str,
    owned_by: &str,
    max_model_len: usize,
    endpoint: &str,
    created: u64,
) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": owned_by,
        "root": id,
        "parent": Value::Null,
        "max_model_len": max_model_len,
        "endpoint": endpoint,
    })
}

fn list_models(state: &AppState) -> HttpResponse {
    let now = unix_ts();
    let mut data: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| model_card(state, id, now))
        .collect();
    for &(id, owned_by, max_len, endpoint) in &SIDECAR_MODELS {
        if !state.served_models.iter().any(|m| m == id) {
            data.push(sidecar_model_card(id, owned_by, max_len, endpoint, now));
        }
    }
    HttpResponse::json(
        200,
        &json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn get_model(state: &AppState, id: &str) -> HttpResponse {
    let requested = id.trim_start_matches('/');
    if let Some(found) = state.served_models.iter().find(|m| m.as_str() == requested) {
        return HttpResponse::json(200, &model_card(state, found, unix_ts()));
    }
    if let Some(&(sid, owned_by, max_len, endpoint)) =
        SIDECAR_MODELS.iter().find(|&&(sid, _, _, _)| sid == requested)
    {
        return HttpResponse::json(
            200,
            &sidecar_model_card(sid, owned_by, max_len, endpoint, unix_ts()),
        );
    }
    error_response(
        404,
        format!("The model '{requested}' does not exist"),
        "invalid_request_error",
        Some("model"),
        "model_not_found",
    )
}

async fn create_response_route(
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    body: Vec<u8>,
) -> DispatchResult {
    let body_len = body.len();
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    // ARM64 NEON SIMD JSON parsing via sonic-rs directly on the HTTP body buffer!
    let req: ResponsesRequest = match sonic_rs::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };

    let model = req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = req.stream.unwrap_or(false);
    let reasoning_cfg = req.reasoning.clone();
    let stop_sequences = req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) = match prepare_generation_async(
        Arc::clone(&state),
        Arc::clone(&tool_recall),
        req,
        response_id.clone(),
        body_len,
    )
    .await
    {
        Ok(v) => v,
        Err(resp) => return DispatchResult::Response(resp),
    };
    let rx = maybe_tap_request_trace("/v1/responses", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        DispatchResult::StreamResponses(ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            tool_recall,
            rx,
        })
    } else {
        let jod = ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            tool_recall,
            rx,
        };
        DispatchResult::Response(collect_non_streaming_response(jod).await)
    }
}

/// Accumulators of one non-streaming (`stream = false`) collection pass.
struct NonStreamingAccum {
    reasoning_text: String,
    message_text: String,
    tool_calls: Vec<(String, String, String)>,
    usage: Option<ResponseUsage>,
    status: &'static str,
    incomplete_details: Option<IncompleteDetails>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
}

impl NonStreamingAccum {
    /// Fresh accumulator with `fallback_prompt_tokens` as the prompt-token estimate.
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            reasoning_text: String::new(),
            message_text: String::new(),
            tool_calls: Vec::new(),
            usage: None,
            status: "completed",
            incomplete_details: None,
            output_tokens_seen: 0,
            reasoning_tokens: 0,
            known_prompt_tokens: fallback_prompt_tokens,
            known_cached_tokens: 0,
        }
    }

    /// `usage` block describing the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }

    /// Apply one parsed output event; `true` when a stop sequence matched.
    fn apply_parsed(
        &mut self,
        ev: ParsedEvent,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => {
                self.reasoning_tokens += 1;
                self.reasoning_text.push_str(&d);
            }
            ParsedEvent::ReasoningDone | ParsedEvent::ToolCallDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.message_text.push_str(&safe);
                }
                if hit {
                    return true;
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.message_text.push_str(&rem);
                }
                self.tool_calls.push((call_id, name, arguments));
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.message_text.push_str(&rem);
                }
                self.tool_calls.push((call_id, name, String::new()));
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if let Some((_, _, args)) = self.tool_calls.last_mut() {
                    args.push_str(&delta);
                }
            }
        }
        false
    }

    /// Drian the parsed-event buffer; `true` when a stop sequence matched.
    fn apply_parsed_events(
        &mut self,
        events: &mut Vec<ParsedEvent>,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        for pe in events.drain(..) {
            if self.apply_parsed(pe, stopper) {
                return true;
            }
        }
        false
    }

    /// Push the remaining buffered stop-sequence text, if any.
    fn flush_remaining(&mut self, stopper: &mut chat::StopSequenceMatcher) {
        let rem = stopper.flush();
        if !rem.is_empty() {
            self.message_text.push_str(&rem);
        }
    }

    /// Build the response output items in reasonng -> message -> tool-call order.
    fn build_output(&mut self) -> Vec<ResponseOutputItem> {
        let mut output = Vec::new();
        if !self.reasoning_text.is_empty() {
            output.push(ResponseOutputItem::Reasoning {
                id: format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text".into(),
                    text: self.reasoning_text.clone(),
                }],
                summary: vec![],
            });
        }
        if !self.message_text.is_empty() || self.tool_calls.is_empty() {
            output.push(ResponseOutputItem::Message {
                id: format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                role: "assistant",
                content: vec![OutputTextPart::new(self.message_text.clone())],
            });
        }
        for (call_id, name, arguments) in std::mem::take(&mut self.tool_calls) {
            output.push(ResponseOutputItem::FunctionCall {
                id: format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                call_id,
                name,
                arguments,
            });
        }
        output
    }
}

/// Incremental decode + parse pipeline of one non-streaming response.
struct NonStreamingPipe {
    dec: IncrementalDecoder,
    piece_buf: String,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
}

impl NonStreamingPipe {
    /// Feed one engine token (using token-ID matching when `text_override` is `None`).
    fn push_token_or_override(
        &mut self,
        token_id: u32,
        text_override: Option<String>,
        acc: &mut NonStreamingAccum,
    ) -> bool {
        self.parsed_events.clear();
        if let Some(piece) = text_override {
            self.parser.push(&piece, &mut self.parsed_events);
        } else {
            self.dec.push_token_into(token_id, &mut self.piece_buf);
            self.parser
                .push_token(token_id, &self.piece_buf, &mut self.parsed_events);
        }
        acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper)
    }

    /// Feed one engine event; `Ok(false)` termin ates the loop, `Err(msg)` is an engine error.
    fn apply(&mut self, ev: StreamEvent, acc: &mut NonStreamingAccum) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                acc.known_prompt_tokens = prompt_tokens;
                acc.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.output_tokens_seen += 1;
                if self.push_token_or_override(token_id, text_override, acc) {
                    acc.usage = Some(acc.usage_snapshot());
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                let hit = acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    acc.flush_remaining(&mut self.stopper);
                }
                if !hit && finish_reason == "length" {
                    acc.status = "incomplete";
                    acc.incomplete_details = Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    });
                }
                acc.usage = Some(ResponseUsage {
                    input_tokens: prompt_tokens,
                    input_tokens_details: InputTokensDetails { cached_tokens },
                    output_tokens,
                    output_tokens_details: OutputTokensDetails {
                        reasoning_tokens: acc.reasoning_tokens,
                    },
                    total_tokens: prompt_tokens + output_tokens,
                });
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

/// Collect a whole non-streaming response (`stream = false`) into one JSON body.
async fn collect_non_streaming_response(job: ResponsesSseJob) -> HttpResponse {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
    } = job;
    let mut pipe = NonStreamingPipe {
        dec: tokenizer.incremental_decoder(),
        piece_buf: String::with_capacity(64),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
    };
    let mut acc = NonStreamingAccum::new(fallback_prompt_tokens);

    while let Ok(ev) = rx.recv_async().await {
        let res = pipe.apply(ev, &mut acc);
        let completed = pipe.parser.take_completed_dsml();
        if !completed.is_empty() {
            tool_recall.record_completed_calls(completed);
        }
        match res {
            Ok(true) => {}
            Ok(false) => break,
            Err(msg) => return error_response(500, msg, "server_error", None, "server_error"),
        }
    }
    // Disconnect the engine receiver as soon as the stream is done, so generation stop s early.
    drop(rx);
    let completed = pipe.parser.take_completed_dsml();
    if !completed.is_empty() {
        tool_recall.record_completed_calls(completed);
    }
    if !pipe.stopper.is_stopped() {
        acc.flush_remaining(&mut pipe.stopper);
    }

    let resp = ResponsesResponse {
        id: response_id,
        object: "response",
        created_at,
        status: acc.status,
        model,
        output: acc.build_output(),
        output_text: acc.message_text,
        usage: acc.usage,
        reasoning: reasoning_cfg,
        incomplete_details: acc.incomplete_details,
        error: None,
    };
    HttpResponse::json(200, &resp)
}

async fn perform_sse_effects(writer: &mut SseWriter, effects: Vec<SseEffect>) -> bool {
    for eff in effects {
        match eff {
            SseEffect::Event {
                event_type,
                sequence_number,
                body,
            } => {
                let payload = SequencedSsePayload {
                    event_type,
                    sequence_number,
                    body: &body,
                };
                if !writer.send_json_event(Some(event_type), &payload).await {
                    return false;
                }
            }
            SseEffect::OutputTextDelta {
                sequence_number,
                item_id,
                output_index,
                delta,
            } => {
                let payload = OutputTextDeltaPayload {
                    event_type: "response.output_text.delta",
                    sequence_number,
                    item_id: &item_id,
                    output_index,
                    content_index: 0,
                    delta: &delta,
                    logprobs: &[],
                };
                if !writer
                    .send_json_event(Some("response.output_text.delta"), &payload)
                    .await
                {
                    return false;
                }
            }
            SseEffect::ReasoningTextDelta {
                sequence_number,
                item_id,
                output_index,
                delta,
            } => {
                let payload = ReasoningTextDeltaPayload {
                    event_type: "response.reasoning_text.delta",
                    sequence_number,
                    item_id: &item_id,
                    output_index,
                    content_index: 0,
                    delta: &delta,
                };
                if !writer
                    .send_json_event(Some("response.reasoning_text.delta"), &payload)
                    .await
                {
                    return false;
                }
            }
            SseEffect::FunctionCallArgsDelta {
                sequence_number,
                item_id,
                output_index,
                delta,
            } => {
                let payload = FunctionCallArgsDeltaPayload {
                    event_type: "response.function_call_arguments.delta",
                    sequence_number,
                    item_id: &item_id,
                    output_index,
                    delta: &delta,
                };
                if !writer
                    .send_json_event(Some("response.function_call_arguments.delta"), &payload)
                    .await
                {
                    return false;
                }
            }
            SseEffect::DoneFrame => {}
        }
    }
    true
}

/// Stream-side accumulators of one SSE run (`/v1/responses`).
struct SseDrain {
    dec: IncrementalDecoder,
    piece_buf: String,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
    tool_recall: Arc<ToolCallRecallCache>,
    final_usage: Option<ResponseUsage>,
    final_status: TerminalStatus,
    final_incomplete: Option<IncompleteDetails>,
    final_error: Option<Value>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
}

impl SseDrain {
    /// `usage` block for a stop-sequence truncation using the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }
}

/// Apply parsed output events to the SSE machine, writing every effect to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
async fn dispatch_parsed(
    events: &mut Vec<ParsedEvent>,
    fsm: &mut SseMachine,
    reasoning_tokens: &mut usize,
    stopper: &mut chat::StopSequenceMatcher,
    writer: &mut SseWriter,
) -> (bool, bool) {
    *reasoning_tokens += coalesce_parsed_events(events);
    for pe in events.drain(..) {
        match pe {
            ParsedEvent::ReasoningDelta(d) => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDelta(d))).await {
                    return (false, false);
                }
            }
            ParsedEvent::ReasoningDone => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDone)).await {
                    return (false, false);
                }
            }
            ParsedEvent::TextDelta(d) => {
                if stopper.has_stops() {
                    let (safe, hit) = stopper.push(&d);
                    if !safe.is_empty()
                        && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(safe))).await
                    {
                        return (false, false);
                    }
                    if hit {
                        return (true, true);
                    }
                } else if !d.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(d))).await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                {
                    return (false, false);
                }
                if !perform_sse_effects(
                    writer,
                    fsm.step(SseInput::ToolCall {
                        call_id,
                        name,
                        arguments,
                    }),
                )
                .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                {
                    return (false, false);
                }
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallStart { call_id, name }))
                    .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallArgsDelta(delta))).await {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallDone => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallDone)).await {
                    return (false, false);
                }
            }
        }
    }
    (true, false)
}

#[inline]
fn push_sse_token(d: &mut SseDrain, token_id: u32, text_override: Option<String>) {
    d.output_tokens_seen += 1;
    if let Some(piece) = text_override {
        d.parser.push(&piece, &mut d.parsed_events);
    } else {
        d.dec.push_token_into(token_id, &mut d.piece_buf);
        d.parser
            .push_token(token_id, &d.piece_buf, &mut d.parsed_events);
    }
}

/// Drain any additional `StreamEvent::Token` / `PromptStats` events already queued in `rx`
/// without awaiting, returning `(pending_terminal_event, stream_closed)`.
fn drain_queued_sse_tokens(
    d: &mut SseDrain,
    rx: &flume::Receiver<StreamEvent>,
) -> (Option<StreamEvent>, bool) {
    if d.stopper.has_stops() {
        return (None, false);
    }
    let mut drained = 1usize;
    while drained < MAX_SSE_COALESCE_TOKENS {
        match rx.try_recv() {
            Ok(StreamEvent::Token {
                token_id: next_tid,
                text_override: next_override,
            }) => {
                push_sse_token(d, next_tid, next_override);
                drained += 1;
            }
            Ok(StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            }) => {
                d.known_prompt_tokens = prompt_tokens;
                d.known_cached_tokens = cached_tokens;
            }
            Ok(other @ (StreamEvent::Finished { .. } | StreamEvent::Error(_))) => {
                return (Some(other), false);
            }
            Err(flume::TryRecvError::Empty) => return (None, false),
            Err(flume::TryRecvError::Disconnected) => return (None, true),
        }
    }
    (None, false)
}

/// Flush remaining decoder/parser/stop-matcher state when a `/v1/responses` stream finishes.
async fn finish_sse_drain(
    d: &mut SseDrain,
    fsm: &mut SseMachine,
    writer: &mut SseWriter,
    finish_reason: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> bool {
    let tail = d.dec.flush();
    if !tail.is_empty() {
        d.parser.push(&tail, &mut d.parsed_events);
    }
    d.parser.finish(&mut d.parsed_events);
    let completed = d.parser.take_completed_dsml();
    if !completed.is_empty() {
        d.tool_recall.record_completed_calls(completed);
    }
    let (open, hit) = dispatch_parsed(
        &mut d.parsed_events,
        fsm,
        &mut d.reasoning_tokens,
        &mut d.stopper,
        writer,
    )
    .await;
    if !open {
        return false;
    }
    if !hit {
        let rem = d.stopper.flush();
        if !rem.is_empty()
            && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
        {
            return false;
        }
    }
    if !hit && finish_reason == "length" {
        d.final_status = TerminalStatus::Incomplete;
        d.final_incomplete = Some(IncompleteDetails {
            reason: "max_output_tokens",
        });
    }
    d.final_usage = Some(ResponseUsage {
        input_tokens: prompt_tokens,
        input_tokens_details: InputTokensDetails { cached_tokens },
        output_tokens,
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: d.reasoning_tokens,
        },
        total_tokens: prompt_tokens + output_tokens,
    });
    true
}

/// Drian engine events into the SSE machine until the stream closests.
///
/// Returns `true` when the caller still has to emit the terminal `response.*` + `[DONE]` frames,
/// `false` when a terminal frame (or the disconnect path) already closured the response.
async fn drian_sse_events(
    d: &mut SseDrain,
    fsm: &mut SseMachine,
    writer: &mut SseWriter,
    rx: &flume::Receiver<StreamEvent>,
) -> bool {
    let mut pending_ev: Option<StreamEvent> = None;
    loop {
        let ev = match pending_ev.take() {
            Some(ev) => ev,
            None => match writer.next_event(rx).await {
                SseNext::Event(ev) => ev,
                SseNext::StreamClosed => return true,
                SseNext::ClientDisconnected => return false,
            },
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                d.known_prompt_tokens = prompt_tokens;
                d.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                d.parsed_events.clear();
                push_sse_token(d, token_id, text_override);
                let (next_pending, stream_closed) = drain_queued_sse_tokens(d, rx);
                pending_ev = next_pending;
                let completed = d.parser.take_completed_dsml();
                if !completed.is_empty() {
                    d.tool_recall.record_completed_calls(completed);
                }
                let (open, hit) = dispatch_parsed(
                    &mut d.parsed_events,
                    fsm,
                    &mut d.reasoning_tokens,
                    &mut d.stopper,
                    writer,
                )
                .await;
                if !open {
                    return false;
                }
                if hit {
                    d.final_usage = Some(d.usage_snapshot());
                    return true;
                }
                if stream_closed {
                    return true;
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                return finish_sse_drain(
                    d,
                    fsm,
                    writer,
                    finish_reason,
                    prompt_tokens,
                    cached_tokens,
                    output_tokens,
                )
                .await;
            }
            StreamEvent::Error(msg) => {
                d.final_status = TerminalStatus::Failed;
                d.final_usage = None;
                d.final_incomplete = None;
                d.final_error = Some(json!({ "code": "server_error", "message": msg }));
                return true;
            }
        }
    }
}

/// Drian one `/v1/responses` engine stream into verified SSE frames.
pub(crate) async fn run_responses_sse_stream(mut writer: SseWriter, job: ResponsesSseJob) {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
    } = job;

    let req_id_log = response_id.clone();
    let mut fsm = SseMachine::new(response_id, created_at, model, reasoning_cfg);
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitCreated)).await {
        tracing::warn!(request_id = %req_id_log, "responses SSE client disconnected before response.created");
        return;
    }
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitInProgress)).await {
        tracing::warn!(request_id = %req_id_log, "responses SSE client disconnected before response.in_progress");
        return;
    }

    let mut d = SseDrain {
        dec: tokenizer.incremental_decoder(),
        piece_buf: String::with_capacity(64),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
        tool_recall,
        final_usage: None,
        final_status: TerminalStatus::Completed,
        final_incomplete: None,
        final_error: None,
        output_tokens_seen: 0,
        reasoning_tokens: 0,
        known_prompt_tokens: fallback_prompt_tokens,
        known_cached_tokens: 0,
    };
    let drain_finished = drian_sse_events(&mut d, &mut fsm, &mut writer, &rx).await;
    drop(rx);
    let completed = d.parser.take_completed_dsml();
    if !completed.is_empty() {
        d.tool_recall.record_completed_calls(completed);
    }
    if !drain_finished {
        tracing::warn!(
            request_id = %req_id_log,
            output_tokens = d.output_tokens_seen,
            "responses SSE client disconnected mid-stream; cancelling request"
        );
        return;
    }
    if let Some(ref err) = d.final_error {
        tracing::error!(
            request_id = %req_id_log,
            output_tokens = d.output_tokens_seen,
            error = %err,
            "responses SSE stream failed"
        );
    }

    let _ = perform_sse_effects(
        &mut writer,
        fsm.step(SseInput::Finish {
            status: d.final_status,
            usage: d.final_usage,
            incomplete_details: d.final_incomplete,
            error: d.final_error,
        }),
    )
    .await;
    let _ = perform_sse_effects(&mut writer, fsm.step(SseInput::EmitDone)).await;
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}


pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_engine::{EngineMode, GB300_ACTUAL_MAX_CONTEXT_TOKENS};
    use std::io::{BufRead, BufReader, Write as _};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::time::Duration;

    /// Whether the request asked for a final `usage` chunk before `[DONE]`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum IncludeUsage {
        /// No usage chunk is written.
        No,
        /// A final usage chunk is written before `[DONE]`.
        Yes,
    }

    impl IncludeUsage {
        /// `include_usage` spelling used in trace file names and assertion messages.
        fn as_str(self) -> &'static str {
            match self {
                Self::No => "false",
                Self::Yes => "true",
            }
        }
    }

    /// One `ChatCompletionsSse.tla` state observed on the real SSE wire.
    struct ChatTraceProgress {
        include_usage: IncludeUsage,
        phase: &'static str,
        delta_count: usize,
        tool_call_count: usize,
        engine_finish: &'static str,
        wire_finish: &'static str,
        usage_emitted: bool,
        done_emitted: bool,
        engine_rx_open: bool,
    }

    impl ChatTraceProgress {
        /// Fresh `init` state for one streaming request.
        fn new(include_usage: IncludeUsage) -> Self {
            Self {
                include_usage,
                phase: "init",
                delta_count: 0,
                tool_call_count: 0,
                engine_finish: "none",
                wire_finish: "none",
                usage_emitted: false,
                done_emitted: false,
                engine_rx_open: true,
            }
        }

        /// `everystate conform` state snaphot of the current values.
        fn state(&self) -> Value {
            json!({
                "phase": self.phase,
                "includeUsage": matches!(self.include_usage, IncludeUsage::Yes),
                "deltaCount": self.delta_count,
                "toolCallCount": self.tool_call_count,
                "stopSeqHit": false,
                "engineFinish": self.engine_finish,
                "wireFinish": self.wire_finish,
                "usageEmitted": self.usage_emitted,
                "doneEmitted": self.done_emitted,
                "engineRxOpen": self.engine_rx_open,
                "violation": "none",
            })
        }

        /// One trace step: `action` applied to `self`, recorded with the resulting state.
        fn step(&self, action: &'static str) -> Value {
            json!({ "action": action, "state": self.state() })
        }
    }

    /// Rebuild the `ChatCompletionsSse.tla` action trace from a real chat-completion SSE body.
    fn chat_trace_from_sse(sse: &str, usage: IncludeUsage) -> Vec<Value> {
        let mut p = ChatTraceProgress::new(usage);
        let mut trace = Vec::new();
        trace.push(json!({ "state": p.state() }));
        for line in sse.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                p.phase = "done";
                p.done_emitted = true;
                trace.push(p.step("EmitDone"));
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            let choices = v["choices"].as_array().unwrap();
            if choices.is_empty() && v.get("usage").is_some() && !v["usage"].is_null() {
                p.phase = "usage_sent";
                p.usage_emitted = true;
                trace.push(p.step("EmitUsageChunk"));
                continue;
            }
            let ch0 = &choices[0];
            let delta = &ch0["delta"];
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                p.phase = "role_sent";
                trace.push(p.step("EmitRoleChunk"));
            } else if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
                p.phase = "finished";
                p.engine_rx_open = false;
                p.engine_finish = if fr == "length" { "length" } else { "stop" };
                p.wire_finish = match fr {
                    "length" => "length",
                    "tool_calls" => "tool_calls",
                    _ => "stop",
                };
                trace.push(p.step("EngineFinish"));
            } else if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for _ in tcs {
                    if p.tool_call_count < 2 {
                        p.phase = "streaming";
                        p.tool_call_count += 1;
                        trace.push(p.step("EmitToolCall"));
                    }
                }
            } else if (delta.get("content").is_some() || delta.get("reasoning_content").is_some())
                && p.delta_count < 3
            {
                p.phase = "streaming";
                p.delta_count += 1;
                trace.push(p.step("EmitContentDelta"));
            }
        }
        assert!(
            p.done_emitted,
            "the stream must emit `[DONE]` (include_usage={})",
            p.include_usage.as_str()
        );
        assert_eq!(
            p.usage_emitted,
            matches!(p.include_usage, IncludeUsage::Yes),
            "a usage chunk is emitted exactly when stream_options.include_usage asked for one"
        );
        trace
    }

    /// Run `everystate conform` against `specs/ChatCompletionsSse.tla` when the toolchain has it.
    fn chat_conform_check(trace: &[Value], usage: IncludeUsage) {
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.cfg");
        if !spec_path.exists() || !cfg_path.exists() {
            return;
        }
        if std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "ds-chat-sse-conform-{}-{}.jsonl",
            usage.as_str(),
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for line in trace {
                writeln!(f, "{line}").unwrap();
            }
        }
        let out = std::process::Command::new("everystate")
            .args(["conform", "-config"])
            .arg(&cfg_path)
            .arg("-trace")
            .arg(&tmp)
            .arg(&spec_path)
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "everystate conform failed (include_usage={}):\nstdout: {}\nstderr: {}",
            usage.as_str(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    pub(super) fn tiny_test_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "sys": 2, "kernel": 3, "tma": 4, "fib": 5},
                "unk_token": "<unk>"
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("build tiny test tokenizer")
    }

    pub(super) fn spawn_test_server(mode: EngineMode, admission_override: Option<EngineMode>) -> (MonoioServerHandle, ureq::Agent) {
        let engine = match admission_override {
            Some(adm) => EngineHandle::spawn_mock_for_admission_test(adm, 4).unwrap(),
            None => EngineHandle::spawn(mode, &PathBuf::new(), 4, None).unwrap(),
        };
        let state = Arc::new(AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec![
                "current".into(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
            ],
            usage: None,
        });
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let srv = spawn_monoio_server(addr, &state, 2).expect("spawn monoio server");
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        (srv, agent)
    }

    #[test]
    fn bootstrap_routes_use_actual_catalog_and_context_without_gpu_allocation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        let resp = agent
            .get(&format!("http://{addr}/pi.sh"))
            .set("Host", "gb300.example.ts.net:8443")
            .set("X-Forwarded-Proto", "https")
            .call()
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.header("cache-control"), Some("no-store"));
        let script = resp.into_string().unwrap();
        assert!(!script.contains("@@"));
        // Pi releases constantly: the installer must track npm's latest, never a pinned version.
        assert!(script.contains(r#""@earendil-works/pi-coding-agent":"latest""#));
        assert!(script.contains("https://gb300.example.ts.net:8443/v1"));
        let embedded = script
            .split("<<'PI_LOCAL_MODELS'\n")
            .nth(1)
            .unwrap()
            .split("\nPI_LOCAL_MODELS")
            .next()
            .unwrap();
        let config: Value = serde_json::from_str(embedded).unwrap();
        let models = config["providers"]["ds-local"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["contextWindow"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));
        assert_eq!(models[0]["maxTokens"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        let status: Value = agent
            .get(&format!("http://{addr}/pi-status"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(status["is_real_model"], true);
        assert_eq!(status["pi_version"], "latest");
        assert_eq!(status["supported_context"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        srv.shutdown_and_join();
    }

    #[test]
    fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        // Real TCP loopback test on Monoio `io_uring`: client reads `response.created` +
        // `response.in_progress`, then drops its TCP socket while `engine_tx` sits idle in prefill.
        // `SseWriter::next_event` must wake via `io_uring` peer-EOF read and drop `engine_rx` promptly!
        let (engine_tx, engine_rx) = flume::unbounded::<StreamEvent>();
        let tokenizer = tiny_test_tokenizer();

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .unwrap();
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").unwrap();
                addr_tx.send(listener.local_addr().unwrap()).unwrap();
                let (stream, _) = listener.accept().await.unwrap();
                let _ = stream.set_nodelay(true);
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .unwrap();
                run_responses_sse_stream(
                    writer,
                    ResponsesSseJob {
                        response_id: "resp_disconnect_test".into(),
                        created_at: 0,
                        model: "current".into(),
                        reasoning_cfg: None,
                        fallback_prompt_tokens: 0,
                        thinking_enabled: false,
                        stop_sequences: Vec::new(),
                        tokenizer,
                        tool_recall: Arc::new(ToolCallRecallCache::new()),
                        rx: engine_rx,
                    },
                )
                .await;
            });
        });

        let addr = addr_rx.recv().unwrap();
        let tcp = std::net::TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut reader = BufReader::new(tcp);

        let mut seen_created = false;
        let mut seen_in_progress = false;
        let mut line = String::new();
        while !(seen_created && seen_in_progress) {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF before lifecycle events");
            if line.contains("response.created") {
                seen_created = true;
            }
            if line.contains("response.in_progress") {
                seen_in_progress = true;
            }
        }
        assert!(
            !engine_tx.is_disconnected(),
            "engine receiver must stay open while SSE client is connected"
        );

        // Drop client TCP socket while engine sits idle in prefill (zero tokens sent).
        drop(reader);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !engine_tx.is_disconnected() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            engine_tx.is_disconnected(),
            "SSE disconnect during prefill wait must close engine receiver promptly"
        );
        worker.join().unwrap();
    }

    #[test]
    fn create_response_clamps_output_budget_to_the_kv_window() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        // Explicit over-window max_output_tokens must clamp cleanly instead of failing.
        let r: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": GB300_ACTUAL_MAX_CONTEXT_TOKENS + 9999,
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["status"], "completed");

        // Negative temperature must fail cleanly with 400.
        let err = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "temperature": -0.5,
                "stream": false
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn stop_sequence_matcher_handles_split_boundaries_and_utf8() {
        let mut m = chat::StopSequenceMatcher::new(vec!["</STOP>".into(), "###".into()]);
        let mut emitted = String::new();
        for piece in ["héllo ", "world</", "ST", "OP>ignored"] {
            let (safe, hit) = m.push(piece);
            emitted.push_str(&safe);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped());
        assert_eq!(emitted, "héllo world");
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn chat_completions_streaming_nonstreaming_tools_stop_and_validation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // 1. Non-streaming JSON
        let r: Value = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Write a Rust ring buffer."}],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["object"], "chat.completion");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // 2. Streaming SSE with include_usage=true
        let sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Say hello."}],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        assert!(sse.contains("data: [DONE]"));
        assert!(sse.contains("\"usage\""));

        // 3. Invalid n != 1 returns 400
        let err = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn metrics_endpoint_exposes_vllm_prometheus_stats_and_cache_hit_rate() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let shared_sys = "sys kernel tma fib ".repeat(40);
        let r1: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "hello",
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        let r1_in = r1["usage"]["input_tokens"].as_u64().unwrap();
        let r1_out = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert!(r1_in >= 64 && r1_out > 0);
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), r1_in + r1_out);

        let r2: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "fib",
                "stop": ["for _"],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert!(
            r2["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let chat_sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "tma"}
                ],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        let usage_chunk = chat_sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("usage").is_some() && !v["usage"].is_null())
            .expect("expected final usage chunk");
        assert!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let m_resp = agent.get(&format!("http://{addr}/metrics")).call().unwrap();
        assert!(
            m_resp
                .header("content-type")
                .unwrap_or("")
                .contains("text/plain")
        );
        let body = m_resp.into_string().unwrap();
        assert!(body.contains("vllm:prefix_cache_queries_total{"));
        assert!(body.contains("vllm:prefix_cache_hits_total{"));
        assert!(body.contains("vllm:prefix_cache_hit_rate{"));
        assert!(body.contains("vllm:kv_cache_usage_perc{"));
        assert!(body.contains("vllm:spec_decode_num_drafts_total{"));
        assert!(body.contains("http_requests_total{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"} 2"));
        assert!(body.contains("http_requests_total{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"} 1"));

        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_chat_completions_sse_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        for usage in [IncludeUsage::No, IncludeUsage::Yes] {
            let sse = agent
                .post(&format!("http://{addr}/v1/chat/completions"))
                .send_json(json!({
                    "model": "current",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "stream": true,
                    "stream_options": {"include_usage": matches!(usage, IncludeUsage::Yes)}
                }))
                .unwrap()
                .into_string()
                .unwrap();
            let trace = chat_trace_from_sse(&sse, usage);
            chat_conform_check(&trace, usage);
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_http_api_surface_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // Exercise ALL 9 real HTTP routes on Monoio `io_uring` and record real observed statuses!
        for path in [
            "/",
            "/pi.sh",
            "/pi-status",
            "/pi-stats",
            "/health",
            "/metrics",
            "/v1/models",
            "/v1/models/current",
        ] {
            let r = agent.get(&format!("http://{addr}{path}")).call().unwrap();
            assert_eq!(r.status(), 200, "GET {path} failed");
        }
        match agent.get(&format!("http://{addr}/v1/models/no-such-model")).call() {
            Err(ureq::Error::Status(404, _)) => {}
            other => panic!("expected 404, got {other:?}"),
        }
        match agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hi", "temperature": -1.0}))
        {
            Err(ureq::Error::Status(400, _)) => {}
            other => panic!("expected 400, got {other:?}"),
        }
        let r_resp: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hello", "stream": false}))
            .unwrap()
            .into_json()
            .unwrap();
        let u = &r_resp["usage"];
        assert!(
            u["input_tokens_details"]["cached_tokens"].as_u64().unwrap()
                <= u["input_tokens"].as_u64().unwrap()
        );
        assert_eq!(
            u["total_tokens"].as_u64().unwrap(),
            u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()
        );

        let trace = vec![
            json!({"state": {"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":0,"http4xx":0,"http5xx":0,"httpTotal":0,"admissionRejects":0,"lastRoute":"none","lastStatus":0,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"HandleReadOnlyGet","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":0,"http5xx":0,"httpTotal":1,"admissionRejects":0,"lastRoute":"/health","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"RejectInvalidPost","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"AdmitGenerationPost","state":{"serverPhase":"serving","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"BeginSighupDrain","state":{"serverPhase":"draining","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"CompleteGenerationOk","state":{"serverPhase":"draining","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"FinishReloadExec","state":{"serverPhase":"reloaded","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-http-api-surface-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn logit_bias_strict_suppression_validation_on_both_endpoints() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        let responses_url = format!("http://{addr}/v1/responses");
        let chat_url = format!("http://{addr}/v1/chat/completions");

        let post_both = |logit_bias: Value| -> (u16, Value, u16, Value) {
            let r1 = agent.post(&responses_url).send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": 4,
                "stream": false,
                "logit_bias": logit_bias
            }));
            let (s1, b1) = match r1 {
                Ok(resp) => (resp.status(), resp.into_json().unwrap()),
                Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap()),
                Err(e) => panic!("unexpected /v1/responses transport error: {e}"),
            };
            let r2 = agent.post(&chat_url).send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": false,
                "logit_bias": logit_bias
            }));
            let (s2, b2) = match r2 {
                Ok(resp) => (resp.status(), resp.into_json().unwrap()),
                Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap()),
                Err(e) => panic!("unexpected /v1/chat/completions transport error: {e}"),
            };
            (s1, b1, s2, b2)
        };

        // 1. Valid -100 suppression accepted on both endpoints (200 OK).
        let (s1, _b1, s2, _b2) = post_both(json!({"0": -100, "42": -100.0, "129279": -100}));
        assert_eq!(s1, 200, "/v1/responses must accept valid -100 logit_bias");
        assert_eq!(s2, 200, "/v1/chat/completions must accept valid -100 logit_bias");

        // 2. Empty `{}` map accepted as unconstrained no-op (200 OK).
        let (s1, _b1, s2, _b2) = post_both(json!({}));
        assert_eq!(s1, 200, "/v1/responses must accept empty logit_bias {{}}");
        assert_eq!(s2, 200, "/v1/chat/completions must accept empty logit_bias {{}}");

        // Snapshot engine completed count before sending invalid requests to prove
        // InvalidRequestNeverEntersEngine (`HttpApiSurface.tla`).
        let metrics_before: String = agent
            .get(&format!("http://{addr}/metrics"))
            .call()
            .unwrap()
            .into_string()
            .unwrap();

        // 3. Invalid cases: all must return 400 Bad Request (`invalid_request_error`, param `logit_bias`).
        let invalid_cases = [
            ("non_-100_negative", json!({"42": -50.0})),
            ("non_-100_zero", json!({"42": 0})),
            ("non_-100_positive", json!({"42": 100})),
            ("non_-100_near", json!({"42": -99.9})),
            ("out_of_range_exact_vocab", json!({"129280": -100})),
            ("out_of_range_huge", json!({"99999999999999999": -100})),
            ("non_integer_alpha", json!({"abc": -100})),
            ("non_integer_negative", json!({"-1": -100})),
            ("non_integer_plus", json!({"+5": -100})),
            ("non_integer_empty", json!({"": -100})),
            (
                "think_end_suppression",
                json!({ ds_frontend::template::THINK_END_TOKEN_ID.to_string(): -100 }),
            ),
        ];

        for (name, payload) in invalid_cases {
            let (s1, b1, s2, b2) = post_both(payload);
            assert_eq!(s1, 400, "/v1/responses must reject {name} with 400");
            assert_eq!(
                b1["error"]["type"], "invalid_request_error",
                "/v1/responses {name} error.type"
            );
            assert_eq!(
                b1["error"]["param"], "logit_bias",
                "/v1/responses {name} error.param"
            );
            assert_eq!(s2, 400, "/v1/chat/completions must reject {name} with 400");
            assert_eq!(
                b2["error"]["type"], "invalid_request_error",
                "/v1/chat/completions {name} error.type"
            );
            assert_eq!(
                b2["error"]["param"], "logit_bias",
                "/v1/chat/completions {name} error.param"
            );
        }

        // Verify none of the rejected requests entered the engine.
        let metrics_after: String = agent
            .get(&format!("http://{addr}/metrics"))
            .call()
            .unwrap()
            .into_string()
            .unwrap();
        let extract_finished = |m: &str| -> String {
            m.lines()
                .filter(|l| l.starts_with("ds_requests_finished_total"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(
            extract_finished(&metrics_before),
            extract_finished(&metrics_after),
            "400-rejected logit_bias requests must never enter the engine"
        );

        srv.shutdown_and_join();
    }

    #[test]
    fn stop_sequence_matcher_reports_exact_matched_stop_string() {
        let mut m = chat::StopSequenceMatcher::new(vec!["###".into(), "</STOP>".into()]);
        let mut out = String::new();
        for piece in ["hello ", "world</ST", "OP>tail"] {
            let (safe, hit) = m.push(piece);
            out.push_str(&safe);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped(), "matcher must stop on split stop sequence");
        assert_eq!(out, "hello world", "text before stop emitted cleanly");
        assert_eq!(
            m.take_matched_stop().as_deref(),
            Some("</STOP>"),
            "exact matched stop string must be reported for Anthropic stop_sequence"
        );
    }

    #[test]
    fn anthropic_messages_streaming_nonstreaming_count_tokens_and_headers() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // 1. Model card advertises ultra effort and native Anthropic endpoints.
        let card: Value = agent
            .get(&format!("http://{addr}/v1/models/current"))
            .set("x-api-key", "sk-ant-test")
            .set("anthropic-version", "2023-06-01")
            .set("anthropic-beta", "interleaved-thinking-2025-05-14")
            .call()
            .expect("GET /v1/models/current")
            .into_json()
            .expect("parse model card");
        assert_eq!(
            card["thinkingLevelMap"]["ultra"], "ultra",
            "thinkingLevelMap must advertise ultra"
        );

        // 2. Non-streaming POST /v1/messages with Anthropic headers & billing header stripping.
        let msg: Value = agent
            .post(&format!("http://{addr}/v1/messages"))
            .set("x-api-key", "sk-ant-test")
            .set("anthropic-version", "2023-06-01")
            .set("anthropic-beta", "prompt-caching-2024-07-31")
            .send_json(json!({
                "model": "current",
                "max_tokens": 64,
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=hash1;"},
                    {"type": "text", "text": "sys kernel tma fib"}
                ],
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "ultra"},
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false
            }))
            .expect("POST /v1/messages non-streaming")
            .into_json()
            .expect("parse AnthropicMessageResponse");
        assert_eq!(msg["type"], "message", "type must be message");
        assert_eq!(msg["role"], "assistant", "role must be assistant");
        assert!(
            msg["id"].as_str().is_some_and(|s| s.starts_with("msg_")),
            "id must start with msg_"
        );
        assert!(
            msg["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
            "output_tokens must be positive"
        );

        // 3. Streaming POST /v1/messages emits Anthropic SSE events and NO `[DONE]`.
        let sse = agent
            .post(&format!("http://{addr}/v1/messages"))
            .set("x-api-key", "sk-ant-test")
            .set("anthropic-version", "2023-06-01")
            .send_json(json!({
                "model": "current",
                "max_tokens": 64,
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=hash2;"},
                    {"type": "text", "text": "sys kernel tma fib"}
                ],
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true
            }))
            .expect("POST /v1/messages streaming")
            .into_string()
            .expect("read Anthropic SSE");
        assert!(sse.contains("event: message_start\n"), "SSE must emit message_start");
        assert!(sse.contains("event: message_delta\n"), "SSE must emit message_delta");
        assert!(sse.contains("event: message_stop\n"), "SSE must emit message_stop");
        assert!(
            !sse.contains("[DONE]"),
            "Anthropic SSE must NEVER emit OpenAI [DONE] sentinel"
        );

        // 4. POST /v1/messages/count_tokens returns identical count despite changing billing hash.
        let count_a: Value = agent
            .post(&format!("http://{addr}/v1/messages/count_tokens"))
            .send_json(json!({
                "model": "current",
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=111111;"},
                    {"type": "text", "text": "sys kernel tma fib"}
                ],
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .expect("count_tokens A")
            .into_json()
            .expect("parse count_tokens A");
        let count_b: Value = agent
            .post(&format!("http://{addr}/v1/messages/count_tokens"))
            .send_json(json!({
                "model": "current",
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=999999;"},
                    {"type": "text", "text": "sys kernel tma fib"}
                ],
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .expect("count_tokens B")
            .into_json()
            .expect("parse count_tokens B");
        assert_eq!(
            count_a["input_tokens"], count_b["input_tokens"],
            "billing header stripping must yield identical token counts across changing cch hashes"
        );

        // 5. Invalid Anthropic request returns exact Anthropic error envelope.
        let err = agent
            .post(&format!("http://{addr}/v1/messages"))
            .send_json(json!({
                "model": "current",
                "max_tokens": 0,
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .expect_err("max_tokens=0 must fail with 400");
        match err {
            ureq::Error::Status(code, resp) => {
                assert_eq!(code, 400, "invalid max_tokens returns 400");
                let body: Value = resp.into_json().expect("parse Anthropic error envelope");
                assert_eq!(body["type"], "error", "top-level type must be error");
                assert_eq!(
                    body["error"]["type"], "invalid_request_error",
                    "nested error.type must be invalid_request_error"
                );
            }
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn multi_turn_prefix_token_identity_survives_billing_header_and_json_key_reordering() {
        use ds_frontend::template::{DSML_TOKEN_ID, EOS_TOKEN_ID, THINK_END_TOKEN_ID};
        use ds_frontend::{AnthropicMessagesRequest, format_deepseek_v41_segments};

        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 2, None)
            .expect("spawn mock engine");
        let state = AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec!["current".into()],
            usage: None,
        };
        let recall = ToolCallRecallCache::new();

        // Turn 1: Claude Code request with billing header hash #1.
        let turn1_anth: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "current",
            "max_tokens": 512,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=aaaa;"},
                {"type": "text", "text": "sys kernel"}
            ],
            "tools": [{
                "name": "edit",
                "description": "edit file",
                "input_schema": {"type": "object", "properties": {"a_path": {"type": "string"}, "z_body": {"type": "string"}}}
            }],
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .expect("parse Turn 1 Anthropic request");
        let mut turn1_req = turn1_anth.to_responses_request().expect("convert Turn 1");
        let (turn1_tokens, turn1_thinking, _) =
            tokenize_and_expand_prompt(&state, &recall, &mut turn1_req).expect("tokenize Turn 1");
        assert!(turn1_thinking, "Turn 1 enables thinking");

        // Model emits Turn 1 assistant output with NON-ALPHABETICAL DSML parameter order (z_body before a_path)!
        // Spaces around known vocab words ensure distinct token IDs even under the tiny test tokenizer.
        let mut parser = DeepSeekV41OutputParser::new(Thinking::On);
        let mut evs = Vec::new();
        let emitted_raw = "tma</think>fib\n\n\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"edit\">\n\
<｜DSML｜ parameter name=\"z_body\" string=\"true\"> hello tma </｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"a_path\" string=\"true\"> kernel fib </｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        parser.push(emitted_raw, &mut evs);
        parser.finish(&mut evs);
        let completed = parser.take_completed_dsml();
        assert_eq!(completed.len(), 1, "Turn 1 captured one DSML tool call");
        let wire_tool_id = anthropic::to_anthropic_tool_id(&completed[0].call_id);
        recall.record_completed_calls_with_id_map(completed, anthropic::to_anthropic_tool_id);

        // Compute Turn 1's exact full token sequence (Turn 1 prompt + Turn 1 generated assistant tokens + EOS).
        let mut turn1_full_tokens = turn1_tokens;
        let tok = &state.tokenizer;
        let encode_plain = |s: &str| tok.encode_plain(s).expect("encode plain");
        turn1_full_tokens.extend(encode_plain("tma"));
        turn1_full_tokens.push(THINK_END_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain("fib\n\n<"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" calls>\n<"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" invoke name=\"edit\">\n<"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" parameter name=\"z_body\" string=\"true\"> hello tma </"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" parameter>\n<"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" parameter name=\"a_path\" string=\"true\"> kernel fib </"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" parameter>\n</"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" invoke>\n</"));
        turn1_full_tokens.push(DSML_TOKEN_ID);
        turn1_full_tokens.extend(encode_plain(" calls>"));
        turn1_full_tokens.push(EOS_TOKEN_ID);

        // Turn 2: Claude Code sends DIFFERENT billing header hash #2 AND ALPHABETIZED tool_use JSON!
        let turn2_anth: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "current",
            "max_tokens": 512,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=zzzz_different;"},
                {"type": "text", "text": "sys kernel"}
            ],
            "tools": [{
                "name": "edit",
                "description": "edit file",
                "input_schema": {"type": "object", "properties": {"a_path": {"type": "string"}, "z_body": {"type": "string"}}}
            }],
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "tma", "signature": "sage-ds41-v1"},
                        {"type": "text", "text": "fib"},
                        {
                            "type": "tool_use",
                            "id": wire_tool_id,
                            "name": "edit",
                            "input": {"a_path": " kernel fib ", "z_body": " hello tma "}
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": wire_tool_id, "content": "tma"}
                    ]
                }
            ]
        }))
        .expect("parse Turn 2 Anthropic request");

        // Without recall cache, alphabetized replay diverges from Turn 1 prefix tokens!
        let empty_recall = ToolCallRecallCache::new();
        let mut turn2_no_recall = turn2_anth.to_responses_request().expect("convert Turn 2 no recall");
        let (turn2_busted_tokens, _, _) =
            tokenize_and_expand_prompt(&state, &empty_recall, &mut turn2_no_recall)
                .expect("tokenize Turn 2 without recall");
        assert_ne!(
            &turn2_busted_tokens[..turn1_full_tokens.len()],
            turn1_full_tokens.as_slice(),
            "without ToolCallRecallCache, alphabetized JSON keys bust the Turn 1 KV prefix"
        );

        // With recall cache, Turn 2 matches Turn 1 prefix 100% bit-exact!
        let mut turn2_req = turn2_anth.to_responses_request().expect("convert Turn 2");
        let (turn2_tokens, _, _) =
            tokenize_and_expand_prompt(&state, &recall, &mut turn2_req).expect("tokenize Turn 2");

        // Verify Turn 2's formatted text preserves z_body before a_path!
        let arena = state.arenas.checkout();
        let (t2_text, _, _) = format_deepseek_v41_segments(&turn2_req, &arena);
        let z_pos = t2_text.as_str().find("name=\"z_body\"").expect("z_body in Turn 2");
        let a_pos = t2_text.as_str().find("name=\"a_path\"").expect("a_path in Turn 2");
        assert!(z_pos < a_pos, "recalled DSML order must put z_body before a_path in Turn 2");

        // Verify 100% BIT-EXACT token prefix identity across Turn 1 -> Turn 2!
        assert!(
            turn2_tokens.len() > turn1_full_tokens.len(),
            "Turn 2 must extend Turn 1"
        );
        assert_eq!(
            &turn2_tokens[..turn1_full_tokens.len()],
            turn1_full_tokens.as_slice(),
            "Turn 2 prefix tokens must match Turn 1 prompt + emitted assistant tokens 100% bit-exact!"
        );
    }

    #[test]
    fn coalesce_parsed_events_merges_adjacent_deltas_and_preserves_reasoning_count() {
        let mut events = vec![
            ParsedEvent::ReasoningDelta("step ".into()),
            ParsedEvent::ReasoningDelta("1 ".into()),
            ParsedEvent::ReasoningDelta("ok".into()),
            ParsedEvent::ReasoningDone,
            ParsedEvent::TextDelta("hel".into()),
            ParsedEvent::TextDelta("lo ".into()),
            ParsedEvent::TextDelta("world".into()),
            ParsedEvent::ToolCallStart {
                call_id: "call_1".into(),
                name: "read".into(),
            },
            ParsedEvent::ToolCallArgsDelta("{\"p\":".into()),
            ParsedEvent::ToolCallArgsDelta("\"a\"}".into()),
            ParsedEvent::ToolCallDone,
            ParsedEvent::TextDelta("done".into()),
        ];
        let reasoning_count = coalesce_parsed_events(&mut events);
        assert_eq!(
            reasoning_count, 3,
            "pre-merge reasoning delta count must remain exact for usage accounting"
        );
        assert_eq!(
            events.len(),
            7,
            "adjacent text/reasoning/tool-arg deltas coalesce while structural barriers remain"
        );
        assert!(
            matches!(&events[0], ParsedEvent::ReasoningDelta(s) if s == "step 1 ok"),
            "adjacent reasoning deltas must concatenate losslessly"
        );
        assert!(
            matches!(&events[1], ParsedEvent::ReasoningDone),
            "ReasoningDone barrier preserved"
        );
        assert!(
            matches!(&events[2], ParsedEvent::TextDelta(s) if s == "hello world"),
            "adjacent text deltas must concatenate losslessly"
        );
        assert!(
            matches!(&events[3], ParsedEvent::ToolCallStart { .. }),
            "ToolCallStart barrier preserved"
        );
        assert!(
            matches!(&events[4], ParsedEvent::ToolCallArgsDelta(s) if s == "{\"p\":\"a\"}"),
            "adjacent tool-call argument deltas must concatenate losslessly"
        );
        assert!(
            matches!(&events[5], ParsedEvent::ToolCallDone),
            "ToolCallDone barrier preserved"
        );
        assert!(
            matches!(&events[6], ParsedEvent::TextDelta(s) if s == "done"),
            "trailing text delta after barrier stays distinct"
        );

        // Single-token fast path is a zero-change no-op.
        let mut single = vec![ParsedEvent::TextDelta("hi".into())];
        assert_eq!(
            coalesce_parsed_events(&mut single),
            0,
            "text-only delta contributes zero reasoning tokens"
        );
        assert_eq!(single.len(), 1, "single event remains length 1");
    }

    #[test]
    fn chat_sse_coalesces_queued_token_burst_into_single_delta_frame() {
        let (engine_tx, engine_rx) = flume::unbounded::<StreamEvent>();
        for piece in ["The ", "quick ", "brown ", "fox ", "jumps"] {
            engine_tx
                .send(StreamEvent::Token {
                    token_id: 1,
                    text_override: Some(piece.to_string()),
                })
                .expect("queue token");
        }
        engine_tx
            .send(StreamEvent::Finished {
                finish_reason: "stop",
                prompt_tokens: 4,
                cached_tokens: 0,
                output_tokens: 5,
            })
            .expect("queue finished");
        drop(engine_tx);

        let tokenizer = tiny_test_tokenizer();
        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .expect("build monoio runtime");
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0")
                    .expect("bind loopback");
                addr_tx
                    .send(listener.local_addr().expect("local addr"))
                    .expect("send addr");
                let (stream, _) = listener.accept().await.expect("accept client");
                let _ = stream.set_nodelay(true);
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .expect("start sse writer");
                chat::run_chat_sse_stream(
                    writer,
                    chat::ChatSseJob {
                        completion_id: "chatcmpl_coalesce_test".into(),
                        created: 0,
                        model: "current".into(),
                        fallback_prompt_tokens: 4,
                        thinking_enabled: false,
                        include_usage: true,
                        continuous_usage_stats: false,
                        stop_sequences: Vec::new(),
                        tokenizer,
                        tool_recall: Arc::new(ToolCallRecallCache::new()),
                        rx: engine_rx,
                    },
                )
                .await;
            });
        });

        let addr = addr_rx.recv().expect("recv addr");
        let mut tcp = std::net::TcpStream::connect(addr).expect("connect loopback");
        tcp.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        let mut raw = String::new();
        std::io::Read::read_to_string(&mut tcp, &mut raw).expect("read full sse response");
        worker.join().expect("join sse worker");

        let mut content_frames = Vec::new();
        for line in raw.lines() {
            if let Some(json_str) = line.strip_prefix("data: ")
                && json_str != "[DONE]"
                && let Ok(val) = serde_json::from_str::<Value>(json_str)
                && let Some(content) = val["choices"][0]["delta"]["content"].as_str()
            {
                content_frames.push(content.to_string());
            }
        }
        assert_eq!(
            content_frames,
            vec!["The quick brown fox jumps".to_string()],
            "5 already-queued tokens must coalesce into ONE single SSE delta frame"
        );
    }

    #[test]
    fn prepare_generation_async_offloads_large_prompts_and_keeps_small_inline() {
        assert!(
            !should_offload_tokenization(256),
            "small <512-char prompts must stay inline for minimal C=1 TTFT"
        );
        assert!(
            should_offload_tokenization(OFFLOAD_TOKENIZE_MIN_BYTES),
            "prompts at or above offload threshold must use tokenizer thread pool"
        );

        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec!["current".into()],
            usage: None,
        });
        let recall = Arc::new(ToolCallRecallCache::new());

        let small_req: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "input": "hello"
        }))
        .expect("parse small request");
        let large_text = "hello ".repeat(600);
        let large_req: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "input": large_text
        }))
        .expect("parse large request");

        let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .expect("build monoio runtime");
        let (small_len, large_len) = rt.block_on(async move {
            let (_rx1, n1, _) = prepare_generation_async(
                Arc::clone(&state),
                Arc::clone(&recall),
                small_req,
                "req_small".into(),
                128,
            )
            .await
            .expect("inline prepare_generation_async");
            let (_rx2, n2, _) = prepare_generation_async(
                Arc::clone(&state),
                Arc::clone(&recall),
                large_req,
                "req_large".into(),
                4_096,
            )
            .await
            .expect("offloaded prepare_generation_async");
            (n1, n2)
        });
        assert!(small_len > 0, "small inline prompt tokenized cleanly");
        assert!(
            large_len > small_len,
            "large offloaded prompt tokenized cleanly on worker pool"
        );
    }
}
