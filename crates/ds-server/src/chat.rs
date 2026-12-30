//! `OpenAI` Chat Completions API (`POST /v1/chat/completions`) and shared streaming
//! stop-sequence matcher for both `/v1/responses` and `/v1/chat/completions`, running
//! natively on Monoio `io_uring` without Tokio or Axum.

use std::fmt::{self, Debug};
use std::sync::Arc;

use ds_engine::StreamEvent;
use ds_frontend::{
    ChatAssistantMessage, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionTokensDetails, ChatCompletionUsage, ChatPromptTokensDetails, ChatToolCall,
    ChatToolCallFunction, DeepSeekTokenizer, DeepSeekV41OutputParser, IncrementalDecoder,
    ParsedEvent, Thinking,
};
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use crate::http::{DispatchResult, HttpResponse, SseNext, SseWriter};
use crate::tool_recall::ToolCallRecallCache;
use crate::{
    AppState, MAX_SSE_COALESCE_TOKENS, coalesce_parsed_events, error_response,
    maybe_tap_request_trace, prepare_generation_async, unix_ts,
};

/// Streaming-safe stop sequence filter over visible assistant text.
///
/// Buffers at most `max_stop_bytes - 1` trailing bytes (always snapped to a UTF-8 char boundary)
/// so a stop sequence split across arbitrary token boundaries is never leaked to the client.
/// Zero buffering when `stops` is empty.
pub(crate) struct StopSequenceMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
    stopped: bool,
    matched_stop: Option<String>,
}

impl StopSequenceMatcher {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(std::string::String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            stopped: false,
            matched_stop: None,
        }
    }

    pub(crate) fn has_stops(&self) -> bool {
        !self.stops.is_empty()
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Take the exact stop string that triggered termination, if any.
    pub(crate) fn take_matched_stop(&mut self) -> Option<String> {
        self.matched_stop.take()
    }

    /// Push a visible text delta. Returns `(safe_to_emit, hit_stop)`.
    pub(crate) fn push(&mut self, delta: &str) -> (String, bool) {
        if self.stopped || delta.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (delta.to_string(), false);
        }

        self.pending.push_str(delta);

        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                let replace = match earliest {
                    None => true,
                    Some((cur_pos, cur_stop)) => {
                        pos < cur_pos || (pos == cur_pos && stop.len() > cur_stop.len())
                    }
                };
                if replace {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, stop)) = earliest {
            let emit = self.pending[..pos].to_string();
            self.matched_stop = Some(stop.to_string());
            self.pending.clear();
            self.stopped = true;
            return (emit, true);
        }

        let keep = self.max_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return (String::new(), false);
        }
        let mut split = self.pending.len() - keep;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.pending[..split].to_string();
        self.pending.drain(..split);
        (emit, false)
    }

    /// Flush any remaining buffered text when the stream finishes without hitting a stop sequence.
    pub(crate) fn flush(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Everything one streaming `/v1/chat/completions` request needs after admission.
pub struct ChatSseJob {
    /// `OpenAI` `completion.id` of this stream.
    pub completion_id: String,
    /// Unix timestamp recorded in the chunk `created` field.
    pub created: u64,
    /// Served model id reported in every chunk.
    pub model: String,
    /// Prompt token count to report when the engine never sends early prompt stats.
    pub fallback_prompt_tokens: usize,
    /// Whether ` response` reasoning parsing is enab led for this request.
    pub thinking_enabled: bool,
    /// Whether a final usage chunk is appended before `[DONE]`.
    pub include_usage: bool,
    /// Whether cumulative `usage` is also attached to each streamed delta chunk (`stream_options.continuous_usage_stats`).
    pub continuous_usage_stats: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental decorder for this stream.
    pub tokenizer: DeepSeekTokenizer,
    /// Shared tool-call recall cache populated on every completed DSML tool call.
    pub tool_recall: Arc<ToolCallRecallCache>,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for ChatSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatSseJob")
            .field("completion_id", &self.completion_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("include_usage", &self.include_usage)
            .field("continuous_usage_stats", &self.continuous_usage_stats)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}
pub(crate) async fn create_chat_completion_route(
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    body: Vec<u8>,
) -> DispatchResult {
    let body_len = body.len();
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    let chat_req: ChatCompletionRequest = match sonic_rs::from_slice(&body) {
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

    let resp_req = match chat_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, param)) => {
            return DispatchResult::Response(error_response(
                400,
                msg,
                "invalid_request_error",
                Some(param),
                "invalid_request",
            ));
        }
    };

    let model = resp_req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = chat_req.stream.unwrap_or(false);
    let include_usage = chat_req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let continuous_usage_stats = include_usage
        && chat_req
            .stream_options
            .as_ref()
            .and_then(|o| o.continuous_usage_stats)
            .unwrap_or(false);
    let stop_sequences = resp_req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) = match prepare_generation_async(
        Arc::clone(&state),
        Arc::clone(&tool_recall),
        resp_req,
        completion_id.clone(),
        body_len,
    )
    .await
    {
        Ok(v) => v,
        Err(resp) => return DispatchResult::Response(resp),
    };
    let rx = maybe_tap_request_trace("/v1/chat/completions", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        DispatchResult::StreamChat(ChatSseJob {
            completion_id,
            created,
            model,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            include_usage,
            continuous_usage_stats,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            tool_recall,
            rx,
        })
    } else {
        DispatchResult::Response(
            collect_non_streaming_chat_completion(ChatSseJob {
                completion_id,
                created,
                model,
                fallback_prompt_tokens: prompt_tokens_len,
                include_usage,
                continuous_usage_stats,
                thinking_enabled,
                stop_sequences,
                tokenizer: state.tokenizer.clone(),
                tool_recall,
                rx,
            })
            .await,
        )
    }
}

/// Accumulators of one non-streaming (`stream = false`) chat collection pass.
struct ChatAccum {
    reason_ing_text: String,
    content_text: String,
    tool_calls: Vec<ChatToolCall>,
    finish_reason: &'static str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
}

impl ChatAccum {
    /// Fresh accumulator with `fallback_prompt_tokens` as the prompt-token estimate.
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            reason_ing_text: String::new(),
            content_text: String::new(),
            tool_calls: Vec::new(),
            finish_reason: "stop",
            prompt_tokens: fallback_prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    /// Apply one parsed output event; `true` when a stop sequence matched.
    fn apply_parsed(&mut self, ev: ParsedEvent, stopper: &mut StopSequenceMatcher) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => {
                self.reasoning_tokens += 1;
                self.reason_ing_text.push_str(&d);
            }
            ParsedEvent::ReasoningDone | ParsedEvent::ToolCallDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.content_text.push_str(&safe);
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
                    self.content_text.push_str(&rem);
                }
                self.tool_calls.push(ChatToolCall {
                    id: call_id,
                    kind: "function".to_string(),
                    function: ChatToolCallFunction { name, arguments },
                });
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.content_text.push_str(&rem);
                }
                self.tool_calls.push(ChatToolCall {
                    id: call_id,
                    kind: "function".to_string(),
                    function: ChatToolCallFunction {
                        name,
                        arguments: String::new(),
                    },
                });
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if let Some(tc) = self.tool_calls.last_mut() {
                    tc.function.arguments.push_str(&delta);
                }
            }
        }
        false
    }

    /// Drian the parsed-event buffer; `true` when a stop sequence matched.
    fn apply_parsed_events(
        &mut self,
        events: &mut Vec<ParsedEvent>,
        stopper: &mut StopSequenceMatcher,
    ) -> bool {
        for pe in events.drain(..) {
            if self.apply_parsed(pe, stopper) {
                return true;
            }
        }
        false
    }

    /// Push the remaining buffered stop-sequence text, if any.
    fn flush_remaining(&mut self, stopper: &mut StopSequenceMatcher) {
        let rem = stopper.flush();
        if !rem.is_empty() {
            self.content_text.push_str(&rem);
        }
    }
}

/// Incremental decode + parse pipeline of one non-streaming chat completion.
struct ChatPipe {
    dec: IncrementalDecoder,
    piece_buf: String,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
}

impl ChatPipe {
    /// Feed one engine token (using token-ID matching when `text_override` is `None`).
    fn push_token_or_override(
        &mut self,
        token_id: u32,
        text_override: Option<String>,
        acc: &mut ChatAccum,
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
    fn apply(&mut self, ev: StreamEvent, acc: &mut ChatAccum) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                acc.prompt_tokens = pt;
                acc.cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.completion_tokens += 1;
                if self.push_token_or_override(token_id, text_override, acc) {
                    acc.finish_reason = "stop";
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason: engine_finish,
                prompt_tokens: pt,
                cached_tokens: ct,
                output_tokens: ot,
            } => {
                acc.prompt_tokens = pt;
                acc.cached_tokens = ct;
                acc.completion_tokens = ot;
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                let hit = acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    acc.flush_remaining(&mut self.stopper);
                }
                acc.finish_reason = if hit {
                    "stop"
                } else if engine_finish == "length" {
                    "length"
                } else if !acc.tool_calls.is_empty() {
                    "tool_calls"
                } else {
                    "stop"
                };
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

/// Collect a whole non-streaming chat completion (`stream = false`) into one JSON body.
async fn collect_non_streaming_chat_completion(job: ChatSseJob) -> HttpResponse {
    let ChatSseJob {
        completion_id,
        created,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
        ..
    } = job;
    let mut pipe = ChatPipe {
        dec: tokenizer.incremental_decoder(),
        piece_buf: String::with_capacity(64),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
    };
    let mut acc = ChatAccum::new(fallback_prompt_tokens);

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

    let content = if acc.content_text.is_empty() && !acc.tool_calls.is_empty() {
        None
    } else {
        Some(acc.content_text)
    };
    let reasoning_content = if acc.reason_ing_text.is_empty() {
        None
    } else {
        Some(acc.reason_ing_text)
    };
    let tool_calls_opt = if acc.tool_calls.is_empty() {
        None
    } else {
        Some(acc.tool_calls)
    };

    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatAssistantMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls: tool_calls_opt,
            },
            logprobs: None,
            finish_reason: acc.finish_reason,
        }],
        usage: ChatCompletionUsage {
            prompt_tokens: acc.prompt_tokens,
            completion_tokens: acc.completion_tokens,
            total_tokens: acc.prompt_tokens + acc.completion_tokens,
            prompt_tokens_details: ChatPromptTokensDetails {
                cached_tokens: acc.cached_tokens,
            },
            completion_tokens_details: ChatCompletionTokensDetails {
                reasoning_tokens: acc.reasoning_tokens,
            },
        },
    };
    HttpResponse::json(200, &resp)
}


/// Borrowed zero-allocation wire view of `ChatCompletionChunk` (schema-identical JSON).
#[derive(Serialize)]
struct ChatChunkBorrowed<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: &'a [ChatChoiceBorrowed<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<&'a ChatCompletionUsage>,
}

/// Borrowed zero-allocation wire view of `ChatCompletionChunkChoice`.
#[derive(Serialize)]
struct ChatChoiceBorrowed<'a> {
    index: u32,
    delta: ChatDeltaBorrowed<'a>,
    logprobs: Option<()>,
    finish_reason: Option<&'static str>,
}

/// Borrowed zero-allocation wire view of `ChatCompletionDelta`.
#[derive(Serialize, Default)]
struct ChatDeltaBorrowed<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[ChatToolCallDeltaBorrowed<'a>; 1]>,
}

/// Borrowed zero-allocation wire view of `ChatToolCallDelta`.
#[derive(Serialize)]
struct ChatToolCallDeltaBorrowed<'a> {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    function: ChatToolCallFunctionDeltaBorrowed<'a>,
}

/// Borrowed zero-allocation wire view of `ChatToolCallFunctionDelta`.
#[derive(Serialize)]
struct ChatToolCallFunctionDeltaBorrowed<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    arguments: &'a str,
}

async fn write_chat_chunk(
    writer: &mut SseWriter,
    completion_id: &str,
    created: u64,
    model: &str,
    choices: &[ChatChoiceBorrowed<'_>],
    usage: Option<&ChatCompletionUsage>,
) -> bool {
    let chunk = ChatChunkBorrowed {
        id: completion_id,
        object: "chat.completion.chunk",
        created,
        model,
        choices,
        usage,
    };
    writer.send_json_event(None, &chunk).await
}

/// Stream-side accumulators of one `/v1/chat/completions` SSE run.
struct ChatDrain {
    dec: IncrementalDecoder,
    piece_buf: String,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
    tool_recall: Arc<ToolCallRecallCache>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    tool_call_index: u32,
    finish_reason: &'static str,
    continuous_usage: bool,
}

/// Identifies the chunk stream one drain writes into (`id`, `created`, `model` fields).
struct ChatChunkTarget {
    completion_id: String,
    created: u64,
    model: String,
}

impl ChatDrain {
    /// `usage` block for the collected counters (emitted when `include_usage` is set).
    fn usage_snapshot(&self) -> ChatCompletionUsage {
        ChatCompletionUsage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.prompt_tokens + self.completion_tokens,
            prompt_tokens_details: ChatPromptTokensDetails {
                cached_tokens: self.cached_tokens,
            },
            completion_tokens_details: ChatCompletionTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
        }
    }
}

/// Write one chat chunk carrying `delta` for the single choice this server emits.
async fn write_chat_delta_chunk(
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    delta: ChatDeltaBorrowed<'_>,
    usage: Option<&ChatCompletionUsage>,
) -> bool {
    let choice = [ChatChoiceBorrowed {
        index: 0,
        delta,
        logprobs: None,
        finish_reason: None,
    }];
    write_chat_chunk(
        writer,
        &target.completion_id,
        target.created,
        &target.model,
        &choice,
        usage,
    )
    .await
}

/// Write the chunk that carries one complete tool call at `index`.
async fn write_chat_tool_chunk(
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    index: u32,
    call_id: &str,
    name: &str,
    arguments: &str,
    usage: Option<&ChatCompletionUsage>,
) -> bool {
    write_chat_delta_chunk(
        writer,
        target,
        ChatDeltaBorrowed {
            tool_calls: Some([ChatToolCallDeltaBorrowed {
                index,
                id: Some(call_id),
                kind: Some("function"),
                function: ChatToolCallFunctionDeltaBorrowed {
                    name: Some(name),
                    arguments,
                },
            }]),
            ..Default::default()
        },
        usage,
    )
    .await
}

async fn write_chat_tool_args_delta(
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    index: u32,
    arguments: &str,
    usage: Option<&ChatCompletionUsage>,
) -> bool {
    write_chat_delta_chunk(
        writer,
        target,
        ChatDeltaBorrowed {
            tool_calls: Some([ChatToolCallDeltaBorrowed {
                index,
                id: None,
                kind: None,
                function: ChatToolCallFunctionDeltaBorrowed {
                    name: None,
                    arguments,
                },
            }]),
            ..Default::default()
        },
        usage,
    )
    .await
}

/// Apply parsed output events, writing one chat chunk per event to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
async fn dispatch_chat_parsed(
    d: &mut ChatDrain,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
) -> (bool, bool) {
    d.reasoning_tokens += coalesce_parsed_events(&mut d.parsed_events);
    let usage = d.continuous_usage.then(|| d.usage_snapshot());
    for pe in d.parsed_events.drain(..) {
        match pe {
            ParsedEvent::ReasoningDelta(delta) => {
                let chunk = ChatDeltaBorrowed {
                    reasoning_content: Some(&delta),
                    ..Default::default()
                };
                if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                    return (false, false);
                }
            }
            ParsedEvent::ReasoningDone => {}
            ParsedEvent::TextDelta(delta) => {
                if d.stopper.has_stops() {
                    let (safe, hit) = d.stopper.push(&delta);
                    if !safe.is_empty() {
                        let chunk = ChatDeltaBorrowed {
                            content: Some(&safe),
                            ..Default::default()
                        };
                        if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                            return (false, false);
                        }
                    }
                    if hit {
                        return (true, true);
                    }
                } else if !delta.is_empty() {
                    let chunk = ChatDeltaBorrowed {
                        content: Some(&delta),
                        ..Default::default()
                    };
                    if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                        return (false, false);
                    }
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = d.stopper.flush();
                if !rem.is_empty() {
                    let chunk = ChatDeltaBorrowed {
                        content: Some(&rem),
                        ..Default::default()
                    };
                    if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                        return (false, false);
                    }
                }
                let idx = d.tool_call_index;
                d.tool_call_index += 1;
                if !write_chat_tool_chunk(
                    writer,
                    target,
                    idx,
                    &call_id,
                    &name,
                    &arguments,
                    usage.as_ref(),
                )
                .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = d.stopper.flush();
                if !rem.is_empty() {
                    let chunk = ChatDeltaBorrowed {
                        content: Some(&rem),
                        ..Default::default()
                    };
                    if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                        return (false, false);
                    }
                }
                let idx = d.tool_call_index;
                if !write_chat_tool_chunk(writer, target, idx, &call_id, &name, "", usage.as_ref())
                    .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                let idx = d.tool_call_index;
                if !write_chat_tool_args_delta(writer, target, idx, &delta, usage.as_ref()).await {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallDone => {
                d.tool_call_index += 1;
            }
        }
    }
    (true, false)
}

/// Outcome of draining one chat-completion SSE stream.
enum ChatDrainOutcome {
    /// Write the terminal chunk (plus the usage chunk when requested) and `[DONE]`, then finish.
    Finished,
    /// The `error` frame and `[DONE]` were already written; only `finish` remains.
    Failed,
    /// The client disconnected; nothing more may be written.
    ClientDisconnected,
}

#[inline]
fn push_chat_token(d: &mut ChatDrain, token_id: u32, text_override: Option<String>) {
    d.completion_tokens += 1;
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
fn drain_queued_chat_tokens(
    d: &mut ChatDrain,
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
                push_chat_token(d, next_tid, next_override);
                drained += 1;
            }
            Ok(StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            }) => {
                d.prompt_tokens = pt;
                d.cached_tokens = ct;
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

/// Drian engine events into chat-completion chunks until the stream closests.
///
/// Returns [`ChatDrainOutcome::Finished`] when the caller still has to write the terminal chunk,
/// the optional usage chunk and `[DONE]`.
async fn drian_chat_events(
    d: &mut ChatDrain,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    rx: &flume::Receiver<StreamEvent>,
) -> ChatDrainOutcome {
    let mut pending_ev: Option<StreamEvent> = None;
    loop {
        let ev = match pending_ev.take() {
            Some(ev) => ev,
            None => match writer.next_event(rx).await {
                SseNext::Event(ev) => ev,
                SseNext::StreamClosed => return ChatDrainOutcome::Finished,
                SseNext::ClientDisconnected => return ChatDrainOutcome::ClientDisconnected,
            },
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                d.prompt_tokens = pt;
                d.cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                d.parsed_events.clear();
                push_chat_token(d, token_id, text_override);
                let (next_pending, stream_closed) = drain_queued_chat_tokens(d, rx);
                pending_ev = next_pending;
                let completed = d.parser.take_completed_dsml();
                if !completed.is_empty() {
                    d.tool_recall.record_completed_calls(completed);
                }
                let (open, hit) = dispatch_chat_parsed(d, writer, target).await;
                if !open {
                    return ChatDrainOutcome::ClientDisconnected;
                }
                if hit {
                    d.finish_reason = "stop";
                    return ChatDrainOutcome::Finished;
                }
                if stream_closed {
                    return ChatDrainOutcome::Finished;
                }
            }
            StreamEvent::Finished {
                finish_reason: engine_finish,
                prompt_tokens: pt,
                cached_tokens: ct,
                output_tokens: ot,
            } => {
                return finish_chat_drain(d, writer, target, engine_finish, pt, ct, ot).await;
            }
            StreamEvent::Error(msg) => {
                let err_payload = json!({
                    "error": {
                        "message": msg,
                        "type": "server_error",
                        "param": null,
                        "code": "server_error",
                    }
                })
                .to_string();
                let _ = writer.send_event(Some("error"), &err_payload).await;
                let _ = writer.send_event(None, "[DONE]").await;
                return ChatDrainOutcome::Failed;
            }
        }
    }
}

/// Write the initial assistant role chunk that opens a chat-completion stream.
async fn write_chat_role_chunk(writer: &mut SseWriter, target: &ChatChunkTarget) -> bool {
    let choice = [ChatChoiceBorrowed {
        index: 0,
        delta: ChatDeltaBorrowed {
            role: Some("assistant"),
            ..Default::default()
        },
        logprobs: None,
        finish_reason: None,
    }];
    write_chat_chunk(
        writer,
        &target.completion_id,
        target.created,
        &target.model,
        &choice,
        None,
    )
    .await
}

/// Finishes one drained chat stream: flush the parser, apply the final events, and pick the
/// `finish_reason` reported in the terminal chunk.
async fn finish_chat_drain(
    d: &mut ChatDrain,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    engine_finish: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> ChatDrainOutcome {
    d.prompt_tokens = prompt_tokens;
    d.cached_tokens = cached_tokens;
    d.completion_tokens = output_tokens;
    let tail = d.dec.flush();
    if !tail.is_empty() {
        d.parser.push(&tail, &mut d.parsed_events);
    }
    d.parser.finish(&mut d.parsed_events);
    let completed = d.parser.take_completed_dsml();
    if !completed.is_empty() {
        d.tool_recall.record_completed_calls(completed);
    }
    let (open, hit) = dispatch_chat_parsed(d, writer, target).await;
    if !open {
        return ChatDrainOutcome::ClientDisconnected;
    }
    if !hit {
        let rem = d.stopper.flush();
        if !rem.is_empty() {
            let chunk = ChatDeltaBorrowed {
                content: Some(&rem),
                ..Default::default()
            };
            let usage = d.continuous_usage.then(|| d.usage_snapshot());
            if !write_chat_delta_chunk(writer, target, chunk, usage.as_ref()).await {
                return ChatDrainOutcome::ClientDisconnected;
            }
        }
    }
    d.finish_reason = if hit {
        "stop"
    } else if engine_finish == "length" {
        "length"
    } else if d.tool_call_index > 0 {
        "tool_calls"
    } else {
        "stop"
    };
    ChatDrainOutcome::Finished
}
/// Drian one `/v1/chat/completions` engine stream into `OpenAI` chat-completion chunks.
pub(crate) async fn run_chat_sse_stream(mut writer: SseWriter, job: ChatSseJob) {
    let ChatSseJob {
        completion_id,
        created,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        include_usage,
        continuous_usage_stats,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
    } = job;
    let target = ChatChunkTarget {
        completion_id,
        created,
        model,
    };

    // Initial assistant role delta chunk (standard OpenAI Chat Completions SSE contract)
    if !write_chat_role_chunk(&mut writer, &target).await {
        return;
    }
    let mut d = ChatDrain {
        dec: tokenizer.incremental_decoder(),
        piece_buf: String::with_capacity(64),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
        tool_recall,
        prompt_tokens: fallback_prompt_tokens,
        cached_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        tool_call_index: 0,
        finish_reason: "stop",
        continuous_usage: include_usage && continuous_usage_stats,
    };
    let outcome = drian_chat_events(&mut d, &mut writer, &target, &rx).await;
    drop(rx);
    let completed = d.parser.take_completed_dsml();
    if !completed.is_empty() {
        d.tool_recall.record_completed_calls(completed);
    }
    match outcome {
        ChatDrainOutcome::Finished => {}
        ChatDrainOutcome::Failed => {
            tracing::error!(
                request_id = %target.completion_id,
                output_tokens = d.completion_tokens,
                "chat SSE stream failed"
            );
            // The `error` frame and `[DONE]` are already written; only the socket closes here.
            writer.finish().await;
            return;
        }
        ChatDrainOutcome::ClientDisconnected => {
            tracing::warn!(
                request_id = %target.completion_id,
                output_tokens = d.completion_tokens,
                "chat SSE client disconnected mid-stream; cancelling request"
            );
            return;
        }
    }

    let final_choice = [ChatChoiceBorrowed {
        index: 0,
        delta: ChatDeltaBorrowed::default(),
        logprobs: None,
        finish_reason: Some(d.finish_reason),
    }];
    if !write_chat_chunk(
        &mut writer,
        &target.completion_id,
        target.created,
        &target.model,
        &final_choice,
        None,
    )
    .await
    {
        return;
    }
    if include_usage {
        let usage = d.usage_snapshot();
        let _ = write_chat_chunk(
            &mut writer,
            &target.completion_id,
            target.created,
            &target.model,
            &[],
            Some(&usage),
        )
        .await;
    }
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}
