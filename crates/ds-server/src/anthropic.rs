//! Native `Anthropic` Messages API handlers (`POST /v1/messages` and
//! `POST /v1/messages/count_tokens`) running natively on Monoio `io_uring`.

use std::fmt::{self, Debug};
use std::sync::Arc;

use ds_engine::StreamEvent;
use ds_frontend::{
    ANTHROPIC_THINKING_SIGNATURE, AnthropicCountTokensResponse, AnthropicErrorBody,
    AnthropicErrorEnvelope, AnthropicMessageResponse, AnthropicMessagesRequest,
    AnthropicResponseBlock, AnthropicUsage, DeepSeekTokenizer, DeepSeekV41OutputParser,
    IncrementalDecoder, ParsedEvent, Thinking,
};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::anthropic_sse_fsm::{AnthropicSseEffect, AnthropicSseInput, AnthropicSseMachine};
use crate::chat::StopSequenceMatcher;
use crate::http::{DispatchResult, HttpResponse, SseNext, SseWriter};
use crate::tool_recall::ToolCallRecallCache;
use crate::{
    AppState, maybe_tap_request_trace, prepare_generation_inner, tokenize_and_expand_prompt,
};

/// Everything one streaming `POST /v1/messages` request needs after admission.
pub struct AnthropicSseJob {
    /// Unique `Anthropic` message ID (`msg_...`).
    pub message_id: String,
    /// Served model identifier echoed in `message_start`.
    pub model: String,
    /// Prompt token count fallback when `PromptStats` does not arrive before tokens.
    pub fallback_prompt_tokens: usize,
    /// Whether `</think>` reasoning parsing starts enabled for this generation.
    pub thinking_enabled: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental UTF-8 decoder.
    pub tokenizer: DeepSeekTokenizer,
    /// Tool-call recall cache populated on every completed DSML invoke.
    pub tool_recall: Arc<ToolCallRecallCache>,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for AnthropicSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicSseJob")
            .field("message_id", &self.message_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}

/// Build an `Anthropic`-spec error response (`{"type":"error","error":{"type":"...","message":"..."}}`).
pub(crate) fn anthropic_error_response(
    status: u16,
    err_type: &'static str,
    message: impl Into<String>,
) -> HttpResponse {
    let msg = message.into();
    if status >= 500 {
        tracing::error!(status, err_type, message = %msg, "Anthropic HTTP server error");
    } else if status >= 400 {
        tracing::warn!(status, err_type, message = %msg, "Anthropic HTTP client error");
    }
    HttpResponse::json(
        status,
        &AnthropicErrorEnvelope {
            kind: "error",
            error: AnthropicErrorBody {
                kind: err_type,
                message: msg,
            },
        },
    )
}

/// Deterministically rewrite a parser `call_...` identifier into an `Anthropic` `toolu_...` ID.
pub(crate) fn to_anthropic_tool_id(parser_call_id: &str) -> String {
    if parser_call_id.starts_with("toolu_") {
        parser_call_id.to_string()
    } else if let Some(rest) = parser_call_id.strip_prefix("call_") {
        format!("toolu_{rest}")
    } else {
        format!("toolu_{parser_call_id}")
    }
}

/// Handle `POST /v1/messages` (streaming SSE and non-streaming JSON).
pub(crate) async fn create_messages_route(
    state: Arc<AppState>,
    tool_recall: Arc<ToolCallRecallCache>,
    body: Vec<u8>,
) -> DispatchResult {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    let anth_req: AnthropicMessagesRequest = match sonic_rs::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(anthropic_error_response(
                400,
                "invalid_request_error",
                format!("Failed to deserialize the JSON body into the target type: {e}"),
            ));
        }
    };
    if anth_req.max_tokens == Some(0) {
        return DispatchResult::Response(anthropic_error_response(
            400,
            "invalid_request_error",
            "max_tokens must be greater than 0",
        ));
    }

    let mut resp_req = match anth_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, _param)) => {
            return DispatchResult::Response(anthropic_error_response(
                400,
                "invalid_request_error",
                msg,
            ));
        }
    };

    let model = resp_req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = anth_req.stream.unwrap_or(false);
    let stop_sequences = resp_req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let message_id = format!("msg_{}", Uuid::new_v4().simple());

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation_inner(&state, &tool_recall, &mut resp_req, message_id.clone()) {
            Ok(v) => v,
            Err(err) => return DispatchResult::Response(err.into_anthropic_response()),
        };
    let rx = maybe_tap_request_trace("/v1/messages", trace_body, prompt_tokens_len, rx);

    let job = AnthropicSseJob {
        message_id,
        model,
        fallback_prompt_tokens: prompt_tokens_len,
        thinking_enabled,
        stop_sequences,
        tokenizer: state.tokenizer.clone(),
        tool_recall,
        rx,
    };

    if stream_mode {
        DispatchResult::StreamAnthropic(job)
    } else {
        DispatchResult::Response(collect_non_streaming_message(job).await)
    }
}

/// Handle `POST /v1/messages/count_tokens`.
///
/// Runs the exact same billing-header sanitization, `ToolCallRecallCache` recall, prompt
/// tokenization, and multimodal image placeholder expansion as `POST /v1/messages`.
pub(crate) fn count_tokens_route(
    state: &AppState,
    tool_recall: &ToolCallRecallCache,
    body: Vec<u8>,
) -> HttpResponse {
    let anth_req: AnthropicMessagesRequest = match sonic_rs::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error_response(
                400,
                "invalid_request_error",
                format!("Failed to deserialize the JSON body into the target type: {e}"),
            );
        }
    };
    let mut resp_req = match anth_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, _param)) => {
            return anthropic_error_response(400, "invalid_request_error", msg);
        }
    };
    match tokenize_and_expand_prompt(state, tool_recall, &mut resp_req) {
        Ok((prompt_tokens, _thinking, _images)) => HttpResponse::json(
            200,
            &AnthropicCountTokensResponse {
                input_tokens: prompt_tokens.len(),
            },
        ),
        Err(err) => err.into_anthropic_response(),
    }
}

struct AnthropicNonStreamAccum {
    thinking_text: String,
    visible_text: String,
    tool_uses: Vec<(String, String, String)>,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

impl AnthropicNonStreamAccum {
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            thinking_text: String::new(),
            visible_text: String::new(),
            tool_uses: Vec::new(),
            prompt_tokens: fallback_prompt_tokens,
            cached_tokens: 0,
            output_tokens: 0,
            stop_reason: "end_turn",
            stop_sequence: None,
        }
    }

    fn apply_parsed(&mut self, ev: ParsedEvent, stopper: &mut StopSequenceMatcher) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => self.thinking_text.push_str(&d),
            ParsedEvent::ReasoningDone | ParsedEvent::ToolCallDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.visible_text.push_str(&safe);
                }
                if hit {
                    self.stop_sequence = stopper.take_matched_stop();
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
                    self.visible_text.push_str(&rem);
                }
                self.tool_uses
                    .push((to_anthropic_tool_id(&call_id), name, arguments));
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.visible_text.push_str(&rem);
                }
                self.tool_uses
                    .push((to_anthropic_tool_id(&call_id), name, String::new()));
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if let Some((_, _, args)) = self.tool_uses.last_mut() {
                    args.push_str(&delta);
                }
            }
        }
        false
    }

    fn apply_events(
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

    fn build_content(&mut self) -> Vec<AnthropicResponseBlock> {
        let mut blocks = Vec::new();
        if !self.thinking_text.is_empty() {
            blocks.push(AnthropicResponseBlock::Thinking {
                thinking: std::mem::take(&mut self.thinking_text),
                signature: ANTHROPIC_THINKING_SIGNATURE.to_string(),
            });
        }
        if !self.visible_text.is_empty() {
            blocks.push(AnthropicResponseBlock::Text {
                text: std::mem::take(&mut self.visible_text),
            });
        }
        for (id, name, arguments) in std::mem::take(&mut self.tool_uses) {
            let input = match serde_json::from_str::<Value>(&arguments) {
                Ok(obj @ Value::Object(_)) => obj,
                _ => Value::Object(Map::new()),
            };
            blocks.push(AnthropicResponseBlock::ToolUse { id, name, input });
        }
        blocks
    }
}

struct AnthropicNonStreamPipe {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
    tool_recall: Arc<ToolCallRecallCache>,
}

impl AnthropicNonStreamPipe {
    fn record_dsml(&mut self) {
        let completed = self.parser.take_completed_dsml();
        if !completed.is_empty() {
            self.tool_recall
                .record_completed_calls_with_id_map(completed, to_anthropic_tool_id);
        }
    }

    fn apply_event(
        &mut self,
        ev: StreamEvent,
        acc: &mut AnthropicNonStreamAccum,
    ) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                acc.prompt_tokens = prompt_tokens;
                acc.cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.output_tokens += 1;
                self.parsed_events.clear();
                if let Some(piece) = text_override {
                    self.parser.push(&piece, &mut self.parsed_events);
                } else {
                    let piece = self.dec.push_token(token_id);
                    self.parser
                        .push_token(token_id, &piece, &mut self.parsed_events);
                }
                self.record_dsml();
                if acc.apply_events(&mut self.parsed_events, &mut self.stopper) {
                    acc.stop_reason = "stop_sequence";
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                acc.prompt_tokens = prompt_tokens;
                acc.cached_tokens = cached_tokens;
                acc.output_tokens = output_tokens;
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                self.record_dsml();
                let hit = acc.apply_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    let rem = self.stopper.flush();
                    if !rem.is_empty() {
                        acc.visible_text.push_str(&rem);
                    }
                }
                acc.stop_reason = if hit {
                    "stop_sequence"
                } else if finish_reason == "length" {
                    "max_tokens"
                } else if !acc.tool_uses.is_empty() {
                    "tool_use"
                } else {
                    "end_turn"
                };
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

async fn collect_non_streaming_message(job: AnthropicSseJob) -> HttpResponse {
    let AnthropicSseJob {
        message_id,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
    } = job;

    let mut pipe = AnthropicNonStreamPipe {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
        tool_recall,
    };
    let mut acc = AnthropicNonStreamAccum::new(fallback_prompt_tokens);

    while let Ok(ev) = rx.recv_async().await {
        match pipe.apply_event(ev, &mut acc) {
            Ok(true) => {}
            Ok(false) => break,
            Err(msg) => return anthropic_error_response(500, "api_error", msg),
        }
    }
    drop(rx);
    pipe.record_dsml();
    if !pipe.stopper.is_stopped() {
        let rem = pipe.stopper.flush();
        if !rem.is_empty() {
            acc.visible_text.push_str(&rem);
        }
    }

    let resp = AnthropicMessageResponse {
        id: message_id,
        kind: "message",
        role: "assistant",
        model,
        content: acc.build_content(),
        stop_reason: Some(acc.stop_reason),
        stop_sequence: acc.stop_sequence,
        usage: AnthropicUsage {
            input_tokens: acc.prompt_tokens.saturating_sub(acc.cached_tokens),
            output_tokens: acc.output_tokens,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: acc.cached_tokens,
        },
    };
    HttpResponse::json(200, &resp)
}

async fn perform_anthropic_effects(
    writer: &mut SseWriter,
    effects: Vec<AnthropicSseEffect>,
) -> bool {
    for eff in effects {
        if !writer.send_json_event(Some(eff.event), &eff.data).await {
            return false;
        }
    }
    true
}

struct AnthropicStreamState {
    fsm: AnthropicSseMachine,
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
    tool_recall: Arc<ToolCallRecallCache>,
    started: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    tool_use_count: usize,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

impl AnthropicStreamState {
    async fn ensure_started(&mut self, writer: &mut SseWriter) -> bool {
        if self.started {
            return true;
        }
        self.started = true;
        let uncached = self.prompt_tokens.saturating_sub(self.cached_tokens);
        perform_anthropic_effects(
            writer,
            self.fsm.step(AnthropicSseInput::Start {
                input_tokens: uncached,
                cache_read_input_tokens: self.cached_tokens,
            }),
        )
        .await
    }

    fn record_completed_dsml(&mut self) {
        let completed = self.parser.take_completed_dsml();
        if !completed.is_empty() {
            self.tool_recall
                .record_completed_calls_with_id_map(completed, to_anthropic_tool_id);
        }
    }

    async fn emit(&mut self, writer: &mut SseWriter, input: AnthropicSseInput) -> bool {
        perform_anthropic_effects(writer, self.fsm.step(input)).await
    }

    async fn flush_pending_text(&mut self, writer: &mut SseWriter) -> bool {
        let rem = self.stopper.flush();
        if rem.is_empty() {
            return true;
        }
        self.emit(writer, AnthropicSseInput::TextDelta(rem)).await
    }

    async fn dispatch_parsed(&mut self, writer: &mut SseWriter) -> (bool, bool) {
        let events = std::mem::take(&mut self.parsed_events);
        for pe in events {
            match pe {
                ParsedEvent::ReasoningDelta(d) => {
                    if !self.emit(writer, AnthropicSseInput::ThinkingDelta(d)).await {
                        return (false, false);
                    }
                }
                ParsedEvent::ReasoningDone => {
                    if !self.emit(writer, AnthropicSseInput::ThinkingDone).await {
                        return (false, false);
                    }
                }
                ParsedEvent::TextDelta(d) => {
                    let (safe, hit) = self.stopper.push(&d);
                    if !safe.is_empty()
                        && !self.emit(writer, AnthropicSseInput::TextDelta(safe)).await
                    {
                        return (false, false);
                    }
                    if hit {
                        self.stop_sequence = self.stopper.take_matched_stop();
                        return (true, true);
                    }
                }
                ParsedEvent::ToolCall {
                    call_id,
                    name,
                    arguments,
                } => {
                    if !self.flush_pending_text(writer).await {
                        return (false, false);
                    }
                    self.tool_use_count += 1;
                    let id = to_anthropic_tool_id(&call_id);
                    let input = AnthropicSseInput::ToolUseComplete {
                        id,
                        name,
                        input_json: arguments,
                    };
                    if !self.emit(writer, input).await {
                        return (false, false);
                    }
                }
                ParsedEvent::ToolCallStart { call_id, name } => {
                    if !self.flush_pending_text(writer).await {
                        return (false, false);
                    }
                    self.tool_use_count += 1;
                    let id = to_anthropic_tool_id(&call_id);
                    if !self
                        .emit(writer, AnthropicSseInput::ToolUseStart { id, name })
                        .await
                    {
                        return (false, false);
                    }
                }
                ParsedEvent::ToolCallArgsDelta(delta) => {
                    if !self
                        .emit(writer, AnthropicSseInput::ToolUseInputDelta(delta))
                        .await
                    {
                        return (false, false);
                    }
                }
                ParsedEvent::ToolCallDone => {
                    if !self.emit(writer, AnthropicSseInput::ToolUseDone).await {
                        return (false, false);
                    }
                }
            }
        }
        (true, false)
    }

    async fn finish_engine_stream(
        &mut self,
        writer: &mut SseWriter,
        finish_reason: &str,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    ) -> AnthropicDrainOutcome {
        self.prompt_tokens = prompt_tokens;
        self.cached_tokens = cached_tokens;
        self.output_tokens = output_tokens;
        if !self.ensure_started(writer).await {
            return AnthropicDrainOutcome::ClientDisconnected;
        }
        let tail = self.dec.flush();
        if !tail.is_empty() {
            self.parser.push(&tail, &mut self.parsed_events);
        }
        self.parser.finish(&mut self.parsed_events);
        self.record_completed_dsml();
        let (open, hit) = self.dispatch_parsed(writer).await;
        if !open {
            return AnthropicDrainOutcome::ClientDisconnected;
        }
        if !hit && !self.flush_pending_text(writer).await {
            return AnthropicDrainOutcome::ClientDisconnected;
        }
        self.stop_reason = if hit {
            "stop_sequence"
        } else if finish_reason == "length" {
            "max_tokens"
        } else if self.tool_use_count > 0 {
            "tool_use"
        } else {
            "end_turn"
        };
        AnthropicDrainOutcome::Finished
    }
}

enum AnthropicDrainOutcome {
    Finished,
    Failed,
    ClientDisconnected,
}

async fn drain_anthropic_events(
    st: &mut AnthropicStreamState,
    writer: &mut SseWriter,
    rx: &flume::Receiver<StreamEvent>,
    msg_id_log: &str,
) -> AnthropicDrainOutcome {
    loop {
        let ev = match writer.next_event(rx).await {
            SseNext::Event(ev) => ev,
            SseNext::StreamClosed => return AnthropicDrainOutcome::Finished,
            SseNext::ClientDisconnected => return AnthropicDrainOutcome::ClientDisconnected,
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                st.prompt_tokens = prompt_tokens;
                st.cached_tokens = cached_tokens;
                if !st.ensure_started(writer).await {
                    return AnthropicDrainOutcome::ClientDisconnected;
                }
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                if !st.ensure_started(writer).await {
                    return AnthropicDrainOutcome::ClientDisconnected;
                }
                st.output_tokens += 1;
                st.parsed_events.clear();
                if let Some(piece) = text_override {
                    st.parser.push(&piece, &mut st.parsed_events);
                } else {
                    let piece = st.dec.push_token(token_id);
                    st.parser.push_token(token_id, &piece, &mut st.parsed_events);
                }
                st.record_completed_dsml();
                let (open, hit) = st.dispatch_parsed(writer).await;
                if !open {
                    return AnthropicDrainOutcome::ClientDisconnected;
                }
                if hit {
                    st.stop_reason = "stop_sequence";
                    return AnthropicDrainOutcome::Finished;
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                return st
                    .finish_engine_stream(
                        writer,
                        &finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        output_tokens,
                    )
                    .await;
            }
            StreamEvent::Error(msg) => {
                tracing::error!(
                    request_id = %msg_id_log,
                    output_tokens = st.output_tokens,
                    error = %msg,
                    "Anthropic SSE stream failed"
                );
                let _ = st
                    .emit(
                        writer,
                        AnthropicSseInput::Error {
                            err_type: "api_error",
                            message: msg,
                        },
                    )
                    .await;
                return AnthropicDrainOutcome::Failed;
            }
        }
    }
}

/// Drive one streaming `POST /v1/messages` engine channel into `Anthropic` SSE frames.
pub(crate) async fn run_anthropic_sse_stream(mut writer: SseWriter, job: AnthropicSseJob) {
    let AnthropicSseJob {
        message_id,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        tool_recall,
        rx,
    } = job;
    let msg_id_log = message_id.clone();

    let mut st = AnthropicStreamState {
        fsm: AnthropicSseMachine::new(message_id, model),
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
        tool_recall,
        started: false,
        prompt_tokens: fallback_prompt_tokens,
        cached_tokens: 0,
        output_tokens: 0,
        tool_use_count: 0,
        stop_reason: "end_turn",
        stop_sequence: None,
    };

    let outcome = drain_anthropic_events(&mut st, &mut writer, &rx, &msg_id_log).await;
    drop(rx);
    st.record_completed_dsml();

    match outcome {
        AnthropicDrainOutcome::ClientDisconnected => {
            tracing::warn!(
                request_id = %msg_id_log,
                output_tokens = st.output_tokens,
                "Anthropic SSE client disconnected mid-stream; cancelling request"
            );
            return;
        }
        AnthropicDrainOutcome::Failed => {}
        AnthropicDrainOutcome::Finished => {
            if !st.ensure_started(&mut writer).await {
                return;
            }
            let stop_sequence = st.stop_sequence.take();
            let _ = st
                .emit(
                    &mut writer,
                    AnthropicSseInput::Finish {
                        stop_reason: st.stop_reason,
                        stop_sequence,
                        output_tokens: st.output_tokens,
                    },
                )
                .await;
        }
    }
    // Anthropic SSE terminates with `message_stop` (never `[DONE]`).
    writer.finish().await;
}
