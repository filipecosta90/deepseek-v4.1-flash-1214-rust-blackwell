//! Pure deterministic SSE state machine for the native `Anthropic` Messages API
//! (`POST /v1/messages` with `stream: true`).
//!
//! Guarantees exact `Anthropic` SSE framing:
//! - `message_start` first with accurate `input_tokens = prompt_tokens - cached_tokens` and
//!   `cache_read_input_tokens = cached_tokens`.
//! - Monotonic `index` across `content_block_start` / `content_block_delta` / `content_block_stop`.
//! - Single open content block invariant: switching from thinking -> text -> tool_use atomically
//!   closes the previous block first.
//! - Every `thinking` block emits a deterministic `signature_delta` (`"sage-ds41-v1"`) before
//!   `content_block_stop`.
//! - Terminal `message_delta` (`stop_reason`, `stop_sequence`, `usage.output_tokens`) followed by
//!   `message_stop` (with NO `[DONE]` frame).

use ds_frontend::ANTHROPIC_THINKING_SIGNATURE;
use serde_json::{Value, json};

/// Lifecycle phase of an `Anthropic` streaming message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnthropicLifecycle {
    /// No SSE events emitted yet.
    Init,
    /// `message_start` emitted; content blocks may stream.
    Streaming,
    /// Terminal `message_stop` or `error` emitted; subsequent inputs are ignored.
    Finished,
}

/// The at-most-one `Anthropic` content block currently open for deltas.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenAnthropicBlock {
    /// No block currently open.
    None,
    /// An open `thinking` content block.
    Thinking {
        /// Monotonic content block index.
        index: u32,
    },
    /// An open `text` content block.
    Text {
        /// Monotonic content block index.
        index: u32,
    },
    /// An open `tool_use` content block streaming `input_json_delta` fragments.
    ToolUse {
        /// Monotonic content block index.
        index: u32,
        /// `Anthropic` `toolu_...` identifier.
        id: String,
        /// Tool function name.
        name: String,
    },
}

/// Pure inputs driving [`AnthropicSseMachine`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnthropicSseInput {
    /// Emit `message_start` with prompt & prefix-cache token counts.
    Start {
        /// Uncached input tokens (`prompt_tokens - cached_tokens`).
        input_tokens: usize,
        /// Prefix-cache hit tokens (`cached_tokens`).
        cache_read_input_tokens: usize,
    },
    /// Stream a thinking text delta.
    ThinkingDelta(String),
    /// Close the open thinking block (emitting `signature_delta` + `content_block_stop`).
    ThinkingDone,
    /// Stream a visible text delta.
    TextDelta(String),
    /// Emit one complete `tool_use` block (string-parser fallback path).
    ToolUseComplete {
        /// `Anthropic` `toolu_...` identifier.
        id: String,
        /// Tool function name.
        name: String,
        /// Complete JSON input string.
        input_json: String,
    },
    /// Open a streaming `tool_use` block (`content_block_start`).
    ToolUseStart {
        /// `Anthropic` `toolu_...` identifier.
        id: String,
        /// Tool function name.
        name: String,
    },
    /// Emit an incremental `input_json_delta` for the currently open `tool_use` block.
    ToolUseInputDelta(String),
    /// Close the currently open `tool_use` block (`content_block_stop`).
    ToolUseDone,
    /// Close any open block and emit `message_delta` + `message_stop`.
    Finish {
        /// Terminal stop reason (`"end_turn"`, `"max_tokens"`, `"stop_sequence"`, `"tool_use"`).
        stop_reason: &'static str,
        /// Matched stop sequence if `stop_reason == "stop_sequence"`.
        stop_sequence: Option<String>,
        /// Total output tokens generated.
        output_tokens: usize,
    },
    /// Emit an `Anthropic` `error` SSE event and terminate the stream.
    Error {
        /// `Anthropic` error type (`"api_error"`, `"overloaded_error"`, etc.).
        err_type: &'static str,
        /// Human-readable error description.
        message: String,
    },
}

/// One SSE frame produced by [`AnthropicSseMachine::step`].
#[derive(Debug, Clone)]
pub struct AnthropicSseEffect {
    /// SSE `event:` header name.
    pub event: &'static str,
    /// JSON payload for the SSE `data:` line.
    pub data: Value,
}

/// Pure deterministic SSE state machine for `POST /v1/messages`.
#[derive(Debug)]
pub struct AnthropicSseMachine {
    message_id: String,
    model: String,
    lifecycle: AnthropicLifecycle,
    open_block: OpenAnthropicBlock,
    next_index: u32,
}

impl AnthropicSseMachine {
    /// Construct a fresh state machine in [`AnthropicLifecycle::Init`].
    pub fn new(message_id: String, model: String) -> Self {
        Self {
            message_id,
            model,
            lifecycle: AnthropicLifecycle::Init,
            open_block: OpenAnthropicBlock::None,
            next_index: 0,
        }
    }

    /// Current lifecycle phase.
    pub fn lifecycle(&self) -> AnthropicLifecycle {
        self.lifecycle
    }

    /// Currently open content block, if any.
    pub fn open_block(&self) -> &OpenAnthropicBlock {
        &self.open_block
    }

    /// Next monotonic content-block index.
    pub fn next_index(&self) -> u32 {
        self.next_index
    }

    /// Apply one input event and return all resulting SSE frames in wire order.
    pub fn step(&mut self, input: AnthropicSseInput) -> Vec<AnthropicSseEffect> {
        let mut out = Vec::new();
        match input {
            AnthropicSseInput::Start {
                input_tokens,
                cache_read_input_tokens,
            } => self.on_start(&mut out, input_tokens, cache_read_input_tokens),
            AnthropicSseInput::ThinkingDelta(delta) => self.on_thinking_delta(&mut out, &delta),
            AnthropicSseInput::ThinkingDone => self.on_thinking_done(&mut out),
            AnthropicSseInput::TextDelta(delta) => self.on_text_delta(&mut out, &delta),
            AnthropicSseInput::ToolUseComplete {
                id,
                name,
                input_json,
            } => self.on_tool_use_complete(&mut out, id, name, &input_json),
            AnthropicSseInput::ToolUseStart { id, name } => {
                self.on_tool_use_start(&mut out, id, name);
            }
            AnthropicSseInput::ToolUseInputDelta(partial) => {
                self.on_tool_use_input_delta(&mut out, &partial);
            }
            AnthropicSseInput::ToolUseDone => self.on_tool_use_done(&mut out),
            AnthropicSseInput::Finish {
                stop_reason,
                stop_sequence,
                output_tokens,
            } => self.on_finish(&mut out, stop_reason, stop_sequence, output_tokens),
            AnthropicSseInput::Error { err_type, message } => {
                self.on_error(&mut out, err_type, message);
            }
        }
        out
    }

    fn close_open_block(&mut self, out: &mut Vec<AnthropicSseEffect>) {
        match std::mem::replace(&mut self.open_block, OpenAnthropicBlock::None) {
            OpenAnthropicBlock::None => {}
            OpenAnthropicBlock::Thinking { index } => {
                out.push(AnthropicSseEffect {
                    event: "content_block_delta",
                    data: json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "signature_delta",
                            "signature": ANTHROPIC_THINKING_SIGNATURE,
                        }
                    }),
                });
                out.push(AnthropicSseEffect {
                    event: "content_block_stop",
                    data: json!({
                        "type": "content_block_stop",
                        "index": index,
                    }),
                });
            }
            OpenAnthropicBlock::Text { index } | OpenAnthropicBlock::ToolUse { index, .. } => {
                out.push(AnthropicSseEffect {
                    event: "content_block_stop",
                    data: json!({
                        "type": "content_block_stop",
                        "index": index,
                    }),
                });
            }
        }
    }

    fn on_start(
        &mut self,
        out: &mut Vec<AnthropicSseEffect>,
        input_tokens: usize,
        cache_read_input_tokens: usize,
    ) {
        if self.lifecycle != AnthropicLifecycle::Init {
            return;
        }
        out.push(AnthropicSseEffect {
            event: "message_start",
            data: json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": input_tokens,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": cache_read_input_tokens,
                        "output_tokens": 0,
                    }
                }
            }),
        });
        self.lifecycle = AnthropicLifecycle::Streaming;
    }

    fn on_thinking_delta(&mut self, out: &mut Vec<AnthropicSseEffect>, delta: &str) {
        if self.lifecycle != AnthropicLifecycle::Streaming || delta.is_empty() {
            return;
        }
        if !matches!(self.open_block, OpenAnthropicBlock::Thinking { .. }) {
            self.close_open_block(out);
            let index = self.next_index;
            self.next_index += 1;
            out.push(AnthropicSseEffect {
                event: "content_block_start",
                data: json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "thinking",
                        "thinking": "",
                    }
                }),
            });
            self.open_block = OpenAnthropicBlock::Thinking { index };
        }
        if let OpenAnthropicBlock::Thinking { index } = self.open_block {
            out.push(AnthropicSseEffect {
                event: "content_block_delta",
                data: json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": delta,
                    }
                }),
            });
        }
    }

    fn on_thinking_done(&mut self, out: &mut Vec<AnthropicSseEffect>) {
        if self.lifecycle != AnthropicLifecycle::Streaming {
            return;
        }
        if matches!(self.open_block, OpenAnthropicBlock::Thinking { .. }) {
            self.close_open_block(out);
        }
    }

    fn on_text_delta(&mut self, out: &mut Vec<AnthropicSseEffect>, delta: &str) {
        if self.lifecycle != AnthropicLifecycle::Streaming || delta.is_empty() {
            return;
        }
        if !matches!(self.open_block, OpenAnthropicBlock::Text { .. }) {
            self.close_open_block(out);
            let index = self.next_index;
            self.next_index += 1;
            out.push(AnthropicSseEffect {
                event: "content_block_start",
                data: json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "text",
                        "text": "",
                    }
                }),
            });
            self.open_block = OpenAnthropicBlock::Text { index };
        }
        if let OpenAnthropicBlock::Text { index } = self.open_block {
            out.push(AnthropicSseEffect {
                event: "content_block_delta",
                data: json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "text_delta",
                        "text": delta,
                    }
                }),
            });
        }
    }

    fn on_tool_use_start(&mut self, out: &mut Vec<AnthropicSseEffect>, id: String, name: String) {
        if self.lifecycle != AnthropicLifecycle::Streaming {
            return;
        }
        self.close_open_block(out);
        let index = self.next_index;
        self.next_index += 1;
        out.push(AnthropicSseEffect {
            event: "content_block_start",
            data: json!({
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": {},
                }
            }),
        });
        self.open_block = OpenAnthropicBlock::ToolUse { index, id, name };
    }

    fn on_tool_use_input_delta(&mut self, out: &mut Vec<AnthropicSseEffect>, partial_json: &str) {
        if self.lifecycle != AnthropicLifecycle::Streaming || partial_json.is_empty() {
            return;
        }
        if let OpenAnthropicBlock::ToolUse { index, .. } = self.open_block {
            out.push(AnthropicSseEffect {
                event: "content_block_delta",
                data: json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": partial_json,
                    }
                }),
            });
        }
    }

    fn on_tool_use_done(&mut self, out: &mut Vec<AnthropicSseEffect>) {
        if self.lifecycle != AnthropicLifecycle::Streaming {
            return;
        }
        if matches!(self.open_block, OpenAnthropicBlock::ToolUse { .. }) {
            self.close_open_block(out);
        }
    }

    fn on_tool_use_complete(
        &mut self,
        out: &mut Vec<AnthropicSseEffect>,
        id: String,
        name: String,
        input_json: &str,
    ) {
        if self.lifecycle != AnthropicLifecycle::Streaming {
            return;
        }
        self.on_tool_use_start(out, id, name);
        if !input_json.is_empty() {
            self.on_tool_use_input_delta(out, input_json);
        }
        self.on_tool_use_done(out);
    }

    fn on_finish(
        &mut self,
        out: &mut Vec<AnthropicSseEffect>,
        stop_reason: &'static str,
        stop_sequence: Option<String>,
        output_tokens: usize,
    ) {
        if self.lifecycle != AnthropicLifecycle::Streaming {
            return;
        }
        self.close_open_block(out);
        out.push(AnthropicSseEffect {
            event: "message_delta",
            data: json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence,
                },
                "usage": {
                    "output_tokens": output_tokens,
                }
            }),
        });
        out.push(AnthropicSseEffect {
            event: "message_stop",
            data: json!({
                "type": "message_stop",
            }),
        });
        self.lifecycle = AnthropicLifecycle::Finished;
    }

    fn on_error(
        &mut self,
        out: &mut Vec<AnthropicSseEffect>,
        err_type: &'static str,
        message: String,
    ) {
        if self.lifecycle == AnthropicLifecycle::Finished {
            return;
        }
        self.close_open_block(out);
        out.push(AnthropicSseEffect {
            event: "error",
            data: json!({
                "type": "error",
                "error": {
                    "type": err_type,
                    "message": message,
                }
            }),
        });
        self.lifecycle = AnthropicLifecycle::Finished;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_exact_anthropic_sse_sequence_for_thinking_text_and_tool_use() {
        let mut fsm = AnthropicSseMachine::new("msg_test123".into(), "current".into());
        let mut all = Vec::new();

        all.extend(fsm.step(AnthropicSseInput::Start {
            input_tokens: 120,
            cache_read_input_tokens: 80,
        }));
        all.extend(fsm.step(AnthropicSseInput::ThinkingDelta("Step 1".into())));
        all.extend(fsm.step(AnthropicSseInput::ThinkingDone));
        all.extend(fsm.step(AnthropicSseInput::TextDelta("Running tool.".into())));
        all.extend(fsm.step(AnthropicSseInput::ToolUseStart {
            id: "toolu_1_abcd".into(),
            name: "read_file".into(),
        }));
        all.extend(fsm.step(AnthropicSseInput::ToolUseInputDelta("{\"path\":\"Cargo.toml\"}".into())));
        all.extend(fsm.step(AnthropicSseInput::ToolUseDone));
        all.extend(fsm.step(AnthropicSseInput::Finish {
            stop_reason: "tool_use",
            stop_sequence: None,
            output_tokens: 42,
        }));
        // Post-terminal deltas must be ignored cleanly.
        all.extend(fsm.step(AnthropicSseInput::TextDelta("ignored".into())));

        let events: Vec<&'static str> = all.iter().map(|e| e.event).collect();
        assert_eq!(
            events,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
            "exact Anthropic SSE frame order must match spec"
        );

        assert_eq!(
            all[0].data["message"]["usage"]["input_tokens"], 120,
            "uncached input_tokens reported in message_start"
        );
        assert_eq!(
            all[0].data["message"]["usage"]["cache_read_input_tokens"], 80,
            "cache_read_input_tokens reported in message_start"
        );
        assert_eq!(
            all[3].data["delta"]["type"], "signature_delta",
            "thinking close must emit signature_delta"
        );
        assert_eq!(
            all[3].data["delta"]["signature"], ANTHROPIC_THINKING_SIGNATURE,
            "signature_delta must use deterministic sage-ds41-v1 signature"
        );
        assert_eq!(
            all[8].data["content_block"]["id"], "toolu_1_abcd",
            "tool_use block preserves toolu_ ID"
        );
        assert_eq!(
            all[8].data["index"], 2,
            "tool_use occupies monotonic block index 2"
        );
        assert_eq!(
            all[11].data["delta"]["stop_reason"], "tool_use",
            "message_delta reports tool_use stop_reason"
        );
        assert_eq!(
            all[11].data["usage"]["output_tokens"], 42,
            "message_delta reports output_tokens"
        );
        assert_eq!(
            fsm.lifecycle(),
            AnthropicLifecycle::Finished,
            "FSM must end in Finished state"
        );
    }

    #[test]
    fn finish_closes_unterminated_thinking_block_with_signature_and_stop_sequence() {
        let mut fsm = AnthropicSseMachine::new("msg_stop".into(), "current".into());
        let mut all = Vec::new();

        all.extend(fsm.step(AnthropicSseInput::Start {
            input_tokens: 10,
            cache_read_input_tokens: 0,
        }));
        all.extend(fsm.step(AnthropicSseInput::ThinkingDelta("partial".into())));
        all.extend(fsm.step(AnthropicSseInput::Finish {
            stop_reason: "stop_sequence",
            stop_sequence: Some("END".into()),
            output_tokens: 5,
        }));

        assert_eq!(
            all[3].data["delta"]["type"], "signature_delta",
            "unterminated thinking block must still emit signature_delta on Finish"
        );
        assert_eq!(
            all[4].event, "content_block_stop",
            "unterminated thinking block must be stopped before message_delta"
        );
        assert_eq!(
            all[5].data["delta"]["stop_reason"], "stop_sequence",
            "stop_reason reported as stop_sequence"
        );
        assert_eq!(
            all[5].data["delta"]["stop_sequence"], "END",
            "matched stop_sequence reported verbatim"
        );
    }
}
