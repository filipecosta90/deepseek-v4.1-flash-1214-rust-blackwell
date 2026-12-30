//! Native `Anthropic` Messages API wire types (`/v1/messages` and `/v1/messages/count_tokens`)
//! and lossless conversion into [`ResponsesRequest`] for `DeepSeek`-V4.1 prompt rendering.

use std::fmt;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::sanitize::strip_billing_header_str;
use crate::types::{
    FunctionCallOutputTag, FunctionCallTag, ReasoningTag, ReasoningTextPart, ResponseContentPart,
    ResponseInputItem, ResponseMessageContent, ResponseTool, ResponseToolOutput, ResponsesInput,
    ResponsesReasoning, ResponsesRequest, StopSequences, ThinkingConfig,
    deserialize_opt_string_or_int, resolve_effective_reasoning_effort,
};

/// Deterministic thinking signature emitted on `Anthropic` `thinking` blocks and `signature_delta`
/// SSE events so multi-turn Claude Code replays stay deterministic.
pub const ANTHROPIC_THINKING_SIGNATURE: &str = "sage-ds41-v1";

/// `POST /v1/messages` and `POST /v1/messages/count_tokens` request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    /// Optional model identifier.
    pub model: Option<String>,
    #[serde(default)]
    /// Maximum output tokens (required on `/v1/messages`, optional on `/v1/messages/count_tokens`).
    pub max_tokens: Option<usize>,
    /// Ordered conversation messages (`user` and `assistant`).
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    /// Optional system prompt (plain string or array of system content blocks).
    pub system: Option<AnthropicSystemPrompt>,
    #[serde(default)]
    /// Optional tool declarations.
    pub tools: Vec<AnthropicTool>,
    #[serde(default)]
    /// Optional tool choice constraint.
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    /// Optional extended thinking configuration (`bool`, `{"type": ...}`, or `null`).
    pub thinking: Option<ThinkingConfig>,
    #[serde(default)]
    /// Optional `Anthropic` `output_config` carrying `effort` and output formatting hints.
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    /// Optional stop sequences.
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    #[serde(default)]
    /// Optional nucleus sampling `top_p`.
    pub top_p: Option<f32>,
    #[serde(default)]
    /// Optional `top_k` accepted for `Anthropic` SDK compatibility.
    pub top_k: Option<usize>,
    #[serde(default)]
    /// Whether to stream SSE frames (`text/event-stream`).
    pub stream: Option<bool>,
    #[serde(default)]
    /// Optional `Anthropic` request metadata (ignored cleanly).
    pub metadata: Option<Value>,
    #[serde(default)]
    /// Optional prefix-cache partition salt.
    pub cache_salt: Option<String>,
    #[serde(default)]
    /// Optional `service_tier` accepted for SDK compatibility.
    pub service_tier: Option<String>,
}

/// `Anthropic` `output_config` object (`{"effort": "low"|"medium"|"high"|"xhigh"|"ultra"|"max"}`).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct AnthropicOutputConfig {
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    /// Optional reasoning effort hint (string alias or integer `1..=100`).
    pub effort: Option<String>,
    #[serde(default)]
    /// Optional structured output format hint.
    pub format: Option<Value>,
}

/// `Anthropic` `system` field: either a plain string or an array of system blocks.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnthropicSystemPrompt {
    /// Single plain system prompt string.
    Text(String),
    /// Array of structured system blocks (commonly with `cache_control` markers).
    Blocks(Vec<AnthropicSystemBlock>),
}

impl<'de> Deserialize<'de> for AnthropicSystemPrompt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SysVisitor;
        impl<'de> Visitor<'de> for SysVisitor {
            type Value = AnthropicSystemPrompt;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a system prompt string or list of system content blocks")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(AnthropicSystemPrompt::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(AnthropicSystemPrompt::Text(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element()? {
                    blocks.push(b);
                }
                Ok(AnthropicSystemPrompt::Blocks(blocks))
            }
        }
        deserializer.deserialize_any(SysVisitor)
    }
}

/// One element of an `Anthropic` `system` content-block array.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(rename = "type", default)]
    /// Block type (typically `"text"`).
    pub kind: String,
    #[serde(default)]
    /// Text content of this system block.
    pub text: Option<String>,
    #[serde(default)]
    /// Optional `Anthropic` prompt-caching hint (accepted and ignored).
    pub cache_control: Option<Value>,
}

/// One conversation message in an `Anthropic` `/v1/messages` request.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    /// Message role (`"user"` or `"assistant"`).
    pub role: String,
    /// Message content (plain string or array of typed content blocks).
    pub content: AnthropicMessageContent,
}

/// Content of an [`AnthropicMessage`]: plain string or list of content blocks.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnthropicMessageContent {
    /// Plain text message.
    Text(String),
    /// Typed content blocks (`text`, `thinking`, `image`, `tool_use`, `tool_result`, etc.).
    Blocks(Vec<AnthropicContentBlock>),
}

impl<'de> Deserialize<'de> for AnthropicMessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;
        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = AnthropicMessageContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of Anthropic content blocks")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(AnthropicMessageContent::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(AnthropicMessageContent::Text(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element()? {
                    blocks.push(b);
                }
                Ok(AnthropicMessageContent::Blocks(blocks))
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

/// Image source inside an `Anthropic` `image` content block (`base64` or `url`).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicImageSource {
    /// Inline base64-encoded image bytes.
    Base64 {
        /// MIME type (e.g. `"image/png"`, `"image/jpeg"`).
        media_type: String,
        /// Base64-encoded image payload.
        data: String,
    },
    /// Remote or data URL image source.
    Url {
        /// Image URL.
        url: String,
    },
}

impl AnthropicImageSource {
    /// Convert into an `OpenAI`-compatible URL or `data:<mime>;base64,<data>` string.
    pub fn to_image_url(&self) -> String {
        match self {
            Self::Base64 { media_type, data } => format!("data:{media_type};base64,{data}"),
            Self::Url { url } => url.clone(),
        }
    }
}

/// Content inside an `Anthropic` `tool_result` block (plain string or nested content blocks).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnthropicToolResultContent {
    /// Plain string tool output.
    Text(String),
    /// Nested content blocks (`text`, `image`, or unknown blocks).
    Blocks(Vec<AnthropicContentBlock>),
}

impl<'de> Deserialize<'de> for AnthropicToolResultContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ToolResultContentVisitor;
        impl<'de> Visitor<'de> for ToolResultContentVisitor {
            type Value = AnthropicToolResultContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of tool_result content blocks")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(AnthropicToolResultContent::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(AnthropicToolResultContent::Text(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element()? {
                    blocks.push(b);
                }
                Ok(AnthropicToolResultContent::Blocks(blocks))
            }
        }
        deserializer.deserialize_any(ToolResultContentVisitor)
    }
}

/// One typed content block in an `Anthropic` message.
///
/// Unknown block types (such as `server_tool_use`, `web_search_tool_result`, `document`,
/// `tool_reference`, etc.) deserialize cleanly into [`AnthropicContentBlock::Unknown`] instead
/// of failing the request.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnthropicContentBlock {
    /// Text content block (`{"type": "text", "text": "..."}`).
    Text {
        /// Text string.
        text: String,
    },
    /// Extended thinking block (`{"type": "thinking", "thinking": "...", "signature"?: "..."}`).
    Thinking {
        /// Reasoning text.
        thinking: String,
        /// Optional signature echoed from a prior turn.
        signature: Option<String>,
    },
    /// Redacted thinking block (`{"type": "redacted_thinking", "data": "..."}`).
    RedactedThinking {
        /// Opaque encrypted payload.
        data: String,
    },
    /// Image content block (`{"type": "image", "source": ...}`).
    Image {
        /// Image source (`base64` or `url`).
        source: AnthropicImageSource,
    },
    /// Assistant tool call (`{"type": "tool_use", "id": "...", "name": "...", "input": {...}}`).
    ToolUse {
        /// Tool call identifier (`toolu_...`).
        id: String,
        /// Tool function name.
        name: String,
        /// JSON input arguments object.
        input: Value,
    },
    /// User-supplied tool output (`{"type": "tool_result", "tool_use_id": "...", ...}`).
    ToolResult {
        /// Identifier of the corresponding `tool_use` block.
        tool_use_id: String,
        /// Optional tool result content.
        content: Option<AnthropicToolResultContent>,
        /// Whether the tool execution errored.
        is_error: bool,
    },
    /// Forward-compatible fallback for unrecognized `Anthropic` block types.
    Unknown {
        /// Original `"type"` discriminator string.
        kind: String,
    },
}

impl<'de> Deserialize<'de> for AnthropicContentBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BlockVisitor;
        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = AnthropicContentBlock;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an Anthropic content block object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut kind: Option<String> = None;
                let mut text: Option<String> = None;
                let mut thinking: Option<String> = None;
                let mut signature: Option<String> = None;
                let mut data: Option<String> = None;
                let mut source: Option<AnthropicImageSource> = None;
                let mut id: Option<String> = None;
                let mut name: Option<String> = None;
                let mut input: Option<Value> = None;
                let mut tool_use_id: Option<String> = None;
                let mut content: Option<AnthropicToolResultContent> = None;
                let mut is_error: Option<bool> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => kind = map.next_value()?,
                        "text" => text = map.next_value()?,
                        "thinking" => thinking = map.next_value()?,
                        "signature" => signature = map.next_value()?,
                        "data" => data = map.next_value()?,
                        "source" => {
                            let val: Value = map.next_value()?;
                            source = serde_json::from_value(val).ok();
                        }
                        "id" => id = map.next_value()?,
                        "name" => name = map.next_value()?,
                        "input" => input = map.next_value()?,
                        "tool_use_id" => tool_use_id = map.next_value()?,
                        "content" => {
                            let val: Option<Value> = map.next_value()?;
                            content = val.and_then(|v| serde_json::from_value(v).ok());
                        }
                        "is_error" => is_error = map.next_value()?,
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let kind_str = kind.unwrap_or_default();
                match kind_str.as_str() {
                    "text" => Ok(AnthropicContentBlock::Text {
                        text: text.unwrap_or_default(),
                    }),
                    "thinking" => Ok(AnthropicContentBlock::Thinking {
                        thinking: thinking.unwrap_or_default(),
                        signature,
                    }),
                    "redacted_thinking" => Ok(AnthropicContentBlock::RedactedThinking {
                        data: data.unwrap_or_default(),
                    }),
                    "image" => {
                        if let Some(src) = source {
                            Ok(AnthropicContentBlock::Image { source: src })
                        } else {
                            Ok(AnthropicContentBlock::Unknown { kind: kind_str })
                        }
                    }
                    "tool_use" => Ok(AnthropicContentBlock::ToolUse {
                        id: id.unwrap_or_default(),
                        name: name.unwrap_or_default(),
                        input: input.unwrap_or_else(|| Value::Object(Map::new())),
                    }),
                    "tool_result" => Ok(AnthropicContentBlock::ToolResult {
                        tool_use_id: tool_use_id.unwrap_or_default(),
                        content,
                        is_error: is_error.unwrap_or(false),
                    }),
                    _ => Ok(AnthropicContentBlock::Unknown { kind: kind_str }),
                }
            }
        }
        deserializer.deserialize_map(BlockVisitor)
    }
}

/// Tool definition in an `Anthropic` `/v1/messages` request.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    #[serde(rename = "type", default)]
    /// Optional built-in tool type (e.g. `"custom"`, `"bash_20250124"`).
    pub kind: Option<String>,
    #[serde(default)]
    /// Tool function name.
    pub name: Option<String>,
    #[serde(default)]
    /// Optional tool description.
    pub description: Option<String>,
    #[serde(default)]
    /// JSON Schema of tool input parameters.
    pub input_schema: Option<Value>,
    #[serde(default)]
    /// Optional `cache_control` marker (accepted and ignored).
    pub cache_control: Option<Value>,
}

/// `Anthropic` `tool_choice` object (`auto`, `any`, `tool`, or `none`).
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicToolChoice {
    #[serde(rename = "type")]
    /// Choice mode (`"auto"`, `"any"`, `"tool"`, `"none"`).
    pub kind: String,
    #[serde(default)]
    /// Required tool name when `type == "tool"`.
    pub name: Option<String>,
    #[serde(default)]
    /// Optional flag disabling parallel tool calls.
    pub disable_parallel_tool_use: Option<bool>,
}

impl AnthropicMessagesRequest {
    /// Convert this `Anthropic` Messages request into a [`ResponsesRequest`] suitable for the
    /// shared `DeepSeek`-V4.1 prompt formatter, stripping any Claude Code
    /// `x-anthropic-billing-header:...` system blocks/lines before tokenization.
    ///
    /// # Errors
    /// Returns `(message, param)` if `messages` is empty or contains an unsupported role.
    pub fn to_responses_request(&self) -> Result<ResponsesRequest, (String, &'static str)> {
        if self.messages.is_empty() {
            return Err(("messages must be a non-empty array".to_string(), "messages"));
        }

        let instructions = self.extract_clean_system_prompt();
        let items = self.convert_messages()?;
        let tools = self.convert_tools();
        let (tool_choice, parallel_tool_calls) = self.convert_tool_choice();

        let output_effort = self
            .output_config
            .as_ref()
            .and_then(|cfg| cfg.effort.clone());
        let resolved_effort = resolve_effective_reasoning_effort(
            self.thinking.as_ref(),
            None,
            output_effort.as_deref(),
            None,
        );
        let reasoning = resolved_effort.map(|eff| ResponsesReasoning {
            effort: Some(eff),
            summary: None,
        });

        Ok(ResponsesRequest {
            model: self.model.clone(),
            input: ResponsesInput::Items(items),
            instructions,
            tools,
            tool_choice,
            parallel_tool_calls,
            max_output_tokens: self.max_tokens,
            reasoning,
            reasoning_effort: output_effort,
            thinking: self.thinking.clone(),
            prediction: None,
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: None,
            stop: self.stop_sequences.clone().map(StopSequences::Many),
            metadata: None,
            user: None,
            store: None,
            ignore_eos: None,
            text: None,
            response_format: None,
            guided_json: None,
            cache_salt: self.cache_salt.clone(),
            logit_bias: None,
        })
    }

    fn extract_clean_system_prompt(&self) -> Option<String> {
        let sys = self.system.as_ref()?;
        match sys {
            AnthropicSystemPrompt::Text(s) => {
                let cleaned = strip_billing_header_str(s);
                (!cleaned.is_empty()).then(|| cleaned.into_owned())
            }
            AnthropicSystemPrompt::Blocks(blocks) => {
                let mut parts: Vec<String> = Vec::with_capacity(blocks.len());
                for block in blocks {
                    let Some(raw) = block.text.as_deref() else {
                        continue;
                    };
                    let cleaned = strip_billing_header_str(raw);
                    if !cleaned.is_empty() {
                        parts.push(cleaned.into_owned());
                    }
                }
                if parts.is_empty() {
                    None
                } else {
                    Some(parts.join("\n\n"))
                }
            }
        }
    }

    fn convert_tools(&self) -> Vec<ResponseTool> {
        self.tools
            .iter()
            .filter_map(|t| {
                let name = t.name.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
                Some(ResponseTool {
                    kind: "function".to_string(),
                    name: Some(name.to_string()),
                    description: t.description.clone(),
                    parameters: Some(
                        t.input_schema
                            .clone()
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    ),
                    function: None,
                })
            })
            .collect()
    }

    fn convert_tool_choice(&self) -> (Option<Value>, bool) {
        let Some(ref tc) = self.tool_choice else {
            return (None, true);
        };
        let parallel = !tc.disable_parallel_tool_use.unwrap_or(false);
        let choice = match tc.kind.as_str() {
            "none" => Some(Value::String("none".to_string())),
            "any" | "tool" => Some(Value::String("required".to_string())),
            _ => Some(Value::String("auto".to_string())),
        };
        (choice, parallel)
    }

    fn convert_messages(&self) -> Result<Vec<ResponseInputItem>, (String, &'static str)> {
        let mut items = Vec::with_capacity(self.messages.len());
        for msg in &self.messages {
            match msg.role.as_str() {
                "user" => convert_user_message(&msg.content, &mut items),
                "assistant" => convert_assistant_message(&msg.content, &mut items),
                other => {
                    return Err((
                        format!("unsupported message role '{other}'"),
                        "messages",
                    ));
                }
            }
        }
        Ok(items)
    }
}

fn flush_user_parts(parts: &mut Vec<ResponseContentPart>, out: &mut Vec<ResponseInputItem>) {
    if parts.is_empty() {
        return;
    }
    let taken = std::mem::take(parts);
    let content = if taken.len() == 1 && taken[0].image_url_str().is_none() {
        ResponseMessageContent::Text(taken[0].text.clone().unwrap_or_default())
    } else {
        ResponseMessageContent::Parts(taken)
    };
    out.push(ResponseInputItem::Message {
        role: "user".to_string(),
        content,
    });
}

fn convert_tool_result_output(content: Option<&AnthropicToolResultContent>) -> ResponseToolOutput {
    let Some(content) = content else {
        return ResponseToolOutput::Text(String::new());
    };
    match content {
        AnthropicToolResultContent::Text(s) => ResponseToolOutput::Text(s.clone()),
        AnthropicToolResultContent::Blocks(blocks) => {
            let mut parts = Vec::with_capacity(blocks.len());
            let mut has_image = false;
            for block in blocks {
                match block {
                    AnthropicContentBlock::Text { text } => {
                        parts.push(ResponseContentPart {
                            kind: "input_text".to_string(),
                            text: Some(text.clone()),
                            image_url: None,
                        });
                    }
                    AnthropicContentBlock::Image { source } => {
                        has_image = true;
                        parts.push(ResponseContentPart {
                            kind: "input_image".to_string(),
                            text: None,
                            image_url: Some(Value::String(source.to_image_url())),
                        });
                    }
                    AnthropicContentBlock::Thinking { .. }
                    | AnthropicContentBlock::RedactedThinking { .. }
                    | AnthropicContentBlock::ToolUse { .. }
                    | AnthropicContentBlock::ToolResult { .. }
                    | AnthropicContentBlock::Unknown { .. } => {}
                }
            }
            if has_image {
                ResponseToolOutput::Parts(parts)
            } else {
                let mut joined = String::new();
                for (idx, p) in parts.iter().enumerate() {
                    if idx > 0 {
                        joined.push('\n');
                    }
                    if let Some(t) = p.text() {
                        joined.push_str(t);
                    }
                }
                ResponseToolOutput::Text(joined)
            }
        }
    }
}

fn convert_user_message(content: &AnthropicMessageContent, out: &mut Vec<ResponseInputItem>) {
    match content {
        AnthropicMessageContent::Text(s) => {
            out.push(ResponseInputItem::Message {
                role: "user".to_string(),
                content: ResponseMessageContent::Text(s.clone()),
            });
        }
        AnthropicMessageContent::Blocks(blocks) => {
            let mut pending_parts: Vec<ResponseContentPart> = Vec::new();
            for block in blocks {
                match block {
                    AnthropicContentBlock::Text { text } => {
                        pending_parts.push(ResponseContentPart {
                            kind: "input_text".to_string(),
                            text: Some(text.clone()),
                            image_url: None,
                        });
                    }
                    AnthropicContentBlock::Image { source } => {
                        pending_parts.push(ResponseContentPart {
                            kind: "input_image".to_string(),
                            text: None,
                            image_url: Some(Value::String(source.to_image_url())),
                        });
                    }
                    AnthropicContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } => {
                        flush_user_parts(&mut pending_parts, out);
                        out.push(ResponseInputItem::FunctionCallOutput {
                            kind: FunctionCallOutputTag::FunctionCallOutput,
                            call_id: tool_use_id.clone(),
                            output: convert_tool_result_output(content.as_ref()),
                        });
                    }
                    AnthropicContentBlock::Thinking { .. }
                    | AnthropicContentBlock::RedactedThinking { .. }
                    | AnthropicContentBlock::ToolUse { .. }
                    | AnthropicContentBlock::Unknown { .. } => {}
                }
            }
            flush_user_parts(&mut pending_parts, out);
        }
    }
}

fn convert_assistant_message(content: &AnthropicMessageContent, out: &mut Vec<ResponseInputItem>) {
    match content {
        AnthropicMessageContent::Text(s) => {
            out.push(ResponseInputItem::Message {
                role: "assistant".to_string(),
                content: ResponseMessageContent::Text(s.clone()),
            });
        }
        AnthropicMessageContent::Blocks(blocks) => {
            let mut visible_text = String::new();
            for block in blocks {
                match block {
                    AnthropicContentBlock::Thinking { thinking, .. } => {
                        if !thinking.is_empty() {
                            out.push(ResponseInputItem::Reasoning {
                                kind: ReasoningTag::Reasoning,
                                content: vec![ReasoningTextPart {
                                    kind: "reasoning_text".to_string(),
                                    text: thinking.clone(),
                                }],
                                summary: Vec::new(),
                            });
                        }
                    }
                    AnthropicContentBlock::Text { text } => {
                        if !visible_text.is_empty() && !text.is_empty() {
                            visible_text.push('\n');
                        }
                        visible_text.push_str(text);
                    }
                    AnthropicContentBlock::ToolUse { id, name, input } => {
                        if !visible_text.is_empty() {
                            out.push(ResponseInputItem::Message {
                                role: "assistant".to_string(),
                                content: ResponseMessageContent::Text(std::mem::take(
                                    &mut visible_text,
                                )),
                            });
                        }
                        let arguments =
                            serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string());
                        out.push(ResponseInputItem::FunctionCall {
                            kind: FunctionCallTag::FunctionCall,
                            call_id: id.clone(),
                            name: name.clone(),
                            arguments,
                            raw_dsml: None,
                        });
                    }
                    AnthropicContentBlock::RedactedThinking { .. }
                    | AnthropicContentBlock::Image { .. }
                    | AnthropicContentBlock::ToolResult { .. }
                    | AnthropicContentBlock::Unknown { .. } => {}
                }
            }
            if !visible_text.is_empty() {
                out.push(ResponseInputItem::Message {
                    role: "assistant".to_string(),
                    content: ResponseMessageContent::Text(visible_text),
                });
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Anthropic Messages API Response & Error Wire Types
// -----------------------------------------------------------------------------

/// Non-streaming `POST /v1/messages` response payload.
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessageResponse {
    /// Unique message identifier (`msg_...`).
    pub id: String,
    #[serde(rename = "type")]
    /// Always `"message"`.
    pub kind: &'static str,
    /// Always `"assistant"`.
    pub role: &'static str,
    /// Served model identifier.
    pub model: String,
    /// Ordered output content blocks (`thinking`, `text`, `tool_use`).
    pub content: Vec<AnthropicResponseBlock>,
    /// Terminal stop reason (`"end_turn"`, `"max_tokens"`, `"stop_sequence"`, `"tool_use"`).
    pub stop_reason: Option<&'static str>,
    /// Matched stop sequence when `stop_reason == Some("stop_sequence")`.
    pub stop_sequence: Option<String>,
    /// Token usage counters including prefix-cache reads.
    pub usage: AnthropicUsage,
}

/// One output content block in [`AnthropicMessageResponse`].
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicResponseBlock {
    /// Extended thinking output block with deterministic signature.
    Thinking {
        /// Reasoning text.
        thinking: String,
        /// Deterministic signature (`"sage-ds41-v1"`).
        signature: String,
    },
    /// Visible assistant text block.
    Text {
        /// Assistant text content.
        text: String,
    },
    /// Assistant tool call invocation block.
    ToolUse {
        /// Tool call identifier (`toolu_...`).
        id: String,
        /// Tool function name.
        name: String,
        /// Parsed JSON object of tool arguments.
        input: Value,
    },
}

/// `Anthropic` token accounting payload (`input_tokens` excludes cached prefix tokens).
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicUsage {
    /// Uncached input tokens (`prompt_tokens - cached_tokens`).
    pub input_tokens: usize,
    /// Generated output tokens.
    pub output_tokens: usize,
    /// Tokens written to prompt cache (always `0` for transparent `KvPark` caching).
    pub cache_creation_input_tokens: usize,
    /// Tokens served from `KvPark` KV prefix cache (`cached_tokens`).
    pub cache_read_input_tokens: usize,
}

/// `POST /v1/messages/count_tokens` response payload.
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicCountTokensResponse {
    /// Exact tokenized prompt length in native `DeepSeek`-V4.1 tokens.
    pub input_tokens: usize,
}

/// `Anthropic` API error response envelope (`{"type": "error", "error": {...}}`).
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorEnvelope {
    #[serde(rename = "type")]
    /// Always `"error"`.
    pub kind: &'static str,
    /// Structured error details.
    pub error: AnthropicErrorBody,
}

/// Inner error object of [`AnthropicErrorEnvelope`].
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorBody {
    #[serde(rename = "type")]
    /// `Anthropic` error type (`"invalid_request_error"`, `"overloaded_error"`, `"api_error"`, etc.).
    pub kind: &'static str,
    /// Human-readable error message.
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{format_deepseek_v41_prompt, resolve_v41_reasoning_effort};
    use ds_arena::BumpArena;

    #[test]
    fn converts_claude_code_request_stripping_billing_header_and_tolerating_unknown_blocks() {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 4096,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.7; cch=abc123;", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}
            ],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "ultra"},
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            ],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect main.rs"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                        {"type": "future_unknown_block", "foo": 123}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Checking main.rs", "signature": "sage-ds41-v1"},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "text", "text": "Reading now."},
                        {"type": "tool_use", "id": "toolu_1_deadbeef", "name": "read_file", "input": {"path": "src/main.rs"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1_deadbeef",
                            "content": [
                                {"type": "text", "text": "fn main() {}"},
                                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
                            ]
                        },
                        {"type": "text", "text": "Explain it."}
                    ]
                }
            ]
        }))
        .expect("parse Claude Code Anthropic request");

        let resp_req = req
            .to_responses_request()
            .expect("convert Anthropic request to ResponsesRequest");

        assert_eq!(
            resp_req.instructions.as_deref(),
            Some("You are Claude Code."),
            "billing header block must be stripped leaving only the real system prompt"
        );
        assert!(
            !resp_req.parallel_tool_calls,
            "disable_parallel_tool_use=true must map to parallel_tool_calls=false"
        );
        assert_eq!(
            resolve_v41_reasoning_effort(resp_req.effective_reasoning_effort().as_deref()),
            (true, 95),
            "adaptive thinking + output_config.effort=ultra must map to 95"
        );
        assert_eq!(
            resp_req.collect_image_urls(),
            vec!["data:image/png;base64,AA==", "https://example.com/a.png"],
            "base64 and url images must preserve exact prompt order across messages and tool_results"
        );

        let arena = BumpArena::new(256 * 1024);
        let (prompt, thinking) = format_deepseek_v41_prompt(&resp_req, &arena);
        assert!(thinking, "thinking must be enabled");
        assert!(
            !prompt.as_str().contains("x-anthropic-billing-header"),
            "billing header must never leak into formatted prompt"
        );
        assert!(
            prompt.as_str().contains("Reasoning Effort: 95 "),
            "ultra effort must emit Reasoning Effort: 95"
        );
        assert!(
            prompt.as_str().contains("<tool_result>fn main() {}\n<｜deepseek_image｜></tool_result>\n\nExplain it."),
            "tool_result with image + follow-up user text must coalesce cleanly"
        );
    }

    #[test]
    fn anthropic_disabled_thinking_overrides_output_config_effort() {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "max"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("parse disabled thinking request");

        let resp_req = req.to_responses_request().expect("convert");
        assert_eq!(
            resolve_v41_reasoning_effort(resp_req.effective_reasoning_effort().as_deref()),
            (false, 0),
            "thinking.type=disabled must always beat output_config.effort"
        );
    }
}
