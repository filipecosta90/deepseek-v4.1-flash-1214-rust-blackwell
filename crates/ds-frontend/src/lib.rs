//! Direct DeepSeek-V4.1 frontend: Responses API types, arena-backed hardcoded template
//! formatter (no template parser), streaming `<think>` + DSML parser, and tokenizer.

pub mod anthropic;
pub mod parser;
pub mod sanitize;
pub mod template;
pub mod tokenizer;
pub mod types;
pub mod vision;

pub use anthropic::{
    ANTHROPIC_THINKING_SIGNATURE, AnthropicCountTokensResponse, AnthropicErrorBody,
    AnthropicErrorEnvelope, AnthropicMessageResponse, AnthropicMessagesRequest,
    AnthropicResponseBlock, AnthropicUsage,
};
pub use deepseek_recipe_encoding::RenderedPrompt;
pub use parser::{CompletedDsmlCall, DeepSeekV41OutputParser, EmittedDsmlParam, ParsedEvent, Thinking};
pub use sanitize::{sanitize_responses_request, strip_billing_header_str};
pub use template::{
    encode_deepseek_v41_prompt, format_deepseek_v41_prompt, format_deepseek_v41_segments,
    render_deepseek_v41_prompt, requires_segmented_v41_encoder,
};
pub use tokenizer::{DeepSeekTokenizer, IncrementalDecoder, PromptSegment, SpecialTok};
pub use types::*;
pub use vision::{PreparedImage, decode_image_url, preprocess_image_bytes};
