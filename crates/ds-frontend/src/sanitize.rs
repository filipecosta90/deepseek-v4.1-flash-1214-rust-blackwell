//! Request prompt sanitization for `KvPark` prefix-cache anti-busting.
//!
//! Coding agents such as Claude Code inject a per-request dynamic billing header
//! (`x-anthropic-billing-header: cc_version=...; cch=<hash>;`) into system prompt
//! blocks. Because the hash changes on every turn, leaving it in token 0 busts the
//! entire KV prefix cache on every request. This module strips those billing-header
//! blocks/lines deterministically from system prompts before tokenization while
//! leaving user, assistant, and tool content completely untouched.

use std::borrow::Cow;

use crate::types::{ResponseInputItem, ResponseMessageContent, ResponsesInput, ResponsesRequest};

/// Prefix identifying Claude Code's per-request billing header line.
pub const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";

#[inline]
fn starts_with_billing_header(s: &str) -> bool {
    let trimmed = s.trim_start();
    trimmed
        .get(..BILLING_HEADER_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(BILLING_HEADER_PREFIX))
}

fn contains_billing_header_line(text: &str) -> bool {
    text.lines().any(starts_with_billing_header)
}

/// Strip leading (or standalone) `x-anthropic-billing-header:...` lines from a system
/// prompt string without allocating on the common clean path.
pub fn strip_billing_header_str(text: &str) -> Cow<'_, str> {
    if text.is_empty() {
        return Cow::Borrowed(text);
    }

    // Fast path: check leading lines first; if no billing header appears anywhere, borrow verbatim.
    let mut rest = text;
    let mut stripped_leading = false;
    loop {
        let trimmed_ws = rest.trim_start_matches([' ', '\t', '\r', '\n']);
        if !starts_with_billing_header(trimmed_ws) {
            break;
        }
        stripped_leading = true;
        if let Some(nl) = trimmed_ws.find('\n') {
            rest = &trimmed_ws[nl + 1..];
        } else {
            return Cow::Borrowed("");
        }
    }

    if stripped_leading {
        // Consume blank separator lines immediately following the stripped header block.
        rest = rest.trim_start_matches(['\r', '\n']);
        if !contains_billing_header_line(rest) {
            return Cow::Borrowed(rest);
        }
    } else if !contains_billing_header_line(text) {
        return Cow::Borrowed(text);
    }

    // Slow path: a billing header line appeared after non-header lines (e.g., joined system blocks).
    let mut out = String::with_capacity(rest.len());
    let mut skipped_prev = false;
    for raw_line in rest.split_inclusive('\n') {
        if starts_with_billing_header(raw_line) {
            skipped_prev = true;
            continue;
        }
        if skipped_prev && raw_line.trim().is_empty() {
            // Drop one redundant blank separator line left behind by a removed block.
            skipped_prev = false;
            continue;
        }
        skipped_prev = false;
        out.push_str(raw_line);
    }
    Cow::Owned(out.trim_matches(['\r', '\n']).to_string())
}

/// Strip `x-anthropic-billing-header:...` blocks and leading lines from system/developer
/// prompts on a [`ResponsesRequest`] in place.
///
/// User, assistant, reasoning, and tool messages are never modified.
/// Returns `true` if any billing header content was removed.
pub fn sanitize_responses_request(req: &mut ResponsesRequest) -> bool {
    let mut changed = false;

    if let Some(cleaned) = req.instructions.as_deref().and_then(strip_if_changed) {
        changed = true;
        req.instructions = (!cleaned.is_empty()).then_some(cleaned);
    }

    if let ResponsesInput::Items(items) = &mut req.input {
        let mut idx = 0usize;
        while idx < items.len() {
            let mut drop_item = false;
            if let ResponseInputItem::Message { role, content } = &mut items[idx]
                && (role == "system" || role == "developer")
            {
                match content {
                    ResponseMessageContent::Text(s) => {
                        if let Some(cleaned) = strip_if_changed(s) {
                            changed = true;
                            if cleaned.is_empty() {
                                drop_item = true;
                            } else {
                                *s = cleaned;
                            }
                        }
                    }
                    ResponseMessageContent::Parts(parts) => {
                        let had_any_part = !parts.is_empty();
                        let mut part_idx = 0usize;
                        while part_idx < parts.len() {
                            let mut drop_part = false;
                            if parts[part_idx].image_url_str().is_none()
                                && let Some(cleaned) =
                                    parts[part_idx].text.as_deref().and_then(strip_if_changed)
                            {
                                changed = true;
                                if cleaned.is_empty() {
                                    drop_part = true;
                                } else {
                                    parts[part_idx].text = Some(cleaned);
                                }
                            }
                            if drop_part {
                                parts.remove(part_idx);
                            } else {
                                part_idx += 1;
                            }
                        }
                        if had_any_part && parts.is_empty() {
                            drop_item = true;
                        }
                    }
                }
            }
            if drop_item {
                items.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    changed
}

fn strip_if_changed(s: &str) -> Option<String> {
    let stripped = strip_billing_header_str(s);
    if stripped.as_ref() == s {
        None
    } else {
        Some(stripped.into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clean_system_prompt_is_borrowed_without_modification() {
        let prompt = "You are a helpful Rust coding assistant.";
        let res = strip_billing_header_str(prompt);
        assert!(matches!(res, Cow::Borrowed(_)), "clean text must not allocate");
        assert_eq!(res.as_ref(), prompt, "clean text must be preserved verbatim");
    }

    #[test]
    fn strips_single_and_multiline_billing_headers_case_insensitively() {
        let only_header = "x-anthropic-billing-header: cc_version=2.1.4; cc_entrypoint=cli; cch=9f81a;";
        assert_eq!(
            strip_billing_header_str(only_header).as_ref(),
            "",
            "standalone billing header must reduce to empty"
        );

        let with_body = "X-Anthropic-Billing-Header: cc_version=2.1.4; cch=deadbeef;\n\nYou are Claude Code.";
        assert_eq!(
            strip_billing_header_str(with_body).as_ref(),
            "You are Claude Code.",
            "leading billing header and blank separator must be stripped"
        );

        let multi_header = "x-anthropic-billing-header: cch=1\nx-anthropic-billing-header: cch=2\n\nReal prompt.";
        assert_eq!(
            strip_billing_header_str(multi_header).as_ref(),
            "Real prompt.",
            "consecutive billing headers must all be stripped"
        );

        let embedded = "Part one.\n\nx-anthropic-billing-header: cch=3\n\nPart two.";
        assert_eq!(
            strip_billing_header_str(embedded).as_ref(),
            "Part one.\n\nPart two.",
            "embedded standalone billing header line must be stripped"
        );
    }

    #[test]
    fn sanitize_responses_request_strips_system_only_and_preserves_user_content() {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "instructions": "x-anthropic-billing-header: cc_version=2.1; cch=aaa;\n\nFollow instructions.",
            "input": [
                {"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1; cch=bbb;"},
                {"role": "developer", "content": [
                    {"type": "input_text", "text": "x-anthropic-billing-header: cch=ccc;"},
                    {"type": "input_text", "text": "Keep this developer note."}
                ]},
                {"role": "user", "content": "x-anthropic-billing-header: keep this literal user quote"}
            ]
        }))
        .expect("parse responses request");

        assert!(
            sanitize_responses_request(&mut req),
            "sanitizer must report that billing headers were removed"
        );
        assert_eq!(
            req.instructions.as_deref(),
            Some("Follow instructions."),
            "instructions billing header must be stripped"
        );
        let ResponsesInput::Items(items) = &req.input else {
            panic!("expected items input");
        };
        assert_eq!(
            items.len(),
            2,
            "empty billing-only system message must be dropped"
        );
        match &items[0] {
            ResponseInputItem::Message {
                role,
                content: ResponseMessageContent::Parts(parts),
            } => {
                assert_eq!(role, "developer", "developer role preserved");
                assert_eq!(parts.len(), 1, "billing-only part dropped");
                assert_eq!(
                    parts[0].text(),
                    Some("Keep this developer note."),
                    "non-billing developer part preserved"
                );
            }
            other => panic!("unexpected first item: {other:?}"),
        }
        match &items[1] {
            ResponseInputItem::Message {
                role,
                content: ResponseMessageContent::Text(t),
            } => {
                assert_eq!(role, "user", "user role preserved");
                assert_eq!(
                    t, "x-anthropic-billing-header: keep this literal user quote",
                    "user content must never be stripped"
                );
            }
            other => panic!("unexpected second item: {other:?}"),
        }
    }
}
