//! Sharded `O(1)` bounded LRU cache mapping emitted tool call IDs (`call_...` / `toolu_...`)
//! to their exact emitted `DeepSeek`-V4.1 DSML parameter order for `KvPark` prefix-cache
//! anti-busting across multi-turn agent loops.
//!
//! When a client replays a previous assistant turn's tool call back as JSON arguments, JSON
//! object serializers often reorder keys alphabetically. Replaying those alphabetized keys
//! produces different DSML tokens than the model originally emitted on Turn `t`, busting
//! the KV prefix cache from that tool call onward. Recalling the exact [`EmittedDsmlParam`]
//! slice captured during Turn `t` guarantees 100% token-for-token KV prefix identity.

use std::collections::HashMap;
use std::fmt::{self, Debug};
use std::sync::{Arc, Mutex, PoisonError};

use ds_frontend::{
    CompletedDsmlCall, EmittedDsmlParam, ResponseInputItem, ResponsesInput, ResponsesRequest,
};

/// Number of independent lock-striped shards (power of two).
pub const SHARDS: usize = 16;
/// Default maximum cached tool calls across all shards.
pub const MAX_ENTRIES: usize = 16_384;
/// Default maximum resident memory across all shards (64 MiB).
pub const MAX_BYTES: usize = 64 * 1024 * 1024;
/// Entries larger than 2 MiB are skipped to prevent a single huge file-write from thrashing
/// the cache.
pub const MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;

/// Recalled tool call record stored in [`ToolCallRecallCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecalledToolCall {
    /// Function name originally emitted on Turn `t` (verified on recall).
    pub name: String,
    /// Exact DSML parameter list in original model emission order.
    pub params: Arc<[EmittedDsmlParam]>,
}

struct LruNode {
    key: String,
    value: RecalledToolCall,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct Shard {
    map: HashMap<String, usize>,
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
}

impl Shard {
    fn new(max_entries: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            bytes: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            max_entry_bytes,
        }
    }

    fn unlink(&mut self, idx: usize) {
        let (prev, next) = match self.nodes.get_mut(idx).and_then(Option::as_mut) {
            Some(node) => (node.prev.take(), node.next.take()),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(Some(pnode)) = self.nodes.get_mut(p) {
                    pnode.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(Some(nnode)) = self.nodes.get_mut(n) {
                    nnode.prev = prev;
                }
            }
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        if let Some(Some(node)) = self.nodes.get_mut(idx) {
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(h) => {
                if let Some(Some(hnode)) = self.nodes.get_mut(h) {
                    hnode.prev = Some(idx);
                }
            }
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    fn evict_tail(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        self.unlink(tail_idx);
        if let Some(node) = self.nodes.get_mut(tail_idx).and_then(Option::take) {
            self.map.remove(&node.key);
            self.bytes = self.bytes.saturating_sub(node.bytes);
            self.free.push(tail_idx);
            true
        } else {
            false
        }
    }

    fn insert(
        &mut self,
        call_id: String,
        name: String,
        params: Arc<[EmittedDsmlParam]>,
        size: usize,
    ) -> bool {
        if call_id.is_empty() || size > self.max_entry_bytes || size > self.max_bytes {
            return false;
        }

        if let Some(&idx) = self.map.get(&call_id) {
            if let Some(Some(node)) = self.nodes.get_mut(idx) {
                self.bytes = self.bytes.saturating_sub(node.bytes).saturating_add(size);
                node.value = RecalledToolCall { name, params };
                node.bytes = size;
            }
            self.move_to_front(idx);
            while self.bytes > self.max_bytes && self.map.len() > 1 {
                if !self.evict_tail() {
                    break;
                }
            }
            return true;
        }

        while self.map.len() >= self.max_entries || self.bytes.saturating_add(size) > self.max_bytes
        {
            if !self.evict_tail() {
                break;
            }
        }

        let node = LruNode {
            key: call_id.clone(),
            value: RecalledToolCall { name, params },
            bytes: size,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        self.map.insert(call_id, idx);
        self.bytes = self.bytes.saturating_add(size);
        self.push_front(idx);
        true
    }

    fn get(&mut self, call_id: &str) -> Option<RecalledToolCall> {
        let &idx = self.map.get(call_id)?;
        self.move_to_front(idx);
        let node = self.nodes.get(idx)?.as_ref()?;
        Some(RecalledToolCall {
            name: node.value.name.clone(),
            params: Arc::clone(&node.value.params),
        })
    }
}

/// Sharded (16-shard) `O(1)` bounded LRU cache for emitted DSML tool calls.
pub struct ToolCallRecallCache {
    shards: [Mutex<Shard>; SHARDS],
}

impl Debug for ToolCallRecallCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCallRecallCache")
            .field("shards", &SHARDS)
            .field("entries", &self.len())
            .field("resident_bytes", &self.resident_bytes())
            .finish()
    }
}

impl Default for ToolCallRecallCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallRecallCache {
    /// Create a cache with the production defaults (`16_384` entries, `64 MiB`, `2 MiB` max entry).
    pub fn new() -> Self {
        Self::with_limits(MAX_ENTRIES, MAX_BYTES, MAX_ENTRY_BYTES)
    }

    /// Create a cache with explicit aggregate entry/byte limits distributed across the 16 shards.
    pub fn with_limits(max_entries: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        let per_shard_entries = (max_entries / SHARDS).max(1);
        let per_shard_bytes = (max_bytes / SHARDS).max(1);
        let shards = std::array::from_fn(|_| {
            Mutex::new(Shard::new(
                per_shard_entries,
                per_shard_bytes,
                max_entry_bytes,
            ))
        });
        Self { shards }
    }

    /// Insert one emitted tool call under `call_id`. Returns `false` if skipped (empty ID or
    /// oversized entry).
    pub fn insert(&self, call_id: String, name: String, params: Arc<[EmittedDsmlParam]>) -> bool {
        if call_id.is_empty() {
            return false;
        }
        let size = estimate_entry_bytes(&call_id, &name, &params);
        let shard_idx = shard_index(&call_id);
        let mut shard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        shard.insert(call_id, name, params, size)
    }

    /// Record a batch of [`CompletedDsmlCall`] records captured from [`ds_frontend::DeepSeekV41OutputParser`].
    pub fn record_completed_calls(&self, calls: Vec<CompletedDsmlCall>) {
        for call in calls {
            let _ = self.insert(call.call_id, call.name, call.params);
        }
    }

    /// Record completed DSML calls while rewriting each `call_id` (for example `call_...` -> `toolu_...`).
    pub fn record_completed_calls_with_id_map(
        &self,
        calls: Vec<CompletedDsmlCall>,
        map_id: impl Fn(&str) -> String,
    ) {
        for call in calls {
            let wire_id = map_id(&call.call_id);
            let _ = self.insert(wire_id, call.name, call.params);
        }
    }

    /// Look up `call_id`, promoting it to MRU on hit.
    pub fn get(&self, call_id: &str) -> Option<RecalledToolCall> {
        if call_id.is_empty() {
            return None;
        }
        let shard_idx = shard_index(call_id);
        let mut shard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        shard.get(call_id)
    }

    /// Attach recalled exact DSML parameters onto matching `FunctionCall` items in `req`,
    /// verifying `recalled.name == name`. Returns the number of tool calls recalled.
    pub fn recall_into_request(&self, req: &mut ResponsesRequest) -> usize {
        let ResponsesInput::Items(items) = &mut req.input else {
            return 0;
        };
        let mut recalled_count = 0usize;
        for item in items {
            if let ResponseInputItem::FunctionCall {
                call_id,
                name,
                raw_dsml,
                ..
            } = item
                && raw_dsml.is_none()
                && !call_id.is_empty()
                && let Some(recalled) = self.get(call_id)
                && recalled.name == *name
            {
                *raw_dsml = Some(recalled.params);
                recalled_count += 1;
            }
        }
        recalled_count
    }

    /// Total cached entries across all shards.
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).map.len())
            .sum()
    }

    /// Whether the cache currently holds zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total estimated resident bytes across all shards.
    pub fn resident_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).bytes)
            .sum()
    }
}

fn shard_index(key: &str) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    usize::try_from(h & 0x0f).unwrap_or(0)
}

fn estimate_entry_bytes(call_id: &str, name: &str, params: &[EmittedDsmlParam]) -> usize {
    let params_bytes: usize = params
        .iter()
        .map(|p| p.name.len().saturating_add(p.raw_value.len()).saturating_add(48))
        .sum();
    call_id
        .len()
        .saturating_add(name.len())
        .saturating_add(params_bytes)
        .saturating_add(96)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_params(val: &str) -> Arc<[EmittedDsmlParam]> {
        Arc::from([EmittedDsmlParam {
            name: "path".to_string(),
            is_string: true,
            raw_value: val.to_string(),
        }])
    }

    fn keys_in_same_shard(count: usize) -> Vec<String> {
        let mut keys = Vec::with_capacity(count);
        let mut n = 0usize;
        while keys.len() < count {
            let candidate = format!("toolu_shard_{n}");
            if shard_index(&candidate) == 0 {
                keys.push(candidate);
            }
            n += 1;
        }
        keys
    }

    #[test]
    fn lru_evicts_least_recently_used_entry_within_shard() {
        // 32 total entries across 16 shards -> 2 entries per shard.
        let cache = ToolCallRecallCache::with_limits(32, 1024 * 1024, 64 * 1024);
        let keys = keys_in_same_shard(3);

        assert!(
            cache.insert(keys[0].clone(), "read".into(), sample_params("a.rs")),
            "insert first key"
        );
        assert!(
            cache.insert(keys[1].clone(), "read".into(), sample_params("b.rs")),
            "insert second key"
        );
        // Touch keys[0] so keys[1] becomes the LRU victim.
        assert_eq!(
            cache.get(&keys[0]).expect("keys[0] must hit").params[0].raw_value,
            "a.rs",
            "keys[0] promoted to MRU"
        );
        // Inserting keys[2] must evict keys[1], keeping keys[0] and keys[2].
        assert!(
            cache.insert(keys[2].clone(), "read".into(), sample_params("c.rs")),
            "insert third key"
        );
        assert!(cache.get(&keys[1]).is_none(), "LRU victim keys[1] must be evicted");
        assert!(cache.get(&keys[0]).is_some(), "MRU keys[0] must survive");
        assert!(cache.get(&keys[2]).is_some(), "newly inserted keys[2] must exist");
        assert_eq!(cache.len(), 2, "shard entry cap must be respected");
    }

    #[test]
    fn byte_cap_evicts_old_entries_and_skips_oversized_entries() {
        // 16 shards * 600 bytes per shard = 9600 bytes total; max single entry = 500 bytes.
        let cache = ToolCallRecallCache::with_limits(1024, 16 * 600, 500);
        let keys = keys_in_same_shard(3);

        // Oversized entry (> 500 bytes) must be rejected without mutating cache.
        let huge = "x".repeat(600);
        assert!(
            !cache.insert(keys[0].clone(), "write".into(), sample_params(&huge)),
            "entry exceeding max_entry_bytes must be skipped"
        );
        assert!(cache.is_empty(), "oversized insert must leave cache empty");

        // Two ~350-byte entries exceed the 600-byte per-shard cap: second evicts first.
        let medium = "y".repeat(200);
        assert!(
            cache.insert(keys[0].clone(), "write".into(), sample_params(&medium)),
            "first medium entry fits"
        );
        assert!(
            cache.insert(keys[1].clone(), "write".into(), sample_params(&medium)),
            "second medium entry evicts first under byte cap"
        );
        assert!(
            cache.get(&keys[0]).is_none(),
            "first medium entry must be evicted by byte limit"
        );
        assert!(
            cache.get(&keys[1]).is_some(),
            "second medium entry must remain resident"
        );
        assert!(
            cache.resident_bytes() <= 600,
            "resident bytes must remain within shard byte budget"
        );
    }

    #[test]
    fn recall_into_request_verifies_tool_name_match() {
        let cache = ToolCallRecallCache::new();
        cache.insert(
            "toolu_1".into(),
            "edit_file".into(),
            Arc::from([
                EmittedDsmlParam {
                    name: "z_content".into(),
                    is_string: true,
                    raw_value: "hello".into(),
                },
                EmittedDsmlParam {
                    name: "a_path".into(),
                    is_string: true,
                    raw_value: "src/main.rs".into(),
                },
            ]),
        );

        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"type": "function_call", "call_id": "toolu_1", "name": "edit_file", "arguments": "{}"},
                {"type": "function_call", "call_id": "toolu_1", "name": "different_tool", "arguments": "{}"}
            ]
        }))
        .expect("parse responses request");

        let count = cache.recall_into_request(&mut req);
        assert_eq!(count, 1, "only the name-matching tool call may be recalled");

        let ResponsesInput::Items(items) = &req.input else {
            panic!("expected items");
        };
        assert!(
            matches!(items[0], ResponseInputItem::FunctionCall { raw_dsml: Some(_), .. }),
            "matching tool name receives raw_dsml"
        );
        assert!(
            matches!(items[1], ResponseInputItem::FunctionCall { raw_dsml: None, .. }),
            "mismatched tool name must NOT receive raw_dsml"
        );
    }
}
