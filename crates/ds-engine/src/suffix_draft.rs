//! Zero-GPU-cost CPU Suffix / Prompt-Lookup Drafter (PLD).
//!
//! Inspired by Magnitude's `suffix.rs`, this module maintains a strictly bounded
//! 32,768-token (`128 KiB`) rolling token ring plus compact 2-way set-associative
//! 4-gram (`64 KiB`) and 3-gram (`32 KiB`) recency hash tables purely on Grace CPU
//! (`0` bytes HBM).
//!
//! - **O(1)** update per prompt or emitted token (`push` / `push_slice`).
//! - **`< 10 µs`** suffix lookup proposing up to `k <= 5` continuation tokens.
//! - **Automatic wraparound eviction**: every stored table entry is an absolute
//!   token position (`abs_pos + 1`, `0` = empty) validated against the live ring
//!   window `[oldest_pos, cur_pos]` before comparing tokens, so overwritten ring
//!   slots can never produce a stale match.
//! - **Greedy-only exactness**: in the scheduler/runner, PLD drafts are verified
//!   only on greedy streams (`temperature <= 1e-4`) against exact target argmax,
//!   producing 100% bit-identical output to plain greedy decode.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dspark_control::{COPY_DRAFT_MAX_K, CopyDraftHint, DSPARK_MAX_K, PldMatchHint};
use crate::nums::id_usize;

/// Rolling token ring capacity (`32,768` tokens = `128 KiB` of `u32`).
pub const SUFFIX_RING_CAP: usize = 32_768;

/// Maximum sliding-window token length indexed by [`Sa16Automaton`] (`32,768` tokens).
pub const SAM_WINDOW_CAP: usize = 32_768;

/// Strict upper bound on states in [`Sa16Automaton`] (`2 * SAM_WINDOW_CAP = 65,536`).
pub const SAM_MAX_STATES: usize = 65_536;

/// Maximum stochastic `SA-16` proposal length (`16` continuation tokens).
pub const SA16_STOCH_MAX_K: usize = 16;

/// Maximum chained `SA-16` / [`FleetCorpusSa`] continuation tokens appended after a neural
/// `DSpark` draft prefix (`DSpark-5 + SA-10 = 15` total draft tokens, `vlen = 16`).
pub const MAX_CHAINED_SA_K: usize = 10;

/// Sentinel token inserted between ingested segments in [`FleetCorpusSa`] so matches
/// and continuations never bridge across distinct completed requests.
pub const FLEET_CORPUS_SEPARATOR: u32 = u32::MAX;

/// Default maximum sliding-window token capacity of [`FleetCorpusSa`] (`131,072` tokens).
pub const DEFAULT_FLEET_CORPUS_MAX_TOKENS: usize = 131_072;

/// Local match length below which [`SuffixDrafter::propose_for_temperature_with_corpus`]
/// probes the subordinate [`FleetCorpusSa`] fallback.
pub const FLEET_FALLBACK_MATCH_LEN: usize = 5;

/// Minimum exact suffix match length required for a [`FleetCorpusSa`] fallback proposal.
pub const FLEET_MIN_MATCH_LEN: usize = 4;

/// Minimum number of valid (non-sentinel) tokens required before ingesting a completed
/// generation into [`FleetCorpusSa`].
pub const FLEET_MIN_INGEST_TOKENS: usize = 16;

/// Maximum number of trailing tokens ingested from a single completed generation.
pub const FLEET_MAX_SINGLE_INGEST_TOKENS: usize = 2_048;

/// Sentinel for absent state / edge indices in [`Sa16Automaton`].
const SAM_NONE: u32 = u32::MAX;

/// Out-degree threshold above which a non-root SAM state spills into the `O(1)` hash map.
const SAM_INLINE_DEG_LIMIT: u16 = 8;

/// Returns `true` when zero-bias `SA-16` causal suffix drafting is enabled for stochastic
/// (`temperature > 1e-4`) streams. Controlled by `SAGE_SA16` (default: ON).
#[must_use]
pub fn sa16_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_SA16").ok().is_none_or(|v| {
            let trimmed = v.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no"))
        })
    })
}

/// Returns `true` when tenant-scoped cross-request [`FleetCorpusSa`] fallback drafting is
/// enabled. Controlled by `SAGE_FLEET_CORPUS` (default: ON unless `"0"` / `"false"`).
#[must_use]
pub fn fleet_corpus_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_FLEET_CORPUS").ok().is_none_or(|v| {
            let trimmed = v.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no"))
        })
    })
}

/// Minimum exact suffix match length required by `SA-16` at `temperature`:
/// - `T <= 1e-4` (greedy): `>= 4`
/// - `1e-4 < T <= 0.7`: `>= 6`
/// - `T > 0.7`: `>= 8`
#[inline]
#[must_use]
pub const fn sa16_min_match_len(temperature: f32) -> usize {
    if temperature <= 1e-4 {
        4
    } else if temperature <= 0.7 {
        6
    } else {
        8
    }
}

#[derive(Debug, Clone, Copy)]
struct SamState {
    len: u32,
    link: u32,
    last_pos: u32,
    head_edge: u32,
    deg: u16,
}

#[derive(Debug, Clone, Copy)]
struct SamEdge {
    tok: u32,
    to: u32,
    next: u32,
}

/// Bounded Online Causal Suffix Automaton (`SA-16`).
///
/// Maintains exact longest-suffix matching over a rolling `<= window_cap`-token window (default
/// `32,768`) with `<= max_states` states (default `65,536`, `0` bytes GPU VRAM, `O(1)` amortized
/// `push`, strictly causal — only observes prompt + committed tokens up to step `t` and never
/// peeks future tokens).
#[derive(Debug, Clone)]
pub struct Sa16Automaton {
    window: Vec<u32>,
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    root_edges: HashMap<u32, u32>,
    overflow_edges: HashMap<(u32, u32), u32>,
    last: u32,
    pending_link_update: Option<(u32, u32)>,
    window_cap: usize,
    max_states: usize,
    compactions: usize,
}

impl Default for Sa16Automaton {
    fn default() -> Self {
        Self::new()
    }
}

impl Sa16Automaton {
    /// Create an empty online causal suffix automaton with the default `32,768`-token window
    /// and `65,536`-state cap (root state only).
    #[must_use]
    pub fn new() -> Self {
        Self::with_window_cap(SAM_WINDOW_CAP)
    }

    /// Create an empty online causal suffix automaton parameterized to `cap` window tokens
    /// and `max_states = (cap * 2).max(128)` states.
    #[must_use]
    pub fn with_window_cap(cap: usize) -> Self {
        let window_cap = cap.max(1);
        let max_states = window_cap.saturating_mul(2).max(128);
        let mut states = Vec::with_capacity(64);
        states.push(SamState {
            len: 0,
            link: SAM_NONE,
            last_pos: 0,
            head_edge: SAM_NONE,
            deg: 0,
        });
        Self {
            window: Vec::with_capacity(64),
            states,
            edges: Vec::with_capacity(64),
            root_edges: HashMap::new(),
            overflow_edges: HashMap::new(),
            last: 0,
            pending_link_update: None,
            window_cap,
            max_states,
            compactions: 0,
        }
    }

    /// Clear all states and tokens while reusing backing allocations.
    pub fn reset(&mut self) {
        self.window.clear();
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: SAM_NONE,
            last_pos: 0,
            head_edge: SAM_NONE,
            deg: 0,
        });
        self.edges.clear();
        self.root_edges.clear();
        self.overflow_edges.clear();
        self.last = 0;
        self.pending_link_update = None;
    }

    /// Current number of automaton states (strictly `<= self.max_states()`).
    #[inline]
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Current number of tokens in the causal sliding window (`<= self.window_cap()`).
    #[inline]
    #[must_use]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Configured sliding-window token capacity.
    #[inline]
    #[must_use]
    pub const fn window_cap(&self) -> usize {
        self.window_cap
    }

    /// Configured maximum number of automaton states (`(window_cap * 2).max(128)`).
    #[inline]
    #[must_use]
    pub const fn max_states(&self) -> usize {
        self.max_states
    }

    /// Number of synchronous `rollover_half_window()` compactions executed by this automaton.
    #[inline]
    #[must_use]
    pub const fn compaction_count(&self) -> usize {
        self.compactions
    }

    /// Approximate CPU heap footprint in bytes (`0` bytes GPU VRAM).
    #[inline]
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.window.capacity() * std::mem::size_of::<u32>()
            + self.states.capacity() * std::mem::size_of::<SamState>()
            + self.edges.capacity() * std::mem::size_of::<SamEdge>()
            + self.root_edges.capacity() * (std::mem::size_of::<(u32, u32)>() + 1)
            + self.overflow_edges.capacity() * (std::mem::size_of::<((u32, u32), u32)>() + 1)
    }

    #[inline]
    fn alloc_state(&mut self, len: u32, link: u32, last_pos: u32) -> u32 {
        let idx = u32::try_from(self.states.len()).unwrap_or(SAM_NONE - 1);
        self.states.push(SamState {
            len,
            link,
            last_pos,
            head_edge: SAM_NONE,
            deg: 0,
        });
        idx
    }

    #[inline]
    fn get_edge(&self, state: u32, tok: u32) -> Option<u32> {
        if state == 0 {
            return self.root_edges.get(&tok).copied();
        }
        let st = self.states[id_usize(state)];
        if st.deg > SAM_INLINE_DEG_LIMIT {
            return self
                .overflow_edges
                .get(&(state, tok))
                .map(|&ei| self.edges[id_usize(ei)].to);
        }
        let mut cur = st.head_edge;
        while cur != SAM_NONE {
            let e = self.edges[id_usize(cur)];
            if e.tok == tok {
                return Some(e.to);
            }
            cur = e.next;
        }
        None
    }

    #[inline]
    fn add_edge(&mut self, state: u32, tok: u32, to: u32) {
        if state == 0 {
            self.root_edges.insert(tok, to);
            return;
        }
        let si = id_usize(state);
        let prev_head = self.states[si].head_edge;
        let ei = u32::try_from(self.edges.len()).unwrap_or(SAM_NONE - 1);
        self.edges.push(SamEdge {
            tok,
            to,
            next: prev_head,
        });
        self.states[si].head_edge = ei;
        let new_deg = self.states[si].deg.saturating_add(1);
        self.states[si].deg = new_deg;
        if new_deg == SAM_INLINE_DEG_LIMIT + 1 {
            let mut cur = ei;
            while cur != SAM_NONE {
                let e = self.edges[id_usize(cur)];
                self.overflow_edges.insert((state, e.tok), cur);
                cur = e.next;
            }
        } else if new_deg > SAM_INLINE_DEG_LIMIT {
            self.overflow_edges.insert((state, tok), ei);
        }
    }

    #[inline]
    fn set_edge(&mut self, state: u32, tok: u32, new_to: u32) {
        if state == 0 {
            self.root_edges.insert(tok, new_to);
            return;
        }
        let st = self.states[id_usize(state)];
        if st.deg > SAM_INLINE_DEG_LIMIT {
            if let Some(&ei) = self.overflow_edges.get(&(state, tok)) {
                self.edges[id_usize(ei)].to = new_to;
            }
            return;
        }
        let mut cur = st.head_edge;
        while cur != SAM_NONE {
            let ei = id_usize(cur);
            if self.edges[ei].tok == tok {
                self.edges[ei].to = new_to;
                return;
            }
            cur = self.edges[ei].next;
        }
    }

    fn clone_edges(&mut self, src: u32, dst: u32) {
        let mut cur = self.states[id_usize(src)].head_edge;
        while cur != SAM_NONE {
            let e = self.edges[id_usize(cur)];
            self.add_edge(dst, e.tok, e.to);
            cur = e.next;
        }
    }

    /// Keep the trailing half of the sliding window and rebuild cleanly so
    /// `window.len() <= self.window_cap` and `states.len() <= self.max_states` hold forever
    /// with `O(1)` amortized cost.
    fn rollover_half_window(&mut self) {
        self.compactions = self.compactions.saturating_add(1);
        let keep = (self.window_cap / 2).min(self.window.len());
        let start = self.window.len().saturating_sub(keep);
        let tail: Vec<u32> = self.window[start..].to_vec();
        self.reset();
        for &tok in &tail {
            self.push_unchecked(tok);
        }
    }

    #[inline]
    fn flush_pending_link_update(&mut self, max_hops: usize) {
        if let Some((mut u, prev_pos)) = self.pending_link_update.take() {
            for _ in 0..max_hops {
                if u == 0 || u == SAM_NONE {
                    break;
                }
                let ui = id_usize(u);
                self.states[ui].last_pos = prev_pos;
                u = self.states[ui].link;
            }
        }
    }

    /// Push one observed token in `O(1)` amortized time, preserving strict causality and bounded state count.
    #[inline]
    pub fn push(&mut self, tok: u32) {
        if self.window.len() >= self.window_cap || self.states.len() + 2 > self.max_states {
            self.rollover_half_window();
        }
        self.push_unchecked(tok);
    }

    fn push_unchecked(&mut self, tok: u32) {
        // Apply deferred recency update from step `t - 1` before indexing step `t`, ensuring
        // every state `u != self.last` strictly satisfies `u.last_pos < t`.
        self.flush_pending_link_update(4);

        let pos = u32::try_from(self.window.len()).unwrap_or(0);
        self.window.push(tok);

        let cur_len = self.states[id_usize(self.last)].len + 1;
        let cur = self.alloc_state(cur_len, SAM_NONE, pos);
        let mut p = self.last;
        while p != SAM_NONE && self.get_edge(p, tok).is_none() {
            self.add_edge(p, tok, cur);
            p = self.states[id_usize(p)].link;
        }

        if p == SAM_NONE {
            self.states[id_usize(cur)].link = 0;
            self.pending_link_update = None;
        } else if let Some(q) = self.get_edge(p, tok) {
            let p_len = self.states[id_usize(p)].len;
            let q_st = self.states[id_usize(q)];
            if p_len + 1 == q_st.len {
                self.states[id_usize(cur)].link = q;
                self.pending_link_update = Some((q, pos));
            } else {
                let clone = self.alloc_state(p_len + 1, q_st.link, q_st.last_pos);
                self.clone_edges(q, clone);
                while p != SAM_NONE && self.get_edge(p, tok) == Some(q) {
                    self.set_edge(p, tok, clone);
                    p = self.states[id_usize(p)].link;
                }
                self.states[id_usize(q)].link = clone;
                self.states[id_usize(cur)].link = clone;
                self.pending_link_update = Some((clone, pos));
            }
        }
        self.last = cur;
    }

    /// Push a slice of tokens in order (`O(tokens.len())` amortized).
    #[inline]
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Push a corpus segment slice and flush pending suffix-link `last_pos` updates up to
    /// 8 suffix-link hops so immediate [`Self::query_suffix`] probes observe the newest
    /// segment occurrences without waiting for future tokens.
    pub fn push_corpus_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.flush_pending_link_update(8);
            self.push(tok);
        }
        self.flush_pending_link_update(8);
    }

    /// Walk from root state `0` over the trailing `<= 32` tokens of `needle` (following suffix
    /// links on miss) and extract up to `k_cap` continuation tokens from `window[end_pos + 1..]`,
    /// stopping strictly before [`FLEET_CORPUS_SEPARATOR`] so the sentinel never leaks and
    /// matches never bridge across ingested segments.
    #[must_use]
    pub fn query_suffix(
        &self,
        needle: &[u32],
        k_cap: usize,
        min_match_len: usize,
    ) -> Option<CopyDraftMatch> {
        let cap = k_cap.min(MAX_COPY_DRAFT_K);
        if cap == 0 || needle.is_empty() || self.window.is_empty() {
            return None;
        }
        let start = needle.len().saturating_sub(32);
        let tail = &needle[start..];

        let mut state: u32 = 0;
        let mut match_len: usize = 0;
        for &tok in tail {
            if tok == FLEET_CORPUS_SEPARATOR {
                state = 0;
                match_len = 0;
                continue;
            }
            while state != 0 && self.get_edge(state, tok).is_none() {
                state = self.states[id_usize(state)].link;
                if state == SAM_NONE {
                    state = 0;
                    match_len = 0;
                    break;
                }
                match_len = id_usize(self.states[id_usize(state)].len);
            }
            if let Some(next) = self.get_edge(state, tok) {
                state = next;
                match_len = match_len.saturating_add(1);
            } else {
                state = 0;
                match_len = 0;
            }
        }

        if state == 0 || match_len < min_match_len {
            return None;
        }
        let end_pos = id_usize(self.states[id_usize(state)].last_pos);
        let cont_start = end_pos.saturating_add(1);
        if cont_start >= self.window.len() || cont_start < match_len {
            return None;
        }

        let mut draft = [0u32; MAX_COPY_DRAFT_K];
        let mut len = 0usize;
        for &tok in self.window[cont_start..].iter().take(cap) {
            if tok == FLEET_CORPUS_SEPARATOR {
                break;
            }
            draft[len] = tok;
            len += 1;
        }
        if len == 0 {
            return None;
        }
        Some(CopyDraftMatch {
            draft,
            len,
            from_prediction: false,
            ngram_len: match_len,
        })
    }

    /// Exact `(match_len, end_pos)` of the longest suffix of `window` that occurred earlier
    /// (`end_pos < window.len() - 1`), or `None` if no earlier occurrence exists.
    #[inline]
    #[must_use]
    pub fn longest_suffix_match(&self) -> Option<(usize, usize)> {
        let cur_pos = self.window.len().checked_sub(1)?;
        let p = self.states[id_usize(self.last)].link;
        if p == 0 || p == SAM_NONE {
            return None;
        }
        let st = self.states[id_usize(p)];
        let match_len = id_usize(st.len);
        let end_pos = id_usize(st.last_pos);
        if match_len == 0 || end_pos >= cur_pos || end_pos + 1 < match_len {
            return None;
        }
        Some((match_len, end_pos))
    }

    /// Propose up to `k_cap` continuation tokens following the most recent longest-suffix match
    /// when `cur_match_len >= min_match_len`.
    #[must_use]
    pub fn propose_copy(&self, k_cap: usize, min_match_len: usize) -> Option<CopyDraftMatch> {
        let cap = k_cap.min(MAX_COPY_DRAFT_K);
        if cap == 0 {
            return None;
        }
        let (match_len, end_pos) = self.longest_suffix_match()?;
        if match_len < min_match_len {
            return None;
        }
        let cur_pos = self.window.len().checked_sub(1)?;
        let avail = cur_pos.saturating_sub(end_pos).min(cap);
        if avail == 0 {
            return None;
        }
        let mut draft = [0u32; MAX_COPY_DRAFT_K];
        let start = end_pos + 1;
        draft[..avail].copy_from_slice(&self.window[start..start + avail]);
        Some(CopyDraftMatch {
            draft,
            len: avail,
            from_prediction: false,
            ngram_len: match_len,
        })
    }
}

/// Double-buffered, zero-stall cross-request Suffix Automaton corpus (`0` bytes GPU VRAM).
///
/// Inspired by Ember's `FleetCorpusSa`, this corpus indexes completed unconstrained generations
/// inside a tenant scope (`cache_salt`) using two [`Sa16Automaton`] instances (`active` and
/// `shadow`):
/// - Once `active` reaches half capacity (`max_window_tokens / 2`), newly ingested segments are
///   mirrored into `shadow` alongside `active`.
/// - When `active` would overflow `max_window_tokens`, an `O(1)` `std::mem::swap(&mut active, &mut shadow)`
///   plus `shadow.reset()` rolls the window forward with zero synchronous compaction stalls.
/// - Segments are strictly separated by [`FLEET_CORPUS_SEPARATOR`] (`u32::MAX`) so matches and
///   continuations never bleed across distinct completed requests.
#[derive(Debug, Clone)]
pub struct FleetCorpusSa {
    active: Sa16Automaton,
    shadow: Sa16Automaton,
    max_window_tokens: usize,
    segments_ingested: u64,
    rollovers: u64,
}

impl Default for FleetCorpusSa {
    fn default() -> Self {
        Self::new(DEFAULT_FLEET_CORPUS_MAX_TOKENS)
    }
}

impl FleetCorpusSa {
    /// Create an empty double-buffered corpus with maximum sliding window `max_window_tokens`
    /// (clamped to `>= 64` so single-segment cap `max_window / 4 >= FLEET_MIN_INGEST_TOKENS`).
    #[must_use]
    pub fn new(max_window_tokens: usize) -> Self {
        let cap = max_window_tokens.max(FLEET_MIN_INGEST_TOKENS.saturating_mul(4));
        Self {
            active: Sa16Automaton::with_window_cap(cap),
            shadow: Sa16Automaton::with_window_cap(cap),
            max_window_tokens: cap,
            segments_ingested: 0,
            rollovers: 0,
        }
    }

    /// Current number of tokens in the `active` corpus automaton (`<= max_window_tokens`).
    #[inline]
    #[must_use]
    pub fn window_len(&self) -> usize {
        self.active.window_len()
    }

    /// Current number of tokens mirrored in the `shadow` corpus automaton.
    #[inline]
    #[must_use]
    pub fn shadow_window_len(&self) -> usize {
        self.shadow.window_len()
    }

    /// Configured maximum token capacity of the `active` corpus window.
    #[inline]
    #[must_use]
    pub const fn max_window_tokens(&self) -> usize {
        self.max_window_tokens
    }

    /// Total number of segments ingested into this corpus.
    #[inline]
    #[must_use]
    pub const fn segments_ingested(&self) -> u64 {
        self.segments_ingested
    }

    /// Total number of `O(1)` double-buffered swaps performed.
    #[inline]
    #[must_use]
    pub const fn rollovers(&self) -> u64 {
        self.rollovers
    }

    /// Total number of synchronous SAM half-window compactions across both buffers (always `0`
    /// under normal double-buffered operation).
    #[inline]
    #[must_use]
    pub const fn compaction_count(&self) -> usize {
        self.active.compaction_count() + self.shadow.compaction_count()
    }

    /// Approximate CPU heap footprint across both buffers in bytes (`0` bytes GPU VRAM).
    #[inline]
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.active.heap_bytes().saturating_add(self.shadow.heap_bytes())
    }

    /// Ingest a completed generation segment into the corpus.
    ///
    /// - Skips segments with fewer than [`FLEET_MIN_INGEST_TOKENS`] (`16`) valid tokens.
    /// - Sanitizes out any [`FLEET_CORPUS_SEPARATOR`] (`u32::MAX`) tokens and clamps to the
    ///   trailing `min(max_window_tokens / 4, FLEET_MAX_SINGLE_INGEST_TOKENS)` valid tokens.
    /// - Inserts [`FLEET_CORPUS_SEPARATOR`] strictly between consecutive segments.
    /// - Swaps `active` and `shadow` in `O(1)` when `active` would exceed `max_window_tokens`,
    ///   and mirrors segments into `shadow` once `active.window_len() >= max_window_tokens / 2`.
    pub fn ingest_segment(&mut self, tokens: &[u32]) -> bool {
        let max_single = (self.max_window_tokens / 4).min(FLEET_MAX_SINGLE_INGEST_TOKENS);
        if max_single < FLEET_MIN_INGEST_TOKENS || tokens.len() < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        let mut cleaned = Vec::with_capacity(tokens.len().min(max_single));
        for &tok in tokens.iter().rev() {
            if tok != FLEET_CORPUS_SEPARATOR {
                cleaned.push(tok);
                if cleaned.len() >= max_single {
                    break;
                }
            }
        }
        if cleaned.len() < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        cleaned.reverse();

        let need_sep = usize::from(self.active.window_len() > 0);
        let needed = cleaned.len().saturating_add(need_sep);
        if self.active.window_len().saturating_add(needed) > self.max_window_tokens {
            std::mem::swap(&mut self.active, &mut self.shadow);
            self.shadow.reset();
            self.rollovers = self.rollovers.saturating_add(1);
            let post_sep = usize::from(self.active.window_len() > 0);
            if self
                .active
                .window_len()
                .saturating_add(cleaned.len().saturating_add(post_sep))
                > self.max_window_tokens
            {
                self.active.reset();
            }
        }

        if self.active.window_len() > 0 {
            self.active.push_corpus_slice(&[FLEET_CORPUS_SEPARATOR]);
        }
        self.active.push_corpus_slice(&cleaned);

        if self.active.window_len() >= self.max_window_tokens / 2 {
            let shadow_sep = usize::from(self.shadow.window_len() > 0);
            let shadow_needed = cleaned.len().saturating_add(shadow_sep);
            if self.shadow.window_len().saturating_add(shadow_needed) <= self.max_window_tokens {
                if self.shadow.window_len() > 0 {
                    self.shadow.push_corpus_slice(&[FLEET_CORPUS_SEPARATOR]);
                }
                self.shadow.push_corpus_slice(&cleaned);
            }
        }

        self.segments_ingested = self.segments_ingested.saturating_add(1);
        true
    }

    /// Query the `active` corpus for a temperature-gated suffix continuation match.
    ///
    /// Requires exact match length `>= FLEET_MIN_MATCH_LEN.max(sa16_min_match_len(temperature))`,
    /// capping stochastic continuation proposals at [`SA16_STOCH_MAX_K`].
    #[must_use]
    pub fn query_fallback(
        &self,
        needle: &[u32],
        k_cap: usize,
        temperature: f32,
    ) -> Option<CopyDraftMatch> {
        let min_match_len = FLEET_MIN_MATCH_LEN.max(sa16_min_match_len(temperature));
        let cap = if temperature > 1e-4 {
            k_cap.min(SA16_STOCH_MAX_K)
        } else {
            k_cap
        };
        self.active.query_suffix(needle, cap, min_match_len)
    }
}

/// Maximum prediction buffer length indexed per sequence (`32,768` tokens = `128 KiB` of `u32`).
pub const PREDICTION_MAX_TOKENS: usize = 32_768;

/// Bitmask for indexing into the power-of-two rolling ring.
const RING_MASK: usize = SUFFIX_RING_CAP - 1;

/// Number of 2-way buckets in the 4-gram hash table (`8,192 * 2 * 4 B = 64 KiB`).
const HASH4_BUCKETS: usize = 8_192;

/// Mask for `HASH4_BUCKETS` (`8,192 - 1`).
const HASH4_MASK: u64 = 8_191;

/// Number of 2-way buckets in the 3-gram hash table (`4,096 * 2 * 4 B = 32 KiB`).
const HASH3_BUCKETS: usize = 4_096;

/// Mask for `HASH3_BUCKETS` (`4,096 - 1`).
const HASH3_MASK: u64 = 4_095;

/// Local forward scan radius around `last_anchor` for monotonic post-hunk resync (`<= 512` tokens).
const PRED_LOCAL_RESYNC_WINDOW: usize = 512;

/// Maximum continuation draft tokens proposed by normal PLD (matches `DSpark`-5 width).
pub const MAX_PLD_DRAFT_K: usize = DSPARK_MAX_K;

/// Maximum continuation draft tokens proposed by wide lossless Copy-Draft (`B = 32` verify).
pub const MAX_COPY_DRAFT_K: usize = COPY_DRAFT_MAX_K;

/// A verified suffix / prompt-lookup match proposing `len` continuation tokens (`1..=5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixMatch {
    /// Proposed continuation draft tokens (entries `0..len` are valid).
    pub draft: [u32; MAX_PLD_DRAFT_K],
    /// Number of valid draft tokens in `draft` (`1..=MAX_PLD_DRAFT_K`).
    pub len: usize,
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
}

impl SuffixMatch {
    /// Compact hint passed to [`crate::dspark_control::DsparkController`] for competition.
    #[inline]
    #[must_use]
    pub const fn hint(self) -> PldMatchHint {
        PldMatchHint {
            ngram_len: self.ngram_len,
            draft_len: self.len,
        }
    }
}

/// A wide copy-draft match proposing up to `MAX_COPY_DRAFT_K` (`31`) continuation tokens
/// from either an explicit request `prediction` payload or the rolling prompt ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyDraftMatch {
    /// Proposed continuation draft tokens (entries `0..len` are valid).
    pub draft: [u32; MAX_COPY_DRAFT_K],
    /// Number of valid draft tokens in `draft` (`1..=MAX_COPY_DRAFT_K`).
    pub len: usize,
    /// `true` when sourced from the request's `prediction` buffer; `false` for prompt ring.
    pub from_prediction: bool,
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
}

impl CopyDraftMatch {
    /// Compact hint passed to [`crate::dspark_control::DsparkController::choose_b1_strategy_with_copy`].
    #[inline]
    #[must_use]
    pub const fn hint(self, cursor_locked: bool) -> CopyDraftHint {
        CopyDraftHint {
            ngram_len: self.ngram_len,
            draft_len: self.len,
            from_prediction: self.from_prediction,
            cursor_locked,
        }
    }

    /// Truncates this match to a standard `<= 5`-token [`SuffixMatch`].
    #[inline]
    #[must_use]
    pub fn as_suffix_match(self) -> SuffixMatch {
        let len = self.len.min(MAX_PLD_DRAFT_K);
        let mut draft = [0u32; MAX_PLD_DRAFT_K];
        draft[..len].copy_from_slice(&self.draft[..len]);
        SuffixMatch {
            draft,
            len,
            ngram_len: self.ngram_len,
        }
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

#[inline]
fn hash4_bucket(t0: u32, t1: u32, t2: u32, t3: u32) -> usize {
    let lo = u64::from(t0) | (u64::from(t1) << 32);
    let hi = u64::from(t2) | (u64::from(t3) << 32);
    let h = mix64(lo ^ mix64(hi.wrapping_add(0x9e37_79b9_7f4a_7c15)));
    usize::try_from(h & HASH4_MASK).unwrap_or(0)
}

#[inline]
fn hash3_bucket(t0: u32, t1: u32, t2: u32) -> usize {
    let lo = u64::from(t0) | (u64::from(t1) << 32);
    let h = mix64(lo ^ u64::from(t2).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    usize::try_from(h & HASH3_MASK).unwrap_or(0)
}

/// Compact zero-GPU-cost index over a request's predicted output tokens (`<= 32,768`).
///
/// Tracks a monotonic/resyncable cursor (`pred_cursor`) for `O(1)` sequential copy tracking
/// across file rewrites, plus 2-way 4-gram and 3-gram hash tables for instant resync after
/// edited hunks or large deletions.
#[derive(Debug, Clone)]
struct PredictionIndex {
    /// Truncated predicted output tokens (`len <= PREDICTION_MAX_TOKENS`).
    tokens: Box<[u32]>,
    /// 2-way 4-gram index storing `next_pos = end_idx + 1` (`0` = empty).
    hash4: Box<[[u32; 2]]>,
    /// 2-way 3-gram index storing `next_pos = end_idx + 1` (`0` = empty).
    hash3: Box<[[u32; 2]]>,
    /// Next expected continuation index into `tokens` when tracking sequentially in `O(1)`.
    pred_cursor: Option<usize>,
    /// Last matched position in `tokens` (anchors monotonic post-hunk local forward resync).
    last_anchor: usize,
    /// Whether the most recent `propose` hit the `O(1)` cursor fast path.
    last_hit_cursor_locked: bool,
}

impl PredictionIndex {
    fn new(raw_tokens: &[u32]) -> Option<Self> {
        if raw_tokens.is_empty() {
            return None;
        }
        let len = raw_tokens.len().min(PREDICTION_MAX_TOKENS);
        let tokens = raw_tokens[..len].to_vec().into_boxed_slice();
        let mut hash4 = vec![[0u32; 2]; HASH4_BUCKETS].into_boxed_slice();
        let mut hash3 = vec![[0u32; 2]; HASH3_BUCKETS].into_boxed_slice();

        // Index every position `end_idx` that has at least 1 continuation token (`end_idx + 1 < len`).
        if len >= 4 {
            for end_idx in 2..(len - 1) {
                let next_pos = end_idx + 1;
                let entry = u32::try_from(next_pos).unwrap_or(0);
                if entry == 0 {
                    continue;
                }
                let t0 = tokens[end_idx - 2];
                let t1 = tokens[end_idx - 1];
                let t2 = tokens[end_idx];
                let slot3 = &mut hash3[hash3_bucket(t0, t1, t2)];
                if slot3[0] == 0 {
                    slot3[0] = entry;
                } else if slot3[0] != entry {
                    slot3[1] = entry;
                }

                if end_idx >= 3 {
                    let t_neg1 = tokens[end_idx - 3];
                    let slot4 = &mut hash4[hash4_bucket(t_neg1, t0, t1, t2)];
                    if slot4[0] == 0 {
                        slot4[0] = entry;
                    } else if slot4[0] != entry {
                        slot4[1] = entry;
                    }
                }
            }
        }

        Some(Self {
            tokens,
            hash4,
            hash3,
            pred_cursor: None,
            last_anchor: 0,
            last_hit_cursor_locked: false,
        })
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.tokens.len() * std::mem::size_of::<u32>()
            + self.hash4.len() * std::mem::size_of::<[u32; 2]>()
            + self.hash3.len() * std::mem::size_of::<[u32; 2]>()
    }

    #[inline]
    fn reset_cursor(&mut self) {
        self.pred_cursor = None;
        self.last_anchor = 0;
        self.last_hit_cursor_locked = false;
    }

    #[inline]
    fn on_push(&mut self, tok: u32) {
        if let Some(pos) = self.pred_cursor {
            if pos < self.tokens.len() && self.tokens[pos] == tok {
                let next = pos + 1;
                self.pred_cursor = Some(next);
                self.last_anchor = next;
            } else {
                self.last_anchor = pos;
                self.pred_cursor = None;
            }
        }
    }

    /// Check if `pred_cursor` matches the trailing 3–4 emitted tokens `[s0, s1, s2, s3]`.
    #[inline]
    fn check_cursor(&self, s0: Option<u32>, s1: u32, s2: u32, s3: u32) -> Option<(usize, usize)> {
        let pos = self.pred_cursor?;
        if pos >= self.tokens.len() || pos < 3 {
            return None;
        }
        if let Some(t0) = s0
            && pos >= 4
            && self.tokens[pos - 4] == t0
            && self.tokens[pos - 3] == s1
            && self.tokens[pos - 2] == s2
            && self.tokens[pos - 1] == s3
        {
            return Some((pos, 4));
        }
        if self.tokens[pos - 3] == s1
            && self.tokens[pos - 2] == s2
            && self.tokens[pos - 1] == s3
        {
            return Some((pos, 3));
        }
        None
    }

    /// Find the best forward-preferring match `(next_pos, ngram_len)` for trailing tokens.
    fn find_resync(&self, s0: Option<u32>, s1: u32, s2: u32, s3: u32) -> Option<(usize, usize)> {
        let len = self.tokens.len();
        if len < 4 {
            return None;
        }

        // 1. Bounded local forward scan around `last_anchor` for monotonic post-hunk resync
        //    (handles repeated boilerplate 4-grams without hash-bucket collisions).
        if let Some(t0) = s0 {
            let start = self.last_anchor.saturating_sub(8).max(3);
            let end = self
                .last_anchor
                .saturating_add(PRED_LOCAL_RESYNC_WINDOW)
                .min(len - 1);
            for end_idx in start..end {
                if self.tokens[end_idx] == s3
                    && self.tokens[end_idx - 1] == s2
                    && self.tokens[end_idx - 2] == s1
                    && self.tokens[end_idx - 3] == t0
                {
                    return Some((end_idx + 1, 4));
                }
            }

            // 2. Global O(1) 2-way 4-gram hash lookup (handles arbitrarily large deletions/jumps).
            let b4 = hash4_bucket(t0, s1, s2, s3);
            let mut best: Option<usize> = None;
            for &entry in &self.hash4[b4] {
                if entry == 0 {
                    continue;
                }
                let next_pos = id_usize(entry);
                if next_pos < 4 || next_pos >= len {
                    continue;
                }
                if self.tokens[next_pos - 1] == s3
                    && self.tokens[next_pos - 2] == s2
                    && self.tokens[next_pos - 3] == s1
                    && self.tokens[next_pos - 4] == t0
                {
                    best = Some(Self::prefer_forward(best, next_pos, self.last_anchor));
                }
            }
            if let Some(pos) = best {
                return Some((pos, 4));
            }
        }

        // 3. Global O(1) 2-way 3-gram hash fallback.
        let b3 = hash3_bucket(s1, s2, s3);
        let mut best: Option<usize> = None;
        for &entry in &self.hash3[b3] {
            if entry == 0 {
                continue;
            }
            let next_pos = id_usize(entry);
            if next_pos < 3 || next_pos >= len {
                continue;
            }
            if self.tokens[next_pos - 1] == s3
                && self.tokens[next_pos - 2] == s2
                && self.tokens[next_pos - 3] == s1
            {
                best = Some(Self::prefer_forward(best, next_pos, self.last_anchor));
            }
        }
        best.map(|pos| (pos, 3))
    }

    #[inline]
    fn prefer_forward(current: Option<usize>, cand: usize, anchor: usize) -> usize {
        let Some(prev) = current else {
            return cand;
        };
        let prev_fwd = prev >= anchor;
        let cand_fwd = cand >= anchor;
        match (prev_fwd, cand_fwd) {
            (false, true) => cand,
            (true, false) => prev,
            _ => prev.min(cand),
        }
    }

    fn build_copy_match(&self, next_pos: usize, cap: usize, ngram_len: usize) -> Option<CopyDraftMatch> {
        let avail = self.tokens.len().saturating_sub(next_pos).min(cap);
        if avail == 0 {
            return None;
        }
        let mut draft = [0u32; MAX_COPY_DRAFT_K];
        draft[..avail].copy_from_slice(&self.tokens[next_pos..next_pos + avail]);
        Some(CopyDraftMatch {
            draft,
            len: avail,
            from_prediction: true,
            ngram_len,
        })
    }

    /// Read-only lookup into `PredictionIndex` (used by immutable `SuffixDrafter::lookup`).
    fn lookup_readonly(
        &self,
        s0: Option<u32>,
        s1: u32,
        s2: u32,
        s3: u32,
        cap: usize,
    ) -> Option<SuffixMatch> {
        let (next_pos, ngram_len) = self
            .check_cursor(s0, s1, s2, s3)
            .or_else(|| self.find_resync(s0, s1, s2, s3))?;
        let avail = self
            .tokens
            .len()
            .saturating_sub(next_pos)
            .min(cap.min(MAX_PLD_DRAFT_K));
        if avail == 0 {
            return None;
        }
        let mut draft = [0u32; MAX_PLD_DRAFT_K];
        draft[..avail].copy_from_slice(&self.tokens[next_pos..next_pos + avail]);
        Some(SuffixMatch {
            draft,
            len: avail,
            ngram_len,
        })
    }

    /// Read-only copy proposal returning `(next_pos, base_ngram)` without mutating cursor state.
    #[inline]
    fn find_copy_readonly(&self, s0: Option<u32>, s1: u32, s2: u32, s3: u32) -> Option<(usize, usize)> {
        self.check_cursor(s0, s1, s2, s3)
            .or_else(|| self.find_resync(s0, s1, s2, s3))
    }

    /// Read-only 4-gram copy proposal without mutating cursor state (never returns a 3-gram-only hit).
    #[inline]
    fn find_copy_4gram_readonly(&self, t0: u32, s1: u32, s2: u32, s3: u32) -> Option<(usize, usize)> {
        self.check_cursor(Some(t0), s1, s2, s3)
            .filter(|&(_, ng)| ng >= 4)
            .or_else(|| {
                self.find_resync(Some(t0), s1, s2, s3)
                    .filter(|&(_, ng)| ng >= 4)
            })
    }

    /// Exact backward suffix match length ending at `next_pos - 1` against the rolling ring.
    #[inline]
    fn suffix_match_len(&self, next_pos: usize, ring: &[u32], cur: u64, live_len: usize) -> usize {
        let max_check = next_pos.min(live_len).min(64);
        let cur_idx = usize::try_from(cur).unwrap_or(0);
        let mut matched = 0usize;
        while matched < max_check
            && self.tokens[next_pos - 1 - matched] == ring[cur_idx.wrapping_sub(matched) & RING_MASK]
        {
            matched += 1;
        }
        matched
    }

    /// Exact backward suffix match length ending at `next_pos - 1` against an explicit slice.
    #[inline]
    fn suffix_match_len_slice(&self, next_pos: usize, needle: &[u32]) -> usize {
        let max_check = next_pos.min(needle.len()).min(64);
        let nlen = needle.len();
        let mut matched = 0usize;
        while matched < max_check
            && self.tokens[next_pos - 1 - matched] == needle[nlen - 1 - matched]
        {
            matched += 1;
        }
        matched
    }

    /// Stateful copy proposal updating `pred_cursor` and `last_anchor` in `O(1)` on sequential hits.
    fn propose_copy(
        &mut self,
        s0: Option<u32>,
        s1: u32,
        s2: u32,
        s3: u32,
        cap: usize,
    ) -> Option<CopyDraftMatch> {
        // 1. O(1) cursor fast path.
        if let Some((next_pos, ngram_len)) = self.check_cursor(s0, s1, s2, s3) {
            self.last_hit_cursor_locked = true;
            return self.build_copy_match(next_pos, cap, ngram_len);
        }
        // Cursor missed or was unset: clear stale cursor and resync.
        if let Some(stale) = self.pred_cursor.take() {
            self.last_anchor = stale;
        }
        self.last_hit_cursor_locked = false;

        let (next_pos, ngram_len) = self.find_resync(s0, s1, s2, s3)?;
        self.pred_cursor = Some(next_pos);
        self.last_anchor = next_pos;
        self.build_copy_match(next_pos, cap, ngram_len)
    }
}

/// Bounded per-sequence CPU suffix / prompt-lookup drafter (`128 KiB` token ring + `96 KiB` index)
/// with optional zero-GPU-cost `PredictionIndex` (`<= 224 KiB` CPU heap).
#[derive(Debug, Clone)]
pub struct SuffixDrafter {
    /// Rolling 32k-token ring (`ring[abs_pos & RING_MASK]`).
    ring: Box<[u32]>,
    /// 2-way recency-ordered 4-gram index storing `abs_pos + 1` (`0` = empty).
    hash4: Box<[[u32; 2]]>,
    /// 2-way recency-ordered 3-gram index storing `abs_pos + 1` (`0` = empty).
    hash3: Box<[[u32; 2]]>,
    /// Total tokens pushed into this drafter (next write goes to `total_pushed & RING_MASK`).
    total_pushed: u64,
    /// Optional predicted output token index (`prediction` API field) with monotonic cursor.
    prediction: Option<PredictionIndex>,
    /// Bounded online causal suffix automaton (`<= 65,536` states over `<= 32,768`-token window).
    sam: Sa16Automaton,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    /// Allocate an empty bounded suffix drafter (`0` bytes HBM, `224 KiB` base CPU heap + lazy `Sa16Automaton`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: vec![0u32; SUFFIX_RING_CAP].into_boxed_slice(),
            hash4: vec![[0u32; 2]; HASH4_BUCKETS].into_boxed_slice(),
            hash3: vec![[0u32; 2]; HASH3_BUCKETS].into_boxed_slice(),
            total_pushed: 0,
            prediction: None,
            sam: Sa16Automaton::new(),
        }
    }

    /// Construct a drafter seeded from `prompt_tokens`.
    ///
    /// Only the trailing `<= SUFFIX_RING_CAP` tokens are scanned, keeping seeding `O(min(P, 32k))`
    /// even for 500k–1M token prompts.
    #[must_use]
    pub fn from_prompt(prompt_tokens: &[u32]) -> Self {
        let mut drafter = Self::new();
        let start = prompt_tokens.len().saturating_sub(SUFFIX_RING_CAP);
        drafter.push_slice(&prompt_tokens[start..]);
        drafter
    }

    /// Construct a compact tail-only drafter bounded to `window_cap` SAM tokens (for `C=16..256`
    /// streams), indexing only the trailing `window_cap.clamp(64, SUFFIX_RING_CAP)` tokens of
    /// `prompt`.
    #[must_use]
    pub fn from_prompt_tail(prompt: &[u32], window_cap: usize) -> Self {
        let cap = window_cap.clamp(64, SUFFIX_RING_CAP);
        let mut drafter = Self {
            ring: vec![0u32; SUFFIX_RING_CAP].into_boxed_slice(),
            hash4: vec![[0u32; 2]; HASH4_BUCKETS].into_boxed_slice(),
            hash3: vec![[0u32; 2]; HASH3_BUCKETS].into_boxed_slice(),
            total_pushed: 0,
            prediction: None,
            sam: Sa16Automaton::with_window_cap(cap),
        };
        let start = prompt.len().saturating_sub(cap);
        drafter.push_slice(&prompt[start..]);
        drafter
    }

    /// Extract up to `max_len` trailing tokens from the rolling token ring in chronological order.
    #[must_use]
    pub fn tail_tokens(&self, max_len: usize) -> Vec<u32> {
        let live = usize::try_from(self.total_pushed)
            .unwrap_or(SUFFIX_RING_CAP)
            .min(SUFFIX_RING_CAP);
        let take = max_len.min(live);
        if take == 0 {
            return Vec::new();
        }
        let start = self
            .total_pushed
            .saturating_sub(u64::try_from(take).unwrap_or(0));
        let base = usize::try_from(start).unwrap_or(0);
        let mut out = Vec::with_capacity(take);
        for j in 0..take {
            out.push(self.ring[base.wrapping_add(j) & RING_MASK]);
        }
        out
    }

    /// Construct a drafter seeded from `prompt_tokens` and optionally attach a `PredictionIndex`.
    ///
    /// `prediction_tokens` is attached *after* seeding the prompt ring so the prediction cursor
    /// starts cleanly at `None` / anchor `0` when decode begins.
    #[must_use]
    pub fn from_prompt_with_prediction(
        prompt_tokens: &[u32],
        prediction_tokens: Option<&[u32]>,
    ) -> Self {
        let mut drafter = Self::from_prompt(prompt_tokens);
        if let Some(tokens) = prediction_tokens {
            drafter.set_prediction(tokens);
        }
        drafter
    }

    /// Builder helper that attaches `prediction_tokens` (truncated to `PREDICTION_MAX_TOKENS`).
    #[must_use]
    pub fn with_prediction(mut self, prediction_tokens: &[u32]) -> Self {
        self.set_prediction(prediction_tokens);
        self
    }

    /// Attach or replace the optional `PredictionIndex` (empty slices clear any existing index).
    pub fn set_prediction(&mut self, prediction_tokens: &[u32]) {
        self.prediction = PredictionIndex::new(prediction_tokens);
    }

    /// Returns `true` if a non-empty `PredictionIndex` is attached.
    #[inline]
    #[must_use]
    pub const fn has_prediction(&self) -> bool {
        self.prediction.is_some()
    }

    /// Current `O(1)` sequential cursor inside the attached `PredictionIndex`, if locked.
    #[inline]
    #[must_use]
    pub fn prediction_cursor(&self) -> Option<usize> {
        self.prediction.as_ref().and_then(|p| p.pred_cursor)
    }

    /// Returns `true` if the most recent [`Self::propose_copy`] call hit the `O(1)` locked
    /// `PredictionIndex` cursor fast path.
    #[inline]
    #[must_use]
    pub fn last_copy_cursor_locked(&self) -> bool {
        self.prediction
            .as_ref()
            .is_some_and(|p| p.last_hit_cursor_locked)
    }

    /// Total tokens pushed into this drafter (including evicted prefix tokens).
    #[inline]
    #[must_use]
    pub const fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    /// Heap memory footprint in bytes (token ring + 4-gram & 3-gram hash tables + optional prediction index).
    #[inline]
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.ring.len() * std::mem::size_of::<u32>()
            + self.hash4.len() * std::mem::size_of::<[u32; 2]>()
            + self.hash3.len() * std::mem::size_of::<[u32; 2]>()
            + self.prediction.as_ref().map_or(0, PredictionIndex::heap_bytes)
    }

    /// Rolling token ring memory in bytes (`131,072` = `128 KiB`).
    #[inline]
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.ring.len() * std::mem::size_of::<u32>()
    }

    /// CPU heap memory used by the bounded online causal suffix automaton (`0` bytes VRAM).
    #[inline]
    #[must_use]
    pub fn sam_heap_bytes(&self) -> usize {
        self.sam.heap_bytes()
    }

    /// Current number of states in the bounded online causal suffix automaton (`<= 65,536`).
    #[inline]
    #[must_use]
    pub fn sam_state_count(&self) -> usize {
        self.sam.state_count()
    }

    /// Exact longest earlier suffix match length tracked by [`Sa16Automaton`], or `0` if none.
    #[inline]
    #[must_use]
    pub fn sam_match_len(&self) -> usize {
        self.sam.longest_suffix_match().map_or(0, |(len, _)| len)
    }

    /// Push one token in `O(1)` time.
    ///
    /// Indexes the *previous* end position (`cur - 1`) once `tok` arrives at `cur`, so every
    /// indexed position is guaranteed to have at least one live continuation token and never
    /// wastes a bucket slot on the current lookup suffix itself.
    #[inline]
    pub fn push(&mut self, tok: u32) {
        // Guard against impossible u32 overflow (>4B tokens) by resetting cleanly.
        if self.total_pushed >= u64::from(u32::MAX) - 1 {
            self.reset();
        }
        let cur = self.total_pushed;
        let cur_idx = usize::try_from(cur).unwrap_or(0) & RING_MASK;
        self.ring[cur_idx] = tok;
        self.total_pushed = cur + 1;

        // Index `prev = cur - 1` now that `cur` provides at least 1 continuation token.
        if cur >= 3 {
            let prev = cur - 1;
            let entry = u32::try_from(prev + 1).unwrap_or(0);
            let p_idx = usize::try_from(prev).unwrap_or(0);
            let t2 = self.ring[p_idx & RING_MASK];
            let t1 = self.ring[p_idx.wrapping_sub(1) & RING_MASK];
            let t0 = self.ring[p_idx.wrapping_sub(2) & RING_MASK];
            let b3 = hash3_bucket(t0, t1, t2);
            let slot3 = &mut self.hash3[b3];
            if slot3[0] != entry {
                slot3[1] = slot3[0];
                slot3[0] = entry;
            }

            if prev >= 3 {
                let t_neg1 = self.ring[p_idx.wrapping_sub(3) & RING_MASK];
                let b4 = hash4_bucket(t_neg1, t0, t1, t2);
                let slot4 = &mut self.hash4[b4];
                if slot4[0] != entry {
                    slot4[1] = slot4[0];
                    slot4[0] = entry;
                }
            }
        }

        if let Some(ref mut pred) = self.prediction {
            pred.on_push(tok);
        }
        self.sam.push(tok);
    }

    /// Push a slice of tokens in order (`O(slice.len())`).
    #[inline]
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Clear all state without reallocating.
    pub fn reset(&mut self) {
        self.hash4.fill([0u32; 2]);
        self.hash3.fill([0u32; 2]);
        self.total_pushed = 0;
        if let Some(ref mut pred) = self.prediction {
            pred.reset_cursor();
        }
        self.sam.reset();
    }

    /// Look up the most recent 4-gram (preferred) or 3-gram suffix match ending at the latest
    /// pushed token, proposing up to `max_k.min(MAX_PLD_DRAFT_K)` continuation tokens.
    #[must_use]
    pub fn lookup(&self, max_k: usize) -> Option<SuffixMatch> {
        let cap = max_k.min(MAX_PLD_DRAFT_K);
        if cap == 0 || self.total_pushed < 3 {
            return None;
        }
        let cur = self.total_pushed - 1;
        let cur_idx = usize::try_from(cur).unwrap_or(0);
        let s3 = self.ring[cur_idx & RING_MASK];
        let s2 = self.ring[cur_idx.wrapping_sub(1) & RING_MASK];
        let s1 = self.ring[cur_idx.wrapping_sub(2) & RING_MASK];
        let s0 = (cur >= 3).then(|| self.ring[cur_idx.wrapping_sub(3) & RING_MASK]);

        if let Some(ref pred) = self.prediction
            && let Some(m) = pred.lookup_readonly(s0, s1, s2, s3, cap)
        {
            return Some(m);
        }

        if self.total_pushed < 4 {
            return None;
        }
        let oldest = self.total_pushed.saturating_sub(
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(u64::MAX),
        );

        // 1. Prefer 4-gram match (most recent valid candidate first).
        if cur >= 4
            && let Some(t0) = s0
        {
            let b4 = hash4_bucket(t0, s1, s2, s3);
            for &entry in &self.hash4[b4] {
                if entry == 0 {
                    continue;
                }
                let m = u64::from(entry - 1);
                if m >= cur || m < oldest.saturating_add(3) {
                    continue;
                }
                let m_idx = id_usize(entry - 1);
                if self.ring[m_idx & RING_MASK] == s3
                    && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                    && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
                    && self.ring[m_idx.wrapping_sub(3) & RING_MASK] == t0
                {
                    return Some(self.build_match(m, cur, cap, 4));
                }
            }
        }

        // 2. Fall back to 3-gram match.
        let b3 = hash3_bucket(s1, s2, s3);
        for &entry in &self.hash3[b3] {
            if entry == 0 {
                continue;
            }
            let m = u64::from(entry - 1);
            if m >= cur || m < oldest.saturating_add(2) {
                continue;
            }
            let m_idx = id_usize(entry - 1);
            if self.ring[m_idx & RING_MASK] == s3
                && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
            {
                return Some(self.build_match(m, cur, cap, 3));
            }
        }

        None
    }

    /// Propose up to `max_k.min(MAX_COPY_DRAFT_K)` (`<= 31`) copy-draft continuation tokens.
    ///
    /// 1. If a `PredictionIndex` is attached, first checks the `O(1)` sequential `pred_cursor`
    ///    fast path (verifying the trailing 3–4 emitted tokens), then falls back to monotonic
    ///    local/hash resync (instantly recovering after edited hunks or deletions).
    /// 2. Otherwise (or on prediction miss), checks the rolling prompt ring: clean 4-gram
    ///    matches propose up to `max_k.min(MAX_COPY_DRAFT_K)` tokens, while 3-gram fallbacks
    ///    stay capped at `MAX_PLD_DRAFT_K` (`5`).
    #[must_use]
    pub fn propose_copy(&mut self, max_k: usize) -> Option<CopyDraftMatch> {
        let cap = max_k.min(MAX_COPY_DRAFT_K);
        if cap == 0 || self.total_pushed < 3 {
            if let Some(ref mut pred) = self.prediction {
                pred.last_hit_cursor_locked = false;
            }
            return None;
        }
        let cur = self.total_pushed - 1;
        let cur_idx = usize::try_from(cur).unwrap_or(0);
        let s3 = self.ring[cur_idx & RING_MASK];
        let s2 = self.ring[cur_idx.wrapping_sub(1) & RING_MASK];
        let s1 = self.ring[cur_idx.wrapping_sub(2) & RING_MASK];
        let s0 = (cur >= 3).then(|| self.ring[cur_idx.wrapping_sub(3) & RING_MASK]);

        // 1. PredictionIndex fast cursor + resync path.
        if let Some(ref mut pred) = self.prediction
            && let Some(m) = pred.propose_copy(s0, s1, s2, s3, cap)
        {
            return Some(m);
        }

        if self.total_pushed < 4 {
            return None;
        }
        let oldest = self.total_pushed.saturating_sub(
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(u64::MAX),
        );

        // 2. Rolling prompt-ring 4-gram match (supports wide copy up to MAX_COPY_DRAFT_K = 31).
        if cur >= 4
            && let Some(t0) = s0
        {
            let b4 = hash4_bucket(t0, s1, s2, s3);
            for &entry in &self.hash4[b4] {
                if entry == 0 {
                    continue;
                }
                let m = u64::from(entry - 1);
                if m >= cur || m < oldest.saturating_add(3) {
                    continue;
                }
                let m_idx = id_usize(entry - 1);
                if self.ring[m_idx & RING_MASK] == s3
                    && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                    && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
                    && self.ring[m_idx.wrapping_sub(3) & RING_MASK] == t0
                {
                    return Some(self.build_ring_copy_match(m, cur, cap, 4));
                }
            }
        }

        // 3. Rolling prompt-ring 3-gram fallback (capped at MAX_PLD_DRAFT_K = 5).
        let cap3 = cap.min(MAX_PLD_DRAFT_K);
        let b3 = hash3_bucket(s1, s2, s3);
        for &entry in &self.hash3[b3] {
            if entry == 0 {
                continue;
            }
            let m = u64::from(entry - 1);
            if m >= cur || m < oldest.saturating_add(2) {
                continue;
            }
            let m_idx = id_usize(entry - 1);
            if self.ring[m_idx & RING_MASK] == s3
                && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
            {
                return Some(self.build_ring_copy_match(m, cur, cap3, 3));
            }
        }

        None
    }

    /// Propose temperature-aware continuation tokens using `PredictionIndex`, the online causal
    /// suffix automaton (`SA-16`), and (for greedy only) 3/4-gram ring fallback:
    ///
    /// - At `temperature <= 1e-4` (greedy): checks `PredictionIndex`, then `Sa16Automaton`
    ///   (`cur_match_len >= 4`, adaptive `k = (cur_match_len * 2).clamp(4, max_k)`), then
    ///   4-gram / 3-gram ring fallback.
    /// - At `temperature > 1e-4` (stochastic, gated by `SAGE_SA16`, default ON): uses
    ///   `PredictionIndex` or `Sa16Automaton` ONLY when `cur_match_len >= sa16_min_match_len(T)`
    ///   (`>= 6` for `T <= 0.7`, `>= 8` for `T > 0.7`), proposing up to
    ///   `k = (cur_match_len * 2).clamp(4, max_k.min(16))` continuation tokens.
    #[must_use]
    pub fn propose_for_temperature(&self, max_k: usize, temperature: f32) -> Option<CopyDraftMatch> {
        self.propose_for_temperature_gated(max_k, temperature, sa16_enabled())
    }

    /// Propose temperature-aware continuation tokens with subordinate [`FleetCorpusSa`] fallback:
    ///
    /// - Always probes this sequence's local `PredictionIndex` / `SA-16` / ring drafter first.
    /// - Only probes `corpus` when the local match is `None` or has
    ///   `match_len < FLEET_FALLBACK_MATCH_LEN.max(sa16_min_match_len(temperature))`.
    /// - Only accepts the `corpus` match if its exact `match_len` is strictly longer than the
    ///   local match length.
    #[must_use]
    pub fn propose_for_temperature_with_corpus(
        &self,
        k_cap: usize,
        temperature: f32,
        corpus: Option<&FleetCorpusSa>,
    ) -> Option<CopyDraftMatch> {
        self.propose_for_temperature_with_corpus_gated(k_cap, temperature, sa16_enabled(), corpus)
    }

    /// Deterministic test entry point for [`Self::propose_for_temperature_with_corpus`] with
    /// explicit `sa16_on` toggle (avoids mutating process environment variables).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors propose_for_temperature_gated for deterministic env-free testing"
    )]
    #[must_use]
    pub fn propose_for_temperature_with_corpus_gated(
        &self,
        k_cap: usize,
        temperature: f32,
        sa16_on: bool,
        corpus: Option<&FleetCorpusSa>,
    ) -> Option<CopyDraftMatch> {
        let local = self.propose_for_temperature_gated(k_cap, temperature, sa16_on);
        let Some(fleet) = corpus else {
            return local;
        };
        if temperature > 1e-4 && !sa16_on {
            return None;
        }
        let fallback_threshold = FLEET_FALLBACK_MATCH_LEN.max(sa16_min_match_len(temperature));
        let local_len = local.map_or(0, |m| m.ngram_len);
        if local_len < fallback_threshold {
            let needle = self.tail_tokens(32);
            if let Some(fleet_match) = fleet.query_fallback(&needle, k_cap, temperature)
                && fleet_match.ngram_len > local_len
            {
                return Some(fleet_match);
            }
        }
        local
    }

    /// Read-only speculative-tail continuation probe after a neural `DSpark` `draft_prefix`.
    ///
    /// Builds a zero-heap-allocation stack needle `[u32; 32]` from the trailing live ring tokens
    /// followed by `draft_prefix[..draft_prefix.len().min(16)]`, enforces the exact temperature
    /// match-length thresholds of [`sa16_min_match_len`] (`>= 4` greedy, `>= 6` for `T <= 0.7`,
    /// `>= 8` for `T > 0.7`), and caps continuation length to `k_cap.min(MAX_CHAINED_SA_K)`.
    ///
    /// Probe order (strictly `&self`, zero state mutation):
    /// 1. `self.prediction` (greedy `temperature <= 1e-4` only, read-only 4-gram match).
    /// 2. `self.sam.query_suffix(&needle[..nlen], cap, min_len)`.
    /// 3. Subordinate `corpus` fallback when `local` is `None` or shorter than
    ///    `FLEET_FALLBACK_MATCH_LEN.max(min_len)`, returning whichever has the longer match
    ///    (preferring local on tie).
    #[must_use]
    pub fn propose_continuation_after_draft(
        &self,
        draft_prefix: &[u32],
        k_cap: usize,
        temperature: f32,
        corpus: Option<&FleetCorpusSa>,
    ) -> Option<CopyDraftMatch> {
        self.propose_continuation_after_draft_gated(
            draft_prefix,
            k_cap,
            temperature,
            sa16_enabled(),
            corpus,
        )
    }

    /// Deterministic test entry point for [`Self::propose_continuation_after_draft`] with an
    /// explicit `sa16_on` toggle (avoids mutating process environment variables).
    #[must_use]
    pub fn propose_continuation_after_draft_gated(
        &self,
        draft_prefix: &[u32],
        k_cap: usize,
        temperature: f32,
        sa16_on: bool,
        corpus: Option<&FleetCorpusSa>,
    ) -> Option<CopyDraftMatch> {
        if draft_prefix.is_empty() || k_cap == 0 {
            return None;
        }
        if temperature > 1e-4 && !sa16_on {
            return None;
        }

        let cap = k_cap.min(MAX_CHAINED_SA_K);
        let min_len = sa16_min_match_len(temperature);

        let draft_take = draft_prefix.len().min(16);
        let live = usize::try_from(self.total_pushed)
            .unwrap_or(SUFFIX_RING_CAP)
            .min(SUFFIX_RING_CAP);
        let ring_take = live.min(32 - draft_take);

        let mut needle = [0u32; 32];
        if ring_take > 0 {
            let start = self
                .total_pushed
                .saturating_sub(u64::try_from(ring_take).unwrap_or(0));
            let base = usize::try_from(start).unwrap_or(0);
            for (j, slot) in needle.iter_mut().take(ring_take).enumerate() {
                *slot = self.ring[base.wrapping_add(j) & RING_MASK];
            }
        }
        needle[ring_take..ring_take + draft_take].copy_from_slice(&draft_prefix[..draft_take]);
        let nlen = ring_take + draft_take;
        let needle_slice = &needle[..nlen];

        // 1. Read-only PredictionIndex probe (greedy only, never mutates cursor/anchor).
        let pred_match = if temperature <= 1e-4 && nlen >= 4 {
            self.prediction.as_ref().and_then(|pred| {
                let (next_pos, base_ng) = pred.find_copy_4gram_readonly(
                    needle_slice[nlen - 4],
                    needle_slice[nlen - 3],
                    needle_slice[nlen - 2],
                    needle_slice[nlen - 1],
                )?;
                let ml = pred
                    .suffix_match_len_slice(next_pos, needle_slice)
                    .max(base_ng);
                (ml >= min_len)
                    .then(|| pred.build_copy_match(next_pos, cap, ml))
                    .flatten()
            })
        } else {
            None
        };

        // 2. Read-only local causal SA-16 probe.
        let local = pred_match.or_else(|| self.sam.query_suffix(needle_slice, cap, min_len));

        // 3. Subordinate FleetCorpusSa fallback (local preferred on tie).
        let fallback_threshold = FLEET_FALLBACK_MATCH_LEN.max(min_len);
        let local_len = local.map_or(0, |m| m.ngram_len);
        if local_len < fallback_threshold
            && let Some(fleet_match) =
                corpus.and_then(|c| c.query_fallback(needle_slice, cap, temperature))
            && fleet_match.ngram_len > local_len
        {
            return Some(fleet_match);
        }
        local
    }

    /// Internal deterministic entry point allowing tests to toggle `sa16_on` without mutating env.
    #[must_use]
    pub fn propose_for_temperature_gated(
        &self,
        max_k: usize,
        temperature: f32,
        sa16_on: bool,
    ) -> Option<CopyDraftMatch> {
        let cap = max_k.min(MAX_COPY_DRAFT_K);
        if cap == 0 || self.total_pushed < 3 {
            return None;
        }
        let cur = self.total_pushed - 1;
        let cur_idx = usize::try_from(cur).unwrap_or(0);
        let s3 = self.ring[cur_idx & RING_MASK];
        let s2 = self.ring[cur_idx.wrapping_sub(1) & RING_MASK];
        let s1 = self.ring[cur_idx.wrapping_sub(2) & RING_MASK];
        let s0 = (cur >= 3).then(|| self.ring[cur_idx.wrapping_sub(3) & RING_MASK]);
        let live_len = usize::try_from(self.total_pushed)
            .unwrap_or(SUFFIX_RING_CAP)
            .min(SUFFIX_RING_CAP);

        if temperature > 1e-4 {
            if !sa16_on {
                return None;
            }
            let min_len = sa16_min_match_len(temperature);
            let stoch_cap = cap.min(SA16_STOCH_MAX_K);
            if stoch_cap == 0 {
                return None;
            }

            // 1. PredictionIndex when exact suffix match length meets the stochastic threshold.
            if let Some(ref pred) = self.prediction
                && let Some((next_pos, _)) = pred.find_copy_readonly(s0, s1, s2, s3)
            {
                let ml = pred.suffix_match_len(next_pos, &self.ring, cur, live_len);
                if ml >= min_len {
                    let adapt_k = if stoch_cap < 4 {
                        stoch_cap
                    } else {
                        ml.saturating_mul(2).clamp(4, stoch_cap)
                    };
                    if let Some(m) = pred.build_copy_match(next_pos, adapt_k, ml) {
                        return Some(m);
                    }
                }
            }

            // 2. Causal Suffix Automaton (`SA-16`) when exact suffix match length >= min_len.
            if let Some((ml, _)) = self.sam.longest_suffix_match()
                && ml >= min_len
            {
                let adapt_k = if stoch_cap < 4 {
                    stoch_cap
                } else {
                    ml.saturating_mul(2).clamp(4, stoch_cap)
                };
                return self.sam.propose_copy(adapt_k, min_len);
            }

            return None;
        }

        // Greedy (`temperature <= 1e-4`):
        // 1. PredictionIndex (full cap for wide lossless copy).
        if let Some(ref pred) = self.prediction
            && let Some((next_pos, base_ng)) = pred.find_copy_readonly(s0, s1, s2, s3)
        {
            let ml = pred
                .suffix_match_len(next_pos, &self.ring, cur, live_len)
                .max(base_ng);
            if let Some(m) = pred.build_copy_match(next_pos, cap, ml) {
                return Some(m);
            }
        }

        // 2. Causal Suffix Automaton (`cur_match_len >= 4`, adaptive `k = (len * 2).clamp(4, cap)`).
        if let Some((ml, _)) = self.sam.longest_suffix_match()
            && ml >= 4
        {
            let adapt_k = if cap < 4 {
                cap
            } else {
                ml.saturating_mul(2).clamp(4, cap)
            };
            if let Some(m) = self.sam.propose_copy(adapt_k, 4) {
                return Some(m);
            }
        }

        // 3. Existing 4-gram / 3-gram rolling ring fallback.
        if self.total_pushed < 4 {
            return None;
        }
        let oldest = self.total_pushed.saturating_sub(
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(u64::MAX),
        );
        if cur >= 4
            && let Some(t0) = s0
        {
            let b4 = hash4_bucket(t0, s1, s2, s3);
            for &entry in &self.hash4[b4] {
                if entry == 0 {
                    continue;
                }
                let m = u64::from(entry - 1);
                if m >= cur || m < oldest.saturating_add(3) {
                    continue;
                }
                let m_idx = id_usize(entry - 1);
                if self.ring[m_idx & RING_MASK] == s3
                    && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                    && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
                    && self.ring[m_idx.wrapping_sub(3) & RING_MASK] == t0
                {
                    return Some(self.build_ring_copy_match(m, cur, cap, 4));
                }
            }
        }

        let cap3 = cap.min(MAX_PLD_DRAFT_K);
        let b3 = hash3_bucket(s1, s2, s3);
        for &entry in &self.hash3[b3] {
            if entry == 0 {
                continue;
            }
            let m = u64::from(entry - 1);
            if m >= cur || m < oldest.saturating_add(2) {
                continue;
            }
            let m_idx = id_usize(entry - 1);
            if self.ring[m_idx & RING_MASK] == s3
                && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
            {
                return Some(self.build_ring_copy_match(m, cur, cap3, 3));
            }
        }

        None
    }

    #[inline]
    fn build_ring_copy_match(
        &self,
        m: u64,
        cur: u64,
        cap: usize,
        ngram_len: usize,
    ) -> CopyDraftMatch {
        let avail = usize::try_from(cur - m).unwrap_or(cap).min(cap);
        let mut draft = [0u32; MAX_COPY_DRAFT_K];
        let base = usize::try_from(m + 1).unwrap_or(0);
        for (j, slot) in draft.iter_mut().enumerate().take(avail) {
            *slot = self.ring[base.wrapping_add(j) & RING_MASK];
        }
        CopyDraftMatch {
            draft,
            len: avail,
            from_prediction: false,
            ngram_len,
        }
    }

    #[inline]
    fn build_match(&self, m: u64, cur: u64, cap: usize, ngram_len: usize) -> SuffixMatch {
        let avail = usize::try_from(cur - m).unwrap_or(cap).min(cap);
        let mut draft = [0u32; MAX_PLD_DRAFT_K];
        let base = usize::try_from(m + 1).unwrap_or(0);
        for (j, slot) in draft.iter_mut().enumerate().take(avail) {
            *slot = self.ring[base.wrapping_add(j) & RING_MASK];
        }
        SuffixMatch {
            draft,
            len: avail,
            ngram_len,
        }
    }
}

/// Read-only cross-stream [`FleetCorpusSa`] continuation probe after a neural `DSpark`
/// `draft_prefix` for streams without a local [`SuffixDrafter`].
///
/// Builds a zero-heap-allocation stack needle `[u32; 32]` from the trailing tokens of
/// `emitted_tail` followed by `draft_prefix[..draft_prefix.len().min(16)]`, enforces the
/// temperature-gated match-length thresholds of [`sa16_min_match_len`], and caps continuation
/// length to `k_cap.min(MAX_CHAINED_SA_K)`.
#[must_use]
pub fn propose_corpus_continuation_after_draft(
    emitted_tail: &[u32],
    draft_prefix: &[u32],
    k_cap: usize,
    temperature: f32,
    corpus: &FleetCorpusSa,
) -> Option<CopyDraftMatch> {
    if draft_prefix.is_empty() || k_cap == 0 {
        return None;
    }
    if temperature > 1e-4 && !sa16_enabled() {
        return None;
    }
    let cap = k_cap.min(MAX_CHAINED_SA_K);
    let draft_take = draft_prefix.len().min(16);
    let tail_take = emitted_tail.len().min(32 - draft_take);
    let tail_start = emitted_tail.len() - tail_take;

    let mut needle = [0u32; 32];
    needle[..tail_take].copy_from_slice(&emitted_tail[tail_start..]);
    needle[tail_take..tail_take + draft_take].copy_from_slice(&draft_prefix[..draft_take]);
    let nlen = tail_take + draft_take;

    corpus.query_fallback(&needle[..nlen], cap, temperature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn four_gram_preferred_over_three_gram_and_recency_wins() {
        let mut sd = SuffixDrafter::new();
        // Earlier 4-gram: [10, 20, 30, 40] -> [100, 101, 102, 103, 104]
        // Later 3-gram only: [99, 20, 30, 40] -> [200, 201, 202]
        // Even later 4-gram: [10, 20, 30, 40] -> [300, 301, 302, 303, 304]
        sd.push_slice(&[
            10, 20, 30, 40, 100, 101, 102, 103, 104, 99, 20, 30, 40, 200, 201, 202, 10, 20, 30,
            40, 300, 301, 302, 303, 304, 7, 8, 10, 20, 30, 40,
        ]);
        let m = sd.lookup(5).expect("expected 4-gram suffix match");
        assert_eq!(m.ngram_len, 4, "4-gram match must take priority over 3-gram");
        assert_eq!(m.len, 5, "should propose 5 continuation tokens");
        assert_eq!(
            &m.draft[..5],
            &[300, 301, 302, 303, 304],
            "most recent 4-gram occurrence must win"
        );
    }

    #[test]
    fn falls_back_to_three_gram_when_four_gram_absent() {
        let mut sd = SuffixDrafter::new();
        sd.push_slice(&[1, 20, 30, 40, 500, 501, 502, 9, 20, 30, 40]);
        let m = sd.lookup(5).expect("expected 3-gram fallback match");
        assert_eq!(m.ngram_len, 3, "should fall back to 3-gram");
        assert_eq!(m.len, 5, "should copy up to 5 continuation tokens");
        assert_eq!(
            &m.draft[..3],
            &[500, 501, 502],
            "first 3 continuation tokens must match"
        );
    }

    #[test]
    fn ring_wraparound_evicts_stale_entries_cleanly() {
        let mut sd = SuffixDrafter::new();
        // Insert a unique 4-gram right at the start of the stream.
        let needle = [900_001u32, 900_002, 900_003, 900_004];
        sd.push_slice(&needle);
        sd.push_slice(&[777, 778, 779, 780, 781]);

        // Push SUFFIX_RING_CAP distinct filler tokens so the original needle is completely evicted.
        for i in 0..SUFFIX_RING_CAP {
            let tok = u32::try_from(10_000 + i).unwrap_or(10_000);
            sd.push(tok);
        }
        // Now push the needle again at the tail — the old hash entry is stale and must NOT match!
        sd.push_slice(&needle);
        assert!(
            sd.lookup(5).is_none(),
            "stale pre-wraparound hash entry must be evicted and return None"
        );

        // Push a fresh continuation and then repeat the needle: now it MUST match the fresh copy!
        sd.push_slice(&[888, 889, 890, 891, 892]);
        sd.push_slice(&needle);
        let m = sd.lookup(5).expect("fresh post-wraparound needle must match");
        assert_eq!(m.ngram_len, 4, "fresh match should be a 4-gram");
        assert_eq!(
            &m.draft[..5],
            &[888, 889, 890, 891, 892],
            "fresh continuation tokens must be returned after wraparound"
        );
    }

    #[test]
    fn memory_bound_is_strictly_constant_across_long_prompts() {
        let long_prompt: Vec<u32> = (0..100_000u32).map(|i| i % 50_000).collect();
        let sd = SuffixDrafter::from_prompt(&long_prompt);
        assert_eq!(
            sd.ring_bytes(),
            128 * 1024,
            "rolling token ring must be exactly 128 KiB (32,768 x u32)"
        );
        assert!(
            sd.heap_bytes() <= 256 * 1024,
            "total per-sequence PLD memory ({} B) must stay strictly bounded <= 256 KiB",
            sd.heap_bytes()
        );
        assert_eq!(
            sd.total_pushed(),
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(0),
            "from_prompt should only scan trailing 32k window on >32k prompts"
        );
    }

    #[test]
    fn repeated_code_json_edit_lookup_is_under_ten_microseconds() {
        // Simulate a 16k-token multi-turn code/JSON edit prompt with repeated struct & tool spans.
        let mut prompt = Vec::with_capacity(16_384);
        for block in 0..512u32 {
            // Repeated JSON tool-call boilerplate + file edit span
            prompt.extend_from_slice(&[
                101, 102, 103, 104, 200 + (block % 16), 301, 302, 303, 304, 305, 401, 402, 403,
                404, 500 + (block % 32), 601, 602, 603, 604, 605, 701, 702, 703, 704, 705, 801,
                802, 803, 804, 805, 901, 902,
            ]);
        }
        // End with a repeated code/JSON edit prefix
        prompt.extend_from_slice(&[301, 302, 303, 304]);
        let sd = SuffixDrafter::from_prompt(&prompt);

        // Warmup + timed 10,000 lookups
        let first = sd.lookup(5).expect("expected repeated code/JSON edit match");
        assert_eq!(first.ngram_len, 4, "expected 4-gram match on repeated JSON span");
        assert_eq!(
            &first.draft[..5],
            &[305, 401, 402, 403, 404],
            "expected exact continuation of repeated code/JSON span"
        );

        let iters = 10_000u32;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            if let Some(m) = sd.lookup(5) {
                acc = acc.wrapping_add(m.len);
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos();
        let per_lookup_ns = elapsed_ns / u128::from(iters);
        assert_eq!(acc, usize::try_from(iters).unwrap_or(0) * 5, "all lookups must hit");
        assert!(
            per_lookup_ns < 10_000,
            "average lookup took {per_lookup_ns} ns (>= 10 us budget!)"
        );
    }

    #[test]
    fn prediction_cursor_tracks_2000_token_file_across_three_edited_hunks_with_k31() {
        // Synthesize a 2,000-token source file (including repeated boilerplate patterns).
        let orig_file: Vec<u32> = (0..2_000u32)
            .map(|i| 10_000 + i)
            .collect();

        // Build target output: original file with 3 edited hunks (replacement, replacement, deletion).
        let mut target_out: Vec<u32> = Vec::with_capacity(2_100);
        target_out.extend_from_slice(&orig_file[0..400]);
        // Hunk 1: replace 400..425 with 22 fresh edited tokens.
        target_out.extend(900_000u32..900_022);
        target_out.extend_from_slice(&orig_file[425..1_000]);
        // Hunk 2: replace 1000..1040 with 18 fresh edited tokens.
        target_out.extend(910_000u32..910_018);
        target_out.extend_from_slice(&orig_file[1_040..1_600]);
        // Hunk 3: pure deletion of 1600..1620 (jump straight to 1620..2000).
        target_out.extend_from_slice(&orig_file[1_620..2_000]);

        let prompt = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut sd = SuffixDrafter::from_prompt_with_prediction(&prompt, Some(&orig_file));
        assert!(sd.has_prediction(), "prediction index must be attached");
        assert_eq!(
            sd.prediction_cursor(),
            None,
            "cursor must start unlocked before decode tokens arrive"
        );

        let mut emitted: Vec<u32> = Vec::with_capacity(target_out.len());
        let mut k31_proposals = 0usize;
        let mut cursor_fast_hits = 0usize;
        let mut total_accepted = 0usize;
        let mut pos = 0usize;

        while pos < target_out.len() {
            if let Some(m) = sd.propose_copy(MAX_COPY_DRAFT_K) {
                assert!(
                    m.from_prediction,
                    "matches on unique file tokens must come from PredictionIndex"
                );
                if m.len == MAX_COPY_DRAFT_K {
                    k31_proposals += 1;
                }
                if sd.last_copy_cursor_locked() {
                    cursor_fast_hits += 1;
                }
                // Simulate exact greedy verification against `target_out`.
                let mut acc = 0usize;
                for &d_tok in &m.draft[..m.len] {
                    if pos + acc < target_out.len() && target_out[pos + acc] == d_tok {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                let commit_len = (acc + 1).min(target_out.len() - pos);
                let committed = &target_out[pos..pos + commit_len];
                emitted.extend_from_slice(committed);
                sd.push_slice(committed);
                total_accepted += acc;
                pos += commit_len;
            } else {
                let tok = target_out[pos];
                emitted.push(tok);
                sd.push(tok);
                pos += 1;
            }
        }

        assert_eq!(
            emitted, target_out,
            "emitted sequence must be 100% bit-identical to target output"
        );
        assert!(
            k31_proposals >= 50,
            "expected >= 50 full k=31 proposals across 2,000-token rewrite, got {k31_proposals}"
        );
        assert!(
            cursor_fast_hits >= 45,
            "expected >= 45 O(1) cursor-locked fast hits across 2,000-token rewrite, got {cursor_fast_hits}"
        );
        assert!(
            total_accepted >= 1_800,
            "expected >= 1,800 accepted draft tokens across 3-hunk rewrite, got {total_accepted}"
        );
    }

    #[test]
    fn prediction_empty_and_short_inputs_handled_cleanly() {
        let mut sd_empty = SuffixDrafter::from_prompt_with_prediction(&[1, 2, 3, 4], Some(&[]));
        assert!(
            !sd_empty.has_prediction(),
            "empty prediction slice must not attach a PredictionIndex"
        );
        assert!(
            sd_empty.propose_copy(MAX_COPY_DRAFT_K).is_none(),
            "empty prediction must return None cleanly"
        );

        for short_len in 1..=3usize {
            let short: Vec<u32> = (100u32..100 + u32::try_from(short_len).unwrap_or(0)).collect();
            let mut sd = SuffixDrafter::from_prompt_with_prediction(&[1, 2, 3, 4], Some(&short));
            assert!(
                sd.has_prediction(),
                "non-empty short prediction (len={short_len}) should attach cleanly"
            );
            sd.push_slice(&short);
            assert!(
                sd.propose_copy(MAX_COPY_DRAFT_K).is_none(),
                "short prediction (len={short_len} < 4) must return None without panicking"
            );
        }
    }

    #[test]
    fn prediction_index_memory_is_strictly_bounded_for_oversized_input() {
        let huge_pred: Vec<u32> = (0..100_000u32).map(|i| 50_000 + (i % 40_000)).collect();
        let sd = SuffixDrafter::from_prompt_with_prediction(&[1, 2, 3, 4], Some(&huge_pred));
        assert!(sd.has_prediction(), "oversized prediction must attach truncated index");
        // Base SuffixDrafter (224 KiB) + PredictionIndex (<= 128 KiB tokens + 64 KiB hash4 + 32 KiB hash3 = 224 KiB) = 448 KiB.
        assert!(
            sd.heap_bytes() <= 460 * 1024,
            "total SuffixDrafter + PredictionIndex heap ({} B) must stay strictly bounded <= 460 KiB",
            sd.heap_bytes()
        );
    }

    #[test]
    fn prompt_ring_wide_copy_lookup_supports_k31_on_four_gram() {
        let mut prompt: Vec<u32> = (5_000u32..5_100).collect();
        // Repeat the first 4 tokens at the tail of the prompt so a 4-gram matches with >= 31 continuations.
        prompt.extend_from_slice(&[5_000, 5_001, 5_002, 5_003]);
        let mut sd = SuffixDrafter::from_prompt(&prompt);
        let m = sd
            .propose_copy(MAX_COPY_DRAFT_K)
            .expect("expected wide prompt-ring 4-gram match");
        assert!(!m.from_prediction, "match must report from_prediction=false");
        assert_eq!(m.ngram_len, 4, "wide ring copy must match 4-gram");
        assert_eq!(m.len, MAX_COPY_DRAFT_K, "expected full k=31 continuation from prompt ring");
        let expected: Vec<u32> = (5_004u32..5_004 + u32::try_from(MAX_COPY_DRAFT_K).unwrap_or(0)).collect();
        assert_eq!(
            &m.draft[..m.len],
            expected.as_slice(),
            "prompt-ring wide draft tokens must match exact continuation"
        );
    }

    #[test]
    fn sa16_automaton_is_strictly_causal_and_computes_exact_longest_suffix() {
        // Build a stream where a 10-token phrase occurs twice with different continuations,
        // and verify at every step `t` that `Sa16Automaton` matches ONLY tokens strictly `< t`
        // and matches the brute-force longest earlier suffix length bit-for-bit!
        let mut seq: Vec<u32> = Vec::new();
        seq.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
        seq.extend_from_slice(&[901, 902, 903, 904, 905, 906, 907, 908]);
        seq.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
        seq.extend_from_slice(&[801, 802, 803, 804, 805, 806, 807, 808]);
        seq.extend_from_slice(&[30, 40, 50, 60, 70, 80, 90, 100]);

        let mut sam = Sa16Automaton::new();
        for t in 0..seq.len() {
            sam.push(seq[t]);

            // Brute-force longest earlier suffix of `seq[0..=t]` ending at some `m < t`.
            let mut expected_len = 0usize;
            for m in 0..t {
                let mut l = 0usize;
                while l <= m && seq[m - l] == seq[t - l] {
                    l += 1;
                }
                if l > expected_len {
                    expected_len = l;
                }
            }

            let got = sam.longest_suffix_match();
            if expected_len == 0 {
                assert_eq!(got, None, "step {t}: expected no earlier suffix match");
            } else {
                let (got_len, got_end) = got.expect("expected earlier suffix match");
                assert_eq!(
                    got_len, expected_len,
                    "step {t}: SAM match length must equal exact brute-force longest suffix"
                );
                assert!(
                    got_end < t,
                    "step {t}: strict causality requires end_pos ({got_end}) < t ({t})"
                );
                assert_eq!(
                    &seq[got_end + 1 - got_len..=got_end],
                    &seq[t + 1 - got_len..=t],
                    "step {t}: matched historical span must match trailing suffix exactly"
                );
                if let Some(cm) = sam.propose_copy(16, 1) {
                    assert!(
                        got_end + cm.len <= t,
                        "step {t}: continuation tokens must come strictly from observed history <= t"
                    );
                    assert_eq!(
                        &cm.draft[..cm.len],
                        &seq[got_end + 1..got_end + 1 + cm.len],
                        "step {t}: proposed continuation must match exact historical tokens"
                    );
                }
            }
        }
    }

    #[test]
    fn sa16_automaton_bounds_states_and_memory_across_window_rollover() {
        let mut sam = Sa16Automaton::new();
        // Push 2.5x the 32,768-token window cap (`81,920` tokens) to force multiple rollovers.
        for i in 0..(SAM_WINDOW_CAP * 2 + SAM_WINDOW_CAP / 2) {
            let tok = u32::try_from((i * 17 + (i / 64)) % 12_000).unwrap_or(0);
            sam.push(tok);
            assert!(
                sam.state_count() <= SAM_MAX_STATES,
                "SAM state count ({}) must stay strictly <= {SAM_MAX_STATES} at step {i}",
                sam.state_count()
            );
            assert!(
                sam.window_len() <= SAM_WINDOW_CAP,
                "SAM window len ({}) must stay strictly <= {SAM_WINDOW_CAP} at step {i}",
                sam.window_len()
            );
        }

        // After rollovers, fresh repeated spans must still match accurately.
        let pattern: Vec<u32> = (80_000u32..80_010).collect();
        let cont: Vec<u32> = (90_000u32..90_016).collect();
        sam.push_slice(&pattern);
        sam.push_slice(&cont);
        sam.push_slice(&pattern);

        let (ml, _) = sam
            .longest_suffix_match()
            .expect("post-rollover fresh pattern must match");
        assert_eq!(ml, 10, "expected exact 10-token suffix match after rollover");
        let m = sam
            .propose_copy(16, 8)
            .expect("post-rollover continuation must propose 16 tokens");
        assert_eq!(m.len, 16);
        assert_eq!(&m.draft[..16], cont.as_slice());

        // Reset clears all states cleanly.
        sam.reset();
        assert_eq!(sam.state_count(), 1);
        assert_eq!(sam.window_len(), 0);
        assert!(sam.longest_suffix_match().is_none());
    }

    #[test]
    fn sa16_temperature_thresholds_and_adaptive_k_for_t0_t06_t10() {
        let cont: Vec<u32> = (70_000u32..70_024).collect();

        // Case A: Exact 4-token suffix match -> fires at T=0.0 (k=8), blocked at T=0.6 and T=1.0!
        let mut sd4 = SuffixDrafter::new();
        sd4.push_slice(&[1001, 1002, 1003, 1004]);
        sd4.push_slice(&cont);
        sd4.push_slice(&[5001, 1001, 1002, 1003, 1004]);
        assert_eq!(sd4.sam_match_len(), 4);

        let m_t0 = sd4
            .propose_for_temperature_gated(31, 0.0, true)
            .expect("T=0.0 must fire on 4-token SAM match");
        assert_eq!(m_t0.ngram_len, 4);
        assert_eq!(m_t0.len, 8, "adaptive k for len=4 must be (4*2).clamp(4, 31) = 8");
        assert_eq!(&m_t0.draft[..8], &cont[..8]);
        assert!(
            sd4.propose_for_temperature_gated(31, 0.6, true).is_none(),
            "T=0.6 requires >= 6 token suffix match"
        );
        assert!(
            sd4.propose_for_temperature_gated(31, 1.0, true).is_none(),
            "T=1.0 requires >= 8 token suffix match"
        );

        // Case B: Exact 6-token suffix match -> fires at T=0.0 (k=12) and T=0.6 (k=12), blocked at T=1.0!
        let mut sd6 = SuffixDrafter::new();
        sd6.push_slice(&[2001, 2002, 2003, 2004, 2005, 2006]);
        sd6.push_slice(&cont);
        sd6.push_slice(&[5002, 2001, 2002, 2003, 2004, 2005, 2006]);
        assert_eq!(sd6.sam_match_len(), 6);

        let m_t06 = sd6
            .propose_for_temperature_gated(31, 0.6, true)
            .expect("T=0.6 must fire on 6-token SAM match");
        assert_eq!(m_t06.ngram_len, 6);
        assert_eq!(m_t06.len, 12, "adaptive k for len=6 must be (6*2).clamp(4, 16) = 12");
        assert_eq!(&m_t06.draft[..12], &cont[..12]);
        assert!(
            sd6.propose_for_temperature_gated(31, 1.0, true).is_none(),
            "T=1.0 must block 6-token match (requires >= 8)"
        );
        assert!(
            sd6.propose_for_temperature_gated(31, 0.6, false).is_none(),
            "SAGE_SA16=0 must disable stochastic proposals cleanly"
        );

        // Case C: Exact 10-token suffix match -> fires at T=0.0 (k=20), T=0.6 (k=16), T=1.0 (k=16)!
        let pat10: Vec<u32> = (3001u32..3011).collect();
        let mut sd10 = SuffixDrafter::new();
        sd10.push_slice(&pat10);
        sd10.push_slice(&cont);
        sd10.push(5003);
        sd10.push_slice(&pat10);
        assert_eq!(sd10.sam_match_len(), 10);

        let m10_t0 = sd10
            .propose_for_temperature_gated(31, 0.0, true)
            .expect("T=0.0 must fire on 10-token SAM match");
        assert_eq!(m10_t0.len, 20, "T=0.0 adaptive k for len=10 must be 20");
        assert_eq!(&m10_t0.draft[..20], &cont[..20]);

        let m10_t06 = sd10
            .propose_for_temperature_gated(31, 0.6, true)
            .expect("T=0.6 must fire on 10-token SAM match");
        assert_eq!(m10_t06.len, 16, "T=0.6 adaptive k must cap at 16");
        assert_eq!(&m10_t06.draft[..16], &cont[..16]);

        let m10_t10 = sd10
            .propose_for_temperature_gated(31, 1.0, true)
            .expect("T=1.0 must fire on 10-token SAM match (>= 8)");
        assert_eq!(m10_t10.len, 16, "T=1.0 adaptive k must cap at 16");
        assert_eq!(&m10_t10.draft[..16], &cont[..16]);
    }

    #[test]
    fn fleet_corpus_separator_never_bleeds_or_bridges_segments() {
        let mut corpus = FleetCorpusSa::new(256);

        // Segment A contains embedded u32::MAX sentinels that must be sanitized away.
        let mut seg_a: Vec<u32> = (100u32..116).collect();
        seg_a.insert(5, FLEET_CORPUS_SEPARATOR);
        seg_a.push(FLEET_CORPUS_SEPARATOR);
        assert!(
            corpus.ingest_segment(&seg_a),
            "segment with 16 valid tokens after sanitizing sentinels must ingest"
        );

        // Short segment (< 16 valid tokens after stripping sentinels) must be skipped.
        let mut too_short: Vec<u32> = (200u32..215).collect();
        too_short.push(FLEET_CORPUS_SEPARATOR);
        too_short.push(FLEET_CORPUS_SEPARATOR);
        assert!(
            !corpus.ingest_segment(&too_short),
            "segment with only 15 valid tokens must be rejected"
        );

        // Segment B starts immediately after Segment A with a separator between them.
        let seg_b: Vec<u32> = (500u32..520).collect();
        assert!(corpus.ingest_segment(&seg_b), "segment B must ingest");

        // 1. Continuation near end of Segment A must stop strictly before FLEET_CORPUS_SEPARATOR
        //    and NEVER bleed tokens from Segment B!
        let m_near_end = corpus
            .query_fallback(&[108, 109, 110, 111], 16, 0.0)
            .expect("expected match inside segment A");
        assert_eq!(m_near_end.ngram_len, 4, "expected 4-token match");
        assert_eq!(
            &m_near_end.draft[..m_near_end.len],
            &[112, 113, 114, 115],
            "continuation must stop before separator and never bleed into segment B"
        );
        assert!(
            !m_near_end.draft[..m_near_end.len].contains(&FLEET_CORPUS_SEPARATOR),
            "separator sentinel must never leak into draft tokens"
        );

        // 2. Matching the exact trailing 4 tokens of Segment A has 0 valid continuation tokens
        //    (next token is FLEET_CORPUS_SEPARATOR), so it must return None.
        assert!(
            corpus.query_fallback(&[112, 113, 114, 115], 16, 0.0).is_none(),
            "suffix ending right before separator must return None"
        );

        // 3. A needle spanning Segment A's tail + Segment B's head (with or without separator)
        //    must NOT bridge across segments.
        assert!(
            corpus
                .query_fallback(&[114, 115, 500, 501], 8, 0.0)
                .is_none(),
            "needle spanning segment boundary must not match across separator"
        );
        assert!(
            corpus
                .query_fallback(&[114, 115, FLEET_CORPUS_SEPARATOR, 500, 501], 8, 0.0)
                .is_none(),
            "needle containing explicit separator must reset match and not bridge"
        );
    }

    #[test]
    fn fleet_corpus_double_buffered_rollover_has_zero_compactions() {
        // Capacity 256 -> max single segment = 64 tokens; push 12 distinct 48-token segments
        // (576+ tokens total, > 2x capacity) to exercise multiple O(1) active/shadow swaps.
        let mut corpus = FleetCorpusSa::new(256);
        for seg_idx in 0..12u32 {
            let base = 10_000 + seg_idx * 100;
            let seg: Vec<u32> = (base..base + 48).collect();
            assert!(
                corpus.ingest_segment(&seg),
                "segment {seg_idx} must ingest cleanly"
            );
            assert!(
                corpus.window_len() <= corpus.max_window_tokens(),
                "active window ({}) must stay <= max_window_tokens ({})",
                corpus.window_len(),
                corpus.max_window_tokens()
            );
            assert_eq!(
                corpus.compaction_count(),
                0,
                "double-buffered rollover must perform 0 synchronous SAM compactions"
            );
        }

        assert!(
            corpus.rollovers() >= 2,
            "expected >= 2 O(1) active/shadow rollovers, got {}",
            corpus.rollovers()
        );
        assert_eq!(corpus.segments_ingested(), 12, "all 12 segments counted");

        // Oldest segment (0) was evicted cleanly.
        assert!(
            corpus
                .query_fallback(&[10_000, 10_001, 10_002, 10_003], 8, 0.0)
                .is_none(),
            "evicted oldest segment must no longer match after rollover"
        );

        // Most recent segments (10 and 11) remain immediately queryable with zero compaction.
        let latest_base = 10_000 + 11 * 100;
        let m_latest = corpus
            .query_fallback(
                &[latest_base, latest_base + 1, latest_base + 2, latest_base + 3],
                8,
                0.0,
            )
            .expect("latest ingested segment must match immediately");
        assert_eq!(m_latest.ngram_len, 4, "exact 4-token match on latest segment");
        assert_eq!(
            &m_latest.draft[..4],
            &[
                latest_base + 4,
                latest_base + 5,
                latest_base + 6,
                latest_base + 7
            ],
            "latest segment continuation must match exactly"
        );

        // Verify parameterized 128k automaton never triggers 32k compaction.
        let sam128k = Sa16Automaton::with_window_cap(DEFAULT_FLEET_CORPUS_MAX_TOKENS);
        assert_eq!(sam128k.window_cap(), 131_072, "128k window cap preserved");
        assert_eq!(sam128k.max_states(), 262_144, "2x state cap preserved");
    }

    #[test]
    fn fleet_corpus_subordinate_fallback_and_temperature_gating() {
        let mut corpus = FleetCorpusSa::new(1_024);
        // Fleet corpus knows a 10-token phrase `[10..20]` followed by `[900..916]`.
        let mut fleet_seg: Vec<u32> = (10u32..20).collect();
        fleet_seg.extend(900u32..916);
        assert!(corpus.ingest_segment(&fleet_seg), "fleet segment must ingest");

        // Case 1: Local match is None -> subordinate fallback accepts fleet match.
        let mut sd_none = SuffixDrafter::new();
        sd_none.push_slice(&[500, 501, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let m_fb = sd_none
            .propose_for_temperature_with_corpus_gated(8, 0.0, true, Some(&corpus))
            .expect("local miss must fall back to fleet corpus");
        assert_eq!(m_fb.ngram_len, 10, "expected 10-token fleet match");
        assert_eq!(
            &m_fb.draft[..4],
            &[900, 901, 902, 903],
            "continuation must come from fleet corpus"
        );

        // Case 2: Local match has len = 4 (< FLEET_FALLBACK_MATCH_LEN = 5), fleet has len = 10 (> 4)
        //         -> subordinate fallback upgrades to strictly longer fleet match!
        let mut sd_short_local = SuffixDrafter::new();
        sd_short_local.push_slice(&[16, 17, 18, 19, 700, 701, 702, 703]);
        sd_short_local.push_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let m_upgraded = sd_short_local
            .propose_for_temperature_with_corpus_gated(8, 0.0, true, Some(&corpus))
            .expect("fleet with strictly longer match must upgrade 4-token local match");
        assert_eq!(m_upgraded.ngram_len, 10, "upgraded match length must be 10");
        assert_eq!(
            &m_upgraded.draft[..4],
            &[900, 901, 902, 903],
            "upgraded continuation must come from fleet corpus"
        );

        // Case 3: Local match has len = 4, fleet also has len = 4 (NOT strictly longer)
        //         -> local match MUST win!
        let mut sd_tie = SuffixDrafter::new();
        sd_tie.push_slice(&[16, 17, 18, 19, 710, 711, 712, 713]);
        sd_tie.push_slice(&[999, 16, 17, 18, 19]);
        let m_tie = sd_tie
            .propose_for_temperature_with_corpus_gated(8, 0.0, true, Some(&corpus))
            .expect("tie must retain local match");
        assert_eq!(m_tie.ngram_len, 4, "tie keeps 4-token local match");
        assert_eq!(
            &m_tie.draft[..4],
            &[710, 711, 712, 713],
            "fleet match must NOT replace local match of equal length"
        );

        // Case 4: Local match has len = 5 (>= FLEET_FALLBACK_MATCH_LEN = 5)
        //         -> local match MUST win without probing fleet even though fleet has len = 10!
        let mut sd_strong_local = SuffixDrafter::new();
        sd_strong_local.push_slice(&[15, 16, 17, 18, 19, 720, 721, 722, 723]);
        sd_strong_local.push_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let m_local = sd_strong_local
            .propose_for_temperature_with_corpus_gated(8, 0.0, true, Some(&corpus))
            .expect("strong local match (>=5) must win");
        assert_eq!(m_local.ngram_len, 5, "local match of length 5 must be retained");
        assert_eq!(
            &m_local.draft[..4],
            &[720, 721, 722, 723],
            "fleet must not override local match >= FLEET_FALLBACK_MATCH_LEN"
        );

        // Case 5: Temperature gating on fleet fallback (`T=0.0` >= 4, `T=0.6` >= 6, `T=1.0` >= 8).
        let mut sd_t5 = SuffixDrafter::new();
        sd_t5.push_slice(&[888, 15, 16, 17, 18, 19]); // 5-token match in fleet
        assert!(
            sd_t5
                .propose_for_temperature_with_corpus_gated(8, 0.0, true, Some(&corpus))
                .is_some(),
            "T=0.0 allows 5-token fleet match (>= 4)"
        );
        assert!(
            sd_t5
                .propose_for_temperature_with_corpus_gated(8, 0.6, true, Some(&corpus))
                .is_none(),
            "T=0.6 blocks 5-token fleet match (requires >= 6)"
        );

        let mut sd_t7 = SuffixDrafter::new();
        sd_t7.push_slice(&[888, 13, 14, 15, 16, 17, 18, 19]); // 7-token match in fleet
        let m_t06 = sd_t7
            .propose_for_temperature_with_corpus_gated(8, 0.6, true, Some(&corpus))
            .expect("T=0.6 allows 7-token fleet match (>= 6)");
        assert_eq!(m_t06.ngram_len, 7, "7-token fleet match at T=0.6");
        assert!(
            sd_t7
                .propose_for_temperature_with_corpus_gated(8, 1.0, true, Some(&corpus))
                .is_none(),
            "T=1.0 blocks 7-token fleet match (requires >= 8)"
        );
        assert!(
            sd_t7
                .propose_for_temperature_with_corpus_gated(8, 0.6, false, Some(&corpus))
                .is_none(),
            "sa16_on=false must block stochastic fleet fallback"
        );

        // Case 6: Compact tail-only drafter (`from_prompt_tail`) + `tail_tokens`.
        let long_prompt: Vec<u32> = (0..10_000u32).collect();
        let tail_sd = SuffixDrafter::from_prompt_tail(&long_prompt, 4_096);
        assert_eq!(
            tail_sd.total_pushed(),
            4_096,
            "from_prompt_tail must index only trailing window_cap tokens"
        );
        assert_eq!(
            tail_sd.tail_tokens(4),
            vec![9_996, 9_997, 9_998, 9_999],
            "tail_tokens must return exact trailing tokens in chronological order"
        );
    }

    #[test]
    fn chained_continuation_after_dspark5_finds_exact_sa10_without_mutating_drafter() {
        // Historical code span: [100..108] (8-token prefix) + [200..205] (5 DSpark draft tokens)
        // + [300..312] (12 continuation tokens).
        let mut sd = SuffixDrafter::new();
        let prefix: Vec<u32> = (100u32..108).collect();
        let dspark5: Vec<u32> = (200u32..205).collect();
        let cont12: Vec<u32> = (300u32..312).collect();

        sd.push_slice(&prefix);
        sd.push_slice(&dspark5);
        sd.push_slice(&cont12);
        // Later in the stream, model has emitted a distinct separator + the same prefix `[100..108]`,
        // and DSpark-5 speculatively predicts `[200..205]`.
        sd.push(999);
        sd.push_slice(&prefix);

        let pushed_before = sd.total_pushed();
        let sam_states_before = sd.sam_state_count();
        let tail_before = sd.tail_tokens(16);

        let m = sd
            .propose_continuation_after_draft_gated(&dspark5, 16, 0.0, true, None)
            .expect("chaining 5 DSpark tokens onto prefix must find exact +10 SA continuation");
        assert_eq!(
            m.len, MAX_CHAINED_SA_K,
            "continuation length must cap at MAX_CHAINED_SA_K=10"
        );
        assert_eq!(
            &m.draft[..m.len],
            &cont12[..MAX_CHAINED_SA_K],
            "chained continuation must return exact +10 tokens following DSpark-5"
        );
        assert_eq!(
            m.ngram_len, 13,
            "exact suffix match length should span 8 ring tokens + 5 DSpark draft tokens = 13"
        );
        assert!(
            !m.from_prediction,
            "local SAM match must report from_prediction=false"
        );

        // Strict read-only invariant: zero mutation of drafter state!
        assert_eq!(
            sd.total_pushed(),
            pushed_before,
            "propose_continuation_after_draft must not mutate total_pushed"
        );
        assert_eq!(
            sd.sam_state_count(),
            sam_states_before,
            "propose_continuation_after_draft must not mutate SAM states"
        );
        assert_eq!(
            sd.tail_tokens(16),
            tail_before,
            "propose_continuation_after_draft must not mutate rolling ring"
        );

        // Empty draft_prefix or zero k_cap returns None cleanly.
        assert!(
            sd.propose_continuation_after_draft_gated(&[], 10, 0.0, true, None)
                .is_none(),
            "empty draft_prefix must return None"
        );
        assert!(
            sd.propose_continuation_after_draft_gated(&dspark5, 0, 0.0, true, None)
                .is_none(),
            "zero k_cap must return None"
        );

        // PredictionIndex read-only probe for greedy T=0.0 does not mutate cursor.
        let pred_doc: Vec<u32> = (400u32..430).collect();
        let mut sd_pred = SuffixDrafter::from_prompt_with_prediction(&[1, 2, 3, 4], Some(&pred_doc));
        sd_pred.push_slice(&pred_doc[0..5]);
        assert_eq!(
            sd_pred.prediction_cursor(),
            None,
            "prediction cursor starts unlocked"
        );
        let pm = sd_pred
            .propose_continuation_after_draft_gated(&pred_doc[5..10], 10, 0.0, true, None)
            .expect("greedy chained probe must hit PredictionIndex");
        assert!(pm.from_prediction, "hit must report from_prediction=true");
        assert_eq!(pm.len, 10, "expected full 10-token chained prediction match");
        assert_eq!(
            &pm.draft[..10],
            &pred_doc[10..20],
            "chained prediction continuation must match tokens 10..20"
        );
        assert_eq!(
            sd_pred.prediction_cursor(),
            None,
            "read-only chained probe must not mutate prediction_cursor"
        );
    }

    #[test]
    fn chained_continuation_enforces_temperature_min_match_lengths() {
        let cont: Vec<u32> = (60_000u32..60_016).collect();

        // Case A: Exact 5-token match (2 ring + 3 draft) -> passes T=0.0 (>=4), blocked at T=0.6 (>=6) & T=1.0 (>=8).
        let mut sd5 = SuffixDrafter::new();
        sd5.push_slice(&[10, 11, 12, 13, 14]);
        sd5.push_slice(&cont);
        sd5.push_slice(&[999, 10, 11]);
        let draft3 = [12u32, 13, 14];

        let greedy_match = sd5
            .propose_continuation_after_draft_gated(&draft3, 10, 0.0, true, None)
            .expect("T=0.0 must accept 5-token chained match (>=4)");
        assert_eq!(greedy_match.ngram_len, 5, "expected exact 5-token match");
        assert_eq!(
            &greedy_match.draft[..greedy_match.len],
            &cont[..10],
            "expected +10 tokens at T=0.0"
        );
        assert!(
            sd5.propose_continuation_after_draft_gated(&draft3, 10, 0.6, true, None)
                .is_none(),
            "T=0.6 must reject 5-token chained match (requires >=6)"
        );
        assert!(
            sd5.propose_continuation_after_draft_gated(&draft3, 10, 1.0, true, None)
                .is_none(),
            "T=1.0 must reject 5-token chained match (requires >=8)"
        );

        // Case B: Exact 7-token match (2 ring + 5 draft) -> passes T=0.0 & T=0.6 (>=6), blocked at T=1.0 (>=8).
        let mut sd7 = SuffixDrafter::new();
        sd7.push_slice(&[20, 21, 22, 23, 24, 25, 26]);
        sd7.push_slice(&cont);
        sd7.push_slice(&[999, 20, 21]);
        let draft5 = [22u32, 23, 24, 25, 26];

        let mid_temp_match = sd7
            .propose_continuation_after_draft_gated(&draft5, 10, 0.6, true, None)
            .expect("T=0.6 must accept 7-token chained match (>=6)");
        assert_eq!(mid_temp_match.ngram_len, 7, "expected exact 7-token match");
        assert_eq!(
            mid_temp_match.len, MAX_CHAINED_SA_K,
            "stochastic chained match must allow full MAX_CHAINED_SA_K=10"
        );
        assert_eq!(
            &mid_temp_match.draft[..10],
            &cont[..10],
            "expected +10 tokens at T=0.6"
        );
        assert!(
            sd7.propose_continuation_after_draft_gated(&draft5, 10, 1.0, true, None)
                .is_none(),
            "T=1.0 must reject 7-token chained match (requires >=8)"
        );
        assert!(
            sd7.propose_continuation_after_draft_gated(&draft5, 10, 0.6, false, None)
                .is_none(),
            "sa16_on=false must block stochastic chained continuations"
        );

        // Case C: Exact 9-token match (4 ring + 5 draft) -> passes T=0.0, T=0.6, AND T=1.0 (>=8)!
        let mut sd9 = SuffixDrafter::new();
        sd9.push_slice(&[30, 31, 32, 33, 34, 35, 36, 37, 38]);
        sd9.push_slice(&cont);
        sd9.push_slice(&[999, 30, 31, 32, 33]);
        let draft5_c = [34u32, 35, 36, 37, 38];

        let high_temp_match = sd9
            .propose_continuation_after_draft_gated(&draft5_c, 10, 1.0, true, None)
            .expect("T=1.0 must accept 9-token chained match (>=8)");
        assert_eq!(high_temp_match.ngram_len, 9, "expected exact 9-token match");
        assert_eq!(
            high_temp_match.len, 10,
            "expected +10 continuation tokens at T=1.0"
        );
        assert_eq!(
            &high_temp_match.draft[..10],
            &cont[..10],
            "exact tokens at T=1.0"
        );
    }

    #[test]
    fn chained_continuation_fleet_corpus_fallback_and_standalone_helper() {
        let mut corpus = FleetCorpusSa::new(1_024);
        // Fleet corpus holds an 8-token prefix [1000..1008] + 5 draft tokens [2000..2005]
        // + 12 continuation tokens [3000..3012].
        let mut seg: Vec<u32> = (1_000u32..1_008).collect();
        seg.extend(2_000u32..2_005);
        seg.extend(3_000u32..3_012);
        assert!(corpus.ingest_segment(&seg), "fleet segment must ingest");

        let draft5: Vec<u32> = (2_000u32..2_005).collect();

        // 1. Local SuffixDrafter has no local match -> FleetCorpusSa fallback supplies exact +10!
        let mut sd = SuffixDrafter::new();
        sd.push_slice(&[1_000, 1_001, 1_002, 1_003, 1_004, 1_005, 1_006, 1_007]);
        let m_fb = sd
            .propose_continuation_after_draft_gated(&draft5, 10, 1.0, true, Some(&corpus))
            .expect("fleet corpus fallback must find 13-token chained match at T=1.0");
        assert_eq!(m_fb.ngram_len, 13, "expected 13-token cross-stream match");
        assert_eq!(m_fb.len, 10, "expected +10 chained continuation tokens");
        assert_eq!(
            &m_fb.draft[..10],
            &[3_000, 3_001, 3_002, 3_003, 3_004, 3_005, 3_006, 3_007, 3_008, 3_009],
            "cross-stream continuation must match exact fleet tokens"
        );

        // 2. Local tie (4-token local vs 4-token fleet at T=0.0) prefers local!
        let mut sd_tie = SuffixDrafter::new();
        sd_tie.push_slice(&[2_001, 2_002, 2_003, 2_004, 8_880, 8_881, 8_882, 8_883]);
        sd_tie.push_slice(&[9_999, 2_001]);
        let m_tie = sd_tie
            .propose_continuation_after_draft_gated(&[2_002, 2_003, 2_004], 4, 0.0, true, Some(&corpus))
            .expect("tie must retain local match");
        assert_eq!(m_tie.ngram_len, 4, "expected 4-token local match on tie");
        assert_eq!(
            &m_tie.draft[..4],
            &[8_880, 8_881, 8_882, 8_883],
            "local match must win over equal-length fleet corpus match"
        );

        // 3. Standalone helper `propose_corpus_continuation_after_draft` for streams without SuffixDrafter!
        let emitted_tail: Vec<u32> = (1_000u32..1_008).collect();
        let m_standalone = propose_corpus_continuation_after_draft(
            &emitted_tail,
            &draft5,
            10,
            0.6,
            &corpus,
        )
        .expect("standalone helper must find cross-stream continuation");
        assert_eq!(m_standalone.ngram_len, 13, "standalone match length must be 13");
        assert_eq!(m_standalone.len, 10, "standalone helper must return +10 tokens");
        assert_eq!(
            &m_standalone.draft[..10],
            &[3_000, 3_001, 3_002, 3_003, 3_004, 3_005, 3_006, 3_007, 3_008, 3_009],
            "standalone helper must return exact fleet continuation tokens"
        );

        // Standalone helper respects temperature gating (5-token match blocked at T=0.6, allowed at T=0.0).
        let short_tail = [9_999u32, 2_000];
        let short_draft = [2_001u32, 2_002, 2_003, 2_004];
        assert!(
            propose_corpus_continuation_after_draft(&short_tail, &short_draft, 10, 0.0, &corpus)
                .is_some(),
            "T=0.0 allows 5-token standalone fleet match"
        );
        assert!(
            propose_corpus_continuation_after_draft(&short_tail, &short_draft, 10, 0.6, &corpus)
                .is_none(),
            "T=0.6 blocks 5-token standalone fleet match (requires >=6)"
        );
        assert!(
            propose_corpus_continuation_after_draft(&emitted_tail, &[], 10, 0.0, &corpus).is_none(),
            "standalone helper returns None on empty draft_prefix"
        );
    }
}
