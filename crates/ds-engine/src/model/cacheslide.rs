//! Wave 25: Pure-CPU RoPE-decoupled `CacheSlide` / `update_diff()` shifted-suffix matcher & planner.
//!
//! Identifies reusable suffix segments `[s_old..e_old) == [s_new..e_new)` separated from an
//! optional common prefix `[0..p_end)` by an edit or prefix eviction, subject to DeepSeek-V4.1's
//! architectural constraints:
//! - Even token shift `delta = s_new - s_old != 0` (`(delta & 1) == 0`) so ratio-2 softmax pair
//!   grouping `(2k, 2k+1)` in layers `2, 8, 14` stays aligned.
//! - `128`-token (`CACHESLIDE_SEAM_REPLAY`) sliding-window seam replay at the start of every
//!   shifted suffix so local SWA layers `0..39` and Engram 4-grams are exact across the edit seam.
//! - At least `CACHESLIDE_MIN_SUFFIX_TOKENS` (`512`) matched tokens before seam replay (`>= 384`
//!   net tokens saved).

use std::collections::HashMap;
use std::sync::OnceLock;

use ds_config::ds41;

/// `128`-token SWA seam replay at the start of every shifted suffix so local sliding-window
/// layers (`0..39`, window = 128) and Engram 4-grams across the edit boundary are exact.
pub const CACHESLIDE_SEAM_REPLAY: usize = ds41::SLIDING_WINDOW;

/// Minimum matched suffix tokens before seam replay (guarantees `>= 384` net tokens saved).
pub const CACHESLIDE_MIN_SUFFIX_TOKENS: usize = 512;

/// Anchor window length for O(N) rolling-hash interior suffix matching.
const CACHESLIDE_ANCHOR_LEN: usize = 64;

/// Odd 64-bit multiplier (FNV-1a prime) for the O(1)-step Rabin-Karp rolling window hash.
const ROLLING_BASE: u64 = 0x0000_0100_0000_01b3;

/// `ROLLING_BASE^(CACHESLIDE_ANCHOR_LEN - 1) mod 2^64`.
const ROLLING_BASE_POW: u64 = {
    let mut acc = 1u64;
    let mut i = 1usize;
    while i < CACHESLIDE_ANCHOR_LEN {
        acc = acc.wrapping_mul(ROLLING_BASE);
        i += 1;
    }
    acc
};

#[inline]
fn rolling_hash_window(blk: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in blk {
        h = h
            .wrapping_mul(ROLLING_BASE)
            .wrapping_add(u64::from(t).wrapping_add(1));
    }
    h
}

#[inline]
fn rolling_hash_step(h: u64, out_tok: u32, in_tok: u32) -> u64 {
    let removed = u64::from(out_tok)
        .wrapping_add(1)
        .wrapping_mul(ROLLING_BASE_POW);
    h.wrapping_sub(removed)
        .wrapping_mul(ROLLING_BASE)
        .wrapping_add(u64::from(in_tok).wrapping_add(1))
}

/// Wave 25 / Wave 26 `CacheSlide` / `update_diff()` shifted-suffix reuse (ON by default;
/// opt-out via `SAGE_CACHESLIDE=0`). Fails closed automatically on odd token deltas or short suffixes.
#[inline]
#[must_use]
pub fn cacheslide_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_CACHESLIDE")
            .map_or(true, |v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "no"))
    })
}

/// Pure-CPU shifted-suffix reuse plan for a new prompt against a resident prefix snapshot:
/// - `[0 .. p_end)`: exact unshifted prefix reuse (even, may be `0` for pure prefix eviction)
/// - `[p_end .. seam_end)`: prefill (`NEW_MID` + `128`-token SWA seam `[s_new .. s_new + 128)`)
/// - `[seam_end .. suffix_end)`: RoPE-shifted KV reuse from snapshot `[old_seam_end .. old_suffix_end)`
///   with non-zero **even** token shift `delta = seam_end - old_seam_end`
/// - `[suffix_end .. new_len)`: prefill (`NEW_TAIL`, at least 1 token for LM head)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSlideMatch {
    /// Even end of the exact unshifted common prefix `[0..p_end)`.
    pub p_end: usize,
    /// Even start of the reused suffix in the source snapshot (after the 128-token seam).
    pub old_seam_end: usize,
    /// Even end of the reused suffix in the source snapshot.
    pub old_suffix_end: usize,
    /// Even start of the reused suffix in the new prompt (after the 128-token seam).
    pub seam_end: usize,
    /// Even end of the reused suffix in the new prompt (`<= max_strict`).
    pub suffix_end: usize,
    /// Non-zero even token displacement `seam_end - old_seam_end`.
    pub delta: isize,
}

impl CacheSlideMatch {
    /// Net prefill tokens skipped by RoPE-shifting `[seam_end..suffix_end)`.
    #[inline]
    #[must_use]
    pub fn saved_suffix_tokens(&self) -> usize {
        self.suffix_end.saturating_sub(self.seam_end)
    }

    /// Total tokens reused across both the unshifted prefix and the RoPE-shifted suffix.
    #[inline]
    #[must_use]
    pub fn total_reused_tokens(&self) -> usize {
        self.p_end.saturating_add(self.saved_suffix_tokens())
    }
}

/// Eagerly extracted sliding-window KV tail from a resident `PrefixSnapshot` at `old_suffix_end`,
/// stored in chronological token order `[old_suffix_end - n_tokens .. old_suffix_end)` so
/// `complete_cacheslide_jump` can upload it into shifted ring positions
/// `[suffix_end - n_tokens .. suffix_end)` and apply `ds_rope_shift_window_mxfp8` in place.
#[derive(Debug)]
#[expect(
    clippy::exhaustive_enums,
    reason = "CacheSlide window-tail restore modes are closed to the three runner SWA states"
)]
pub enum CacheSlideWindowTail {
    /// Full `n_layers` (`0..40`) tail extracted from `snap.window_kv` plus optional 3-layer
    /// `DSpark` MTP tail from `snap.mtp_window_kv`.
    FullTailRing {
        /// Number of chronological trailing tokens extracted (`128..=256`).
        n_tokens: usize,
        /// Packed `[n_layers, n_tokens, WIN_KV_BYTES]` `MXFP8` KV rows (unshifted).
        window_kv: Vec<u8>,
        /// Optional packed `[NUM_MTP_LAYERS, n_tokens, WIN_KV_BYTES]` `MXFP8` KV rows (unshifted).
        mtp_window_kv: Option<Vec<u8>>,
    },
    /// Encoder-only (`0..ENC_SWA_LAYERS`, layers `0..=20`) 128-token tail extracted from
    /// `snap.window_blocks` plus optional 3-layer `DSpark` MTP tail. Decoder SWA layers
    /// `21..39` are recovered via bounded replay from `suffix_end`.
    EncoderBlocks {
        /// Number of chronological trailing tokens extracted (`128`).
        n_tokens: usize,
        /// Packed `[enc_layers, n_tokens, WIN_KV_BYTES]` `MXFP8` KV rows (unshifted).
        window_kv: Vec<u8>,
        /// Optional packed `[NUM_MTP_LAYERS, n_tokens, WIN_KV_BYTES]` `MXFP8` KV rows (unshifted).
        mtp_window_kv: Option<Vec<u8>>,
    },
    /// Neither tail ring nor `WindowBlock`s cover `old_suffix_end`; both encoder and decoder SWA
    /// replay cleanly from `suffix_end`.
    BoundedReplayOnly,
}

/// Prepared Wave 25 `CacheSlide` jump attached to an active sequence at admission.
///
/// The RoPE-shifted compressed KV (`compress_kv` and `index_k` across all 4 sources) for
/// `[seam_end .. suffix_end)` is already materialized into the sequence slot's exclusively-owned
/// pages before `[restored_len .. seam_end)` is prefilled. Once chunked prefill reaches
/// `seam_end`, `complete_cacheslide_jump` uploads and RoPE-shifts `window_tail` into
/// `scratch.window_kv` and advances the sequence directly to `suffix_end`.
#[derive(Debug)]
pub struct CacheSlidePendingJump {
    /// Even position where seam prefill stops and the jump triggers.
    pub seam_end: usize,
    /// Even position to jump to after `complete_cacheslide_jump` (`> seam_end`).
    pub suffix_end: usize,
    /// Non-zero even token displacement `suffix_end - old_suffix_end`.
    pub delta: isize,
    /// Exact 3-token compressed Engram history ending at `suffix_end`.
    pub suffix_engram_hist: [i64; 3],
    /// Eagerly extracted SWA tail covering `[suffix_end - n_tokens .. suffix_end)`.
    pub window_tail: CacheSlideWindowTail,
    /// Contiguous trailing `DSpark` KV window coverage restored at `suffix_end` (`0..=256`).
    pub dspark_seeded_len: usize,
}

impl CacheSlidePendingJump {
    /// Net prefill tokens skipped when jumping from `seam_end` to `suffix_end`.
    #[inline]
    #[must_use]
    pub const fn saved_suffix_tokens(&self) -> usize {
        self.suffix_end.saturating_sub(self.seam_end)
    }
}

#[inline]
fn make_cacheslide_plan(
    p_end: usize,
    max_strict: usize,
    mut s_old: usize,
    mut e_old: usize,
    mut s_new: usize,
    mut e_new: usize,
) -> Option<CacheSlideMatch> {
    // Hard DeepSeek-V4.1 ratio-2 compressor requirement: delta MUST be even.
    if ((s_new ^ s_old) & 1) != 0 {
        return None;
    }
    if (s_old & 1) != 0 {
        s_old += 1;
        s_new += 1;
    }
    e_old &= !1;
    e_new &= !1;
    if e_old <= s_old || e_new <= s_new {
        return None;
    }
    let len = (e_old - s_old).min(e_new - s_new) & !1;
    if len < CACHESLIDE_MIN_SUFFIX_TOKENS {
        return None;
    }
    let delta = isize::try_from(s_new).ok()? - isize::try_from(s_old).ok()?;
    if delta == 0 {
        return None;
    }
    let seam_end = s_new + CACHESLIDE_SEAM_REPLAY;
    let old_seam_end = s_old + CACHESLIDE_SEAM_REPLAY;
    let suffix_end = s_new + len;
    let old_suffix_end = s_old + len;
    if suffix_end <= seam_end || suffix_end > max_strict {
        return None;
    }
    Some(CacheSlideMatch {
        p_end,
        old_seam_end,
        old_suffix_end,
        seam_end,
        suffix_end,
        delta,
    })
}

/// Finds the longest even-shifted matching block `[s_old..e_old) == [s_new..e_new)` after `p_end`.
///
/// Handles both:
/// 1. Tail-anchored edits / pure `CacheSlide` prefix eviction (`e_old == old_tokens.len()`,
///    `e_new == max_strict`) in `O(suf_len)`.
/// 2. Coding-agent edits with a newly appended user turn (`[e_new..max_strict)`) via an `O(N)`
///    `64`-token rolling-hash anchor scan covering **every** even token shift `delta`.
#[must_use]
pub fn find_cacheslide_match(
    old_tokens: &[u32],
    new_tokens: &[u32],
    max_strict: usize,
) -> Option<CacheSlideMatch> {
    let max_strict = max_strict.min(new_tokens.len());
    if old_tokens.len() < CACHESLIDE_MIN_SUFFIX_TOKENS
        || max_strict < CACHESLIDE_MIN_SUFFIX_TOKENS
    {
        return None;
    }

    let p_end =
        crate::prefix_policy::longest_common_prefix(old_tokens, &new_tokens[..max_strict]) & !1;
    let old_rem = old_tokens.len().saturating_sub(p_end);
    let new_rem = max_strict.saturating_sub(p_end);
    if old_rem < CACHESLIDE_MIN_SUFFIX_TOKENS || new_rem < CACHESLIDE_MIN_SUFFIX_TOKENS {
        return None;
    }

    let mut best: Option<CacheSlideMatch> = None;

    // Fast path 1: Tail-anchored reverse scan (pure CacheSlide eviction / in-place mid edit).
    let max_suf = old_rem.min(new_rem);
    let mut rlen = 0usize;
    while rlen < max_suf
        && old_tokens[old_tokens.len() - 1 - rlen] == new_tokens[max_strict - 1 - rlen]
    {
        rlen += 1;
    }
    if rlen >= CACHESLIDE_MIN_SUFFIX_TOKENS {
        best = make_cacheslide_plan(
            p_end,
            max_strict,
            old_tokens.len() - rlen,
            old_tokens.len(),
            max_strict - rlen,
            max_strict,
        );
    }

    // Fast path 2: O(N) 64-token rolling-hash anchor scan (catches unchanged repo files followed
    // by a newly appended user turn for ANY even shift `delta`, not just multiples of 32/64).
    let mut anchors: HashMap<u64, usize> =
        HashMap::with_capacity(old_rem / CACHESLIDE_ANCHOR_LEN + 1);
    let mut pos = p_end;
    while pos + CACHESLIDE_ANCHOR_LEN <= old_tokens.len() {
        let h = rolling_hash_window(&old_tokens[pos..pos + CACHESLIDE_ANCHOR_LEN]);
        anchors.entry(h).or_insert(pos);
        pos += CACHESLIDE_ANCHOR_LEN;
    }

    let mut npos = p_end;
    if npos + CACHESLIDE_ANCHOR_LEN <= max_strict {
        let mut h = rolling_hash_window(&new_tokens[npos..npos + CACHESLIDE_ANCHOR_LEN]);
        loop {
            // Every anchor `opos` in `anchors` is even (`p_end + 64*k`), so even `delta` requires
            // `(npos & 1) == 0`.
            if (npos & 1) == 0
                && let Some(&opos) = anchors.get(&h)
                && old_tokens[opos..opos + CACHESLIDE_ANCHOR_LEN]
                    == new_tokens[npos..npos + CACHESLIDE_ANCHOR_LEN]
            {
                let mut so = opos;
                let mut sn = npos;
                while so > p_end && sn > p_end && old_tokens[so - 1] == new_tokens[sn - 1] {
                    so -= 1;
                    sn -= 1;
                }
                let mut eo = opos + CACHESLIDE_ANCHOR_LEN;
                let mut en = npos + CACHESLIDE_ANCHOR_LEN;
                while eo < old_tokens.len() && en < max_strict && old_tokens[eo] == new_tokens[en] {
                    eo += 1;
                    en += 1;
                }
                if let Some(cand) = make_cacheslide_plan(p_end, max_strict, so, eo, sn, en)
                    && best.is_none_or(|b| cand.saved_suffix_tokens() > b.saved_suffix_tokens())
                {
                    best = Some(cand);
                }
                // Advance past the maximal matched run to preserve strict O(N) runtime.
                npos = en;
                if npos + CACHESLIDE_ANCHOR_LEN > max_strict {
                    break;
                }
                h = rolling_hash_window(&new_tokens[npos..npos + CACHESLIDE_ANCHOR_LEN]);
                continue;
            }
            if npos + CACHESLIDE_ANCHOR_LEN >= max_strict {
                break;
            }
            h = rolling_hash_step(h, new_tokens[npos], new_tokens[npos + CACHESLIDE_ANCHOR_LEN]);
            npos += 1;
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::{
        CACHESLIDE_ANCHOR_LEN, CACHESLIDE_MIN_SUFFIX_TOKENS, CACHESLIDE_SEAM_REPLAY,
        CacheSlideMatch, find_cacheslide_match, rolling_hash_step, rolling_hash_window,
    };

    fn seq_tokens(base: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| base.wrapping_add(u32::try_from(i).expect("test len fits u32")))
            .collect()
    }

    fn assert_valid_match(
        m: CacheSlideMatch,
        old_tokens: &[u32],
        new_tokens: &[u32],
        max_strict: usize,
    ) {
        assert_eq!(m.p_end & 1, 0, "p_end must be even");
        assert_eq!(m.old_seam_end & 1, 0, "old_seam_end must be even");
        assert_eq!(m.old_suffix_end & 1, 0, "old_suffix_end must be even");
        assert_eq!(m.seam_end & 1, 0, "seam_end must be even");
        assert_eq!(m.suffix_end & 1, 0, "suffix_end must be even");
        assert_ne!(m.delta, 0, "delta must be non-zero");
        assert_eq!(m.delta & 1, 0, "delta must be even for ratio-2 compressor");
        assert!(
            m.seam_end >= m.p_end + CACHESLIDE_SEAM_REPLAY,
            "seam_end must lie at least CACHESLIDE_SEAM_REPLAY after p_end"
        );
        assert!(
            m.suffix_end > m.seam_end && m.suffix_end <= max_strict,
            "suffix_end must be strictly above seam_end and <= max_strict"
        );
        assert_eq!(
            isize::try_from(m.seam_end).expect("seam_end fits isize")
                - isize::try_from(m.old_seam_end).expect("old_seam_end fits isize"),
            m.delta,
            "seam_end - old_seam_end must equal delta"
        );
        assert_eq!(
            isize::try_from(m.suffix_end).expect("suffix_end fits isize")
                - isize::try_from(m.old_suffix_end).expect("old_suffix_end fits isize"),
            m.delta,
            "suffix_end - old_suffix_end must equal delta"
        );
        assert_eq!(
            &old_tokens[..m.p_end],
            &new_tokens[..m.p_end],
            "prefix [0..p_end) must match exactly"
        );
        let old_s = m.old_seam_end - CACHESLIDE_SEAM_REPLAY;
        let new_s = m.seam_end - CACHESLIDE_SEAM_REPLAY;
        assert_eq!(
            &old_tokens[old_s..m.old_suffix_end],
            &new_tokens[new_s..m.suffix_end],
            "full seam + shifted suffix tokens must match exactly"
        );
        assert!(
            m.saved_suffix_tokens() >= CACHESLIDE_MIN_SUFFIX_TOKENS - CACHESLIDE_SEAM_REPLAY,
            "saved suffix tokens must be at least MIN_SUFFIX - SEAM_REPLAY"
        );
    }

    #[test]
    fn rolling_hash_matches_direct_window() {
        let toks = seq_tokens(10_000, 256);
        let mut h = rolling_hash_window(&toks[..CACHESLIDE_ANCHOR_LEN]);
        for i in 0..(toks.len() - CACHESLIDE_ANCHOR_LEN) {
            assert_eq!(
                h,
                rolling_hash_window(&toks[i..i + CACHESLIDE_ANCHOR_LEN]),
                "rolling hash mismatch at offset {i}"
            );
            h = rolling_hash_step(h, toks[i], toks[i + CACHESLIDE_ANCHOR_LEN]);
        }
        assert_eq!(
            h,
            rolling_hash_window(&toks[toks.len() - CACHESLIDE_ANCHOR_LEN..]),
            "rolling hash mismatch at final window"
        );
    }

    #[test]
    fn tail_anchored_mid_file_edit_positive_and_negative_even_delta() {
        let prefix = seq_tokens(100, 256);
        let old_mid = seq_tokens(10_000, 40);
        let suffix = seq_tokens(50_000, 1024);

        let mut old_tokens = Vec::new();
        old_tokens.extend_from_slice(&prefix);
        old_tokens.extend_from_slice(&old_mid);
        old_tokens.extend_from_slice(&suffix);

        // Positive even delta (+24): replacement mid is 24 tokens longer.
        let mut new_pos = Vec::new();
        new_pos.extend_from_slice(&prefix);
        new_pos.extend_from_slice(&seq_tokens(20_000, 64));
        new_pos.extend_from_slice(&suffix);
        new_pos.push(999_999); // final token excluded by max_strict
        let max_strict_pos = new_pos.len() - 1;

        let m_pos = find_cacheslide_match(&old_tokens, &new_pos, max_strict_pos)
            .expect("positive even delta mid-file edit must match");
        assert_valid_match(m_pos, &old_tokens, &new_pos, max_strict_pos);
        assert_eq!(m_pos.p_end, 256, "prefix length must be 256");
        assert_eq!(m_pos.delta, 24, "delta must be +24");
        assert_eq!(m_pos.old_seam_end, 256 + 40 + CACHESLIDE_SEAM_REPLAY, "old_seam_end");
        assert_eq!(m_pos.seam_end, 256 + 64 + CACHESLIDE_SEAM_REPLAY, "seam_end");
        assert_eq!(m_pos.suffix_end, max_strict_pos, "suffix_end must reach max_strict");
        assert_eq!(
            m_pos.saved_suffix_tokens(),
            1024 - CACHESLIDE_SEAM_REPLAY,
            "saved suffix tokens must equal suffix - seam"
        );
        assert_eq!(
            m_pos.total_reused_tokens(),
            256 + 1024 - CACHESLIDE_SEAM_REPLAY,
            "total reused tokens"
        );

        // Negative even delta (-16): replacement mid is 16 tokens shorter.
        let mut new_neg = Vec::new();
        new_neg.extend_from_slice(&prefix);
        new_neg.extend_from_slice(&seq_tokens(30_000, 24));
        new_neg.extend_from_slice(&suffix);
        new_neg.push(999_998);
        let max_strict_neg = new_neg.len() - 1;

        let m_neg = find_cacheslide_match(&old_tokens, &new_neg, max_strict_neg)
            .expect("negative even delta mid-file edit must match");
        assert_valid_match(m_neg, &old_tokens, &new_neg, max_strict_neg);
        assert_eq!(m_neg.p_end, 256, "prefix length must be 256");
        assert_eq!(m_neg.delta, -16, "delta must be -16");
        assert_eq!(m_neg.saved_suffix_tokens(), 1024 - CACHESLIDE_SEAM_REPLAY, "saved tokens");
    }

    #[test]
    fn odd_delta_rejected_for_non_periodic_suffix_and_even_only_when_tokens_match() {
        let prefix = seq_tokens(100, 200);
        let old_mid = seq_tokens(10_000, 50);
        let suffix = seq_tokens(50_000, 1000);

        let mut old_tokens = Vec::new();
        old_tokens.extend_from_slice(&prefix);
        old_tokens.extend_from_slice(&old_mid);
        old_tokens.extend_from_slice(&suffix);

        // Odd delta (+1): distinct suffix tokens cannot match at any even shift -> must be None.
        let mut new_odd_pos = Vec::new();
        new_odd_pos.extend_from_slice(&prefix);
        new_odd_pos.extend_from_slice(&seq_tokens(20_000, 51));
        new_odd_pos.extend_from_slice(&suffix);
        assert_eq!(
            find_cacheslide_match(&old_tokens, &new_odd_pos, new_odd_pos.len()),
            None,
            "odd +1 delta with unique suffix tokens must be rejected"
        );

        // Odd delta (-3): also rejected.
        let mut new_odd_neg = Vec::new();
        new_odd_neg.extend_from_slice(&prefix);
        new_odd_neg.extend_from_slice(&seq_tokens(20_000, 47));
        new_odd_neg.extend_from_slice(&suffix);
        assert_eq!(
            find_cacheslide_match(&old_tokens, &new_odd_neg, new_odd_neg.len()),
            None,
            "odd -3 delta with unique suffix tokens must be rejected"
        );

        // Constant/periodic suffix shifted by +1: if returned, it MUST adjust to an even delta
        // where every token in the matched span genuinely equals the source!
        let const_suffix = vec![42u32; 1000];
        let mut old_const = Vec::new();
        old_const.extend_from_slice(&prefix);
        old_const.extend_from_slice(&old_mid);
        old_const.extend_from_slice(&const_suffix);

        let mut new_const = Vec::new();
        new_const.extend_from_slice(&prefix);
        new_const.extend_from_slice(&seq_tokens(20_000, 51));
        new_const.extend_from_slice(&const_suffix);

        if let Some(m) = find_cacheslide_match(&old_const, &new_const, new_const.len()) {
            assert_valid_match(m, &old_const, &new_const, new_const.len());
            assert_eq!(m.delta & 1, 0, "adjusted match must have strictly even delta");
        }
    }

    #[test]
    fn coding_agent_edit_with_appended_user_turn_anchor_scan() {
        let sys_prompt = seq_tokens(1, 300);
        let file_a_old = seq_tokens(10_000, 120);
        let unchanged_files_b_to_z = seq_tokens(50_000, 2048);
        let old_user_turn = seq_tokens(90_000, 90);

        let mut old_tokens = Vec::new();
        old_tokens.extend_from_slice(&sys_prompt);
        old_tokens.extend_from_slice(&file_a_old);
        old_tokens.extend_from_slice(&unchanged_files_b_to_z);
        old_tokens.extend_from_slice(&old_user_turn);

        // Test multiple even deltas including non-multiples of 32/64 (+6, -10, +134)!
        for delta in [6isize, -10isize, 134isize] {
            let new_mid_len = usize::try_from(120isize + delta).expect("positive mid len");
            let file_a_new = seq_tokens(20_000, new_mid_len);
            let new_user_turn = seq_tokens(120_000, 173);

            let mut new_tokens = Vec::new();
            new_tokens.extend_from_slice(&sys_prompt);
            new_tokens.extend_from_slice(&file_a_new);
            new_tokens.extend_from_slice(&unchanged_files_b_to_z);
            new_tokens.extend_from_slice(&new_user_turn);

            let max_strict = new_tokens.len() - 1;
            let m = find_cacheslide_match(&old_tokens, &new_tokens, max_strict)
                .expect("coding-agent edit with appended user turn must match via anchor scan");
            assert_valid_match(m, &old_tokens, &new_tokens, max_strict);
            assert_eq!(m.p_end, 300, "system prompt prefix must be reused");
            assert_eq!(m.delta, delta, "delta must match exact even edit shift");
            assert_eq!(
                m.saved_suffix_tokens(),
                2048 - CACHESLIDE_SEAM_REPLAY,
                "entire unchanged file block minus 128-token seam must be reused"
            );
        }
    }

    #[test]
    fn pure_prefix_eviction_cacheslide_p_end_zero_negative_even_delta() {
        let evicted_prefix = seq_tokens(1_000, 600);
        let retained_body = seq_tokens(50_000, 1500);

        let mut old_tokens = Vec::new();
        old_tokens.extend_from_slice(&evicted_prefix);
        old_tokens.extend_from_slice(&retained_body);

        // Pure sliding-window prefix eviction: oldest 600 tokens dropped -> p_end == 0, delta == -600.
        let mut new_tokens = retained_body.clone();
        new_tokens.push(888_888);
        let max_strict = new_tokens.len() - 1;

        let m = find_cacheslide_match(&old_tokens, &new_tokens, max_strict)
            .expect("pure prefix eviction must match with p_end == 0");
        assert_valid_match(m, &old_tokens, &new_tokens, max_strict);
        assert_eq!(m.p_end, 0, "pure prefix eviction has p_end == 0");
        assert_eq!(m.delta, -600, "delta must equal -600");
        assert_eq!(m.old_seam_end, 600 + CACHESLIDE_SEAM_REPLAY, "old_seam_end");
        assert_eq!(m.seam_end, CACHESLIDE_SEAM_REPLAY, "seam_end");
        assert_eq!(m.suffix_end, 1500, "suffix_end");
        assert_eq!(
            m.saved_suffix_tokens(),
            1500 - CACHESLIDE_SEAM_REPLAY,
            "saved suffix tokens"
        );
    }

    #[test]
    fn minimum_suffix_threshold_enforced() {
        let prefix = seq_tokens(100, 200);
        let old_mid = seq_tokens(10_000, 20);
        let new_mid = seq_tokens(20_000, 30); // delta = +10 (even)

        // 510 tokens (< 512) -> must return None.
        let short_suffix = seq_tokens(50_000, CACHESLIDE_MIN_SUFFIX_TOKENS - 2);
        let mut old_short = Vec::new();
        old_short.extend_from_slice(&prefix);
        old_short.extend_from_slice(&old_mid);
        old_short.extend_from_slice(&short_suffix);

        let mut new_short = Vec::new();
        new_short.extend_from_slice(&prefix);
        new_short.extend_from_slice(&new_mid);
        new_short.extend_from_slice(&short_suffix);

        assert_eq!(
            find_cacheslide_match(&old_short, &new_short, new_short.len()),
            None,
            "suffix shorter than CACHESLIDE_MIN_SUFFIX_TOKENS (512) must return None"
        );

        // 511 tokens (rounds down to 510 after even alignment) -> still < 512 -> None.
        let short_odd = seq_tokens(50_000, CACHESLIDE_MIN_SUFFIX_TOKENS - 1);
        let mut old_short_odd = Vec::new();
        old_short_odd.extend_from_slice(&prefix);
        old_short_odd.extend_from_slice(&old_mid);
        old_short_odd.extend_from_slice(&short_odd);

        let mut new_short_odd = Vec::new();
        new_short_odd.extend_from_slice(&prefix);
        new_short_odd.extend_from_slice(&new_mid);
        new_short_odd.extend_from_slice(&short_odd);

        assert_eq!(
            find_cacheslide_match(&old_short_odd, &new_short_odd, new_short_odd.len()),
            None,
            "511-token suffix must return None"
        );

        // Exactly 512 tokens -> must match and save 384 tokens!
        let exact_suffix = seq_tokens(50_000, CACHESLIDE_MIN_SUFFIX_TOKENS);
        let mut old_exact = Vec::new();
        old_exact.extend_from_slice(&prefix);
        old_exact.extend_from_slice(&old_mid);
        old_exact.extend_from_slice(&exact_suffix);

        let mut new_exact = Vec::new();
        new_exact.extend_from_slice(&prefix);
        new_exact.extend_from_slice(&new_mid);
        new_exact.extend_from_slice(&exact_suffix);

        let m = find_cacheslide_match(&old_exact, &new_exact, new_exact.len())
            .expect("exact 512-token suffix must match");
        assert_valid_match(m, &old_exact, &new_exact, new_exact.len());
        assert_eq!(
            m.saved_suffix_tokens(),
            CACHESLIDE_MIN_SUFFIX_TOKENS - CACHESLIDE_SEAM_REPLAY,
            "512-token suffix saves 384 tokens"
        );
    }
}
