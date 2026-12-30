#!/usr/bin/env python3
"""
Unified Peer Benchmark & Determinism Parity Suite for sage-infer
(DeepSeek-V4.1-Flash-1214).

Suites:
  - samuel:       samuelcardillo seq16-short (C=1,2,4,8,16) + seq16-code30k (C=1,4,8,16)
  - kvpark30k:    shared ~30k-token repository warm KvPark (C=16, 128)
  - miaai:        MiaAI-Lab c1-chat, c1-code, distinct 16, distinct 128, distinct 256
  - baseten:      basetenlabs single-file Tetris (temp=1.0 & temp=0.0, 3 runs each)
  - loopy_parity: loopy-inspired exact greedy batch-vs-B=1 determinism check
                  (B=8 and B=16 on 4 prompts compared verbatim against B=1, reporting matched/total)

Pure Python standard library only (no third-party dependencies).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import statistics
import sys
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8020"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
ALL_SUITES = (
    "samuel",
    "kvpark30k",
    "miaai",
    "baseten",
    "copy_draft",
    "anthropic",
    "loopy_parity",
)


@dataclass
class StreamResult:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    ttft_s: float
    wall_s: float
    content: str
    reasoning: str

    @property
    def full_text(self) -> str:
        return self.reasoning + self.content

    @property
    def decode_s(self) -> float:
        return max(1e-6, self.wall_s - self.ttft_s)

    @property
    def e2e_tps(self) -> float:
        return self.completion_tokens / max(1e-6, self.wall_s)

    @property
    def decode_tps(self) -> float:
        return self.completion_tokens / self.decode_s


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * pct))
    return sorted_vals[idx]


async def post_chat_sse(
    host: str,
    port: int,
    use_ssl: bool,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    timeout: float = 600.0,
    system_prompt: str | None = None,
    thinking_off: bool = True,
    ignore_eos: bool = False,
    prediction: str | None = None,
) -> StreamResult:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_off:
        payload["thinking"] = {"type": "disabled"}
    if ignore_eos:
        payload["ignore_eos"] = True
    if prediction is not None:
        payload["prediction"] = {"type": "content", "content": prediction}
    body = json.dumps(payload).encode("utf-8")
    ssl_ctx = ssl.create_default_context() if use_ssl else None

    t0 = time.perf_counter()
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx),
        timeout=min(30.0, timeout),
    )
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()

    status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    parts = status_line.decode("latin1", errors="replace").split()
    if len(parts) < 2 or int(parts[1]) != 200:
        rest = await asyncio.wait_for(reader.read(1024), timeout=10.0)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        raise RuntimeError(f"HTTP error: {status_line!r} {rest!r}")

    while True:
        hdr_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not hdr_line or hdr_line == b"\r\n":
            break

    ttft_s: float | None = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    while True:
        raw_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except json.JSONDecodeError:
            continue
        usage = ev.get("usage")
        if usage:
            prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
            completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            details = usage.get("prompt_tokens_details") or {}
            cached_tokens = int(details.get("cached_tokens", cached_tokens))
        choices = ev.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            c_piece = delta.get("content") or ""
            r_piece = delta.get("reasoning_content") or ""
            if c_piece or r_piece:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                chunks += 1
                if c_piece:
                    content_parts.append(c_piece)
                if r_piece:
                    reasoning_parts.append(r_piece)

    wall_s = time.perf_counter() - t0
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    if completion_tokens == 0:
        completion_tokens = chunks
    return StreamResult(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        ttft_s=ttft_s if ttft_s is not None else wall_s,
        wall_s=wall_s,
        content="".join(content_parts),
        reasoning="".join(reasoning_parts),
    )


# ---------------------------------------------------------------------------
# Deterministic Prompt Generators
# ---------------------------------------------------------------------------

SHORT_TOPICS = [
    "Explain how lock-free MPSC ring buffers avoid false sharing on modern x86_64 and ARM64 CPUs.",
    "Compare slab allocation against buddy allocation for GPU paged KV-cache page tables.",
    "Describe why sliding-window attention must be paired with bounded replay or global KV blocks.",
    "Outline the mechanics of speculative rejection sampling and why it preserves exact target distributions.",
    "Explain PCIe Gen5 BAR1 write-combining and how it affects multi-GPU peer-to-peer transfers.",
    "Summarize the trade-offs between Data-Parallel Attention with Expert-Parallel MoE versus Tensor Parallelism.",
    "Explain how prefix-cache copy-on-write page tables avoid duplicating shared prompt KV blocks.",
    "Describe how Page-Hinkley drift detection prevents single latency outliers from poisoning online controllers.",
    "Explain the difference between prefill-bound compute intensity and decode-bound memory bandwidth intensity.",
    "Compare FP8 E4M3 and NVFP4 block-scaled quantization formats for transformer weight matrices.",
    "Explain how CUDA Graphs eliminate host launch overhead and what constraints they impose on dynamic shapes.",
    "Describe how continuous batching interleaves chunked prefill steps with batched decode steps.",
    "Explain why atomic Release/Acquire fences are required when updating unified-memory page tables before GPU launch.",
    "Outline how rotary position embeddings (RoPE) can be phase-shifted in-place to relocate cached KV suffixes.",
    "Compare radix-tree prefix indexing against block-hash L1/L2 prefix caches for multi-GPU routing.",
    "Describe how structured output grammar masks constrain token sampling without breaking batch throughput.",
]


def build_code_repo_30k(repo_id: str, approx_tokens: int = 30_000) -> tuple[str, str]:
    """Generate a realistic ~30k-token synthetic Rust/Python repository with a unique needle."""
    needle = f"SIG-{repo_id}-7391-ALPHA"
    header = (
        f"// Repository Snapshot: {repo_id}\n"
        f"// Architecture: Distributed KV-Cache & Speculative Engine\n"
        f"// Build Manifest: edition=2024 target=sm120\n\n"
    )
    sections: list[str] = [header]
    # Each module block is ~210 tokens (~840 chars). ~145 blocks -> ~30,000 tokens.
    n_modules = max(20, approx_tokens // 205)
    needle_mod = n_modules // 2
    for m in range(n_modules):
        extra = ""
        if m == needle_mod:
            extra = (
                f"    /// Canonical deployment signature for {repo_id}: {needle}\n"
                f"    pub const REPO_DEPLOY_SIGNATURE: &str = \"{needle}\";\n"
            )
        mod_src = (
            f"// --- file: crates/core/src/mod_{repo_id}_{m:03d}.rs ---\n"
            f"pub mod worker_{m:03d} {{\n"
            f"{extra}"
            f"    pub const SHARD_ID: usize = {m};\n"
            f"    pub const RING_CAP: usize = {256 + (m % 8) * 64};\n"
            f"    #[derive(Debug, Clone, Copy)]\n"
            f"    pub struct ShardMetrics_{m:03d} {{\n"
            f"        pub active_pages: usize,\n"
            f"        pub cow_forks: u64,\n"
            f"        pub p99_latency_us: u64,\n"
            f"    }}\n"
            f"    pub fn compute_credit_budget_{m:03d}(depth: usize, queued: usize) -> usize {{\n"
            f"        let base = depth.saturating_mul(16).min(RING_CAP);\n"
            f"        let pressure = queued.saturating_add({(m % 13) + 1});\n"
            f"        base.saturating_sub(pressure / 4).max(1)\n"
            f"    }}\n"
            f"    pub fn validate_page_bounds_{m:03d}(slot: usize, pages: &[i32]) -> bool {{\n"
            f"        slot < {64 + (m % 32)} && pages.iter().all(|&p| p >= 0)\n"
            f"    }}\n"
            f"}}\n\n"
        )
        sections.append(mod_src)
    return "".join(sections), needle


def summarize_batch(
    label: str,
    concurrency: int,
    results: list[StreamResult],
    wall_s: float,
    extra: str = "",
) -> dict[str, Any]:
    tot_in = sum(r.prompt_tokens for r in results)
    tot_out = sum(r.completion_tokens for r in results)
    tot_cached = sum(r.cached_tokens for r in results)
    ttfts = sorted(r.ttft_s for r in results)
    p50_ttft = statistics.median(ttfts) if ttfts else 0.0
    p99_ttft = percentile(ttfts, 0.99)
    min_ttft = ttfts[0] if ttfts else 0.0
    e2e_tps = tot_out / max(1e-6, wall_s)
    dec_wall = max(1e-6, wall_s - min_ttft)
    dec_tps = tot_out / dec_wall
    mean_user_tps = statistics.mean(r.decode_tps for r in results) if results else 0.0
    cache_pct = 100.0 * tot_cached / max(1, tot_in)

    suffix = f" | {extra}" if extra else ""
    print(
        f"  {label:<24s} C={concurrency:3d} | in={tot_in:8d} (cache {cache_pct:5.1f}%) "
        f"out={tot_out:6d} | wall={wall_s:6.2f}s | "
        f"E2E={e2e_tps:7.1f} DEC={dec_tps:7.1f} user={mean_user_tps:6.1f} tok/s | "
        f"TTFT p50={p50_ttft*1e3:7.1f}ms p99={p99_ttft*1e3:7.1f}ms{suffix}",
        flush=True,
    )
    return {
        "label": label,
        "concurrency": concurrency,
        "prompt_tokens": tot_in,
        "completion_tokens": tot_out,
        "cached_tokens": tot_cached,
        "cache_pct": round(cache_pct, 2),
        "wall_s": round(wall_s, 4),
        "e2e_tps": round(e2e_tps, 2),
        "dec_tps": round(dec_tps, 2),
        "mean_user_tps": round(mean_user_tps, 2),
        "ttft_p50_ms": round(p50_ttft * 1e3, 2),
        "ttft_p99_ms": round(p99_ttft * 1e3, 2),
    }


# ---------------------------------------------------------------------------
# Suite 1: samuel (samuelcardillo seq16-short + seq16-code30k)
# ---------------------------------------------------------------------------


async def run_suite_samuel(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: samuel (samuelcardillo seq16-short & seq16-code30k) ===", flush=True)
    out: dict[str, Any] = {"seq16_short": [], "seq16_code30k": []}

    for c in (1, 2, 4, 8, 16):
        prompts = [
            f"[samuel-short-{tag}-c{c}-r{i}] {SHORT_TOPICS[i % len(SHORT_TOPICS)]} "
            f"Provide a crisp, structured 3-point systems explanation."
            for i in range(c)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                post_chat_sse(
                    host, port, use_ssl, model, p, 512, 0.0, 1.0, timeout,
                    thinking_off=True, ignore_eos=True,
                )
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
        out["seq16_short"].append(summarize_batch("seq16-short", c, results, wall))

    for c in (1, 4, 8, 16):
        repos = [build_code_repo_30k(f"sam-{tag}-c{c}-r{i}", 30_000) for i in range(c)]
        prompts = [
            repo
            + f"\nQuestion: Identify `REPO_DEPLOY_SIGNATURE`, explain what `compute_credit_budget_000` "
            f"computes, and summarize how `validate_page_bounds_000` guards page table access."
            for repo, _ in repos
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                post_chat_sse(
                    host, port, use_ssl, model, p, 512, 0.0, 1.0, timeout,
                    thinking_off=True, ignore_eos=True,
                )
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
        hits = sum(1 for r, (_, ndl) in zip(results, repos) if ndl in r.full_text)
        rec = summarize_batch("seq16-code30k", c, results, wall, extra=f"needle={hits}/{c}")
        rec["needle_hits"] = hits
        rec["needle_total"] = c
        out["seq16_code30k"].append(rec)

    return out


# ---------------------------------------------------------------------------
# Suite 2: kvpark30k (shared 30k repo warm KvPark C=16, 128)
# ---------------------------------------------------------------------------


async def run_suite_kvpark30k(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: kvpark30k (shared 30k repo warm KvPark C=16, 128) ===", flush=True)
    repo, needle = build_code_repo_30k(f"kvp30k-{tag}", 30_000)

    # Warm seed pass (C=1) so KvPark L1/L2 holds the 30k shared repo snapshot.
    t0 = time.perf_counter()
    seed_res = await post_chat_sse(
        host,
        port,
        use_ssl,
        model,
        repo + "\nQuestion: State `REPO_DEPLOY_SIGNATURE` verbatim.",
        32,
        0.0,
        1.0,
        timeout,
    )
    seed_wall = time.perf_counter() - t0
    seed_rec = summarize_batch(
        "kvpark30k-seed",
        1,
        [seed_res],
        seed_wall,
        extra=f"needle={int(needle in seed_res.full_text)}/1",
    )

    out: dict[str, Any] = {"seed": seed_rec, "runs": []}
    for c, max_toks in ((16, 512), (128, 256)):
        prompts = [
            repo
            + f"\n[warm-query-{c}-{i}] Report the exact `REPO_DEPLOY_SIGNATURE` and explain "
            f"`compute_credit_budget_{i % 20:03d}` concisely."
            for i in range(c)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                post_chat_sse(
                    host, port, use_ssl, model, p, max_toks, 0.0, 1.0, timeout,
                    thinking_off=True, ignore_eos=True,
                )
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
        hits = sum(1 for r in results if needle in r.full_text)
        rec = summarize_batch(f"kvpark30k-warm", c, results, wall, extra=f"needle={hits}/{c}")
        rec["needle_hits"] = hits
        rec["needle_total"] = c
        out["runs"].append(rec)

    return out


# ---------------------------------------------------------------------------
# Suite 3: miaai (MiaAI-Lab c1-chat, c1-code, distinct 16/128/256)
# ---------------------------------------------------------------------------


async def run_suite_miaai(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: miaai (MiaAI-Lab c1-chat, c1-code, distinct 16/128/256) ===", flush=True)
    out: dict[str, Any] = {}

    # c1-chat
    chat_prompt = (
        f"[miaai-chat-{tag}] You are advising a distributed systems team designing an LLM serving "
        f"cluster on 4 Blackwell GPUs over PCIe Gen5 without NVLink. Explain the top 5 architectural "
        f"bottlenecks and concrete mitigation strategies in clear prose."
    )
    t0 = time.perf_counter()
    res_chat = await post_chat_sse(host, port, use_ssl, model, chat_prompt, 512, 0.6, 0.95, timeout)
    out["c1_chat"] = summarize_batch("miaai-c1-chat", 1, [res_chat], time.perf_counter() - t0)

    # c1-code
    code_prompt = (
        f"[miaai-code-{tag}] Write a complete, well-commented Rust implementation of a fixed-capacity "
        f"LRU cache with O(1) get/put using an arena of indexed nodes (no unsafe code), plus unit tests."
    )
    t0 = time.perf_counter()
    res_code = await post_chat_sse(host, port, use_ssl, model, code_prompt, 512, 0.0, 1.0, timeout)
    out["c1_code"] = summarize_batch("miaai-c1-code", 1, [res_code], time.perf_counter() - t0)

    # distinct 16, 128, 256
    out["distinct"] = []
    for c in (16, 128, 256):
        prompts = [
            f"[miaai-dist-{tag}-c{c}-id{i:04d}] Topic #{i}: {SHORT_TOPICS[i % len(SHORT_TOPICS)]} "
            f"Include one concrete failure mode specific to batch size {(i % 16) + 1} and how to measure it."
            for i in range(c)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                post_chat_sse(
                    host, port, use_ssl, model, p, 512, 0.0, 1.0, timeout,
                    thinking_off=True, ignore_eos=True,
                )
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
        out["distinct"].append(summarize_batch(f"miaai-distinct-{c}", c, results, wall))

    return out


# ---------------------------------------------------------------------------
# Suite 4: baseten (basetenlabs Tetris temp=1.0 & temp=0.0, 3 runs each)
# ---------------------------------------------------------------------------

BASETEN_TETRIS_PROMPT = (
    "Write a complete, playable, single-file HTML5 Tetris game using HTML, CSS, and vanilla JavaScript. "
    "Include all 7 standard tetrominoes with rotation and wall kicks, keyboard controls (arrow keys + space "
    "for hard drop + P to pause), line-clear scoring, next-piece preview, level speed-up, and game-over "
    "restart. Output the complete self-contained HTML file."
)


async def run_suite_baseten(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: baseten (basetenlabs Tetris temp=1.0 & temp=0.0, 3 runs each) ===", flush=True)
    out: dict[str, Any] = {}

    for temp_label, temp in (("temp_1.0", 1.0), ("temp_0.0", 0.0)):
        runs: list[dict[str, Any]] = []
        for r_idx in range(1, 4):
            # Vary only a tiny trailing run nonce so cold/warm behavior is honest per run
            prompt = f"[baseten-tetris-{tag}-{temp_label}-run{r_idx}]\n{BASETEN_TETRIS_PROMPT}"
            t0 = time.perf_counter()
            res = await post_chat_sse(
                host, port, use_ssl, model, prompt, 4096, temp, 1.0, timeout,
                thinking_off=True,
            )
            wall = time.perf_counter() - t0
            txt_low = res.content.lower()
            valid_html = ("<html" in txt_low or "<canvas" in txt_low) and "<script" in txt_low
            rec = summarize_batch(
                f"tetris-{temp_label}-#{r_idx}",
                1,
                [res],
                wall,
                extra=f"html_ok={valid_html}",
            )
            rec["html_ok"] = valid_html
            runs.append(rec)

        dec_tps_vals = [r["dec_tps"] for r in runs]
        e2e_tps_vals = [r["e2e_tps"] for r in runs]
        summary = {
            "temperature": temp,
            "runs": runs,
            "dec_tps_median": round(statistics.median(dec_tps_vals), 2),
            "dec_tps_mean": round(statistics.mean(dec_tps_vals), 2),
            "e2e_tps_median": round(statistics.median(e2e_tps_vals), 2),
            "all_html_ok": all(r["html_ok"] for r in runs),
        }
        print(
            f"  >> baseten {temp_label} summary: DEC median={summary['dec_tps_median']:.1f} tok/s "
            f"(mean={summary['dec_tps_mean']:.1f}, min={min(dec_tps_vals):.1f}, max={max(dec_tps_vals):.1f}) | "
            f"E2E median={summary['e2e_tps_median']:.1f} tok/s | html_ok={summary['all_html_ok']}",
            flush=True,
        )
        out[temp_label] = summary

    return out


# ---------------------------------------------------------------------------
# Suite 5: copy_draft (Lossless Predicted-Output File Rewrite k=15/31)
# ---------------------------------------------------------------------------


def build_rewrite_fixture() -> str:
    blocks = [
        "// File: crates/kv/src/ring_pool.rs\n"
        "use std::collections::VecDeque;\n\n"
        "pub const DEFAULT_PAGE_TOKENS: usize = 512;\n"
        "pub const MAX_RING_SLOTS: usize = 256;\n\n"
    ]
    for i in range(18):
        blocks.append(
            f"#[derive(Debug, Clone, PartialEq, Eq)]\n"
            f"pub struct PoolShard{i:02d} {{\n"
            f"    pub shard_id: usize,\n"
            f"    pub capacity: usize,\n"
            f"    pub allocated: usize,\n"
            f"    pub free_list: VecDeque<u32>,\n"
            f"}}\n\n"
            f"impl PoolShard{i:02d} {{\n"
            f"    pub fn new(capacity: usize) -> Self {{\n"
            f"        let mut free_list = VecDeque::with_capacity(capacity);\n"
            f"        for slot in 0..capacity {{\n"
            f"            free_list.push_back(slot as u32);\n"
            f"        }}\n"
            f"        Self {{ shard_id: {i}, capacity, allocated: 0, free_list }}\n"
            f"    }}\n\n"
            f"    pub fn acquire(&mut self) -> Option<u32> {{\n"
            f"        let id = self.free_list.pop_front()?;\n"
            f"        self.allocated += 1;\n"
            f"        Some(id)\n"
            f"    }}\n\n"
            f"    pub fn release(&mut self, id: u32) {{\n"
            f"        debug_assert!((id as usize) < self.capacity);\n"
            f"        self.allocated = self.allocated.saturating_sub(1);\n"
            f"        self.free_list.push_back(id);\n"
            f"    }}\n"
            f"}}\n\n"
        )
    return "".join(blocks)


async def run_suite_copy_draft(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: copy_draft (Lossless Predicted-Output File Rewrite k=15/31) ===", flush=True)
    src = build_rewrite_fixture()
    prompt = (
        f"[copy-draft-{tag}]\n"
        "Update the Rust file below by changing ONLY `DEFAULT_PAGE_TOKENS` from `512` to `1024` "
        "and `MAX_RING_SLOTS` from `256` to `512`. Output the ENTIRE updated file verbatim with no "
        "markdown fences and no omissions:\n\n"
        + src
    )
    t0 = time.perf_counter()
    res_base = await post_chat_sse(
        host, port, use_ssl, model, prompt, 3072, 0.0, 1.0, timeout,
        thinking_off=True, prediction=None,
    )
    rec_base = summarize_batch("copy-draft-baseline", 1, [res_base], time.perf_counter() - t0)

    t0 = time.perf_counter()
    res_pred = await post_chat_sse(
        host, port, use_ssl, model, prompt, 3072, 0.0, 1.0, timeout,
        thinking_off=True, prediction=src,
    )
    exact = res_base.content == res_pred.content
    rec_pred = summarize_batch(
        "copy-draft-prediction", 1, [res_pred], time.perf_counter() - t0,
        extra=f"bit_exact={exact}",
    )
    rec_pred["bit_exact"] = exact
    speedup = rec_pred["dec_tps"] / max(1e-6, rec_base["dec_tps"])
    print(
        f"  >> copy_draft speedup: {rec_base['dec_tps']:.1f} -> {rec_pred['dec_tps']:.1f} tok/s "
        f"({speedup:.2f}x) | bit_exact={exact}",
        flush=True,
    )
    return {"baseline": rec_base, "prediction": rec_pred, "speedup": round(speedup, 2), "bit_exact": exact}


# ---------------------------------------------------------------------------
# Suite 6: anthropic (/v1/messages + count_tokens + billing-header KvPark)
# ---------------------------------------------------------------------------


async def run_suite_anthropic(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    import urllib.request

    print("\n=== Suite: anthropic (/v1/messages + count_tokens + KvPark billing-header) ===", flush=True)
    scheme = "https" if use_ssl else "http"
    base = f"{scheme}://{host}:{port}"

    def post_json(path: str, payload: dict[str, Any]) -> tuple[int, str]:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8")

    sys_body = f"Session {tag}: " + " ".join(f"rule_{i}: keep diffs minimal and exact." for i in range(90))
    st_ct, ct_txt = post_json("/v1/messages/count_tokens", {
        "model": model,
        "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.1; cch=aaaa;"}, {"type": "text", "text": sys_body}],
        "messages": [{"role": "user", "content": "Reply with PONG."}],
    })
    ct_val = json.loads(ct_txt).get("input_tokens", 0)

    st1, t1_txt = post_json("/v1/messages", {
        "model": model,
        "max_tokens": 16,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.1; cch=1111;"}, {"type": "text", "text": sys_body}],
        "messages": [{"role": "user", "content": "Reply with ONLY PONG."}],
    })
    u1 = json.loads(t1_txt).get("usage", {})

    st2, t2_txt = post_json("/v1/messages", {
        "model": model,
        "max_tokens": 16,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.1; cch=9999;"}, {"type": "text", "text": sys_body}],
        "messages": [{"role": "user", "content": "Reply with ONLY PONG."}],
    })
    u2 = json.loads(t2_txt).get("usage", {})
    read_toks = int(u2.get("cache_read_input_tokens", 0))
    tot_toks = read_toks + int(u2.get("input_tokens", 0))
    hit_pct = 100.0 * read_toks / max(1, tot_toks)
    print(
        f"  anthropic count_tokens={ct_val} (HTTP {st_ct}) | turn1 HTTP {st1} in={u1.get('input_tokens')} | "
        f"turn2 (mutated billing header) HTTP {st2} cache_read={read_toks}/{tot_toks} ({hit_pct:.1f}%)",
        flush=True,
    )
    return {
        "count_tokens": ct_val,
        "turn1_usage": u1,
        "turn2_usage": u2,
        "cache_hit_pct": round(hit_pct, 2),
        "pass": st_ct == 200 and st1 == 200 and st2 == 200 and hit_pct >= 95.0,
    }


# ---------------------------------------------------------------------------
# Suite 7: loopy_parity (greedy B=8 & B=16 vs B=1 verbatim determinism)
# ---------------------------------------------------------------------------

LOOPY_PARITY_PROMPTS = [
    "Explain the difference between write-through and write-back CPU caches in exactly four numbered bullet points.",
    "Write a concise Rust function `fn binary_search_first_ge(xs: &[i32], target: i32) -> usize` with doc comment and complexity note.",
    "Compute (37 * 43) + (19 * 29) - 114 step by step and end with `FINAL: <number>`.",
    "Return a JSON object with keys `protocol`, `transport`, `port`, and `features` (array of 3 strings) describing HTTP/3.",
]


def first_diff_snippet(expected: str, actual: str) -> str:
    n = min(len(expected), len(actual))
    diff_at = n
    for idx in range(n):
        if expected[idx] != actual[idx]:
            diff_at = idx
            break
    lo = max(0, diff_at - 24)
    exp_slice = expected[lo : diff_at + 40]
    act_slice = actual[lo : diff_at + 40]
    return f"diff@{diff_at} (len {len(expected)} vs {len(actual)}): exp={exp_slice!r} got={act_slice!r}"


async def run_suite_loopy_parity(
    host: str, port: int, use_ssl: bool, model: str, timeout: float, tag: str
) -> dict[str, Any]:
    print("\n=== Suite: loopy_parity (greedy B=8 & B=16 vs B=1 exact determinism) ===", flush=True)
    max_tokens = 128
    # Keep prompts identical across B=1, B=8, B=16 (tagged once per suite run).
    prompts = [f"[loopy-{tag}-p{i}] {p}" for i, p in enumerate(LOOPY_PARITY_PROMPTS)]

    # 1. Golden B=1 single-stream greedy baselines (run strictly sequentially).
    baselines: list[StreamResult] = []
    t0_base = time.perf_counter()
    for p in prompts:
        res = await post_chat_sse(host, port, use_ssl, model, p, max_tokens, 0.0, 1.0, timeout)
        baselines.append(res)
    base_wall = time.perf_counter() - t0_base
    summarize_batch("loopy-B1-baseline", 1, baselines, base_wall)

    total_matched = 0
    total_checked = 0
    batch_reports: dict[str, Any] = {}

    # 2. Batched B=8 and B=16 concurrent greedy comparisons against B=1 baselines.
    for b_size in (8, 16):
        batch_prompts = [prompts[i % len(prompts)] for i in range(b_size)]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                post_chat_sse(host, port, use_ssl, model, p, max_tokens, 0.0, 1.0, timeout)
                for p in batch_prompts
            ]
        )
        wall = time.perf_counter() - t0
        matched = 0
        mismatches: list[dict[str, Any]] = []
        for i, res in enumerate(results):
            p_idx = i % len(prompts)
            exp = baselines[p_idx].full_text
            got = res.full_text
            if got == exp:
                matched += 1
            else:
                mismatches.append(
                    {
                        "slot": i,
                        "prompt_idx": p_idx,
                        "detail": first_diff_snippet(exp, got),
                    }
                )
        total_matched += matched
        total_checked += b_size
        rec = summarize_batch(
            f"loopy-B{b_size}-vs-B1",
            b_size,
            results,
            wall,
            extra=f"parity={matched}/{b_size}",
        )
        rec["matched"] = matched
        rec["total"] = b_size
        rec["mismatches"] = mismatches[:4]
        for mm in mismatches[:4]:
            print(
                f"    [MISMATCH] B={b_size} slot={mm['slot']} prompt={mm['prompt_idx']}: {mm['detail']}",
                flush=True,
            )
        batch_reports[f"B{b_size}"] = rec

    print(
        f"  >> loopy_parity OVERALL: {total_matched}/{total_checked} exact verbatim matches "
        f"({'PASS' if total_matched == total_checked else 'MISMATCH'})",
        flush=True,
    )
    return {
        "matched": total_matched,
        "total": total_checked,
        "pass": total_matched == total_checked,
        "batches": batch_reports,
    }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(args.url)
    use_ssl = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if use_ssl else 80)

    requested = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in requested if s not in ALL_SUITES]
    if unknown:
        raise SystemExit(f"Unknown suite(s): {', '.join(unknown)}. Valid: {', '.join(ALL_SUITES)}")

    tag = args.run_tag or str(int(time.time()))
    print(
        f"sage-infer Peer Benchmark Suite | url={args.url} | model={args.model} | "
        f"suites={','.join(requested)} | tag={tag}",
        flush=True,
    )

    report: dict[str, Any] = {
        "url": args.url,
        "model": args.model,
        "tag": tag,
        "suites": {},
    }
    runners = {
        "samuel": run_suite_samuel,
        "kvpark30k": run_suite_kvpark30k,
        "miaai": run_suite_miaai,
        "baseten": run_suite_baseten,
        "copy_draft": run_suite_copy_draft,
        "anthropic": run_suite_anthropic,
        "loopy_parity": run_suite_loopy_parity,
    }
    for name in requested:
        report["suites"][name] = await runners[name](
            host, port, use_ssl, args.model, args.timeout, tag
        )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nSaved JSON report to {args.json_out}", flush=True)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Unified peer benchmark & greedy parity suite for sage-infer"
    )
    ap.add_argument("--url", default=DEFAULT_URL, help=f"Server base URL (default: {DEFAULT_URL})")
    ap.add_argument(
        "--suites",
        default=",".join(ALL_SUITES),
        help=f"Comma-separated suites to run (default: {','.join(ALL_SUITES)})",
    )
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Served model name (default: {DEFAULT_MODEL})",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request timeout in seconds (default: 600.0)",
    )
    ap.add_argument(
        "--run-tag",
        default="",
        help="Optional unique tag for prompt cache isolation (default: unix timestamp)",
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="Optional path to write full JSON results",
    )
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_all(args))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
