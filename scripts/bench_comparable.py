#!/usr/bin/env python3
"""
Leaderboard-comparable benchmark harness for sage-infer (DeepSeek-V4.1-Flash-1214).

Measures and records raw JSON, exact commands, git commit, GPU clocks/power/VRAM,
and Prometheus DSpark acceptance deltas under bench/comparable/<date>/.
Measure-only: never submits to any external leaderboard.
"""

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def get_gpu_telemetry() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,power.limit,power.draw,clocks.max.gr,clocks.max.mem,clocks.gr,clocks.mem,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 12:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "driver": parts[2],
                        "power_limit_w": float(parts[3]),
                        "power_draw_w": float(parts[4]),
                        "max_gr_mhz": float(parts[5]),
                        "max_mem_mhz": float(parts[6]),
                        "cur_gr_mhz": float(parts[7]),
                        "cur_mem_mhz": float(parts[8]),
                        "vram_used_mib": float(parts[9]),
                        "vram_total_mib": float(parts[10]),
                        "temp_c": float(parts[11]),
                    }
                )
        return gpus
    except Exception as e:
        return [{"error": str(e)}]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=5
        ).strip()
    except Exception:
        return "unknown"


def scrape_metrics(base_url: str) -> dict[str, float]:
    res: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as r:
            for line in r.read().decode("utf-8", "ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        res[parts[0]] = float(parts[-1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return res


def parse_journal_dspark_since(since_epoch: float) -> dict[str, Any]:
    """Extract DSpark step/accepted stats from sage-infer journalctl since timestamp."""
    try:
        since_str = f"@{int(since_epoch)}"
        out = subprocess.check_output(
            [
                "journalctl",
                "-u",
                "sage-infer",
                "--since",
                since_str,
                "--no-pager",
            ],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        steps = 0
        accepted = 0
        reqs_with_dspark = 0
        reqs_total = 0
        for line in out.splitlines():
            if "request completed" in line:
                reqs_total += 1
            if "DSpark-5 speculative decode stats" in line:
                reqs_with_dspark += 1
                for tok in line.split():
                    if tok.startswith("dspark_steps="):
                        steps += int(tok.split("=", 1)[1])
                    elif tok.startswith("dspark_accepted="):
                        accepted += int(tok.split("=", 1)[1])
        avg_tok_step = ((steps + accepted) / steps) if steps > 0 else 0.0
        acc_rate_k5 = (accepted / (steps * 5.0)) if steps > 0 else 0.0
        return {
            "dspark_reqs": reqs_with_dspark,
            "completed_reqs": reqs_total,
            "dspark_steps": steps,
            "dspark_accepted": accepted,
            "avg_tok_per_step": round(avg_tok_step, 3),
            "accept_rate_vs_k5": round(acc_rate_k5, 4),
        }
    except Exception as e:
        return {"error": str(e)}


def build_prompt_approx_tokens(target_tokens: int, unique_tag: str, kind: str = "code") -> str:
    """Build a deterministic prompt calibrated to ~target_tokens (~4 chars/tok for prose/code)."""
    if target_tokens <= 32:
        return f"[{unique_tag}] Write a detailed technical guide on lock-free concurrent ring buffers in Rust with complete code."
    if kind == "code":
        unit = (
            "fn process_frame_{n}(buf: &mut [u64], mask: u64, seq: usize) -> u64 {\n"
            "    let mut acc = seq as u64 ^ mask;\n"
            "    for (i, slot) in buf.iter_mut().enumerate() {\n"
            "        acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i as u64);\n"
            "        *slot ^= acc.rotate_left((i & 31) as u32);\n"
            "    }\n"
            "    acc\n"
            "}\n"
        )
        # ~116 tokens per unit (calibrated on DeepSeek-V4.1 tokenizer: 107 units -> 12,476 tok)
        n_units = max(1, int((target_tokens - 64) / 116))
        body = "".join(unit.replace("{n}", f"{unique_tag}_{i}") for i in range(n_units))
        return (
            f"// Context tag: {unique_tag}\n"
            f"{body}\n"
            f"// Task ({unique_tag}): Refactor the pipeline above into a lock-free multi-producer Rust module "
            f"with unit tests, invariants, and benchmark harness. Write thorough, complete code.\n"
        )
    else:
        unit = (
            "Section {n}: Distributed systems must balance throughput, tail latency, memory bandwidth, "
            "and cache locality across heterogeneous PCIe topologies while preserving exact numerical "
            "determinism and verifiable fault recovery across long-running interactive sessions.\n"
        )
        # ~40 tokens per unit
        n_units = max(1, int((target_tokens - 40) / 40))
        body = "".join(unit.replace("{n}", f"{unique_tag}_{i}") for i in range(n_units))
        return (
            f"Document {unique_tag}:\n{body}\n"
            f"Summarize the key architectural trade-offs above and propose a concrete engineering plan "
            f"with detailed examples and performance analysis."
        )


def build_shared_prefix(target_tokens: int, shared_tag: str) -> str:
    unit = (
        "module_{n}: pub struct WorkerRing_{n} {{ head: usize, tail: usize, cap: usize, epoch: u64 }}\n"
        "impl WorkerRing_{n} {{ pub fn push(&mut self, v: u64) -> bool {{ self.head = self.head.wrapping_add(1); v > 0 }} }}\n"
    )
    # ~68 tokens per unit (calibrated on DeepSeek-V4.1 tokenizer)
    n_units = max(1, int((target_tokens - 48) / 68))
    return (
        f"// Shared repository snapshot {shared_tag}\n"
        + "".join(unit.replace("{n}", str(i)) for i in range(n_units))
    )


async def stream_chat_request(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    thinking_disabled: bool,
    timeout_s: float,
    reasoning_effort: str | None = None,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_disabled:
        payload["thinking"] = {"type": "disabled"}
    elif reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if ignore_eos:
        payload["ignore_eos"] = True

    body = json.dumps(payload).encode("utf-8")
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii") + body

    ttft_t: float | None = None
    last_t: float | None = None
    itls_ms: list[float] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    chunks = 0
    finish_reason = None
    status_code = 0

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=4 * 1024 * 1024), timeout=30.0
        )
        writer.write(req_bytes)
        await asyncio.wait_for(writer.drain(), timeout=30.0)

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            writer.close()
            return {"ok": False, "error": "empty_status", "elapsed_s": time.perf_counter() - t0}
        sp = status_line.decode("utf-8", "ignore").split()
        status_code = int(sp[1]) if len(sp) >= 2 and sp[1].isdigit() else 0

        # Read headers
        while True:
            h = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not h or h == b"\r\n":
                break

        if status_code != 200:
            err_body = await asyncio.wait_for(reader.read(512), timeout=10.0)
            writer.close()
            return {
                "ok": False,
                "error": f"http_{status_code}:{err_body.decode('utf-8','ignore')[:160]}",
                "elapsed_s": time.perf_counter() - t0,
            }

        while True:
            rem = timeout_s - (time.perf_counter() - t0)
            if rem <= 0:
                writer.close()
                return {"ok": False, "error": "timeout", "elapsed_s": time.perf_counter() - t0}
            line = await asyncio.wait_for(reader.readline(), timeout=rem)
            if not line:
                break
            s = line.decode("utf-8", "ignore").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].strip()
            if d == "[DONE]":
                break
            try:
                ev = json.loads(d)
            except Exception:
                continue
            usage = ev.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                ptd = usage.get("prompt_tokens_details") or {}
                if isinstance(ptd, dict):
                    cached_tokens = int(ptd.get("cached_tokens") or cached_tokens)
            ch = ev.get("choices") or []
            if ch:
                c0 = ch[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    chunks += 1
                    if ttft_t is None:
                        ttft_t = now
                    elif last_t is not None:
                        itls_ms.append((now - last_t) * 1e3)
                    last_t = now

        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        t_end = time.perf_counter()
        ttft_s = (ttft_t - t0) if ttft_t is not None else (t_end - t0)
        gen_s = max(1e-6, (last_t - ttft_t) if (ttft_t is not None and last_t is not None and last_t > ttft_t) else (t_end - t0))
        if completion_tokens == 0:
            completion_tokens = chunks
        return {
            "ok": True,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "chunks": chunks,
            "ttft_s": ttft_s,
            "gen_s": gen_s,
            "elapsed_s": t_end - t0,
            "t_first": ttft_t or t_end,
            "t_end": t_end,
            "itls_ms": itls_ms,
            "finish_reason": finish_reason,
        }
    except asyncio.TimeoutError:
        return {"ok": False, "error": "timeout", "elapsed_s": time.perf_counter() - t0}
    except Exception as e:
        return {"ok": False, "error": str(e)[:160], "elapsed_s": time.perf_counter() - t0}


async def run_concurrency_cell(
    host: str,
    port: int,
    base_url: str,
    model: str,
    label: str,
    concurrency: int,
    prompts: list[str],
    max_tokens: int,
    temperature: float,
    top_p: float,
    thinking_disabled: bool,
    timeout_s: float,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    gpu_before = get_gpu_telemetry()
    t_epoch0 = time.time()
    t0 = time.perf_counter()

    async def one(p: str) -> dict[str, Any]:
        async with sem:
            return await stream_chat_request(
                host=host,
                port=port,
                model=model,
                prompt=p,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                thinking_disabled=thinking_disabled,
                timeout_s=timeout_s,
                ignore_eos=ignore_eos,
            )

    results = await asyncio.gather(*[one(p) for p in prompts])
    wall_s = time.perf_counter() - t0
    gpu_after = get_gpu_telemetry()
    dspark = parse_journal_dspark_since(t_epoch0)

    ok_res = [r for r in results if r.get("ok")]
    err_res = [r for r in results if not r.get("ok")]
    timeouts = sum(1 for r in err_res if r.get("error") == "timeout")

    tot_in = sum(r["prompt_tokens"] for r in ok_res)
    tot_cached = sum(r["cached_tokens"] for r in ok_res)
    tot_out = sum(r["completion_tokens"] for r in ok_res)

    ttfts_ms = sorted(r["ttft_s"] * 1e3 for r in ok_res)
    per_user_tps = sorted(
        r["completion_tokens"] / max(1e-6, r["gen_s"]) for r in ok_res if r["completion_tokens"] > 0
    )
    # Effective per-token ITL: (gen_s / max(1, completion_tokens - 1)) * 1000 AND raw SSE delta ITLs
    eff_itls_ms = sorted(
        (r["gen_s"] / max(1, r["completion_tokens"] - 1)) * 1e3
        for r in ok_res
        if r["completion_tokens"] > 1
    )
    raw_itls_ms: list[float] = []
    for r in ok_res:
        raw_itls_ms.extend(r["itls_ms"])
    raw_itls_ms.sort()

    first_tok_min = min((r["t_first"] for r in ok_res), default=t0)
    last_tok_max = max((r["t_end"] for r in ok_res), default=t0 + wall_s)
    dec_window_s = max(1e-6, last_tok_max - first_tok_min)

    e2e_tps = tot_out / max(1e-6, wall_s)
    dec_tps = tot_out / dec_window_s
    total_tps = (tot_in + tot_out) / max(1e-6, wall_s)

    cell = {
        "label": label,
        "concurrency": concurrency,
        "num_requests": len(prompts),
        "ok_requests": len(ok_res),
        "errors": len(err_res),
        "timeouts": timeouts,
        "sample_errors": [r.get("error") for r in err_res[:3]],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "thinking_disabled": thinking_disabled,
        "wall_s": round(wall_s, 3),
        "decode_window_s": round(dec_window_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / max(1, tot_in), 2),
        "total_output_tokens": tot_out,
        "mean_prompt_tokens": round(tot_in / max(1, len(ok_res)), 1),
        "mean_output_tokens": round(tot_out / max(1, len(ok_res)), 1),
        "e2e_tok_s": round(e2e_tps, 2),
        "decode_tok_s": round(dec_tps, 2),
        "per_user_tok_s_p50": round(percentile(per_user_tps, 50), 2),
        "per_user_tok_s_mean": round(statistics.mean(per_user_tps), 2) if per_user_tps else 0.0,
        "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2),
        "itl_p50_ms": round(percentile(eff_itls_ms, 50), 3),
        "itl_p95_ms": round(percentile(eff_itls_ms, 95), 3),
        "sse_chunk_itl_p50_ms": round(percentile(raw_itls_ms, 50), 3),
        "sse_chunk_itl_p95_ms": round(percentile(raw_itls_ms, 95), 3),
        "total_tok_s": round(total_tps, 2),
        "dspark": dspark,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
    }
    print(
        f"[{label:24s}] C={concurrency:4d} ok={len(ok_res):4d}/{len(prompts):4d} err={len(err_res):2d} | "
        f"in={cell['mean_prompt_tokens']:7.0f} (hit={cell['cache_hit_pct']:5.1f}%) out={cell['mean_output_tokens']:6.0f} | "
        f"E2E={cell['e2e_tok_s']:8.1f} DEC={cell['decode_tok_s']:8.1f} user={cell['per_user_tok_s_p50']:6.1f} tot={cell['total_tok_s']:8.1f} tok/s | "
        f"TTFT p50/p95={cell['ttft_p50_ms']:7.1f}/{cell['ttft_p95_ms']:7.1f}ms ITL p50/p95={cell['itl_p50_ms']:5.2f}/{cell['itl_p95_ms']:5.2f}ms | "
        f"DSpark tok/step={dspark.get('avg_tok_per_step', 0):.2f} wall={wall_s:6.2f}s",
        flush=True,
    )
    return cell


async def run_rtx6kpro_window(
    host: str,
    port: int,
    model: str,
    concurrency: int,
    duration_s: float,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    """Run one sustained decode window of duration_s seconds matching karmic-kraken-serving.md."""
    stop_at = time.perf_counter() + duration_s
    t_epoch0 = time.time()
    t_start = time.perf_counter()
    prompt_base = (
        "Write an exhaustive, deeply technical essay covering the design and implementation of "
        "modern GPU memory hierarchies, asynchronous collective communication over PCIe Gen 5, "
        "and sparse Mixture-of-Experts serving engines. Include complete Rust and CUDA examples."
    )

    tokens_in_window = 0
    reqs_done = 0
    errors = 0
    ttfts_ms: list[float] = []
    itls_ms: list[float] = []

    async def worker(wid: int) -> None:
        nonlocal tokens_in_window, reqs_done, errors
        req_n = 0
        while time.perf_counter() < stop_at:
            req_n += 1
            rem = max(2.0, stop_at - time.perf_counter())
            p = f"[win-{int(t_start)}-{wid}-{req_n}] {prompt_base}"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 8192,
                "temperature": temperature,
                "top_p": top_p,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            body = json.dumps(payload).encode("utf-8")
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Connection: close\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii") + body
            t0 = time.perf_counter()
            ttft_t = None
            last_t = None
            chunk_cnt = 0
            usage_out = 0
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port, limit=2 * 1024 * 1024), timeout=15.0
                )
                writer.write(req_bytes)
                await asyncio.wait_for(writer.drain(), timeout=15.0)
                st = await asyncio.wait_for(reader.readline(), timeout=15.0)
                while True:
                    h = await asyncio.wait_for(reader.readline(), timeout=15.0)
                    if not h or h == b"\r\n":
                        break
                if b"200" not in st:
                    errors += 1
                    writer.close()
                    continue
                while time.perf_counter() < stop_at:
                    rrem = max(0.05, stop_at - time.perf_counter())
                    try:
                        line = await asyncio.wait_for(reader.readline(), timeout=rrem)
                    except asyncio.TimeoutError:
                        break
                    if not line:
                        break
                    s = line.decode("utf-8", "ignore").strip()
                    if not s.startswith("data:"):
                        continue
                    d = s[5:].strip()
                    if d == "[DONE]":
                        break
                    try:
                        ev = json.loads(d)
                    except Exception:
                        continue
                    if ev.get("usage") and ev["usage"].get("completion_tokens"):
                        usage_out = int(ev["usage"]["completion_tokens"])
                    ch = ev.get("choices") or []
                    if ch:
                        delta = ch[0].get("delta") or {}
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if piece:
                            now = time.perf_counter()
                            chunk_cnt += 1
                            if ttft_t is None:
                                ttft_t = now
                                ttfts_ms.append((now - t0) * 1e3)
                            elif last_t is not None:
                                itls_ms.append((now - last_t) * 1e3)
                            last_t = now
                writer.close()
                # Count exact usage_out if request finished cleanly, else estimate from SSE chunks (1 tok/chunk when uncoalesced, or usage)
                # Note: ds-server coalesces up to 64 tokens per SSE frame under load, so prefer exact completion_tokens or non-coalesced single-stream count!
                tokens_in_window += usage_out if usage_out > 0 else chunk_cnt
                reqs_done += 1
            except Exception:
                errors += 1

    await asyncio.gather(*[worker(i) for i in range(concurrency)])
    elapsed = time.perf_counter() - t_start
    dspark = parse_journal_dspark_since(t_epoch0)
    ttfts_ms.sort()
    itls_ms.sort()
    return {
        "concurrency": concurrency,
        "duration_s": round(elapsed, 2),
        "tokens": tokens_in_window,
        "tok_s": round(tokens_in_window / max(1e-6, elapsed), 2),
        "per_user_tok_s": round((tokens_in_window / max(1e-6, elapsed)) / concurrency, 2),
        "reqs_done": reqs_done,
        "errors": errors,
        "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2),
        "itl_p50_ms": round(percentile(itls_ms, 50), 2),
        "itl_p95_ms": round(percentile(itls_ms, 95), 2),
        "dspark": dspark,
    }


async def run_rtx6kpro_suite(host: str, port: int, base_url: str, model: str, tag: str) -> dict[str, Any]:
    """Match karmic-kraken-serving.md + R38: temp=1.0, top_p=0.95, 5x30s windows (C=1, C=8) + Sieve 5x + 32K cold prefill."""
    out: dict[str, Any] = {"suite": "rtx6kpro", "temperature": 1.0, "top_p": 0.95}
    print("\n=== Suite: rtx6kpro (temp=1.0, top_p=0.95, 5x30s C=1/C=8 + R38 Sieve 5x + 32K prefill) ===", flush=True)

    # Note: because ds-server coalesces SSE chunks on mid-stream disconnect, use finite max_tokens=2048
    # inside the 30s window loop so every completed request reports exact `usage.completion_tokens`!
    # Wait: even better, for accurate 30s window measurement, run continuous requests with max_tokens=2048
    # (takes ~7-8s at C=1, ~15s at C=8 -> completes inside 30s with exact usage.completion_tokens!).
    for c in (1, 8):
        # 1 warmup
        _ = await run_concurrency_cell(
            host, port, base_url, model, f"rtx6k-warm-c{c}", c,
            [f"[warm-{tag}-{c}-{i}] Explain PCIe Gen 5 P2P collectives in detail." for i in range(c)],
            max_tokens=512, temperature=1.0, top_p=0.95, thinking_disabled=False, timeout_s=120.0,
        )
        windows = []
        for w in range(5):
            # Target ~30s window: C=1 @ ~250 tok/s -> 6,000 tok (~24-30s); C=8 @ ~100 tok/s/user -> 2,500 tok (~25-30s)
            mtok = 6144 if c == 1 else 2560
            prompts = [
                f"[rtx6k-{tag}-c{c}-w{w}-{i}] Write a comprehensive technical reference on Rust systems programming, "
                f"async runtimes, lock-free queues, and GPU kernel scheduling with complete code examples."
                for i in range(c)
            ]
            cell = await run_concurrency_cell(
                host, port, base_url, model, f"rtx6k-c{c}-w{w+1}", c, prompts,
                max_tokens=mtok, temperature=1.0, top_p=0.95, thinking_disabled=False, timeout_s=180.0,
            )
            windows.append(cell)
        decs = sorted(x["decode_tok_s"] for x in windows)
        e2es = sorted(x["e2e_tok_s"] for x in windows)
        out[f"c{c}_windows"] = windows
        out[f"c{c}_median_decode_tok_s"] = round(percentile(decs, 50), 2)
        out[f"c{c}_median_e2e_tok_s"] = round(percentile(e2es, 50), 2)
        print(f"  >> rtx6kpro C={c} median over 5 windows: DEC={out[f'c{c}_median_decode_tok_s']} E2E={out[f'c{c}_median_e2e_tok_s']} tok/s", flush=True)

    # R38 Sieve of Eratosthenes 1 warmup + 5 measured runs (temp=1.0, top_p=0.95, max_tokens=2000, reasoning_effort=high)
    sieve_prompt = "Write a Python script that implements the Sieve of Eratosthenes."
    sieve_runs = []
    for r_idx in range(6):
        res = await stream_chat_request(
            host, port, model, f"{sieve_prompt}" if r_idx > 0 else f"{sieve_prompt} (warmup)",
            max_tokens=2000, temperature=1.0, top_p=0.95, thinking_disabled=False,
            timeout_s=120.0, reasoning_effort="high",
        )
        if r_idx > 0 and res.get("ok"):
            gen_tps = res["completion_tokens"] / max(1e-6, res["gen_s"])
            sieve_runs.append({
                "run": r_idx,
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": round(res["ttft_s"] * 1e3, 2),
                "gen_s": round(res["gen_s"], 3),
                "generation_tok_s": round(gen_tps, 2),
                "e2e_tok_s": round(res["completion_tokens"] / max(1e-6, res["elapsed_s"]), 2),
            })
    sieve_tps = sorted(x["generation_tok_s"] for x in sieve_runs)
    out["sieve_5x"] = sieve_runs
    out["sieve_median_tok_s"] = round(percentile(sieve_tps, 50), 2) if sieve_tps else 0.0
    print(f"  >> rtx6kpro R38 Sieve 5x median: {out['sieve_median_tok_s']} tok/s (runs={[x['generation_tok_s'] for x in sieve_runs]})", flush=True)

    # 32K cold prefill (3 unique uncached requests, median prompt_tokens / ttft)
    pf32_runs = []
    for k in range(3):
        p32 = build_prompt_approx_tokens(32768, f"pf32_{tag}_{k}", kind="prose")
        res = await stream_chat_request(
            host, port, model, p32, max_tokens=16, temperature=1.0, top_p=0.95,
            thinking_disabled=True, timeout_s=120.0,
        )
        if res.get("ok"):
            pf32_runs.append({
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "ttft_ms": round(res["ttft_s"] * 1e3, 2),
                "prefill_tok_s": round(res["prompt_tokens"] / max(1e-6, res["ttft_s"]), 1),
            })
    pf_vals = sorted(x["prefill_tok_s"] for x in pf32_runs)
    out["prefill_32k_cold"] = pf32_runs
    out["prefill_32k_cold_median_tok_s"] = round(percentile(pf_vals, 50), 1) if pf_vals else 0.0
    print(f"  >> rtx6kpro 32K cold prefill median: {out['prefill_32k_cold_median_tok_s']} tok/s", flush=True)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8020")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--suite", required=True, help="Comma-separated: vokbench,modelperf,rtx6kpro,longctx")
    ap.add_argument("--concs", default="1,8,16,32,64,128,256,512,1024,4096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode (default disabled for fixed output length)")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args()

    url = args.url.rstrip("/")
    hp = url.split("://", 1)[-1].split("/", 1)[0]
    host, port_s = hp.split(":")
    port = int(port_s)
    concs = [int(x) for x in args.concs.split(",") if x.strip()]
    suites = [x.strip() for x in args.suite.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = str(int(time.time()))

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "git_commit": args.git_commit or get_git_commit(),
        "url": url,
        "model": args.model,
        "gpu_initial": get_gpu_telemetry(),
    }

    for suite in suites:
        suite_data: dict[str, Any] = {"meta": meta, "suite": suite, "cells": []}
        if suite == "vokbench":
            top_p = 0.95 if args.top_p is None else args.top_p
            print(f"\n=== Suite: vokbench (8192 in / 1280 out, temp={args.temp}, top_p={top_p}) ===", flush=True)
            for c in concs:
                # For C>=1024 on 8k prompts, respect KV capacity (~7.16M tokens -> 8k * 1024 = 8.4M exceeds 7.16M if all uncached!).
                # Run faithfully and record exact ok/error/timeout counts as required!
                prompts = [build_prompt_approx_tokens(8192, f"vb_{tag}_c{c}_{i}", kind="code") for i in range(c)]
                cell = await run_concurrency_cell(
                    host, port, url, args.model, f"vokbench-c{c}", c, prompts,
                    max_tokens=1280, temperature=args.temp, top_p=top_p,
                    thinking_disabled=not args.thinking, timeout_s=args.timeout, ignore_eos=True,
                )
                suite_data["cells"].append(cell)
        elif suite == "modelperf":
            top_p = 1.0 if args.top_p is None else args.top_p
            print(f"\n=== Suite: modelperf (1024 in / 1024 out, temp={args.temp}, top_p={top_p}) ===", flush=True)
            for c in concs:
                prompts = [build_prompt_approx_tokens(1024, f"mp_{tag}_c{c}_{i}", kind="prose") for i in range(c)]
                cell = await run_concurrency_cell(
                    host, port, url, args.model, f"modelperf-c{c}", c, prompts,
                    max_tokens=1024, temperature=args.temp, top_p=top_p,
                    thinking_disabled=not args.thinking, timeout_s=args.timeout, ignore_eos=True,
                )
                suite_data["cells"].append(cell)
        elif suite == "rtx6kpro":
            suite_data = {"meta": meta, **(await run_rtx6kpro_suite(host, port, url, args.model, tag))}
        elif suite == "longctx":
            top_p = 1.0 if args.top_p is None else args.top_p
            lc_concs = [c for c in concs if c in (1, 16, 128)] or [1, 16, 128]
            print(f"\n=== Suite: longctx (32K & 128K in / 1024 out, temp={args.temp}, top_p={top_p}, cold & warm) ===", flush=True)
            for ctx_len in (32768, 131072):
                ctx_k = ctx_len // 1024
                # 1. COLD (unique uncached prompt per request)
                for c in lc_concs:
                    if ctx_len * c > 7_000_000:
                        # 128 * 128K = 16.7M uncached tokens exceeds 7.16M GPU KV capacity!
                        # Still test honestly or record capacity limit cleanly.
                        pass
                    prompts = [build_prompt_approx_tokens(ctx_len, f"lc_cold_{ctx_k}k_{tag}_c{c}_{i}", kind="code") for i in range(c)]
                    cell = await run_concurrency_cell(
                        host, port, url, args.model, f"longctx-{ctx_k}k-cold-c{c}", c, prompts,
                        max_tokens=1024, temperature=args.temp, top_p=top_p,
                        thinking_disabled=not args.thinking, timeout_s=args.timeout, ignore_eos=True,
                    )
                    suite_data["cells"].append(cell)
                # 2. WARM (seed shared prefix ONCE, then hit warm KvPark at C=1, 16, 128!)
                shared_tag = f"lc_warm_{ctx_k}k_{tag}"
                shared_prefix = build_shared_prefix(ctx_len - 48, shared_tag)
                _ = await run_concurrency_cell(
                    host, port, url, args.model, f"longctx-{ctx_k}k-seed", 1,
                    [f"{shared_prefix}\n// Seed query {shared_tag}: reply READY."],
                    max_tokens=16, temperature=0.0, top_p=1.0,
                    thinking_disabled=True, timeout_s=args.timeout,
                )
                for c in lc_concs:
                    prompts = [
                        f"{shared_prefix}\n// Warm agent query #{i} ({shared_tag}): refactor module_{i % 64} with tests."
                        for i in range(c)
                    ]
                    cell = await run_concurrency_cell(
                        host, port, url, args.model, f"longctx-{ctx_k}k-warm-c{c}", c, prompts,
                        max_tokens=1024, temperature=args.temp, top_p=top_p,
                        thinking_disabled=not args.thinking, timeout_s=args.timeout, ignore_eos=True,
                    )
                    suite_data["cells"].append(cell)
        else:
            raise SystemExit(f"Unknown suite: {suite}")

        out_name = args.out_name or f"{suite}_t{args.temp:.1f}.json"
        out_path = out_dir / out_name
        out_path.write_text(json.dumps(suite_data, indent=2))
        print(f"Saved raw results -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
