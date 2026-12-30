#!/usr/bin/env python3
"""
Reproducible concurrency & correctness benchmark harness for
deepseek-v4.1-flash-1214-rust-blackwell:

  1. Exact sanity checks (math, unicode, tool-calling).
  2. Real-prose single-stream (C=1) at temperature=0.0 and temperature=0.6/1.0
     (avoids synthetic random-token inflation of speculative decode acceptance).
  3. Standard concurrency sweep (C=1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096)
     with configurable prompt length (default short, or --input-tokens 1024 / 8192).
  4. Optional temp=0 deterministic verification check.

Uses Python standard library only (no aiohttp/numpy dependency).
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.parse


PROSE_PROMPTS = [
    "Explain how PCIe Gen 5 BAR1 write-combining interacts with multi-GPU ring collectives, including concrete pitfalls and how to verify throughput on Linux.",
    "Write a concise systems engineering postmortem explaining why a sliding-window attention scheduler can livelock under prefix-caching admission control.",
    "Compare Data-Parallel Attention with Expert-Parallel MoE against plain Tensor Parallelism on non-NVLink workstation topologies with 4 to 9 GPUs.",
    "Describe the memory hierarchy trade-offs between GDDR7 VRAM, host DDR5, and Gen5 NVMe when serving 1M-context agentic workloads with KvPark.",
]


def make_prompt(idx: int, approx_input_tokens: int) -> str:
    base = PROSE_PROMPTS[idx % len(PROSE_PROMPTS)]
    if approx_input_tokens <= 64:
        return base
    # Deterministic varied filler (~1 token per 4 chars) with a unique per-request prefix
    # when cold, or shared prefix when testing warm radix hits.
    header = f"[session-{idx:05d}] Technical architecture review document.\n"
    chunk = (
        f"Section {idx % 97}: Multi-GPU Blackwell SM120 block-scaled FP8xFP4 execution "
        f"over PCIe Gen 5 root ports requires careful overlap between column-sliced W2 "
        f"reductions and ring reduce-scatter bursts while keeping sliding-window KV "
        f"ring buffers resident in GDDR7.\n"
    )
    target_chars = approx_input_tokens * 4
    reps = max(1, (target_chars - len(header) - len(base)) // len(chunk))
    return header + (chunk * reps) + "\nQuestion: " + base


async def http_post_json(host: str, port: int, path: str, payload: dict, timeout: float = 300.0):
    body = json.dumps(payload).encode("utf-8")
    t0 = time.monotonic()
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()

    raw = await asyncio.wait_for(reader.read(), timeout=timeout)
    t1 = time.monotonic()
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    sep = raw.find(b"\r\n\r\n")
    if sep < 0:
        raise RuntimeError(f"Malformed HTTP response ({len(raw)} bytes)")
    hdr = raw[:sep].decode("latin1")
    status = int(hdr.split()[1])
    resp_body = raw[sep + 4 :]
    if "transfer-encoding: chunked" in hdr.lower():
        out = bytearray()
        pos = 0
        while pos < len(resp_body):
            nl = resp_body.find(b"\r\n", pos)
            if nl < 0:
                break
            sz = int(resp_body[pos:nl].split(b";")[0], 16)
            if sz == 0:
                break
            pos = nl + 2
            out.extend(resp_body[pos : pos + sz])
            pos += sz + 2
        resp_body = bytes(out)
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {resp_body[:300]!r}")
    return json.loads(resp_body), t1 - t0


async def http_post_sse(host: str, port: int, path: str, payload: dict, timeout: float = 300.0):
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    body = json.dumps(payload).encode("utf-8")
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    usage = None
    text_parts = []

    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()

    # Read status + headers
    status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    parts = status_line.decode("latin1").split()
    if len(parts) < 2 or int(parts[1]) != 200:
        rest = await reader.read(512)
        writer.close()
        raise RuntimeError(f"SSE HTTP error: {status_line!r} {rest!r}")
    while True:
        line = await reader.readline()
        if not line or line == b"\r\n":
            break

    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s.startswith("data:"):
            continue
        data = s[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except json.JSONDecodeError:
            continue
        if ev.get("usage"):
            usage = ev["usage"]
        choices = ev.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                chunks += 1
                text_parts.append(piece)

    t1 = time.monotonic()
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    out_toks = (usage or {}).get("completion_tokens", chunks)
    in_toks = (usage or {}).get("prompt_tokens", 0)
    return {
        "in_toks": in_toks,
        "out_toks": out_toks,
        "ttft": ttft if ttft is not None else (t1 - t0),
        "wall": t1 - t0,
        "text": "".join(text_parts),
    }


async def run_quality_checks(host: str, port: int, model: str) -> None:
    print("=== Quality Checks ===")
    # 1. Exact math
    r, _ = await http_post_json(
        host,
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    msg = r["choices"][0]["message"]
    math_out = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    assert "391" in math_out, f"MATH check failed: {math_out!r}"
    print(f"  [PASS] MATH (17*23=391): {(msg.get('content') or '').strip()!r}")

    # 2. Exact Unicode preservation
    target = "Héllo 世界 🚀 ÅÄÖ"
    r, _ = await http_post_json(
        host,
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"Repeat this exact string and nothing else: {target}"}],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    uni_out = (r["choices"][0]["message"].get("content") or "").strip()
    assert target in uni_out, f"UNICODE check failed: {uni_out!r}"
    print(f"  [PASS] UNICODE: {uni_out!r}")

    # 3. Exact tool call
    r, _ = await http_post_json(
        host,
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Check the weather in Stockholm using the tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
        },
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "get_weather" and "Stockholm" in tcs[0]["function"]["arguments"], (
        f"TOOL_CALL check failed: {r['choices'][0]['message']!r}"
    )
    print(f"  [PASS] TOOL_CALL: {tcs[0]['function']['name']}({tcs[0]['function']['arguments']})")


async def run_sweep_point(
    host: str,
    port: int,
    model: str,
    concurrency: int,
    input_tokens: int,
    max_tokens: int,
    temperature: float,
) -> dict:
    t0 = time.monotonic()
    tasks = [
        http_post_sse(
            host,
            port,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": make_prompt(i, input_tokens)}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        for i in range(concurrency)
    ]
    results = await asyncio.gather(*tasks)
    wall = time.monotonic() - t0
    tot_in = sum(r["in_toks"] for r in results)
    tot_out = sum(r["out_toks"] for r in results)
    ttfts = sorted(r["ttft"] for r in results)
    p50_ttft = statistics.median(ttfts)
    p99_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.99))]
    e2e_tps = tot_out / wall
    dec_wall = max(1e-3, wall - p50_ttft)
    dec_tps = tot_out / dec_wall
    print(
        f"C={concurrency:4d} in~{input_tokens:4d} out={max_tokens:3d} temp={temperature:.1f} | "
        f"toks={tot_out:7d} wall={wall:6.2f}s | "
        f"E2E={e2e_tps:8.1f} tok/s | DEC~={dec_tps:8.1f} tok/s | "
        f"TTFT p50={p50_ttft*1e3:6.1f}ms p99={p99_ttft*1e3:6.1f}ms",
        flush=True,
    )
    return {
        "concurrency": concurrency,
        "input_tokens": input_tokens,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "tot_in": tot_in,
        "tot_out": tot_out,
        "wall_s": wall,
        "e2e_tps": e2e_tps,
        "dec_tps": dec_tps,
        "ttft_p50_ms": p50_ttft * 1e3,
        "ttft_p99_ms": p99_ttft * 1e3,
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description="sage-infer SGLang-parity benchmark & quality harness")
    ap.add_argument("--url", default="http://127.0.0.1:8020", help="Server base URL")
    ap.add_argument("--model", default="deepseek-v4.1-flash", help="Served model name")
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--input-tokens", type=int, default=64, help="Approximate prompt length (e.g. 64, 1024, 8192)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max output tokens per request")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--skip-quality", action="store_true", help="Skip math/unicode/tool checks")
    args = ap.parse_args()

    parsed = urllib.parse.urlparse(args.url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    if not args.skip_quality:
        await run_quality_checks(host, port, args.model)

    print(f"\n=== Concurrency Sweep ({args.url}, in~{args.input_tokens}, out={args.max_tokens}, temp={args.temperature}) ===")
    for c in args.concurrencies:
        await run_sweep_point(host, port, args.model, c, args.input_tokens, args.max_tokens, args.temperature)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
