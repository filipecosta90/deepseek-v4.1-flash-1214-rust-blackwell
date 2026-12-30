#!/usr/bin/env python3
"""KvPark L1/L2/L3, Super-Large KV Concurrency, Rebalancing, and Cold Prefill Benchmark Suite."""
import argparse
import asyncio
import json
import statistics
import time

HOST = "127.0.0.1"
PORT = 8020
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def make_doc(doc_id: int, target_words: int):
    needle = f"OMEGA-{doc_id:04d}-{(doc_id * 7919 + 1337) % 100000:05d}"
    chunks = [f"Document archive {doc_id} technical specification section.\n"]
    block = (
        f"In architecture module {doc_id}, memory hierarchy bandwidth, cache line alignment, "
        f"paged attention descriptors, and PCIe Gen5 root port credit allocation govern sustained "
        f"concurrent inference latency across distributed Blackwell tensor cores. "
    )
    n_blocks = max(10, target_words // 28)
    for i in range(n_blocks):
        if i == n_blocks // 2:
            chunks.append(f"\nCRITICAL RECORD FOR DOC {doc_id}: The secret verification code is {needle}.\n")
        chunks.append(f"[S{doc_id}.{i}] " + block)
    return "".join(chunks), needle


async def send_req(prompt: str, max_tokens: int = 64, stream: bool = True, temp: float = 0.0):
    t0 = time.perf_counter()
    r, w = await asyncio.open_connection(HOST, PORT)
    b = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": stream,
        "stream_options": {"include_usage": True} if stream else None,
    }).encode()
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {HOST}:{PORT}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(b)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + b
    w.write(req)
    await w.drain()

    # Read headers
    while True:
        line = await r.readline()
        if not line or line == b"\r\n":
            break

    ttft = None
    ptoks = 0
    ctoks = 0
    cached = 0
    text_parts = []
    if stream:
        while True:
            line = await r.readline()
            if not line:
                break
            s = line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data: "):
                continue
            payload = s[6:]
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text_parts.append(piece)
            u = obj.get("usage")
            if u:
                ptoks = u.get("prompt_tokens", ptoks)
                ctoks = u.get("completion_tokens", ctoks)
                details = u.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", cached)
    else:
        raw = await r.read()
        ttft = time.perf_counter() - t0
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        u = obj.get("usage") or {}
        ptoks = u.get("prompt_tokens", 0)
        ctoks = u.get("completion_tokens", 0)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        choices = obj.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            text_parts.append(msg.get("content") or msg.get("reasoning_content") or "")

    total = time.perf_counter() - t0
    w.close()
    try:
        await w.wait_closed()
    except Exception:
        pass
    if ttft is None:
        ttft = total
    return ptoks, ctoks, cached, ttft, total, "".join(text_parts)


async def run_suite(modes, base_id: int, target_words: int):
    docs = [make_doc(base_id + i, target_words) for i in range(16)]

    if "nvme16" in modes:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                doc + f"\n\nConfirm the secret verification code for DOC {base_id + i} (NVMe reload check).",
                64,
                True,
            )
            for i, (doc, _) in enumerate(docs)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for r, (_, ndl) in zip(res, docs) if ndl in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        dec_t = max(1e-6, wall - min(ttfts))
        print(
            f"NVME  16x71k | needle={ok}/16 | ptoks={pt} cached={cc} ({100*cc/max(1,pt):.1f}%) "
            f"ctoks={ct} | wall={wall:.2f}s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s | DEC={ct/dec_t:.1f} tok/s"
        )

    if "warm16" in modes:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                doc + f"\n\nRepeat the exact secret verification code for DOC {base_id + i} and summarize module {base_id + i} in two sentences.",
                96,
                True,
            )
            for i, (doc, _) in enumerate(docs)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for r, (_, ndl) in zip(res, docs) if ndl in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        dec_t = max(1e-6, wall - min(ttfts))
        print(
            f"WARM  16x71k | needle={ok}/16 | ptoks={pt} cached={cc} ({100*cc/max(1,pt):.1f}%) "
            f"ctoks={ct} | wall={wall:.2f}s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s | DEC={ct/dec_t:.1f} tok/s"
        )

    if "warm64" in modes:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                docs[i % 16][0]
                + f"\n\n[Query #{i}] State the exact secret verification code for DOC {base_id + (i % 16)} and explain PCIe Gen5 credit allocation concisely.",
                96,
                True,
            )
            for i in range(64)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for i, r in enumerate(res) if docs[i % 16][1] in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        dec_t = max(1e-6, wall - min(ttfts))
        print(
            f"WARM  64x71k | needle={ok}/64 | ptoks={pt} cached={cc} ({100*cc/max(1,pt):.1f}%) "
            f"ctoks={ct} | wall={wall:.2f}s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s | E2E={ct/wall:.1f} DEC={ct/dec_t:.1f} tok/s"
        )

    if "partial" in modes:
        # Take first ~72% of docs[0..4] (past the needle at 50%, well before 100% -> tests deep partial KvPark enc_replay!)
        sub = []
        for i in range(4):
            doc, ndl = docs[i]
            cut = int(len(doc) * 0.72)
            sub.append((doc[:cut], ndl, base_id + i))
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                prefix + f"\n\n[Truncated prefix check] What is the exact secret verification code for DOC {did}? Reply with only the code.",
                48,
                True,
            )
            for prefix, _, did in sub
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for r, (_, ndl, _) in zip(res, sub) if ndl in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        print(
            f"PARTIAL 4x51k | needle={ok}/4 | ptoks={pt} cached={cc} ({100*cc/max(1,pt):.1f}%) "
            f"ctoks={ct} | wall={wall:.2f}s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s"
        )

    if "pin_rebalance" in modes:
        import urllib.request

        def read_dp_metrics():
            txt = urllib.request.urlopen(f"http://{HOST}:{PORT}/metrics", timeout=5).read().decode()
            pins = rebals = 0
            for ln in txt.splitlines():
                if ln.startswith("sage_dp_pin_hits_total"):
                    pins = int(float(ln.split()[-1]))
                elif ln.startswith("sage_dp_rebalances_total"):
                    rebals = int(float(ln.split()[-1]))
            return pins, rebals

        # Step A: Warm 16 distinct 71k docs (populates L1 across all 4 GPUs, 4 docs/GPU)
        await asyncio.gather(*[
            send_req(doc + f"\n\n[Pin-Seed] Code for DOC {base_id + i}?", 32, True)
            for i, (doc, _) in enumerate(docs)
        ])
        p0, r0 = read_dp_metrics()
        # Step B: Multi-turn follow-up on the SAME 16 distinct 71k docs -> should hit 16/16 soft pins!
        t0 = time.perf_counter()
        res_pin = await asyncio.gather(*[
            send_req(doc + f"\n\n[Pin-Turn2] Repeat code for DOC {base_id + i} and summarize in one line.", 64, True)
            for i, (doc, _) in enumerate(docs)
        ])
        wall_pin = time.perf_counter() - t0
        p1, r1 = read_dp_metrics()
        ok_pin = sum(1 for r, (_, ndl) in zip(res_pin, docs) if ndl in r[5])
        pt_pin = sum(r[0] for r in res_pin)
        cc_pin = sum(r[2] for r in res_pin)
        ttfts_pin = [r[3] for r in res_pin]
        print(
            f"PIN   16x71k | needle={ok_pin}/16 | cached={100*cc_pin/max(1,pt_pin):.1f}% | "
            f"pin_hits=+{p1-p0} rebalances=+{r1-r0} | wall={wall_pin:.2f}s | TTFT p50={statistics.median(ttfts_pin):.2f}s max={max(ttfts_pin):.2f}s"
        )

        # Step C: Skew burst — 16 concurrent requests ALL hitting DOC base_id (owned by ONE GPU in L1!)
        # Soft pinning keeps 4 on home GPU and automatically rebalances 12 across the other 3 GPUs via KvPark L2!
        doc0, ndl0 = docs[0]
        p2, r2 = read_dp_metrics()
        t0 = time.perf_counter()
        res_sk = await asyncio.gather(*[
            send_req(doc0 + f"\n\n[Skew-{j}] Verify code for DOC {base_id} and list 2 key topics.", 64, True)
            for j in range(16)
        ])
        wall_sk = time.perf_counter() - t0
        p3, r3 = read_dp_metrics()
        ok_sk = sum(1 for r in res_sk if ndl0 in r[5])
        pt_sk = sum(r[0] for r in res_sk)
        cc_sk = sum(r[2] for r in res_sk)
        ttfts_sk = [r[3] for r in res_sk]
        print(
            f"SKEW  16x1doc| needle={ok_sk}/16 | cached={100*cc_sk/max(1,pt_sk):.1f}% | "
            f"pin_hits=+{p3-p2} rebalances=+{r3-r2} | wall={wall_sk:.2f}s | TTFT p50={statistics.median(ttfts_sk):.2f}s max={max(ttfts_sk):.2f}s"
        )

    if "cold16" in modes:
        cold_docs = [make_doc(base_id + 500 + i, target_words) for i in range(16)]
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                doc + f"\n\nWhat is the exact secret verification code for DOC {base_id + 500 + i}? Reply with only the code.",
                48,
                True,
            )
            for i, (doc, _) in enumerate(cold_docs)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for r, (_, ndl) in zip(res, cold_docs) if ndl in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        print(
            f"COLD  16x71k | needle={ok}/16 | ptoks={pt} cached={cc} ctoks={ct} | wall={wall:.2f}s | "
            f"prefill_e2e={pt/wall:.0f} tok/s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s"
        )

    if "cold32" in modes:
        cold_docs = [make_doc(base_id + 1500 + i, target_words) for i in range(32)]
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                doc + f"\n\nWhat is the exact secret verification code for DOC {base_id + 1500 + i}? Reply with only the code.",
                48,
                True,
            )
            for i, (doc, _) in enumerate(cold_docs)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for r, (_, ndl) in zip(res, cold_docs) if ndl in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        print(
            f"COLD  32x71k | needle={ok}/32 | ptoks={pt} cached={cc} ctoks={ct} | wall={wall:.2f}s | "
            f"prefill_e2e={pt/wall:.0f} tok/s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s"
        )

    if "warm128" in modes:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            send_req(
                docs[i % 16][0]
                + f"\n\n[Q128 #{i}] State the exact secret verification code for DOC {base_id + (i % 16)} and summarize PCIe Gen5 credit allocation.",
                96,
                True,
            )
            for i in range(128)
        ])
        wall = time.perf_counter() - t0
        ok = sum(1 for i, r in enumerate(res) if docs[i % 16][1] in r[5])
        pt = sum(r[0] for r in res)
        ct = sum(r[1] for r in res)
        cc = sum(r[2] for r in res)
        ttfts = [r[3] for r in res]
        dec_t = max(1e-6, wall - min(ttfts))
        print(
            f"WARM 128x71k | needle={ok}/128 | ptoks={pt} cached={cc} ({100*cc/max(1,pt):.1f}%) "
            f"ctoks={ct} | wall={wall:.2f}s | TTFT p50={statistics.median(ttfts):.2f}s max={max(ttfts):.2f}s | E2E={ct/wall:.1f} DEC={ct/dec_t:.1f} tok/s"
        )

    if "cold1" in modes:
        for tag, tw in [("64k", 44000), ("128k", 88000), ("256k", 160000)]:
            did = base_id + 9000 + tw
            doc, ndl = make_doc(did, tw)
            pt, ct, cc, ttft, tot, txt = await send_req(
                doc + f"\n\nWhat is the exact secret verification code for DOC {did}? Reply with only the code.",
                64,
                True,
            )
            ok = int(ndl in txt)
            print(
                f"COLD  1x{tag:4s} | needle={ok}/1 | ptoks={pt} cached={cc} ctoks={ct} | "
                f"TTFT={ttft:.2f}s | prefill={pt/max(1e-6,ttft):.0f} tok/s"
            )

    if "ctx1m" in modes:
        # ~980k-1,020k token full 1M context needle-in-a-haystack + warm KvPark follow-up!
        did = base_id + 999991
        doc, ndl = make_doc(did, 575000)
        pt, ct, cc, ttft, tot, txt = await send_req(
            doc + f"\n\nWhat is the exact secret verification code for DOC {did}? Reply with only the code.",
            64,
            True,
        )
        ok = int(ndl in txt)
        print(
            f"COLD  1x1M   | needle={ok}/1 | ptoks={pt} cached={cc} ctoks={ct} | "
            f"TTFT={ttft:.2f}s | prefill={pt/max(1e-6,ttft):.0f} tok/s"
        )
        pt2, ct2, cc2, ttft2, tot2, txt2 = await send_req(
            doc + f"\n\n[Warm 1M Turn 2] Confirm the exact secret verification code for DOC {did}.",
            64,
            True,
        )
        ok2 = int(ndl in txt2)
        print(
            f"WARM  1x1M   | needle={ok2}/1 | ptoks={pt2} cached={cc2} ({100*cc2/max(1,pt2):.1f}%) ctoks={ct2} | "
            f"TTFT={ttft2:.2f}s | eff_prefill={pt2/max(1e-6,ttft2):.0f} tok/s"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="nvme16,warm16,warm64,partial")
    ap.add_argument("--base-id", type=int, default=100)
    ap.add_argument("--target-words", type=int, default=44000)
    args = ap.parse_args()
    asyncio.run(run_suite(args.modes.split(","), args.base_id, args.target_words))


if __name__ == "__main__":
    main()
