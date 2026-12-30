# DeepSeek-V4.1-Flash-1214 Comparable Benchmark & Competitor Report (`sage`, 2026-12-30)

**Status:** Measure-and-report only. Nothing submitted to any leaderboard; `README.md` untouched pending review.

---

## Hardware, Build & Telemetry Snapshot (Every Run)

- **Host (`sage`):** AMD Threadripper PRO 9965WX (24c/48t, Zen 5 AVX-512), 251 GiB DDR5, Linux 7.0, PCIe Gen 5 x16 (**no NVLink**).
- **GPUs:** **4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GiB GDDR7, `sm_120a`)**.
- **Power Limits (measured via `nvidia-smi`):** `GPU0 = 300 W`, `GPU1 = 325 W`, `GPU2 = 300 W`, `GPU3 = 325 W` (**1,250 W total** thermal-balanced Max-Q cap from `gpu-power-cap.service` — half the 2,400 W envelope of 4× 600 W full Workstation cards).
- **Clocks:** **Stock** (`3,090 MHz` max graphics, `14,001 MHz` stock GDDR7 — **no VRAM overclock**).
- **Driver / CUDA:** NVIDIA Open Server Driver `620.70.10`, CUDA `13.5.1`.
- **Engine & Checkpoint:** `sage-infer` native Rust + SM120 CUDA, base git commit `331c1de51bc541df2dab6d0a3b476d387cafbf0b` + Wave 34/34.5/35 local working tree (`DeepSeek-V4.1-Flash-1214`, native MXFP4/MXFP8/BF16, FP4/MXFP8 heterogeneous KV, `15,360/15,360` experts in GDDR7, `0` UVA spill, **full `1,048,576` (1M) context**, `7,161,344` GPU KV tokens, vision + grammar compiler enabled, **DSpark-5** enabled, `96,532–96,662 / 97,887 MiB` allocated per GPU).
- **Raw JSON artifacts:** `/home/frz/Projects/sage-infer/bench/comparable/2026-12-30/`
  - `vokbench_t1.0.json`, `vokbench_c1024_t1.0.json`, `vokbench_c4096_t1.0.json`
  - `vok_official_full.json`, `vok_official_swarm_512_1024.json`
  - `modelperf_t1.0.json`
  - `rtx6kpro_t1.0.json`
  - `longctx_t1.0.json`

> **Sampling & Speculation Discipline:** Greedy (`temp=0.0`, official `vok` client) and stochastic (`temp=1.0`) tables are kept strictly separate. DSpark-5 status (`on`/`off` + engine-reported `avg tok/step` where `1.0 + accepted/steps`, max `6.0`) is listed explicitly on every row.

---

## Part 1 & Part 3: Comparable Benchmarks Side-by-Side With Competition

### Workload 1A: VokBench-Style Code (`temp=1.0, top_p=0.95`, `ignore_eos=True`, `thinking=off`, `0%` prefix hit)

- **Commands:**
  - `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite vokbench --concs 1,8,16,32,64,128,256,512 --out-dir bench/comparable/2026-12-30 --temp 1.0 --top-p 0.95 --timeout 600` (actual tokenized input: **`12,476`** tok / `1,280` out — ~1.52× heavier input than `8,192`)
  - `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite vokbench --concs 1024 --out-dir bench/comparable/2026-12-30 --out-name vokbench_c1024_t1.0.json --temp 1.0 --top-p 0.95 --timeout 850` (recalibrated input: **`8,258`** tok / `1,280` out)
  - `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite vokbench --concs 4096 --out-dir bench/comparable/2026-12-30 --out-name vokbench_c4096_t1.0.json --temp 1.0 --top-p 0.95 --timeout 600` (recalibrated input: `8,258` tok / `1,280` out; exceeds 600s SLA — `33.8M` uncached input tokens > `7.16M` GPU KV pool)

| System / Row | C | In / Out (tok) | E2E tok/s | Decode tok/s | Per-User p50 (tok/s) | Total (In+Out) tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | DSpark (tok/step) | Err / TO | Key Mismatches vs Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **sage-infer (4× Max-Q 300/325W)** | 1 | 12,476 / 1,280 | 94.9 | 111.8 | 111.8 | 1,019.7 | 2,041 / 2,041 | 8.95 / 8.95 | ON (3.57) | 0 / 0 | Baseline (`12,476` in vs `8,192`) |
| **sage-infer** | 8 | 12,476 / 1,280 | 450.2 | 565.9 | 75.5 | 4,838.2 | 4,648 / 4,649 | 13.26 / 14.06 | ON (3.63) | 0 / 0 | `12,476` in vs `8,192` |
| **sage-infer** | 16 | 12,476 / 1,280 | 467.1 | 581.5 | 36.3 | 5,020.1 | 8,621 / 8,622 | 27.54 / 27.54 | ON (3.39) | 0 / 0 | `top_p=0.95` disables fast sharded DSpark |
| **sage-infer** | 32 | 12,476 / 1,280 | 583.3 | 829.4 | 26.0 | 6,268.6 | 21,041 / 21,044 | 38.45 / 38.55 | partial (1.29) | 0 / 0 | `top_p=0.95` falls back to 1 tok/step |
| **sage-infer** | 64 | 12,476 / 1,280 | 771.4 | 1,260.5 | 19.8 | 8,290.2 | 41,600 / 41,608 | 50.49 / 50.61 | OFF (0) | 0 / 0 | `top_p=0.95` plain 1 tok/step |
| **sage-infer** | 128 | 12,476 / 1,280 | 1,016.8 | 1,990.7 | 15.6 | 10,927.3 | 78,826 / 78,835 | 64.34 / 64.34 | OFF (0) | 0 / 0 | `top_p=0.95` plain 1 tok/step |
| **sage-infer** | 256 | 12,476 / 1,280 | 1,241.4 | 2,889.5 | 11.3 | 13,340.9 | 150,543 / 150,565 | 88.64 / 88.65 | OFF (0) | 0 / 0 | `top_p=0.95` plain 1 tok/step |
| **sage-infer** | 512 | 12,476 / 1,280 | 1,571.9 | 4,735.9 | 9.2 | 16,892.6 | 278,517 / 278,560 | 108.15 / 108.17 | OFF (0) | 0 / 0 | `6.39M` cold input fits 7.16M KV pool |
| **sage-infer** | 1024 | 8,258 / 1,280 | 2,463.4 | **7,075.3** | 6.9 | **18,355.7** | 346,778 / 346,857 | 144.75 / 144.79 | OFF (0) | 0 / 0 | `8.46M` cold in (`>7.16M` KV -> 2 waves) |
| **sage-infer** | 4096 | 8,258 / 1,280 | — | — | — | — | — | — | OFF | 4096 / 4096 | `33.8M` cold in > 600s client timeout |
| *Comp: 8× RTX PRO 6000D SGLang Wave 4* ([VokBench](https://bench.vok.sh/api/v1/runs?model=deepseek-v4.1-flash)) | 1 / 8 / 32 | 8,192 / 1,280 | — | 255.4 / 1,365.1 / 3,225.8 | 255.4 / 198.0 / 123.2 | — | — (10.3k / 25.6k / 33.8k PF) | — | Speculative | 0 | **8 GPUs (672 GB)** vs our 4; FP8 KV; 1M ctx |
| *Comp: 8× RTX PRO 6000D HyperFlare V3* ([GitHub](https://github.com/a775828b-dot/hyperflare_86kd/blob/main/bench/reports/02-tf500-hyperflare-4x2-%E5%90%8C%E5%8F%A3%E5%BE%84%E9%95%BF%E4%B8%8A%E4%B8%8B%E6%96%87%E6%B5%8B%E9%80%9F%E7%9F%A9%E9%98%B5.md)) | 1 / 8 / 32 | 8,192 / 1,280 | — | 323.5 / 1,552.7 / 3,249.5 | 323.3 / 221.3 / 116.4 | — | 280 / 820 / 3,050 (cold PF) | 3.09 / 4.52 / 8.59 | DSpark K7 | 0 | **8 GPUs (2×TP4, 3,177 W)** vs our 4 (1,250 W); phase-2 decode 100% warm prefix |
| *Comp: 4× NVIDIA B200 vLLM `0909`* ([VokBench](https://bench.vok.sh/api/v1/runs?model=deepseek-v4.1-flash)) | 1 / 8 / 32 / 128 / 256 | 8,192 / 1,024 | 374.8 (C1) | 410.8 / 1,637.7 / 3,197.5 / 4,347.7 / 4,858.7 | 410.8 / 221.3 / 110.2 / 44.0 / 29.6 | — | 178 / 193 / 214 / 571 / 2,314 | — | MTP k=5 adaptive | 0 | **4× B200 (768 GB HBM3e, NVLink 5)**; pre-1214 (`0909`, Oct 4); **16K ctx**; `--language-model-only` |

### Workload 1B: Official `vok` Client (Measure-Only, NO `--submit`, **`temp=0.0` Greedy**, `--no-thinking`)

- **Commands:**
  - `vok bench run ai/endpoint --out bench/comparable/2026-12-30/vok_official_full.json -- --url http://127.0.0.1:8020 --suite full --concs 8,16,32,64,128,256 --no-thinking --engine sage-infer --engine-version wave35 --quant MXFP4 --kv FP4 --draft DSpark-5`
  - `vok bench run ai/endpoint --out bench/comparable/2026-12-30/vok_official_swarm_512_1024.json -- --url http://127.0.0.1:8020 --suite swarm --concs 512,1024 --no-thinking --engine sage-infer --engine-version wave35 --quant MXFP4 --kv FP4 --draft DSpark-5`
- **Mandatory Correctness Gates:** **3/3 PASS** on both runs (`arithmetic: 17*23+91=482`, `json-schema: count=42`, `niah 8K: ALPHA-QUARTZ-88`).
- **Note on Sampling:** `vok`'s `runner.vok` defaults to `temperature=0.0` (greedy) with natural EOS stop (except `mixed-256x`, which staggers 256 lanes by 250ms = 64s forced stagger). Kept strictly separate from `temp=1.0` tables.

| Official `vok` Item | Slots | In / Out (tok) | Value | First Token / Warm First (ms) | Wall (ms) | Measured 4-GPU Power (W) | tok/s per W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `answers/right` | 1 | — | **3 / 3 PASS** | — | — | — | — |
| `solo-conv` | 1 | 53 / 384 | 75.72 tok/s | 80 | 5,138 | 655 W | 0.12 |
| `solo-prose` | 1 | 47 / 384 | 75.36 tok/s | 108 | 5,191 | 648 W | 0.12 |
| `solo-code` | 1 | 42 / 384 | 146.52 tok/s | 118 | 2,733 | 772 W | 0.19 |
| `solo-json` | 1 | 57 / 384 | 188.30 tok/s | 113 | 2,147 | 780 W | 0.24 |
| `prefill-2k` | 1 | 2,407 / 64 | 5,597.7 tok/s PF | 430 cold / **15 warm** | 999 | 711 W | — |
| `prefill-16k` | 1 | 19,263 / 64 | 6,797.3 tok/s PF | 2,482 cold / **28 warm** | 3,026 | 737 W | — |
| `parallel-8x` | 8 | 40 / 256 | 641.0 tok/s (80.1/u) | 177 | 3,195 | 1,178 W | 0.54 |
| `parallel-16x` | 16 | 40 / 256 | 920.2 tok/s (57.5/u) | 143 | 4,451 | 1,183 W | 0.78 |
| `parallel-32x` | 32 | 40 / 256 | 1,175.5 tok/s (36.7/u) | 184 | 6,969 | 1,057 W | 1.11 |
| `parallel-64x` | 64 | 40 / 256 | 1,693.4 tok/s (26.5/u) | 293 | 9,675 | 1,001 W | 1.69 |
| `parallel-128x` | 128 | 40 / 256 | 2,072.4 tok/s (16.2/u) | 553 | 15,812 | 934 W | 2.22 |
| `parallel-256x` | 256 | 40 / 256 | 2,920.4 tok/s (11.4/u) | 873 | 22,441 | 966 W | 3.02 |
| `mixed-256x` | 256 | 380 / 243 | 885.0 tok/s (3.5/u) | 411 | 70,487 | 898 W | 0.99 |
| `parallel-512x` (swarm, polyglot) | 512 | 35 / 419 | **5,854.0 tok/s** (11.4/u) | 1,502 | 36,690 | 838 W | **6.99** |
| `parallel-1024x` (swarm, polyglot) | 1024 | 36 / 419 | **8,942.5 tok/s** (8.7/u) | 2,676 | 48,074 | 1,012 W | **8.84** |

---

### Workload 2: ModelPerf-Style Chat (`1,024 in / 1,024 out`, `temp=1.0, top_p=1.0`, `ignore_eos=True`, `0%` hit)

- **Command:** `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite modelperf --concs 1,8,16,32,64,128,256,512,1024,4096 --out-dir bench/comparable/2026-12-30 --temp 1.0 --top-p 1.0 --timeout 900`
- **Actual prompt tokens:** `1,285–1,329` tokens (`0%` cache hit) / `1,024` forced output tokens.

| System / Row | C | In / Out (tok) | E2E tok/s | Decode tok/s | Per-User p50 (tok/s) | Total (In+Out) tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | DSpark (tok/step) | Err / TO | Key Mismatches vs Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **sage-infer (4× Max-Q 300/325W)** | 1 | 1,285 / 1,024 | 95.5 | 98.4 | 98.4 | 215.4 | 315.1 / 315.1 | 10.17 / 10.17 | ON (2.87) | 0 / 0 | 1M ctx; `1,285` cold in |
| **sage-infer** | 8 | 1,285 / 1,024 | 521.8 | 543.5 | 73.7 | 1,176.6 | 1,062 / 1,063 | 13.58 / 14.21 | ON (2.61) | 0 / 0 | |
| **sage-infer** | 16 | 1,285 / 1,024 | 793.5 | 823.5 | 55.5 | 1,789.3 | 1,236 / 1,238 | 18.02 / 18.87 | ON (2.59) | 0 / 0 | |
| **sage-infer** | 32 | 1,285 / 1,024 | 880.5 | 982.9 | 32.1 | 1,985.3 | 3,878 / 3,879 | 31.21 / 32.41 | ON (2.54) | 0 / 0 | |
| **sage-infer** | 64 | 1,285 / 1,024 | 1,237.6 | 1,314.6 | 23.8 | 2,790.7 | 7,306 / 7,310 | 42.07 / 44.39 | ON (2.59) | 0 / 0 | |
| **sage-infer** | 128 | 1,285 / 1,024 | 1,535.5 | 1,815.9 | 14.7 | 3,462.4 | 13,177 / 13,183 | 68.00 / 70.04 | ON (2.53) | 0 / 0 | Fixed K=5 overhead > gain at high C |
| **sage-infer** | 256 | 1,285 / 1,024 | 2,008.4 | 2,470.7 | 10.0 | 4,528.8 | 24,417 / 24,430 | 100.43 / 103.07 | ON (2.53) | 0 / 0 | Fixed K=5 slows C=256 vs C=512 plain! |
| **sage-infer** | 512 | 1,285 / 1,024 | 3,254.8 | 4,600.1 | 9.0 | 7,339.1 | 47,097 / 47,121 | 111.36 / 111.38 | OFF (0) | 0 / 0 | Plain 1 tok/step jumps `1.86×` over C=256 |
| **sage-infer** | 1024 | 1,311 / 1,024 | 3,779.5 | 6,319.8 | 6.2 | 8,616.8 | 111,471 / 111,523 | 162.10 / 162.13 | OFF (0) | 0 / 0 | |
| **sage-infer** | 4096 | 1,329 / 1,024 | **5,646.6** | **9,893.4** | 2.4 | **12,974.5** | 318,722 / 318,942 | 413.94 / 414.15 | OFF (tail only) | **0 / 0** | `9.64M` total tokens in 742.8s, 0 errors |
| *Comp: 4× NVIDIA B300 vLLM `0.32.0`* ([ModelPerf](https://modelperf.ai/models/deepseek-ai/DeepSeek-V4.1-Flash)) | 1 / 256 | 1,024 / 1,024 | — | **192.7 (C1) / 12,730 (C256)** | 192.7 (C1) / — | — | **33 ms (C1)** | — | vLLM default | 0 | **4× B300 HBM3e + NVLink 5**; pre-1214 (Nov 9); **8,192 ctx**; `1,700 s` cold start (vs our ~72 s) |

---

### Workload 3: `rtx6kpro` Wiki & R38 Style (`temp=1.0, top_p=0.95`, 5×30s C=1/C=8 + R38 Sieve 5× + 32K Cold Prefill)

- **Command:** `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite rtx6kpro --out-dir bench/comparable/2026-12-30 --temp 1.0 --top-p 0.95`
- **Our 5-window C=1 decode runs:** `[150.90, 158.60, 168.59, 174.55, 178.37]` tok/s (`DSpark 2.81–3.32 tok/step`, `TTFT 47.4–69.5 ms`, `ITL 5.61–6.63 ms`, `0` errors).
- **Our 5-window C=8 decode runs:** `[535.46, 511.56, 543.90, 538.10, 507.23]` tok/s (`DSpark 3.65–3.89 tok/step`, `TTFT 129.4–256.7 ms`, `ITL 13.66–14.84 ms`, `0` errors).
- **Our R38 Sieve 5× runs (`reasoning_effort=75`, `max_tokens=2000`):** `[192.05, 181.30, 200.15, 202.27, 196.97]` tok/s (`TTFT 53.9–57.0 ms`, `0` errors).
- **Our 32K cold prefill (3 unique uncached `41,754`-tok prompts):** `[5,186.4, 5,041.5, 6,795.7]` tok/s (`TTFT 6,144–8,282 ms`).

| System | Hardware / Power / Clocks | Checkpoint & Ctx | Speculation | C=1 Median (tok/s) | C=8 Median (tok/s) | R38 Sieve 5× (tok/s) | 32K Cold Prefill C=1 (tok/s) | Key Mismatches |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **sage-infer (ours)** | **4× PRO 6000 Max-Q**, **300/325 W (1,250 W)**, **stock clocks** | `1214`, **1,048,576 ctx** | DSpark **K=5** | **168.59** (E2E 168.31) | **535.46** (E2E 534.29) | **196.97** | **5,186.4** (41.8K tok) | Stock Max-Q; 1M ctx; DP=4 attn (1 GPU/req on C=1 PF); K=5 |
| *vLLM Karmic Kraken* ([rtx6kpro](https://github.com/local-inference-lab/rtx6kpro/blob/master/benchmarks/karmic-kraken-serving.md)) | 4× PRO 6000 Max-Q, **325 W**, **VRAM +6000 OC** | `fb2764a5` (Sep), **131,072 ctx** | Adaptive DSpark **K=7** | **249.1** (98.58 steps/s) | **805.5** (361.87 steps/s) | — | **17,982** | **+6000 VRAM OC**, 325W all 4, **131K ctx**, **K=7**, TP4 attn |
| *vLLM Community R38* ([rtx6kpro](https://github.com/local-inference-lab/rtx6kpro/blob/master/models/deepseek-v4.1-flash-community-r38.md)) | 4× PRO 6000 **Workstation 600 W (2,400 W)**, stock clocks | `fb2764a5` (Sep), **131,072 ctx** | Adaptive DSpark **K=7** | **259.27** (257.0–261.6) | **810.61** (801.3–819.9) | **375.58** (357–413) | **21,035.2** | **2× GPU TDP (600 W)**, **131K ctx**, **K=7**, TP4 attn |
| *SGLang 0xSero* ([llamaperf](https://llamaperf.com/report/0620a7fc-53d2-47e8-afa3-bb4611525f1f) / [GitHub](https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000)) | 4× PRO 6000, **275 W cap (1,100 W)**, 128 GB RAM + NVMe Engram | `1017` (Oct 6), 524,288 ctx | DSpark **K=5** | **200.9** (512 in, 8K forced out) | **713.5** (512 in) | — | **7,438.7** (32K C1) | `1017` ckpt; repeated synthetic text (high ~79–88% DSpark acc); 8 slots max; 512K ctx |
| *NVIDIA FLARE v0.7.4* ([rep 1](https://llamaperf.com/report/1847932b-5c10-4ef2-a1d7-e6bc70018ceb), [rep 2](https://llamaperf.com/report/7944ecf4-8b7e-4054-ac37-3e65a0204e24), [rep 3](https://llamaperf.com/report/ae532bba-fa31-41f3-a26b-93b7d1dcf8d5)) | 4× PRO 6000 **Workstation** (non-Max-Q, 96 GB) | `1214` (Dec 12/14), **32K ctx** (rep 1: 1M) | **MTP-7** adaptive | **450.1–464.0** (coding: 701–766, 1,076 pk) | — (**C=64: 4,304–4,318.5**) | — | **32,724** (64K) – **88,226** (128K) | **Full Workstation 600 W**, **MTP-7**, **32K ctx** on rep 2/3, sampling/prompt details not fully published on llamaperf |
| *SGLang 0.5.23 Max-Q* ([llamaperf](https://llamaperf.com/report/5aefca11-f306-447f-8a0d-ffa0d2652dd4)) | 4× PRO 6000 Max-Q, 768 GB RAM | **`1017`** (Nov 11), FP8 config | Undisclosed | **1,280.0** (concurrency undisclosed!) | — | — | — | **`1017` ckpt**; concurrency C, prompt/output length, sampling & metric definition NOT disclosed (clearly multi-stream aggregate, not C=1) |

---

### Workload 4: Long Context (`32K` & `128K` in / `1,024` out, `temp=1.0, top_p=1.0`, Cold vs. Warm `KvPark` Strictly Separate)

- **Command:** `python3 scripts/bench_comparable.py --url http://127.0.0.1:8020 --suite longctx --concs 1,16,128 --out-dir bench/comparable/2026-12-30 --temp 1.0 --top-p 1.0 --timeout 900`

#### 4A. Cold Long Context (`0.0%` Prefix Cache Hit)

| Cell (`sage-infer`) | C | In / Out (tok) | E2E tok/s | Decode tok/s | Per-User p50 | Total (In+Out) tok/s | TTFT p50 / p95 (ms) | Implied Cold PF (tok/s) | ITL p50 / p95 (ms) | DSpark (tok/step) | Err / TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32k-cold-c1` | 1 | 34,076 / 1,024 | 88.8 | 150.8 | 150.8 | 3,043.8 | 4,741 / 4,741 | 7,188 | 6.64 / 6.64 | ON (3.50) | 0 / 0 |
| `32k-cold-c16` | 16 | 34,076 / 1,024 | 508.5 | 1,133.5 | 78.0 | 17,429.0 | 17,765 / 17,768 | **30,693** | 12.84 / 13.46 | ON (3.54) | 0 / 0 |
| `32k-cold-c128` | 128 | 34,076 / 1,024 | 581.8 | **3,027.7** | 24.6 | 19,943.4 | 181,966 / 181,988 | 23,972 | 40.73 / 41.96 | ON (2.70) | 0 / 0 |
| `128k-cold-c1` | 1 | 136,813 / 1,024 | 30.0 | 113.7 | 113.7 | 4,038.9 | 25,120 / 25,120 | 5,446 | 8.80 / 8.80 | ON (3.42) | 0 / 0 |
| `128k-cold-c16` | 16 | 136,813 / 1,024 | 154.8 | 873.2 | 57.7 | 20,840.7 | 87,050 / 87,057 | **25,147** | 17.34 / 18.12 | ON (3.47) | 0 / 0 |
| `128k-cold-c128` | 128 | 136,813 / 1,024 | 163.4 | **2,521.6** | 20.4 | 21,998.1 | 749,969 / 750,040 | 23,350 | 49.12 / 50.52 | ON (2.54) | **0 / 0** |

*Competitor Cold Reference Points (different hardware / power / C):*
- *0xSero SGLang (275 W, `1017`, 8 slots max):* `32K C=1`: `211.5` dec / `7,439` PF; `32K C=8`: `747.7` dec / `7,421` PF; `128K C=1`: `203.4` dec / `7,065` PF; `128K C=8`: `736.3` dec / `7,090` PF.
- *FLARE (4× Workstation 600 W):* `64K` cold PF `32,724` tok/s (rep 1), `128K` cold PF `31,308` (rep 1) to `88,226` tok/s (rep 2/3, 32K ctx config).
- *HyperFlare V3 (8× 6000D, 2×TP4, 3,177 W):* `32K C=16`: `67,960` PF / `2,258` dec; `128K C=16`: `66,737` PF / `2,263` dec (2× GPUs, 2.5× power).
- **Nobody** has a published 4-GPU `128K × C=128` cold entry (`17.5M` uncached input tokens completed with `128/128 ok, 0 errors`).

#### 4B. Warm Long Context (`KvPark` Prefix Cache Hit `99.9%–100.0%`)

| Cell (`sage-infer`) | C | In / Out (tok) | Cache Hit | E2E tok/s | Decode tok/s | Per-User p50 | Total (In+Out) tok/s | TTFT p50 / p95 (ms) | TTFT vs Cold | ITL p50 / p95 (ms) | DSpark (tok/step) | Err / TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32k-warm-c1` | 1 | 31,729 / 1,024 | 99.9% | 136.2 | 137.9 | 137.9 | 4,356.8 | **92.5** / 92.5 | **51.3×** | 7.26 / 7.26 | ON (4.10) | 0 / 0 |
| `32k-warm-c16` | 16 | 31,729 / 1,024 | 99.9% | **959.8** | 973.3 | 73.6 | 30,699.3 | **234.1** / 236.2 | **75.9×** | 13.60 / 16.39 | ON (4.17) | 0 / 0 |
| `32k-warm-c128` | 128 | 31,729 / 1,024 | 99.9% | **3,000.9** | **3,031.1** | 27.9 | **95,983.8** | **1,744.0** / 1,768.9 | **104.3×** | 35.93 / 39.43 | ON (3.47) | 0 / 0 |
| `128k-warm-c1` | 1 | 129,943 / 1,024 | 100.0% | 108.3 | 109.9 | 109.9 | 13,851.8 | **139.2** / 139.2 | **180.5×** | 9.11 / 9.11 | ON (3.57) | 0 / 0 |
| `128k-warm-c16` | 16 | 129,943 / 1,024 | 100.0% | **924.2** | 956.2 | 66.2 | 118,200.9 | **585.5** / 593.1 | **148.7×** | 15.12 / 16.47 | ON (4.11) | 0 / 0 |
| `128k-warm-c128` | 128 | 129,943 / 1,024 | 100.0% | **2,896.3** | **3,014.6** | 27.0 | **370,426.9** | **4,058.9** / 4,168.9 | **184.8×** | 37.12 / 40.10 | ON (3.20) | **0 / 0** |

---

### Workload 5: Agentic (SemiAnalysis InferenceX `AgentX` Standalone — Feasibility Check)

- **Source checked:** `https://github.com/SemiAnalysisAI/InferenceX` (`inferencex-e2e/docs/agentx-standalone.md`).
- **Status:** **Not run yet (blocked on host Python environment).** `agentx-harness==1.0.15` requires Python `3.11–3.13` + `uv` and runs a 1-hour soak, whereas `sage` currently ships only `Python 3.14.4` with no `pip`, no `uv`, and no `python3.11`–`3.13`. Ready to install `uv` + Python 3.12 and execute the 1-hour unofficial `AgentX` soak on go-ahead.

---

## Part 2: Competitor Teardown (Primary Sources Opened & Verified)

1. **NVIDIA FLARE (`v0.7.4` & earlier) on 4× / 3× RTX PRO 6000 Blackwell**
   - *Opened URLs:* [`llamaperf 1847932b`](https://llamaperf.com/report/1847932b-5c10-4ef2-a1d7-e6bc70018ceb), [`llamaperf 7944ecf4`](https://llamaperf.com/report/7944ecf4-8b7e-4054-ac37-3e65a0204e24), [`llamaperf ae532bba`](https://llamaperf.com/report/ae532bba-fa31-41f3-a26b-93b7d1dcf8d5).
   - *Setup:* Full **Workstation** RTX PRO 6000 Blackwell 96 GB (non-Max-Q, 600 W class), native MXFP4, TP=4 (and TP=3), **MTP draft-7 with adaptive verification**, RAM Engram; rep 1 used `1,048,576` ctx, rep 2/3 (`v0.7.4`) used **`32K` ctx** (`21.96–21.98M` KV tokens in 73.6 GiB).
   - *Numbers:* Rep 1: `701–766` avg coding decode (`1,076` peak), `32,724` 64K cold PF, `31,308` 128K PF, `2,651.8` @ C=32. Rep 2/3 (`v0.7.4`): `450.1–464.0` C=1, `88,226` 128K PF, `4,304–4,318.5` @ C=64 (`4,415` peak @ 0K); 3-GPU TP=3: `404–415.7` C=1, `1,880–1,917.9` @ C=16.
   - *Why faster than us at C=1..64 & C=1 PF:* (a) **MTP-7 + adaptive verification** (up to 8 tok/step vs our fixed 6, trimming dynamically at high C), (b) **TP=4 attention** uses all 4 GPUs on a single `C=1` prefill (vs our DP=4 attention using 1 GPU on C=1), (c) **600 W full Workstation cards** (2× TDP headroom vs our 300/325 W Max-Q), (d) rep 2/3 cap context at `32K` rather than `1M`.
   - *Adoptable (with credit):* **Adaptive K=7 speculation** + **TP=4 single-stream prefill** + **3-card all-resident MXFP4 tuning**.

2. **SGLang `1,280 tok/s` on 4× RTX PRO 6000 Max-Q & `0xSero` `200.9 tok/s` @ 275 W**
   - *Opened URLs:* [`llamaperf 5aefca11`](https://llamaperf.com/report/5aefca11-f306-447f-8a0d-ffa0d2652dd4), [`llamaperf 0620a7fc`](https://llamaperf.com/report/0620a7fc-53d2-47e8-afa3-bb4611525f1f), [`github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000`](https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000).
   - *Setup (`5aefca11`):* 4× RTX PRO 6000 Max-Q (Dell Precision, 768 GB RAM), SGLang `0.5.23`, **`1017` checkpoint**, FP8 config, TP4 + Sybil/DeepGEMM/HiCache/SWA patches. Concurrency `C`, prompt/output lengths, sampling, and metric definition are **not disclosed** — `1,280 tok/s` is not a C=1 number and cannot be compared like-for-like.
   - *Setup (`0620a7fc` / `0xSero`):* 4× PRO 6000 capped at **275 W**, SGLang, **`1017` checkpoint**, FP4 routed experts + FP8 components, DSpark block 5, `524,288` ctx, 128 GB RAM + NVMe Engram, max **8 slots**, `8,192` forced output tokens on repeated synthetic text (`~79–88%` DSpark acceptance).
   - *Why faster/slower:* `0xSero` beats our `rtx6kpro` `C=1`/`C=8` (`200.9`/`713.5` vs `168.6`/`535.5`) largely due to **TP=4 attention**, repeated synthetic text giving `79–88%` acceptance, and `1017` ckpt; we crush it on **multi-stream cold prefill** (`30.7k` vs `7.4k` at 32K = `4.1×`), **context** (`1M` vs `512K`), and **concurrency** (`C=4096` vs max 8 slots).

3. **vLLM + B12X (`local-inference-lab/rtx6kpro`: Karmic Kraken & Community R38)**
   - *Opened URLs:* [`karmic-kraken-serving.md`](https://github.com/local-inference-lab/rtx6kpro/blob/master/benchmarks/karmic-kraken-serving.md), [`deepseek-v4.1-flash-community-r38.md`](https://github.com/local-inference-lab/rtx6kpro/blob/master/models/deepseek-v4.1-flash-community-r38.md).
   - *Setup:* vLLM `dev/jovian-judgement` + `B12X` SM120 kernels, TP4/DCP1, RAM Engram, **adaptive DSpark K=7** (compatible padded-graph cost pricing, PR #748), **`131,072` ctx**, `temp=1.0, top_p=0.95`, `reasoning_effort=75`, checkpoint `fb2764a5` (Sep 2026). Karmic Kraken runs **Max-Q at 325 W + `+6000` VRAM OC**; R38 runs **600 W full Workstation stock clocks**.
   - *Numbers:* KK: `249.1` C1, `805.5` C8, `17,982` 32K PF. R38: `259.27` C1, `810.61` C8, `375.58` Sieve 5×, `21,035.2` 32K PF.
   - *Why faster at C=1/C=8 & 32K C1 PF:* (a) **Adaptive DSpark K=7** (vs our fixed K=5), (b) **TP=4 attention** on C=1 prefill & decode (`98.6–101.2` verifier steps/s), (c) **600 W** (R38) or **`+6000` VRAM OC** (KK), (d) `131K` ctx vs `1M`.
   - *Adoptable (with credit to `local-inference-lab/vllm` #748 & `B12X`):* **Padded-graph cost-priced adaptive DSpark verification (K=7 -> K=0)** — directly fixes both our `C=1/C=8` gap AND our `C=256` fixed-K=5 slowdown!

4. **VokBench (`8× RTX PRO 6000D` SGLang / HyperFlare & `4× B200` Lambda vLLM)**
   - *Opened URLs:* [`bench.vok.sh/api/v1/runs?model=deepseek-v4.1-flash`](https://bench.vok.sh/api/v1/runs?model=deepseek-v4.1-flash), [`hyperflare_86kd` V3 report](https://github.com/a775828b-dot/hyperflare_86kd/blob/main/bench/reports/02-tf500-hyperflare-4x2-%E5%90%8C%E5%8F%A3%E5%BE%84%E9%95%BF%E4%B8%8A%E4%B8%8B%E6%96%87%E6%B5%8B%E9%80%9F%E7%9F%A9%E9%98%B5.md).
   - *`8× 6000D`:* 8× 84 GB GPUs (672 GB total, `3,177 W` peak on HyperFlare V3 `2×TP4`), `8,192/1,280`, `1M` ctx -> Wave 4 SGLang: `255.4` C1 / `1,365.1` C8 / `3,225.8` C32; HyperFlare V3: `323.5` C1 / `1,552.7` C8 / `3,249.5` C32 / `68K` PF. Faster at C=1..32 due to **2× GPUs (2.5× power)** + TP4/K7; stops at C=32.
   - *`4× B200`:* 4× 192 GB HBM3e (768 GB, NVLink 5, ~4,000 W), vLLM `deepseekv41-flash-0909` (Oct 4, pre-1214), **`16,384` ctx**, `--language-model-only`, NVFP4 + FP4 KV, MTP k=5 adaptive, AIPerf `8,192/1,024` -> `410.8` C1, `1,637.7` C8, `3,197.5` C32, `4,347.7` C128, `4,858.7` C256. Faster at C=1..256 due to **~4.5× higher HBM3e bandwidth + NVLink 5**; capped at `C=256` & `16K` ctx (our 4× Max-Q surpasses its peak aggregate decode at `C=1024`: `7,075.3 tok/s`).

5. **ModelPerf (`4× NVIDIA B300` vLLM `0.32.0`)**
   - *Opened URLs:* [`modelperf.ai/models/deepseek-ai/DeepSeek-V4.1-Flash`](https://modelperf.ai/models/deepseek-ai/DeepSeek-V4.1-Flash), [`modelperf.ai/methodology`](https://modelperf.ai/methodology).
   - *Setup:* 4× B300 SXM (HBM3e + NVLink 5), vLLM `0.32.0` default config, TP4×PP1, measured Nov 9, 2026 (pre-1214), **`8,192` ctx**, chat `1,024/1,024`.
   - *Numbers:* `192.7` C1 (`33 ms` TTFT), **`12,730` @ C=256** (`3,183/GPU`), `1,700 s` cold start.
   - *Why faster:* Datacenter B300 HBM3e + NVLink 5 + ~4× power; however, our 4× Max-Q reaches `77.7%` of its peak output rate (`9,893.4` DEC / `12,974.5` total at `C=4096`), boots **23× faster** (`~72 s` vs `1,700 s`), and serves **128× longer context** (`1M` vs `8K`).

---

## Part 3: Verdict & Proposed `README.md` Changes

### Verdict
- **Where we lead:**
  1. **Massive-concurrency serving on workstation GPUs (`C=512..4096`)**: `7,075.3 DEC / 18,355.7 total` at `C=1024` (`8,258/1,280`, `temp=1.0, top_p=0.95`), `9,893.4 DEC / 12,974.5 total` at `C=4096` (`1,329/1,024`, `temp=1.0`), and **`8,942.5 tok/s` (`8.84 tok/s/W`)** on the official `vok` client at `C=1024` with `3/3` correctness gates passing.
  2. **Long-context multi-agent `KvPark` serving (`32K–128K × C=128`)**: `104×–185×` TTFT reduction (`128K C=128`: `750 s -> 4.06 s`, `2,896 E2E / 3,015 DEC / 370.4k total tok/s`, `100%` hit, `0` errors) and full `1M` context + vision on 4× 300/325 W stock Max-Q cards.
  3. **Cold start (`~20–72 s` vs `1,700 s` on ModelPerf vLLM)** and **power efficiency** (`1,250 W` max cap vs `2,400–4,000+ W`).
- **Where we trail (and our top 3 engineering fixes next):**
  1. **Low-concurrency `C=1..8` stochastic decode (`rtx6kpro`)**: `168.6` C1 / `535.5` C8 / `197.0` Sieve vs vLLM (`249–259` / `806–811` / `376`) and FLARE (`450–464` / `4,304` C64) — driven by **fixed DSpark K=5 vs adaptive K=7**, **DP=4 vs TP=4**, and **Max-Q 300/325W stock vs 600W / +6000 OC**.
  2. **Single-stream `C=1` cold prefill**: `5.2K–7.2K tok/s` vs vLLM `18–21K` and FLARE `33–88K` because DP=4 attention runs a `C=1` prompt on only 1 GPU (jumping to `30.7K` at `C=16`).
  3. **Mid-concurrency `C=32..256` at `temp=1.0`**: `top_p=0.95` disables our sharded stochastic DSpark (`>=C=32`), while `top_p=1.0` runs fixed K=5 all the way to `C=256` even where plain decode is `1.86×` faster (`C=512`: `4,600` vs `C=256`: `2,471`).
- **Where nobody has a comparable entry:**
  - `C=512..4096` on DeepSeek-V4.1-Flash-1214 (both `vok` and `1K/8K` sweeps).
  - `128K × C=128` cold (`17.5M` uncached input tokens, `0` errors) and warm `KvPark` (`16.6M` live KV tokens, `4.06 s` TTFT, `2,896 E2E`).

### Proposed `README.md` Changes Checklist (Pending Your Review — Not Yet Applied)
1. **Make Max-Q hardware unmistakable everywhere:** Update the title/hero, Measured Performance header, and **all rows of the "Lowering the Hardware Barrier" table** (`2×, 3×, 4×` rows currently omit `Max-Q`) to explicitly state **`NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GiB GDDR7, 300 W inner / 325 W outer = 1,250 W total, stock 14,001 MHz GDDR7 — no VRAM overclock)`**, explicitly contrasting against 600 W full Workstation cards (`2,400 W`) and `+6000` VRAM OC runs.
2. **Add a dedicated "Public Leaderboard-Style Comparable Benchmarks" section** with separate tables by sampling mode (`temp=0.0` official `vok` client vs `temp=1.0, top_p=1.0` ModelPerf-style vs `temp=1.0, top_p=0.95` VokBench-style & `rtx6kpro` vs Cold/Warm `32K`/`128K` Long Context), linking directly to `bench/comparable/2026-12-30/` raw JSONs and exact commands.
3. **Never mix sampling temperatures or speculative settings:** Add explicit `Temp / top_p` and `DSpark (on/off + avg tok/step)` columns to the main performance table so `temp=0.0`, `temp=0.6`, and `temp=1.0` are never conflated.
4. **Honest trade-offs callout box:** Explicitly document the three measured gaps (single-stream `C=1` DP=4 cold prefill `5.2K–7.2K` vs `30.7K` multi-stream; `rtx6kpro` `C=1`/`C=8` `168.6`/`535.5` with stock Max-Q + K=5 vs 600W/OC + adaptive K=7; and `C=4096 × 8K` uncached exceeding the 7.16M GPU KV pool).
5. **Add attributions for newly studied peers:** Credit `local-inference-lab/rtx6kpro` & `B12X` (adaptive DSpark K=7 / padded-graph verification pricing), `NVIDIA FLARE`, `0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000`, `hyperflare_86kd`, `VokBench` (`vok`), and `ModelPerf.ai`.
6. **Keep prior-repo note clean:** Do not add any speedup comparison against our old SGLang V4-0731 repo.
