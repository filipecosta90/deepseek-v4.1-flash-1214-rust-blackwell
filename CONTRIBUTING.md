# Contributing

Contributions, bug reports, kernel optimizations, and benchmarks on additional Blackwell (`sm_120a`) topologies (e.g., 2×–9× RTX PRO 6000, 4×–8× RTX 5090, PCIe Gen 4/5 root complexes) are welcome.

## Development Workflow

1. **Build**:
   ```bash
   export CUDA_HOME=/usr/local/cuda
   cargo build --release --bin ds
   ```
2. **Run Unit Tests** (stop any running server first so GPU-allocating tests have free VRAM):
   ```bash
   cargo test --release -p ds-engine --lib
   cargo test --release -p ds-engram --lib
   ```
3. **Verify Quality & Benchmarks** against a live server on `:8020`:
   ```bash
   ulimit -n 65536
   python3 scripts/bench_concurrency.py --url http://127.0.0.1:8020
   python3 scripts/bench_kvpark.py --base-id 100
   ```

## Engineering Bar

- **Full 1M context window (`1,048,576` tokens)**: Do not shrink max context or silently truncate inputs.
- **Zero quality compromises**: Preserve native MXFP4/MXFP8/BF16 precision, exact math/needle recall, exact lossless `temperature > 0` verification, and exact Unicode/tool-call streaming.
- **Arbitrary-N scaling (`N = 1..=16`)**: Collective and scheduling changes must work for non-power-of-2 GPU counts (e.g., 2, 3, 5, 7, 9 GPUs) as well as power-of-2 counts.
- **Honest benchmarks**: Include hardware specs, driver/CUDA versions, `temperature` / `top_p`, and before/after measurements on silicon in performance PRs.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License, Version 2.0](./LICENSE).
