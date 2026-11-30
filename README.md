# FastPair-Sirius

This repository is the [Sirius](https://github.com/sirius-db/sirius) GPU SQL engine extended with
FastPair string compression and GPU decoding, chunk-selective nvCOMP decoding with Decompression
Engine routing, and an end-to-end ClickBench benchmark harness.

Related repositories:
- [fastpair-artifacts](https://github.com/anon-hercynite-sorrel/fastpair-artifacts): recorded
  measurements (including the end-to-end ClickBench runs under `results/e2e-clickbench`),
  figure generators, and verification scripts.
- [fastpair-harness](https://github.com/anon-hercynite-sorrel/fastpair-harness): standalone
  FastPair CUDA kernels and microbenchmark harness.

## Additions over upstream Sirius

- FastPair (OnPair-16, `K=6` / 192-code batches) string compression and GPU decoding under
  `src/compression/simpatico_codegen/` (`onpair_compressor.cu`, `onpair_kernels.cuh`,
  `onpair_k6.cuh`, `onpair_like.cu`, and `rust/onpair-bridge/`).
- Chunk-selective string decoding for nvCOMP codecs (Snappy, LZ4, GDeflate, gANS) and selectable
  Blackwell Decompression Engine (DE) routing for Snappy and LZ4.
- End-to-end ClickBench benchmark harness under [test/clickbench_performance/](test/clickbench_performance/README.md).
- `cucascade/` is vendored directly (including CUDA driver initialization and MIG NVML UUID
  fixes); initialize the remaining submodules with `git submodule update --init --recursive`.

## Building

See [docs/building.md](docs/building.md) and [test/clickbench_performance/README.md](test/clickbench_performance/README.md)
for build and benchmark instructions (`pixi run make`).
