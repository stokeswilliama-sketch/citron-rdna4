# Performance benchmarks

**One RX 9070 · 16 GiB VRAM · Qwen4-35B-A3B GSQ-RCO IQ3_XXS · Native Vulkan**

| | |
| :---: | :---: |
| **574 tok/s** — peak speculative decode | **536 tok/s** — 4,096-output speculative decode |
| **3,903 tok/s** — 22K-input prefill | **3.19×** — matched synthetic decode acceleration |
| **287 tok/s** — Hermes, 23,751 outputs at 128K configured | **415 tok/s** — experimental 256K synthetic decode |

All highlight figures are measured experimental results, rounded above. Ordinary 16K/32K/64K inference is the released beta; DFlash2/PF08 and 128K/256K are opt-in. Different prompts and timing boundaries can produce very different speeds.

## 1. Fastest measured results

| Workload | Input | Actual output | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| Peak synthetic, 16K | 326 | 256 | 1,345.89 | **573.72** |
| HTTP synthetic, 64K | 326 | 512 | 1,377.41 | **566.73** |
| Sustained synthetic, 64K | 326 | 4,096 | 1,392.33 | **535.75** |
| Live generation (historical) | — | 1,577 | — | **440.23** |
| Live generation (historical) | — | 7,265 | — | **404.84** |
| Long prefill (EX05) | 22,014 | 512 | **3,903.05** | 318.12 |
| Long prompt, 64K | 22,014 | 624 | 3,881.09 | **321.83** |

DFlash2 + PF08. Selected direct/HTTP greedy probes: one measured trial after warmup; historical live segments were observed separately (85.30% / 81.33% draft acceptance). HTTP times use engine-reported decode timing, not end-to-end client wall time. [Candidate evidence and exact settings](docs/evidence/2026-12-14-dflash2-candidate.md) · [EX05 evidence](docs/evidence/2026-12-14-ex05-baseline.md).

## 2. Matched decode acceleration

| Same-workload control | Ordinary tok/s | DFlash2 tok/s | Decode speedup |
|---|---:|---:|---:|
| 326 input / 4,096 output, 64K | 168.17 | **535.75** | **3.19×** |
| 22,014 input / 624 output, 64K | 166.10 | **321.83** | **1.94×** |
| 258,048 input / 4,096 output, 256K | 148.86 | **415.31** | **2.79×** |

The 64K controls share the experimental prefill environment (not default ordinary beta settings); exact greedy output IDs matched, and synthetic acceptance was 99.17%. The 256K experiment matched generated token hashes; it used static host backing and remains uncertified. Speedups apply to decode, not total wall time or general model quality.

## 3. Real agent workflows — 128K Hermes

| Metric | Measured result |
|---|---:|
| Configured context | 131,072 tokens |
| Largest actual prompt | 55,979 tokens |
| One sustained generation | **23,751 output tokens at 286.81 tok/s** |
| Completed real inference requests | 5 |
| Aggregate prefix-cache reuse | 67.48% |

The maintainer regularly uses this experimental Hermes profile. The recorded run did not exercise a full-capacity 128K agent prompt; socket resets were observed, with no reported GPU allocation failure/device loss in that excerpt. A separate near-capacity 128K synthetic probe emitted 256 tokens at **434.53 tok/s**. [128K profile and evidence](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/HERMES-LONG-CONTEXT-BASELINE.md).

## 4. Experimental 256K context on 16 GiB

| Metric | Ordinary | DFlash2 |
|---|---:|---:|
| Actual input tokens | 258,048 | 258,048 |
| Actual output tokens | 4,096 | 4,096 |
| Decode tok/s | 148.86 | **415.31** |
| Peak sampled VRAM (MiB) | 15,637 | 15,659 |
| Minimum sampled free VRAM (MiB) | 667 | 645 |
| Total worker wall (s, incl. initialization) | 141.49 | 134.58 |

One full-capacity cyclic synthetic trial per mode, native physical batch 4096, static host-backed KV with matching greedy output. Decode acceleration was 2.79×; overall worker wall time improved only 4.9%. Independent fully resident reference remained blocked; no production, dynamic active-KV streaming, or near-capacity HTTP certification. [EX06 experimental evidence](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/EX06-PR-CLOSURE.md) · [256K Hermes HTTP smoke](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/HERMES-256K-VALIDATION-ADDENDUM.md).

## 5. Supported ordinary beta

| Context / physical batch | Actual input | Actual output | Prefill tok/s | Decode tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| 16K / 32 | 15,982 | 256 | 922.0 | **167.20** | 14.13 GiB |
| 32K / 4096 | 32,472 | 256 | 3,782.0 | **165.64** | 14.10 GiB |
| 64K / 4096 | 65,197 | 256 | **3,791.8** | **164.57** | 14.45 GiB |
| 32K / 4096 sustained | 21,782 | 4,096 | 3,767.1 | **167.31** | 14.10 GiB |

R3 matrix at 8d9471b (reused for the frozen release after production-source continuity review); three measured repeats per profile; minimum sampled active headroom 1.47–1.82 GiB. [R3 evidence](docs/STATE.md#r3-attribution-validation--evidence-collected-2026-12-18).

**Stability at the frozen release:** 30-minute, 64K-configured ordinary soak: 873 completed, zero failed, one intentional cancellation, 291 samples and no sampled VRAM/GTT growth. All three standalone shutdowns returned exactly to the GPU idle baseline. [Release acceptance and provenance](https://github.com/tmasabari/citron-rdna4/issues/21).

## 6. Engine comparison — observed results

| Engine | GPU | Observed prefill tok/s | Observed decode tok/s |
|---|---|---:|---:|
| **Citron-RDNA4** | RX 9070 16 GiB | 3,903.05 | **535.75** |
| Strata HIP | RX 9070 16 GiB | 4,928.5 | 200.5 |
| Original Citron | RX 7900 XTX 24 GiB | 4,558.2 | 303.25 |

Selected observations, not matched speedups: Citron-RDNA4 prefill is the 22K EX05 probe and decode is the 4K-output synthetic probe; Strata is separately reported single-slot INT8 KV prefill and patched Q4_0 KV + MTP decode; upstream is RX 7900 XTX adaptive DFlash2 (English / Python). Model packing, PLE, KV quantization, sampling, prompt and output lengths differ. Strata leads observed prefill; no universal decode or cross-GPU speedup claim. See [comparison protocol](docs/VALIDATION.md#benchmark-comparison-methodology) and [pinned upstream benchmark](https://github.com/kazuho/citron/blob/1dae5ce55c21ef3165d47774005605222fc0f6f6/benchmark.md).

## 7. P8K INT8 prefill — experimental, not enabled

Measured on RX 9070 (gfx1201, RADV) with the validated Qwen4-35B-A3B
GSQ-RCO IQ3_XXS model, 32K/4096 ordinary profile, greedy, seed 42, limit 16,
one repeat per cell (warmups 0). These are screening measurements, not a
release gate, and the INT8 path is disabled by default.

Historical screening cells (superseded by the current state below):

| Path | Prefill tok/s | Decode tok/s | Note |
|---|---|---|---|
| FP16 WMMA (default) | 3818 / 3852 / 3854 | 120–160 | matched baseline cells |
| INT8 DP4A (opt-in, disabled) | 2902 / 3162 / 3181 | 105–160 | 17–24% slower; divergent output |

Current status (2026-12-20): matched 3-repeat cold server runs on RX 9070
(`32768:4096`, `GSQ-RCO-IQ3_XXS`, `diagnostics/p8k-rx9070-validate.sh`,
`native_int8_executed_without_fallback: true`, `int8_selected_count: 192`,
`greedy_exact_match: true`, Stage 4 **24/24** GPU equivalence PASS):

| Path | Cold 8K (`8,215` tok, median) | Cold 16K (`16,407` tok, median) | Note |
|---|---:|---:|---|
| FP16 WMMA (production default) | `3,779.8` tok/s | `3,876.6` tok/s | matched baseline (`32768:4096`) |
| Native INT8 Coop v1 (`coopMatStore`) | `3,122.0` tok/s | `3,198.5` tok/s | -17.1% vs FP16 (LDS/barrier bound) |
| Native INT8 Coop v2 (K64 reg-frag) | **`3,840.0` tok/s** | **`3,931.4` tok/s** | **+1.6% / +1.4% vs FP16**; 0 fallbacks |

The v2 K64 register-fragment routed kernel (`shaders/qwen4_routed_int8_coop.comp`,
18,176 B LDS, zero `coopMatStore`/`tilebuf`/`hvals`, compact `IQ2_XXS`/`IQ2_XS`/
`IQ2_S`/`IQ3_XXS`/`IQ3_S`) beats FP16 WMMA on RX 9070, but the **8,000 tok/s**
target is **not yet met** (routed MoE is 16.8% of total prefill time; dense
`qwen4_dense_wmma.comp` at 33.2% is next) and FP16 remains the production default.
Short 32-token decode bursts after cold prefill showed 20–33% thermal/PLE variance
in both directions (`decode_qwen4` is unchanged); warmed `max_tokens: 128` decode
validation remains open. See [STATE.md](docs/STATE.md) P8K and
[docs/evidence/p8k-coop-review-459a5d5.md](docs/evidence/p8k-coop-review-459a5d5.md)
for the full record and remaining acceptance gates.

## Reproduce and inspect evidence

- [Tested model setup](docs/GUIDE.md#tested-model-setup) · [Physical validation and reproduction](docs/VALIDATION.md#physical-validation-and-reproduction) · [Experimental launcher](docs/EXPERIMENTS.md#recommended-dflash2--pf08-candidate-parameters).
- [Historical complete benchmark tables at the frozen release commit](https://github.com/tmasabari/citron-rdna4/blob/1d8b5ced6eac3b82284293c886c821f3bc948f36/benchmark.md) retain earlier batch-size, microbenchmark, cross-engine and historical observations without crowding this page. [Evidence index](docs/evidence/README.md).

The recorded tests use native Linux/Mesa RADV on RX 9070; important source/model/driver identities and measured timing boundaries are in the linked evidence. Report actual token counts, cache state, output correctness, timings, acceptance and GPU headroom for reproducibility. Numerical research (#6/#8), speculative repeatability, full sampled parity and full long-context HTTP certification remain deferred; no general throughput guarantee.
