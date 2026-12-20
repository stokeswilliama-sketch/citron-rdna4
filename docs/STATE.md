# Current state — 2026-12-18

**RELEASED — ordinary beta [0.1.0-beta.1](https://github.com/tmasabari/citron-rdna4/releases/tag/v0.1.0-beta.1).** Final acceptance and publication are recorded in [#21](https://github.com/tmasabari/citron-rdna4/issues/21); the release tag is immutable at `1d8b5ced6eac3b82284293c886c821f3bc948f36`. This post-release documentation update does not change the tagged source or execute hardware tests. Requirements remain in [VALIDATION.md](VALIDATION.md).

## Release gates

| Gate | State and accepted evidence |
|---|---|
| R0 identity | PASS: maintainer accepted residual historical hosting privacy risk; candidate guards passed (286 files, 71 commits). Not proof of erased history or comprehensive secret scanning. |
| R1 build | PASS: clean local recursive build and release_check, pinned model/dependency hashes, candidate [CI run 50334922664](https://github.com/tmasabari/citron-rdna4/actions/runs/50334922664) passed. |
| R2 correctness | PASS: focused CPU isolation on 439a8a4 retained (subsequent changes documentation only), final-candidate ordinary API functional checks passed; #6/#8 accepted provisional P2, remain open. No universal numerical parity claim. |
| R3 physical fit | PASS: retained 8d9471b near-capacity/sustained matrix, 1.47–1.82 GiB minimum sampled headroom, #19 closed; relevant production software unchanged to RC. |
| R4 server | PASS: applicable prior all-profile/cache evidence retained; final candidate 16K restart and 64K monitoring/API smoke, deterministic fixed response, 873 completed requests during 1800.21 s, zero failed, one intentional cancellation. 291 samples, no sampled VRAM/GTT growth; all three exits 0, exactly restored idle VRAM/GTT. |
| R5 supply chain | PASS: candidate CI, privacy disposition, retained MIT notice, pinned dependency licenses and reproducible source-only package/manifest verified. PR #11 residual HTTP memory/fairness risk explicitly accepted for trusted loopback single-user use only. |
| R6 publication | PASS: [annotated source-only pre-release](https://github.com/tmasabari/citron-rdna4/releases/tag/v0.1.0-beta.1) on exact frozen SHA; acceptance and verified uploaded assets in [#21](https://github.com/tmasabari/citron-rdna4/issues/21). |

## Correctness prioritization

- **#6 (medium/P2):** scalar/batch greedy differences on UTF-8 and JSON fixtures; layer-0 DeltaNet state divergence is consistent with rounding amplification. Longer production schedules also showed drift (PR #15). No material functional defect established.
- **#8 (low-to-medium/P2):** CPU isolation fix merged in PR #12; local structured scheduler audit and ordinary verifier report reproduced positions 2, 14, 19 (20/23 historical top-1 matches). Sampled Q4_K arithmetic is explained; full numerical cause is not. The historical comparison is not numerical parity certification; the new focused CPU isolation evidence is recorded below.
- **PR #11 residual hardening (provisional P2 within trusted-local scope):** aggregate request-body budgeting and slow/long-client slot fairness accepted for post-beta deferral within trusted loopback. Existing HTTP limits and error handling remain mandatory; no public or multi-tenant service support.
- **Disposition:** #6/#8 numerical research is provisionally P2 and remains open; accepted for the scoped ordinary beta after focused isolation, functional checks and applicable dispatch evidence. PR #11 aggregate body memory and slow-client fairness are accepted post-beta limitations for trusted loopback only. No parity, HTTP-limit or memory-guard waiver.

## R2 focused functional validation — 2026-12-18

- **CPU isolation PASS**, clean local source `439a8a494ba6b5eff19f4dcfcaaf9c3ad9d537a0`, pinned llama.cpp `7258196bf3df9cd7d78e8a00111f5412cf8c55da` and validated model/PLE hashes. Independently replayed audit checks against the supplied evidence. The 32K/Q8_0 reference used CPU-only scheduling for all 23 logit and 38 greedy audited scheduler calls. Audited and unaudited logits were byte-identical (23 × 248320 finite FP32 values; SHA256 `60f7d172b71ee2d78b30bf72fee10485ce1cd08a2ff7f355e5e14e333438d395`); the strict greedy reference emitted 16/16 valid token IDs. The fixed 23-token fixture matched its pinned SHA256. This establishes CPU isolation/noninterference, not CPU/GPU numerical equivalence.
- **Ordinary functional smoke PASS (maintainer-reported)**: `diagnostics/issue8/api-check.py` passed greedy, UTF-8, JSON, stop and tool-call cases (3/3 repetitions each); same-seed sampling matched 3/3, with five unique outputs across five seeds. All 22 requests passed; no functional failure reported. The script requires idle, draft-disabled server status. The earlier condensed output did not establish runtime provenance; the final clean frozen-candidate run repeated the checks and passed with the verified model and ordinary 64K profile.
- The R3 near-capacity ordinary matrix (16K/32, 32K/4096, 64K/4096) is retained for actual-width coverage under the existing evidence policy; comparison to the frozen candidate found no changed relevant production inference source. The short API smoke alone is not proof of wide-batch equivalence.
- **Disposition:** final ordinary API smoke on the frozen candidate passed all six representative checks. Retained CPU-only isolation and applicable R3 actual-width evidence complete focused R2 requirements. #6/#8 historical discrepancies remain documented; keep both issues open as accepted provisional P2. No universal numerical parity claim.

## Recent validated results and limits

- PR #13: on 14e5761, exclusive RX 9070 issue #5 diagnostic passed 24/24 HTTP-text parity comparisons across the two valid 32K/4096 and 16K/32 profiles, three repeats, cold/primed/warm; exactly one output token, 23 cached tokens in warm cases, 12 clean server lifecycles. Matched verified model hashes, 512 MiB guard, Mesa 26.2.4. Short 24-token fixture uses scalar tails in both profiles; it does not establish exact token-ID/logit or wide-batch parity or R2 closure. Issue #5 is closed.
- PR #12: portable diagnostics for cache reuse, strict/natural continuation with emitted counts/EOG and CPU reference isolation; native-backed cache suite still needs authoritative CI. QKV sampled oracle reconstructed CPU/GPU arithmetic (relative L2 1.01e-7 / 5.18e-8); this explains sampled projection difference only. Disabling sparse split reproduced dense logits, small synthetic kernel probes passed, downstream amplification remains unresolved. F02/F05 deferred; no R2 waiver.
- PR #11: 128 MiB completion-body limit, eight clients, malformed/slow uploads handled as client errors, pinned LangFix checksum. All ordinary profiles passed historical API smoke. Aggregate client memory and slow-client slot starvation remain limitations; trusted loopback only. Full final soak stopped before completion, not counted.
- Ordinary physical evidence: historical near-limit 16/32/64K medians 920/167.322, 3776.2/165.606, 3779.0/164.348 prefill/decode tok/s. 21,808 input/4096 output 3761.1/167.154. Enhanced 64K short-prompt soak 843 completed, 0 failed, 1 intentional cancellation, 1805.81 s; no sampled VRAM/GTT growth. These are historical and not immutable-final-candidate evidence.
- Issue #10 code-recovery hardening (PR #17, merged): exception-safe `Compute::Lifetime#close` (every cleanup callback runs, first error re-raised), guaranteed `PromptCache` state reset via `ensure`, and exception-safe `Server#close` (vocab always released even when cache cleanup fails). Guard rejection is classified separately from driver OOM end-to-end: native creation routes nonzero status through `Compute.check`, so `CITRON_GUARD_REJECTED` surfaces as `InferenceDiagnostics::MemoryGuardError` (`details` code `memory_guard_error`; the sentinel is reported as `internal_status`, never as a Vulkan result); guard thresholds and semantics unchanged. `CITRON_MEMORY_TRACE` reports per-allocation outcomes with the driver status, and freed sizes under the allocation category, logged after the actual `vkFreeMemory` (static consistency tests guard alloc/free category parity). Static analysis: strict `gcc -Werror` syntax check on `src/compute.c`, full native build, both C tests under `-Werror`, 36/36 Ruby test files. At that stage, physical GTT attribution, controlled real-hardware recovery and immutable-candidate reruns remained open; see PR #18 and the subsequent R3 evidence below.
- PR #18 (issue #10 recovery harness): controlled native fault injection on the physical RX 9070 validated same-process Vulkan allocation failure and recovery - 35/35 cycles across all five fault stages (10 guard rejections, 10 device-allocation failures, 5 host-allocation failures, 5 resident-buffer bind failures, 5 mapped-buffer mapping failures), each recovering in the same PID with identical greedy output, a balanced allocation/free trace, and the 512 MiB guard intact (sampled headroom >= 1.82 GiB). Validated at commit 404ac28 with pinned model hashes and driver. This is controlled injection, not physical driver OOM or device loss; issue #10 is closed as narrowed and GTT attribution plus the immutable-candidate rerun are tracked in [#19](https://github.com/tmasabari/citron-rdna4/issues/19).
- Experimental disposition is in [EXPERIMENTS.md](EXPERIMENTS.md); no experimental gate substitutes for ordinary acceptance.

- Issue #7: the portable dispatch-history counterexample is confirmed on ordinary schedules. Ordered lineage and cache-lifecycle regression tests (cold/live/parked reuse, edits, checkpoint lineage around 31/32/33 and 4095/4096/4097/8191/8192/8193, zero host budget, abandoned checkpoints) and an exact-token physical diagnostic are added; no production replay policy or kernel change. Portable validation re-run on 2026-12-18: 25 Ruby suites, 129 runs, 102122 assertions, exit 0, no failures/errors/skips; both GPU-policy C tests pass. Physical validation recorded on the RX 9070 at source fe7167a (clean committed tree, pinned submodules, pinned model hashes, Mesa 26.2.4 RADV GFX1201, 512 MiB guard, 4096 MiB host budget): smoke 11/11 comparisons, 0 mismatches (evidence build/issue7/20261217T201123-876937); full matrix 198/198 comparisons across the three supported profiles (16K/32, 32K/4096, 64K/4096; prose + structured fixtures; 23→64 extensions, edits around checkpoint 8192, live/parked restores, session-switch cases), 0 output mismatches, all three profiles closed (evidence build/issue7/20261217T201454-877431). An intermediate partial run (20261217T200138-874990: 61 comparisons, 0 mismatches, incomplete) and an empty aborted run (20261217T195607-874265) are retained for provenance but are not the final matrix. The only commits after fe7167a are documentation-only, so the verified code SHA remains fe7167a and production inference code, performance, and memory guards are unchanged. No output divergence was observed, so no code fix or performance trade-off was introduced. Scope: the diagnostic exercises the server's actual PromptCache engine with exact synthetic token IDs — not HTTP/SSE serialization, sustained generation, independent reference logits, or R2/R4 closure (#5 and #7 are closed; #6 and #8 remain open). EXP01–EXP07 are deferred in EXPERIMENTS.md; no experimental gate substitutes for ordinary acceptance.

## R3 attribution validation — evidence collected 2026-12-18

Issue #19 on commit `8d9471be63f8ba61f39d7cf7e5fac9ca2d93862c` (clean tree,
pinned model hashes, RX 9070 / card1, Mesa RADV GFX1201, 512 MiB guard): the
opt-in collector ran for every matrix trial. All four profiles passed the
mandatory counts/reserve/R3 checks; every run recorded `REVIEW_REQUIRED`
(collection passed, not residency certification), zero same-allocation decode
shifts, and minimum active-phase headroom of 1.47–1.82 GiB (limit 512 MiB).

| Profile | Input | Output | Measured | Prefill tok/s | Decode tok/s | Peak VRAM | Min headroom |
|---|---|---|---|---|---|---|---|
| 16K/32 | 15,982 | 256 | 3/3 | 922.0 | 167.198 | 14.13 GiB | 1.79 GiB |
| 32K/4096 | 32,472 | 256 | 3/3 | 3782.0 | 165.635 | 14.10 GiB | 1.82 GiB |
| 64K/4096 | 65,197 | 256 | 3/3 | 3791.8 | 164.571 | 14.45 GiB | 1.47 GiB |
| 32K/4096 sustained | 21,782 | 4096 | 3/3 | 3767.1 | 167.313 | 14.10 GiB | 1.82 GiB |

Historical comparators (not current-candidate): 920/167.322, 3776.2/165.606,
3779.0/164.348, and 3761.1/167.154. All deltas are within ~0.5%.

The 22K gate: the checked-in `p22k.txt` (21,762 tokens) ends with a complete
passage and the model emits EOS at 196 tokens, so it cannot satisfy the
4096-output criterion. Used `p22k-long.txt` (21,782 tokens, sha256
`2ccb39a3bc04e363863925d4ad6b821de5bcf6653464339a501993168b389feb`): the same
passage plus a continuation instruction. 3/3 runs emitted 4096 tokens.

API smoke: 3/3 contexts (16K/32, 32K/4096, 64K/4096) passed for both
`rx9070-api-smoke.rb` and `beta-api-smoke.rb`, including monitoring.

Evidence: `build/beta-r3/20261218T145247Z-186094/` (preserved; raw traces stay
local and out of git). Partial/superseded runs retained for provenance:
`build/beta-evidence/20261218T143926Z-172895` (aborted at long: `p22k.txt`
196-token EOS) and `build/beta-evidence/20261218T144748Z-180708` (SIGTERM
during near64); neither is final evidence.

**Closure disposition (2026-12-18):** the maintainer confirmed review of the
retained local attribution traces: observed GTT usage was attributable to
expected host staging, with no unexplained migration, unbalanced allocations
or persistent memory retention at the reviewed boundaries. This is maintainer
attestation, not an independent remote trace inspection or a new GPU run.
[Issue #19 closure record](https://github.com/tmasabari/citron-rdna4/issues/19#issuecomment-7845339269).
R3 passes for the supported ordinary scope; the successful collection status
`REVIEW_REQUIRED` remains unchanged and is not an automatic residency verdict.
The evidence on 8d9471b carries forward to 93ad981 because intervening changes
do not alter inference kernels, allocator or guard behavior. Revalidate
affected evidence if relevant source, dependencies, configuration, model,
fixtures, hardware or driver change.

Final R4 evidence: frozen candidate standalone shutdown/restart and 64K-configured 30-minute soak passed; exact post-exit memory baselines restored and no sampled VRAM/GTT growth. This is not certification of untested modes or real driver OOM/device loss.

## P8K INT8 prefill — implementation and validation record (2026-12-19)

Scope: native Vulkan INT8 routed expert FFN for the validated Qwen4-35B-A3B
GSQ-RCO IQ3_XXS model on RX 9070 (gfx1201), target 8,000 cold prefill tok/s at
8K–16K. FP8, INT4, mandatory requantization and DFlash2/decode changes are out
of scope. FP16 remains the default and is unchanged.

**Delivered in this patch**

- `shaders/qwen4_routed_int8.comp` — routed gate/up FFN with signed INT8 codes,
  `dotPacked4x8EXT` (V_DOT4) INT32 partials, per-32 weight/activation scale
  products applied in FP32, IQ3_XXS/IQ3_S only, Q8 packed and FP32 outputs,
  64 rows x 64 jobs per workgroup, uniform barriers, inactive-job guards.
- Build/workspace registration (`ext/citron/shaders.mk`), policy
  (`CITRON_RDNA4_PREFILL_MATH=int8|auto|fp16`, default fp16), and a segmented
  routed-path selection in `lib/citron/qwen4.rb`.
- Portable tests `test/prefill_int8_test.rb` (selection, format gating, explicit
  validation acknowledgement) and the existing suites remain green.

**Toolchain finding (REVISED 2026-12-19 — the compiler blocker was refuted)**

The claim that pinned glslang 16.1/16.2 cannot express INT8 x INT8 with an INT32
cooperative-matrix accumulator is REFUTED (see docs/evidence/p8k-int8-toolchain-verification.md).
The repo's own production shader shaders/qwen4_iq4_matrix_prompt.comp (int8 coop-mat,
int32 accumulator, element access) compiles with pinned glslc and passes spirv-val;
its SPIR-V emits CooperativeMatrixKHR + coopmat<int8_t>/coopmat<int> +
OpCooperativeMatrixMulAddKHR. The GLSL spec defines int8/int32 coopMatLoad/coopMatStore
overloads and glslang PR #4022 coopMatMulAdd checks accept the valid production pattern.
The only glslang gap (coopMatLoad directly into an int accumulator) is non-blocking —
production initializes accumulators with (0) and never loads into one. There is NO
compiler/toolchain blocker for native INT8 WMMA; the DP4A path was a workaround for a
false premise.

GPU execution status (superseded by ENV01–ENV04 below): the earlier compute-pipeline
crash was isolated to diagnostic harness defects, not a RADV or toolchain defect.
Independent Vulkan compute smoke passed 12/12 on RADV RX 9070 and lavapipe, and
the native INT8 cooperative-matrix primitive harness passed 9/9 cases on RX 9070
(with the integer mismatch pass/fail gate in `diagnostics/p8k-int8-wmma-correctness.c`
now fixed and covered by `--self-test-negative`).

**PR #23 progress (2026-12-19, continued)**
- Step 2 (production -O): PASS with `glslc -O --target-env=vulkan1.3` (the `-O`-without-target-env
  failure is a target-env/SPIR-V-version issue — optimizer emits SPV_KHR_vulkan_memory_model
  needing 1.3 — NOT an int-accumulator limitation).
- Step 5 (original defect): FALSE PREMISE / misattribution, disproven. coopMatStore, element
  access, AND coopMatLoad-into-int-accumulator all compile+validate with --target-env=vulkan1.3.
  The routed shader's rejection claim is false; the DP4A path was a false-premise workaround.
- Step 1: preserved diagnostic probe in diagnostics/int8-wmma-probe/ (shader + spv + disasm +
  variants). Step 6: core SCAFFOLD diagnostics/p8k-int8-wmma-prefill.comp (static-compiles+
  validates; NOT a complete validated production kernel). Steps 7-10 (full production kernel with
  packed IQ3/scaling/geometry/staging/optimizations, GPU correctness/performance) are
  pending/blocked by the environment pipeline-creation crash (steps 3/4).

**Measured (32K/4096, p32k/p32k-repeat fixtures, greedy, seed 42, limit 16,
warmups 0, one repeat per cell, RX 9070 / RADV 26.2.x)**

| Path | Prefill tok/s | Decode tok/s | Output vs FP16 |
|---|---|---|---|
| FP16 WMMA (default) | 3818 / 3852 / 3854 | 120–160 | reference |
| INT8 DP4A (opt-in, pre-fix and post-activation-sign-fix) | 2902 / 3162 / 3181 | 105–160 | divergent |

INT8 DP4A is 17–24% slower than the FP16 baseline at this configuration: DP4A
has roughly 4x lower per-MAC throughput than FP16 WMMA and the kernel retains
per-K-block packed-weight reconstruction. The 8,000 tok/s target was not met;
the best measured FP16 prefill remains ~3.85K tok/s at 32K/4096.

**Coverage and status**

- The INT8 shader is selected only for prefill batch >= 4096 (the 32K/4096 and
  64K/4096 profiles). The 16K/32 ordinary profile uses `qwen4_segment_prompt`
  and is not covered; extending INT8 there is a separate kernel.
- The DP4A build produced divergent outputs on the validated model and is
  therefore **not enabled for production**; `int8_routed_shader` requires an
  explicit validation acknowledgement and returns nil without it. FP16 default
  behavior is unchanged.
- Not validated: end-to-end 8K–16K INT8 throughput, decode/DFlash2 regression
  under INT8, 128K/256K behavior, memory attribution. No performance or quality
  gate is claimed for the INT8 path.

**Gate separation and remaining blockers to a validated 8,000 tok/s result (updated 2026-12-20):**
- *Primitive correctness*: CLOSED on RX 9070 (9/9 native INT8 coop-mat cases exact, 0 mismatches;
  harness integer-mismatch gate fixed and host-verified with `--self-test-negative`).
- *Routed production kernel correctness*: CLOSED on RX 9070. `shaders/qwen4_routed_int8_coop.comp`
  (v2: K64-blocked `shared uint` staging, 18,176 B LDS, direct `fragment_row` register scaling
  with 0 `coopMatStore` / `tilebuf` / `hvals`, register-only SwiGLU+Q8 epilogue, and all five
  compact GSQ-RCO/Swift routed formats `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`) passed
  **24/24** GPU equivalence cases against the independent CPU reference (`max_q8_diff=0`) and
  executed end-to-end on `GSQ-RCO-IQ3_XXS` with zero fallbacks (`int8_selected_count: 192`,
  `fallbacks: []`, `greedy_exact_match: true`, 128K health check PASS, VRAM guard OOM rejection
  + fresh-process completion recovery PASS).
- *Production throughput (8,000 tok/s cold 8K–16K)*: OPEN. Matched 3-repeat cold server runs on
  RX 9070 (`32768:4096`, `GSQ-RCO-IQ3_XXS`) beat FP16 WMMA for the first time — **3,840.0** vs
  **3,779.8 tok/s** at 8,215 tokens (+1.6%; +23.0% over v1's 3,122.0) and **3,931.4** vs
  **3,876.6 tok/s** at 16,407 tokens (+1.4%; +22.9% over v1's 3,198.5) — but remain below the
  8,000 tok/s target because routed MoE is only 16.8% of total prefill time. Next optimization
  targets: native INT8 coop-mat for `shaders/qwen4_dense_wmma.comp` (`backbone`/`hc`/`small`/
  `dense`, 33.2% of prefill), followed by `qwen4_delta_wave` (13.1%) and `qwen4_sparse_gated` (7.6%).
- *Release readiness*: OPEN. FP16 remains the production default and `auto` remains conservative
  until the 8,000 tok/s target, warmed `max_tokens: 128` decode gate (short 32-token bursts
  after cold prefill showed 20–33% thermal/PLE variance in both directions despite unchanged
  `decode_qwen4`), DFlash2, and full memory-attribution gates pass.

## Evidence and work tracking

- [Full release ledger at the final PR #13 source tree](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/release/STATUS.md): exact fixtures, hashes, timings, source distinctions, unsuccessful runs, and limitations. Preserve the record; do not copy its chronological narrative into this file.
- [Historical evidence index](evidence/README.md) and [benchmark comparison](../benchmark.md).
- Post-beta research remains tracked in #6 and #8 and the residual PR #11 HTTP hardening. [#21](https://github.com/tmasabari/citron-rdna4/issues/21) records the final source-only release acceptance and publication; no raw local evidence is added.

## P0 ENV01–ENV04 — Vulkan compute smoke and harness root cause (2026-12-19)

- Independent descriptor-free compute smoke passes **12/12** fresh-process runs on RADV RX 9070 and lavapipe (primary + dataflow; dataflow 4096/4096 exact), validation layer on, zero validation errors. The earlier "any compute pipeline crashes RADV" claim is not reproducible with an independent test.
- Root cause of the Citron harness crash was in the harness, not the loader/driver: missing `VkComputePipelineCreateInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT` (SIGSEGV in `libvulkan_radeon` at `vkCreateComputePipelines`), uninitialized `VkWriteDescriptorSet` `pNext`/`dstArrayElement` (invalid descriptor updates), missing `shaderInt8`/`storageBuffer8BitAccess` device features, and an epilogue reporting bug that masked mismatches. The non-standard `vkGetPhysicalDeviceQueueProperties` declaration/dlsym was also removed; production `src/compute.c` already uses `vkGetPhysicalDeviceQueueFamilyProperties`.
- Fixed harness: **7/7 integer (`EPIL=0`) cases bit-exact**; both `EPIL=1` float-epilogue cases remain unverified due to a separate harness defect (invalid buffer handles `0x0`/`0x2a`/`0x4` for bindings 2–4).
- FP16 Citron inference still works: 16K/32, HTTP 200, 32 tokens, graph ready, ~119 tok/s decode, no INT8 override.
- Evidence: `docs/evidence/p0-env01-vulkan-compute-smoke.md`; raw logs under `build/env01-20261219T1205/` (ignored). No release-gate verdict changed and no production inference code changed.

## P8K PR #23 — EPIL=1 harness fix and ISA/tooling status (2026-12-19)

- Fixed the EPIL=1 descriptor defect: the epilogue `VkDescriptorBufferInfo`
  objects were block-scoped and their addresses escaped into `w[2..4]` after
  the block closed (dangling stack pointers, exposed at -O1/-O2 as invalid
  buffer handles `0x0`/`0x2a`/`0x4`). Moved them to function scope with
  compound-literal assignment. Also fixed a shared-scratch race across
  workgroups by giving each workgroup a 256-int scratch slice
  (`grid_x` push constant). Both FP32 epilogue cases now pass bit-exact at
  -O0, -O1 and -O2; the canonical `diagnostics/p8k-int8-wmma-correctness.sh`
  exits 0 with 9/9 and zero descriptor errors.
- ISA capture for the int8 coop-mat shader is blocked: ROCm `clrxdisasm`/RGA
  and `llvm-spirv` are not installed, and the constraints forbid replacing the
  ROCm/toolchain stack. Functional evidence remains: 9/9 bit-exact, the device
  advertises int8 16x16x16→int32 cooperative matrices, and the SPIR-V contains
  `OpCooperativeMatrixMulAddKHR` with `coopmat<int8_t>`/`coopmat<int>`.
- Production routed kernel: the DP4A shader remains the opt-in int8 path. The
  coop-mat production replacement (staged int8 tiling, per-32 scaling, fused
  SwiGLU/Q8, dispatch integration) is not shipped unvalidated. Next slice:
  coop-mat shader plus an equivalence harness against the DP4A shader, then
  policy/build integration, then the 8K–16K benchmark.
- The compiler investigation stays closed (toolchain refutation is recorded in
  the P8K section above); no toolchain or environment change was made.

## P8K PR #23 — coop-mat production shader, integration and status (2026-12-19)

- Added `shaders/qwen4_routed_int8_coop.comp`: native int8 cooperative-matrix
  routed expert FFN. Same Arena/params and Q8/SwiGLU epilogue as the DP4A
  shader; 16x16 int8 coop-mat K16 steps (two per per-32 block), int32
  accumulation, per-32 blockwise FP32 scaling, fused gate/up+SwiGLU, Q8
  output, compact int8 staging, per-workgroup scratch, inactive-job guards.
  Builds with `glslc --target-env=vulkan1.3 -O` and passes `spirv-val`.
- ISA: `RADV_DEBUG=shaders` on the correctness harness emitted 6×
  `v_wmma_i32_16x16x16_iu8` in the ACO output on gfx1201 (no extra toolchain).
- Integration: `ext/citron/shaders.mk` builds `build/qwen4_routed_int8_coop.spv`;
  `PrefillPolicy.int8_routed_shader` now selects the coop kernel by default
  (`CITRON_RDNA4_PREFILL_INT8_BACKEND=dp4a` selects the previous DP4A kernel),
  still gated by `CITRON_RDNA4_PREFILL_MATH=int8` and the explicit
  `CITRON_RDNA4_PREFILL_INT8_VALIDATED=1` acknowledgement; FP16 remains default.
- Server 32K/4096 check with `build/beta-current-fixtures/p32k.txt`: FP16,
  coop and DP4A all produced identical 32-token greedy output at ~3670
  prefill tok/s, and the temporary INT8 selection log was absent — the
  segmented INT8 branch was not entered for that fixture/config. So the
  production coop-vs-DP4A equivalence and the 8000 tok/s target are NOT
  confirmed by this run; the measured ~3.67K tok/s is the FP16 path.
- Remaining: a prompt/config that enters the segmented INT8 branch (or a direct
  Arena equivalence harness coop vs DP4A vs CPU quantization reference), then
  8K/16K cold benchmarks, functional/DFlash2/long-context/memory checks, and
  the PR #23/VALIDATION/benchmark/P8K doc updates.
- Policy/unit tests added (`test/prefill_int8_coop_test.rb`, 6/6 pass) covering
  coop default, dp4a opt-in, ack gating, FP16 unaffected, invalid backend
  raising, and unsupported format nil; math/layout suites still green
  (101 + 17 assertions, 0 failures). `build/qwen4_routed_int8_coop.spv`
  passes `spirv-val`.
  - P8K server INT8 branch root cause (2026-12-19): the segmented INT8 branch IS
  reached (dispatch trace shows `segmented=true` with matrix-format/routed-quant
  checks true for the main gate/up dispatch), but the GSQ-RCO-IQ3_XXS and Swift
  variants ship mixed per-layer routed expert formats — gate/up mostly
  IQ2_XXS/IQ2_S/IQ2_XS/IQ1_M (only blk.7 is IQ3_S across gate/up/down), with
  down IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S — while the coop/DP4A kernels support
  only IQ3_XXS/IQ3_S gate/up (18/21). `PrefillPolicy.int8_routed_shader` correctly
  returns nil, so the branch falls back to the routed WMMA — correct behavior, not
  a dispatch bug. The coop kernel remains validated by
  `diagnostics/p8k-int8-wmma-correctness` (9/9 bit-exact on RX 9070) and is
  built/integrated; server-side coop==DP4A equivalence needs a model with
  IQ3_XXS/IQ3_S gate/up (not present locally) or a kernel extension to IQ2_XXS
  (out of scope; the shader supports IQ3_XXS/IQ3_S only). Test-harness fixes: the
  nested-`env` launcher and a malformed temporary Ruby warn (SyntaxError at
  qwen4.rb:706) that prevented the coop server from starting are corrected; the
  reproducible harness is `diagnostics/int8_server_validate.sh` (verified: runs,
  corrected launcher/hard checks). FP16 path intact (~3670 prefill tok/s at 32K).
  No release-gate verdict changed.
- P8K runtime policy FIX09/FIX10 (2026-12-19): added `PrefillPolicy.int8_capable?`
  (device int8 coop-mat gate; the server/engine publishes
  `CITRON_RDNA4_PREFILL_INT8_CAPABLE` from compute.c's device detection, default
  '1' trusts that guarantee, '0' refuses the int8 kernel) and
  `int8_unsupported_reason`; the qwen4.rb segmented branch now warns explicitly
  when explicit INT8 is requested but unsupported (capability/ack/format/backend)
  instead of silently falling back to the routed WMMA (FIX10). FIX01-FIX08 remain
  fixed in the coop shader (per-subgroup scratch, correct staging offsets,
  matrix/column ownership, single-projection guard, inactive tiles, accumulator).
  Tests: prefill_int8_test.rb 14 runs/20 assertions, 0 failures; full suite 42
  files, 0 failing. The GSQ-RCO/Swift IQ2_* gate/up still decline the int8 kernel
  and now warn explicitly; int8 on those models still needs the IQ2_* gate/up
  kernel extension or an IQ3_XXS/IQ3_S-gate/up model.
