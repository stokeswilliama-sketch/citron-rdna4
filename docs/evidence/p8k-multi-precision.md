# P8K multi-precision capability gate

FP16 remains the default. INT8 and FP8 are experimental candidates, not implemented runtime modes. RX 9070 RADV 26.2.4 reports KHR cooperative matrix and EXT shader float8 features. Exact tuples remain unverified.

Run `bash diagnostics/p8k-matrix-capabilities.sh` with recent Vulkan headers and loader. The probe selects AMD discrete device ID 7550 and prints all matrix tuples using numeric VkComponentTypeKHR values (interpret using installed Vulkan headers). It does not create a logical device or dispatch shaders. A reported tuple is necessary but not sufficient for native execution. Next validate feature enabling, subgroup size, SPIR-V, GPU results and ISA. Preserve existing FP16, decode, model format and memory guards. Adaptive route dispatch is independent of precision. No HIP dependency is required by this probe.

2026-12-19 update: the validated GSQ-RCO-IQ3_XXS and Swift routed FFNs are
mixed-precision per layer — gate/up mostly IQ2_XXS/IQ2_S/IQ2_XS/IQ1_M (only
blk.7 is IQ3_S across gate/up/down), with down IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/
IQ2_S — while the coop/DP4A kernels support only IQ3_XXS/IQ3_S gate/up. The
policy therefore adds FIX09 (`int8_capable?`, device int8 coop-mat gate) and
declines/falls back (now explicitly warned, FIX10) for the IQ2_* gate/up rather
than executing unsupported INT8. Follow-up update: `shaders/qwen4_routed_int8_coop.comp` and `PrefillPolicy::INT8_COOP_ROUTED_FORMATS`
now support all five compact GSQ-RCO/Swift routed formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `IQ3_S`), using single K32 scaling for `IQ2_XXS`/`IQ3_XXS`/`IQ3_S` and compile-time
specialized split K16 half-scales for `IQ2_XS`/`IQ2_S` (exact signed INT8 with zero clipping).
2026-12-20 physical RX 9070 validation (`diagnostics/p8k-rx9070-validate.sh`):
the v2 K64 register-fragment `shaders/qwen4_routed_int8_coop.comp` (zero
`coopMatStore`/`tilebuf`/`hvals`, 18,176 B LDS, `shared uint` staging) passed
**9/9** primitive cases, **24/24** routed GPU equivalence cases across all five
compact formats (`max_q8_diff=0`), 128K health, and VRAM guard OOM rejection +
recovery, and executed end-to-end on `GSQ-RCO-IQ3_XXS` (`32768:4096`, `REPS=3`)
with **0 fallbacks** (`int8_selected_count: 192`, `greedy_exact_match: true`),
reaching **3,840.0 tok/s** (8,215 tok, +1.6% vs FP16 3,779.8) and **3,931.4 tok/s**
(16,407 tok, +1.4% vs FP16 3,876.6). FP16 remains the production default until the
8,000 tok/s target (next: dense `qwen4_dense_wmma.comp` INT8 coop-mat) and warmed
decode/DFlash2 gates pass.
