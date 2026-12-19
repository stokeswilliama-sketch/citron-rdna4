# P8K multi-precision capability gate

FP16 remains the default. INT8 and FP8 are experimental candidates, not implemented runtime modes. RX 9070 RADV 26.2.4 reports KHR cooperative matrix and EXT shader float8 features. Exact tuples remain unverified.

Run `bash diagnostics/p8k-matrix-capabilities.sh` with recent Vulkan headers and loader. The probe selects AMD discrete device ID 7550 and prints all matrix tuples using numeric VkComponentTypeKHR values (interpret using installed Vulkan headers). It does not create a logical device or dispatch shaders. A reported tuple is necessary but not sufficient for native execution. Next validate feature enabling, subgroup size, SPIR-V, GPU results and ISA. Preserve existing FP16, decode, model format and memory guards. Adaptive route dispatch is independent of precision. No HIP dependency is required by this probe.

2026-12-19 update: the validated GSQ-RCO-IQ3_XXS and Swift routed FFNs are
mixed-precision per layer — gate/up mostly IQ2_XXS/IQ2_S/IQ2_XS/IQ1_M (only
blk.7 is IQ3_S across gate/up/down), with down IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/
IQ2_S — while the coop/DP4A kernels support only IQ3_XXS/IQ3_S gate/up. The
policy therefore adds FIX09 (`int8_capable?`, device int8 coop-mat gate) and
declines/falls back (now explicitly warned, FIX10) for the IQ2_* gate/up rather
than executing unsupported INT8. A uniform IQ3_XXS/IQ3_S-gate/up model or an
IQ2_* gate/up kernel extension is required to exercise the INT8 routed kernel
server-side.
