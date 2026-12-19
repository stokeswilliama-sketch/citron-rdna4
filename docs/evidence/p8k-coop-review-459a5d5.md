# Native INT8 routed kernel review — 459a5d5

The original kernel has out-of-bounds K32 staging, overlapping subgroup scratch,
incorrect row/column ownership and an uninitialized up-projection read in the
single-matrix case. The remediation uses reusable K32 staging, four disjoint
scratch slices, wave32 subgroup IDs and eight elements per lane per 16x16 tile.
Inactive column tiles and absent up projections are skipped. The existing Q8
packing and FP32 output ABI are retained. FP16 remains the default.

Portable geometry tests cover all 64 active-job counts, scratch ownership and
staging bounds. These are host-side models, not GPU numerical equivalence tests.

Acceptance remains pending in part and is updated 2026-12-19: the coop shader
compiles with `glslc --target-env=vulkan1.3 -O`, passes `spirv-val`, and the
portable geometry test covers all 64 active-job counts/scratch/staging bounds
(91 assertions, host-side models, not GPU numerical equivalence). FIX01–FIX08
are fixed in the shader; FIX09 (device capability gate) and FIX10 (explicit
fallback warning) are added to the policy with tests. The server path for the
available GSQ-RCO/Swift models is NOT exercised as INT8 because their routed
gate/up are mixed IQ2_* (only blk.7 IQ3_S) against the IQ3-only kernels; the
policy correctly declines and now warns explicitly. Still OPEN (no gate closed):
GPU routed-kernel equivalence vs an independent CPU reference (multiple K32
blocks, gate/up and single projection), wave32 dispatch verification, the
8,000 tok/s target, and ordinary/DFlash2/long-context/memory-recovery tests.
The previous 9/9 primitive result does not establish routed-kernel correctness.

Follow-up continuation updates:
- `shaders/qwen4_routed_int8_coop.comp`: added `GL_GOOGLE_include_directive`, hoisted weight `coopMatLoad` outside the column-tile loop, reused column-major `am0`/`am1` across gate/up, skipped global activation loads for `pos >= n`, and applied 16-byte-aligned strided LDS (`SW_STRIDE=48`, `SA_STRIDE=48`; 30,720 B < 32 KiB).
- Runtime capability enforcement: `citron_int8_coop_capable` (`src/compute.c`) + `Compute.int8_coop_capable?` (`ext/citron/compute.c`) + pre-submission FP16 fallback (`lib/citron/graph.rb`, `lib/citron/qwen4.rb`, `lib/citron/prefill_policy.rb`).
- Fixed missing `ok = (mism==0)` integer pass/fail check and queue-family selection in `diagnostics/p8k-int8-wmma-correctness.c` (added `--self-test-negative`).
- Added `diagnostics/p8k-routed-int8-equivalence.c` (16 GPU cases vs independent CPU quantization reference + `--self-test-cpu`) and consolidated runner `diagnostics/p8k-rx9070-validate.sh`.
