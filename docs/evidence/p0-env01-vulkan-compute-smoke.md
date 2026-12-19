# P0 ENV01–ENV04 — standalone Vulkan compute smoke and harness root cause

Date: 2026-12-19
Scope: independent minimal Vulkan compute smoke test (no Citron code), environment
isolation, root-cause of the reported compute-pipeline crash, and recovery
acceptance including the existing FP16 Citron inference path. Raw logs are under
`build/env01-20261219T1205/` (ignored). No release-gate verdict and no production
inference code was changed by this note.

## Environment observed

- RX 9070: PCI `1002:7550`, RADV GFX1201, Mesa 26.2.4-1ubuntu1~26.04.1,
  Vulkan 1.4.354, driver `109060100`, DRM card1.
- Raphael iGPU: `1002:13c0`, RADV; llvmpipe: LLVM 22.1.2.
- `libvulkan1` 1.4.341.0, `vulkan-tools` 1.4.341, `mesa-vulkan-drivers` 26.2.4,
  `shaderc` 2026.1, gcc 15.2.0.
- ICD manifests present: radeon, lvp, intel, asahi, freedreno, gfxstream,
  nouveau, virtio. Khronos validation layer 1.4.341 loaded per run via
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` only; no other layers, no
  `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`/`VK_LAYER_PATH` overrides, no
  `VK_*`/`MESA_*` environment changes.
- The system `vulkan_core.h` (header 341) is stripped: it lacks
  `VkPhysicalDeviceQueueProperties`, short `VkResult` aliases,
  `VK_MAJOR_VERSION`/`driverInfo`, and some `VkPhysicalDeviceVulkan13Features`
  fields (`vulkanMemoryModel`). The independent test therefore avoids those
  names and prints the packed API version with bit shifts. Official full headers
  are also present under the local Vulkan SDK but were not required.

## Artifacts and hashes

| Artifact | SHA-256 |
|---|---|
| `diagnostics/env01-vulkan-compute/vulkan_compute_smoke.c` | `48d827d51c723c13617e722b00f92831096a676f3164a070c0bc7661781b86e4` |
| `diagnostics/env01-vulkan-compute/trivial.comp` | `7fe963379197314dfd16b99ffcee73f9e5656fbdc8ea9875fc2fb2b705c7a3de` |
| `diagnostics/env01-vulkan-compute/dataflow.comp` | `2467fd1f04c89e6fe0498407ebb007fd93af412aa7491ed023a31d26e4f02a41` |
| `diagnostics/p8k-int8-wmma-correctness.c` (harness fix applied) | `e63ac1e8939d83980f6ef3b0f7eb46054cb62be16991f0df6a797c6bcdf3c7f6` |
| `build/env01-20261219T1205/smoke/smoke` | `acfcac2ec45775b78deb6a9a4059d47fd394eb9962108981a7886e7a2f73e9db` |
| `build/env01-20261219T1205/smoke/smoke-asan` | `e48273c2b85bd8c1f28ea56aecb5f069d65743f249f0400280246ecf11e41ac9` |
| `build/env01-20261219T1205/p8k/diag-O.spv` | `f9664cff3c3ea15eb55a7391e502c8dcff2266c49c688e0189a59ba76f844075` |

## Build and run

```sh
cd diagnostics/env01-vulkan-compute
./build.sh
# build/smoke (-Wall -Wextra -Werror -O2) and build/smoke-asan
# (-fsanitize=address,undefined) plus validated SPIR-V

VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  DEVICE_NAME="RX 9070" ./build/smoke --variant primary --spv build/trivial.spv
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  DEVICE_NAME="RX 9070" ./build/smoke --variant dataflow --spv build/dataflow.spv
# lavapipe: DEVICE_NAME=llvmpipe (or --device-index 2)
```

`primary` is a resource-free shader (no descriptors, no push constants, no
cooperative matrices, no INT8); `dataflow` uses exactly one storage-buffer
descriptor binding and checks all 4096 outputs (`data[i] = i*3+1`).

## ENV01/ENV02 — independent smoke and environment isolation

Twelve fresh-process runs (3 per backend × 2 variants), validation layer on,
all exit 0, all with zero `[vulkan:ERROR]`/`[vulkan:WARNING]` messages:

| Backend | Variant | Runs | Result | Dataflow |
|---|---|---|---|---|
| RADV RX 9070 | primary | 3/3 | PASS | — |
| RADV RX 9070 | dataflow | 3/3 | PASS | 4096/4096 exact |
| lavapipe | primary | 3/3 | PASS | — |
| lavapipe | dataflow | 3/3 | PASS | 4096/4096 exact |

The validation layer was confirmed loaded via `VK_LOADER_DEBUG=warn`
(`Inserted device layer "VK_LAYER_KHRONOS_validation"` with manifest and
library paths). The ASan/UBSan binary builds and passes on RADV (primary and
dataflow) with `ASAN_OPTIONS=detect_leaks=0`; with default leak detection it
exits 1 on a 128-byte leak inside the Vulkan loader/pthread runtime, with no
AddressSanitizer memory errors and no UBSan runtime reports. Sanitizers are
host-side only and do not instrument GPU memory.

## ENV03 — root cause (harness defect, not the loader/driver)

The independent test passes on RADV and lavapipe, so the reported
"any compute pipeline crashes RADV" claim is not reproducible with an
independent test. The Citron harness `diagnostics/p8k-int8-wmma-correctness.c`
had four defects plus one non-crashing API error:

1. **Missing compute stage.** `VkComputePipelineCreateInfo.stage.stage` was never
   set to `VK_SHADER_STAGE_COMPUTE_BIT`, so `vkCreateComputePipelines` received
   stage 0. GDB on the `-O0` build: `SIGSEGV` in `libvulkan_radeon.so`, caller
   `main` at `p8k-int8-wmma-correctness.c:201` (`build_pipe`). Adding
   `.stage = VK_SHADER_STAGE_COMPUTE_BIT` lets pipeline creation succeed.
2. **Uninitialized descriptor writes.** The `WB` macro did not set
   `pNext`/`dstArrayElement`, and `VkWriteDescriptorSet w[8]` was not zeroed.
   GDB at `vkUpdateDescriptorSets` showed `w[0].dstArrayElement = 21845` and
   `w[1].pNext` pointing into stack garbage. Zero-initializing the array and
   setting both fields clears the invalid descriptor updates.
3. **Missing INT8 device features.** The device creation enabled only
   `cooperativeMatrix`; it did not enable `shaderInt8` /
   `storageBuffer8BitAccess`, producing SPIR-V capability validation errors.
   Adding a `VkPhysicalDeviceVulkan12Features` chain resolves them.
4. **Epilogue reporting bug.** For the FP32-epilogue variant, `ok` was never set
   from `mism`, so real mismatches were printed as `PASS` and counted in a fake
   9/9. The fix sets `ok = (mism == 0)` and prints the mismatch count.
5. **Non-standard API (not the crash).** The harness declared and `dlsym`'d
   `vkGetPhysicalDeviceQueueProperties`, which is not exported by RADV or
   lavapipe and is not in the header; `dlsym` returned NULL and the harness fell
   back to queue family 0. Production `src/compute.c` already uses the correct
   `vkGetPhysicalDeviceQueueFamilyProperties`. The harness now calls that
   function directly and selects a compute family.

After these fixes the harness runs to completion: **7/7 integer (`EPIL=0`) cases
are bit-exact** against the CPU int64 reference (16×16×16 row/col, K32,
32×32×32 row/col multi-tile, and the all-−128 edge case). Both
`EPIL=1` float-scale cases still fail, but for a separate harness reason:
`vkUpdateDescriptorSets` receives invalid buffer handles for epilogue bindings
2–4 (`0x0`, `0x2a`, `0x4`), so the output buffer stays zero. That is an open
harness defect, not a measured driver failure; the float epilogue path is
therefore not validated.

The diagnostic `spirv-dis` output contains `OpCooperativeMatrixMulAddKHR` with
`coopmat<int8_t>`/`coopmat<int>`; the device advertises int8 16×16×16→int32
cooperative matrices. An ISA-level WMMA/MFMA instruction dump was not captured
in this pass.

**Conclusion:** the compute-pipeline failure was caused by the diagnostic
harness's own invalid pipeline/descriptor setup, not by the Vulkan loader, RADV
or lavapipe. No driver or loader replacement is warranted, and the loader should
not be described as defective without such evidence.

## ENV04 — recovery acceptance and FP16 inference

- Smoke: 12/12 fresh-process passes on RADV RX 9070 and lavapipe (3 runs per
  backend/variant), validation layer on, zero validation errors.
- FP16 Citron inference: 16K/32 ordinary profile on the RX 9070 (Vulkan index 1,
  DRM card1), default FP16 with no
  `CITRON_RDNA4_PREFILL_MATH`/INT8 acknowledgement set. HTTP `200`, graph
  ready, 16 prompt tokens, 32 generated tokens, `finish_reason: length`,
  decode ~119.26 tok/s. Startup log confirms the RX 9070 and int8 coop-mat
  capability exposure; the default path remains FP16.

## Open items

- `EPIL=1` harness descriptor defect (invalid buffer handles 0x0/0x2a/0x4)
  blocks validation of the float-scale epilogue.
- ISA-level WMMA/MFMA instruction dump not captured.
- Production INT8 kernel, packed IQ3 reconstruction and performance work are
  untouched by this P0 and remain per PR #23/STATE.md.
