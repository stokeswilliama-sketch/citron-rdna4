# ENV01 — standalone Vulkan compute smoke test

Minimal native Vulkan compute test using the official Vulkan headers and the
system loader. It deliberately shares no code with Citron (no Ruby FFI, no
Vulkan wrappers, no generated structures, no diagnostic harness).

## Variants

| Variant | Shader | Resources | Purpose |
|---|---|---|---|
| `primary` | `trivial.comp` | none | Pipeline creation + dispatch completion with a descriptor-free shader (no descriptors, no push constants, no cooperative matrices, no INT8). This isolates the environment's pipeline-creation path. |
| `dataflow` | `dataflow.comp` | one storage-buffer binding | Proves actual execution/output: writes `data[i] = i*3+1` for 4096 elements and the host checks every element. The only descriptor use. |

The shader is compiled with `glslc --target-env=vulkan1.3` and validated with
`spirv-val` (falling back to `glslangValidator`).

## Build

```sh
./build.sh
```

Produces `build/smoke` (warnings as errors, `-O2`) and `build/smoke-asan`
(`-fsanitize=address,undefined -fno-omit-frame-pointer -g`). Shader validation
runs as part of the build.

## Run

Device selection is by index or case-insensitive name substring; with no
argument and multiple devices it prefers a discrete AMD `0x7550` (RX 9070).
Validation layers are supplied through the standard loader environment, not by
the test binary:

```sh
# RX 9070 (RADV, GFX1201)
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/smoke --variant primary --spv build/trivial.spv

VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/smoke --variant dataflow --spv build/dataflow.spv

# lavapipe (software)
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/smoke --variant primary --spv build/trivial.spv --device-index 2
```

Use `--device-index N` or `--device <name-substring>` (the binary also accepts
`DEVICE_INDEX` / `DEVICE_NAME` environment variables). The binary prints every
physical device and the selected compute queue family.

Each invocation is a fresh process; run several times to check reproducibility.
ASan/UBSan build:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./build/smoke-asan --variant primary
```

## Output

Successful runs end with a line like:

```
RESULT PASS variant=dataflow device=AMD Radeon RX 9070 (RADV GFX1201) dispatch=64x64
```

Exit codes: `0` pass, `2` Vulkan/application failure, `3` device selection
failure.

## Scope and limits

- Tests compute pipeline creation, dispatch and (for `dataflow`) output
  correctness. It does not test INT8, cooperative matrices, descriptors beyond
  the single binding above, or production kernels.
- ASan/UBSan instrument host-side memory/UB only; they cannot see GPU memory.
- A pass on one backend is not a pass on another; run both.
