#!/usr/bin/env bash
# Build the standalone Vulkan compute smoke test (plain + ASan/UBSan).
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p build

glslc --target-env=vulkan1.3 -o build/trivial.spv trivial.comp
glslc --target-env=vulkan1.3 -o build/dataflow.spv dataflow.comp

if command -v spirv-val >/dev/null 2>&1; then
    for spv in build/trivial.spv build/dataflow.spv; do spirv-val "$spv"; done
else
    glslangValidator trivial.comp dataflow.comp
fi

CC=${CC:-gcc}
$CC -std=c11 -Wall -Wextra -Werror -O2 \
    vulkan_compute_smoke.c -lvulkan -o build/smoke
$CC -std=c11 -Wall -Wextra -Werror -g -O1 \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    vulkan_compute_smoke.c -lvulkan -o build/smoke-asan

echo "built: build/smoke, build/smoke-asan, build/trivial.spv, build/dataflow.spv"
