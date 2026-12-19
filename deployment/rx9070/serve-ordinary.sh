#!/usr/bin/env bash

set -euo pipefail

usage() {
    echo "Usage: $0 CONTEXT BATCH [PORT]" >&2
    exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || usage

context=$1
batch=$2
port=${3:-8083}

: "${CITRON_MODEL:?Set CITRON_MODEL to first GGUF shard}"
: "${CITRON_GPU:?Set CITRON_GPU to RX 9070 Vulkan index}"

[[ -r "$CITRON_MODEL" ]] || {
    echo "Model file not readable" >&2
    exit 2
}

case "$context:$batch" in
    16384:32|32768:4096|65536:4096|131072:768|262144:768) ;;
    *) usage ;;
esac

[[ $port =~ ^[1-9][0-9]{0,4}$ ]] || usage
(( port <= 65535 )) || usage
[[ $CITRON_GPU =~ ^[0-9]+$ ]] || usage

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

source "$root/deployment/rx9070/ordinary-env.sh"
citron_ordinary_environment CITRON_MODEL CITRON_GPU

echo "Starting Citron-RDNA4 ordinary beta"
echo "Context: $context"
echo "Prefill batch: $batch"
echo "GPU: $CITRON_GPU"
echo "Port: $port"

# Opt into unvalidated extended contexts (>65536) or explicit CITRON_EXPERIMENTAL=1.
EXTRA=()
(( context > 65536 )) && EXTRA+=(--experimental)
[[ "${CITRON_EXPERIMENTAL:-0}" == "1" ]] && EXTRA+=(--experimental)

exec "$root/bin/citron" \
    --listen "127.0.0.1:$port" \
    --model "$CITRON_MODEL" \
    --gpu "$CITRON_GPU" \
    --context-size "$context" \
    --prefill-batch "$batch" \
    --cache-sessions 2 \
    --cache-ram 4096 \
    --reasoning off \
    --alias qwen4-35b-a3b-rdna4 \
    "${EXTRA[@]}"
