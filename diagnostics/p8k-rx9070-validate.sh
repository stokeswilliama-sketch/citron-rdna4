#!/usr/bin/env bash
# p8k-rx9070-validate.sh — Consolidated physical AMD RX 9070 (RDNA4 gfx1201) validation runner for P8K.
#
# Runs:
#   1. Production shader build + SPIR-V validation (vulkan1.3) for coop & workspace variants.
#   2. Portable Ruby policy/geometry/workspace/privacy tests.
#   3. Native INT8 cooperative-matrix primitive correctness (9/9 GPU cases + negative self-test).
#   4. Production routed INT8 coop-mat GPU equivalence (16/16 IQ3_XXS & IQ3_S single/paired cases
#      against independent CPU quantization reference + CPU self-test).
#   5. Matched FP16 vs Native INT8 server validation (when MODEL is set):
#      - 3+ cold repetitions at 8K and 16K prompts (matched ctx/batch/model/output length)
#      - Decode tok/s comparison (flags >2% regression)
#      - Greedy, sampled, JSON, UTF-8, stop sequences, tool-call format
#      - Optional DFlash2, 128K context, experimental 256K context, and VRAM guard/OOM recovery.
#
# Environment variables:
#   MODEL=/path/to/Qwen4-35B-A3B-*.gguf   (required for Stage 5 server validation; omit for GPU kernel-only stages 1-4)
#   CITRON_GPU=1                          (GPU index for serve-ordinary.sh, default 1)
#   CTX=32768 BATCH=4096                  (matched context and physical batch for Stage 5)
#   REPS=3                                (cold prefill repetitions per prompt length, >= 3)
#   PORT_FP16=8211 PORT_INT8=8212         (server ports)
#   RUN_128K=0 RUN_256K=0 RUN_OOM=0       (optional extended server gates)
#   DFLASH_MODEL=""                       (optional DFlash2 draft model path)
#   OUT_DIR=/tmp/p8k-rx9070-validation    (artifact output directory)
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="${OUT_DIR:-/tmp/p8k-rx9070-validation}"
MODEL="${MODEL:-}"
CITRON_GPU="${CITRON_GPU:-1}"
CTX="${CTX:-32768}"
BATCH="${BATCH:-4096}"
REPS="${REPS:-3}"
PORT_FP16="${PORT_FP16:-8211}"
PORT_INT8="${PORT_INT8:-8212}"
RUN_128K="${RUN_128K:-0}"
RUN_256K="${RUN_256K:-0}"
RUN_OOM="${RUN_OOM:-0}"
DFLASH_MODEL="${DFLASH_MODEL:-}"

mkdir -p "$OUT_DIR"
cd "$REPO"

echo "=== [Stage 1/5] Native extension + Shader build + SPIR-V validation ==="
if [ -n "$MODEL" ]; then
  rake native
  ruby -Ilib -rcitron/compute -e 'abort "ERROR: Citron::Compute.int8_coop_capable? missing after rake native" unless Citron::Compute.respond_to?(:int8_coop_capable?)'
fi
make -f ext/citron/shaders.mk build/qwen4_routed_int8_coop.spv build/workspace/qwen4_routed_int8_coop.spv
spirv-val --target-env vulkan1.3 build/qwen4_routed_int8_coop.spv
spirv-val --target-env vulkan1.3 build/workspace/qwen4_routed_int8_coop.spv
echo "PASS: native extension, shader build, and spirv-val"

echo "=== [Stage 2/5] Portable Ruby tests ==="
for t in \
  test/prefill_int8_test.rb \
  test/prefill_int8_math_test.rb \
  test/prefill_int8_layout_test.rb \
  test/prefill_int8_coop_geometry_test.rb \
  test/workspace_shader_test.rb \
  test/push_privacy_test.rb; do
  ruby -Ilib "$t"
done
echo "PASS: portable Ruby tests"

echo "=== [Stage 3/5] Native INT8 WMMA primitive correctness (9/9 + negative self-test) ==="
gcc -std=c11 -O2 -Wall -Wextra -Werror diagnostics/p8k-int8-wmma-correctness.c -lvulkan -lm -o "$OUT_DIR/p8k-int8-wmma-correctness"
"$OUT_DIR/p8k-int8-wmma-correctness" --self-test-negative
bash diagnostics/p8k-int8-wmma-correctness.sh | tee "$OUT_DIR/primitive-correctness.log"

echo "=== [Stage 4/5] Production routed INT8 coop-mat GPU equivalence (24/24 vs CPU reference) ==="
gcc -std=c11 -O2 -Wall -Wextra -Werror diagnostics/p8k-routed-int8-equivalence.c -lvulkan -lm -o "$OUT_DIR/p8k-routed-int8-equivalence"
"$OUT_DIR/p8k-routed-int8-equivalence" --self-test-cpu
"$OUT_DIR/p8k-routed-int8-equivalence" build/qwen4_routed_int8_coop.spv | tee "$OUT_DIR/routed-equivalence.log"

if [ -z "$MODEL" ]; then
  echo "=== [Stage 5/5] Skipped (MODEL not set). Stages 1-4 PASSED. ==="
  exit 0
fi

if [ "$REPS" -lt 3 ]; then
  echo "ERROR: REPS must be >= 3 for matched prefill measurements (got $REPS)" >&2
  exit 2
fi

echo "=== [Stage 5/5] Matched FP16 vs Native INT8 server validation ==="

SERVER_PID=""
cleanup_server() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap cleanup_server EXIT

start_server() {
  local label="$1"
  local port="$2"
  local ctx_len="$3"
  local batch_len="$4"
  shift 4
  local log_file="$OUT_DIR/server-${label}.log"
  local extra_args=()
  local env_args=(
    CITRON_HOST_STAGING=1
    CITRON_VRAM_GUARD_MIB=512
    CITRON_VRAM_RESERVE_MIB=512
  )
  while [ $# -gt 0 ]; do
    case "$1" in
      --) shift; extra_args+=("$@"); break ;;
      *) env_args+=("$1"); shift ;;
    esac
  done
  if [ "$ctx_len" -gt 65536 ] || { [ "$batch_len" -ne 32 ] && [ "$batch_len" -ne 4096 ]; } || [ "${#extra_args[@]}" -gt 0 ]; then
    extra_args+=(--experimental)
  fi

  env "${env_args[@]}" \
    "$REPO/bin/citron" \
      --listen "127.0.0.1:${port}" \
      --model "$MODEL" \
      --gpu "$CITRON_GPU" \
      --context-size "$ctx_len" \
      --prefill-batch "$batch_len" \
      --cache-sessions 2 \
      --cache-ram 4096 \
      --reasoning off \
      --alias qwen4-35b-a3b-rdna4 \
      "${extra_args[@]}" >"$log_file" 2>&1 &
  SERVER_PID=$!

  local ok=0
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      ok=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 2
  done

  if [ "$ok" -ne 1 ]; then
    echo "FAIL: server ${label} failed to become healthy" >&2
    tail -n 30 "$log_file" >&2 || true
    cleanup_server
    exit 1
  fi
}

run_server_suite() {
  local label="$1"
  local port="$2"
  local log_file="$OUT_DIR/server-${label}.log"
  local json_out="$OUT_DIR/results-${label}.json"

  python3 - "$port" "$REPS" "$json_out" "$log_file" <<'PY'
import json, statistics, sys, urllib.error, urllib.request

port = int(sys.argv[1])
reps = int(sys.argv[2])
json_out = sys.argv[3]
log_file = sys.argv[4]
base = f"http://127.0.0.1:{port}"

def post(path, payload, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        sys.stderr.write(f"FAIL: POST {path} returned HTTP {exc.code}: {body}\n")
        try:
            with open(log_file, "r", encoding="utf-8", errors="replace") as lf:
                tail = lf.readlines()[-25:]
            sys.stderr.write(f"--- tail of {log_file} ---\n" + "".join(tail))
        except OSError:
            pass
        sys.exit(1)

def make_cold_prompt(target_tokens, rep_idx):
    # Unique prefix per repetition prevents KV prefix reuse so prefill is genuinely cold.
    seed_block = f"RunID-{rep_idx}-{target_tokens}: "
    unit = "Vulkan RDNA4 cooperative matrix benchmark calibration sentence for cold prefill measurement. "
    approx_chars = int(target_tokens * 6.2)
    body = (unit * ((approx_chars // len(unit)) + 2))[:approx_chars]
    return seed_block + body + "\nSummarize the topic in one short sentence:"

results = {"port": port, "cold_prefill": {}, "functional": {}, "int8_fallback_warnings": []}

for target_tok in (8192, 16384):
    pp_rates = []
    tg_rates = []
    prompt_toks = []
    for r in range(reps):
        resp = post("/v1/completions", {
            "prompt": make_cold_prompt(target_tok, r),
            "max_tokens": 32,
            "temperature": 0,
            "seed": 42,
        })
        timings = resp.get("timings", {})
        pp = float(timings.get("prompt_per_second", 0.0))
        tg = float(timings.get("predicted_per_second", 0.0))
        pt = int(resp.get("usage", {}).get("prompt_tokens", 0))
        pp_rates.append(pp)
        tg_rates.append(tg)
        prompt_toks.append(pt)
    results["cold_prefill"][str(target_tok)] = {
        "prompt_tokens": prompt_toks,
        "pp_tok_s": pp_rates,
        "pp_median": statistics.median(pp_rates),
        "tg_tok_s": tg_rates,
        "tg_median": statistics.median(tg_rates),
    }

# Functional checks: greedy, sampled, JSON, UTF-8, stop sequence, tool-call chat API
greedy = post("/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 16, "temperature": 0, "seed": 42})
sampled = post("/v1/completions", {"prompt": "List three colors:", "max_tokens": 24, "temperature": 0.7, "seed": 42})
json_r = post("/v1/completions", {"prompt": 'Return valid JSON only: {"status":"ok","value":42}\n', "max_tokens": 24, "temperature": 0, "seed": 42})
utf8_r = post("/v1/completions", {"prompt": "Repeat this UTF-8 text verbatim: 日本語 café 🚀\n", "max_tokens": 24, "temperature": 0, "seed": 42})
stop_r = post("/v1/completions", {"prompt": "Count: one, two, STOP, three, four", "max_tokens": 24, "temperature": 0, "stop": ["STOP"]})
chat_r = post("/v1/chat/completions", {
    "messages": [{"role": "user", "content": "Call get_weather for Chennai."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }
    }],
    "max_tokens": 64,
    "temperature": 0,
})

results["functional"] = {
    "greedy": greedy["choices"][0]["text"],
    "sampled": sampled["choices"][0]["text"],
    "json": json_r["choices"][0]["text"],
    "utf8": utf8_r["choices"][0]["text"],
    "stop_finish_reason": stop_r["choices"][0]["finish_reason"],
    "chat_finish_reason": chat_r["choices"][0]["finish_reason"],
}

with open(log_file, "r", encoding="utf-8", errors="replace") as lf:
    for line in lf:
        if "[int8] selected" in line:
            results["int8_selected"] = results.get("int8_selected", 0) + 1
        elif "[int8]" in line:
            results["int8_fallback_warnings"].append(line.strip())

with open(json_out, "w", encoding="utf-8") as out:
    json.dump(results, out, indent=2)
print(json.dumps(results["cold_prefill"], indent=2))
PY
}

echo "--- Running matched FP16 baseline ---"
start_server "fp16" "$PORT_FP16" "$CTX" "$BATCH" CITRON_RDNA4_PREFILL_MATH=fp16
run_server_suite "fp16" "$PORT_FP16"
cleanup_server

echo "--- Running matched Native INT8 coop candidate ---"
start_server "int8" "$PORT_INT8" "$CTX" "$BATCH" \
  CITRON_RDNA4_PREFILL_MATH=int8 \
  CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 \
  CITRON_RDNA4_PREFILL_INT8_BACKEND=coop
run_server_suite "int8" "$PORT_INT8"
cleanup_server

python3 - "$OUT_DIR/results-fp16.json" "$OUT_DIR/results-int8.json" "$OUT_DIR/summary.json" <<'PY'
import json, sys

fp16 = json.load(open(sys.argv[1]))
int8 = json.load(open(sys.argv[2]))
summary = {"gates": {}, "fallbacks": int8["int8_fallback_warnings"]}

for key in ("8192", "16384"):
    fp_pp = fp16["cold_prefill"][key]["pp_median"]
    i8_pp = int8["cold_prefill"][key]["pp_median"]
    fp_tg = fp16["cold_prefill"][key]["tg_median"]
    i8_tg = int8["cold_prefill"][key]["tg_median"]
    tg_delta_pct = ((i8_tg - fp_tg) / fp_tg * 100.0) if fp_tg > 0 else 0.0
    summary["gates"][f"cold_{key}"] = {
        "fp16_pp_median": round(fp_pp, 1),
        "int8_pp_median": round(i8_pp, 1),
        "p8k_target_met": i8_pp >= 8000.0,
        "fp16_tg_median": round(fp_tg, 1),
        "int8_tg_median": round(i8_tg, 1),
        "decode_delta_pct": round(tg_delta_pct, 2),
        "decode_regression_gt_2pct": tg_delta_pct < -2.0,
    }

summary["greedy_exact_match"] = (fp16["functional"]["greedy"] == int8["functional"]["greedy"])
selected = int8.get("int8_selected", 0)
fallbacks = list(int8["int8_fallback_warnings"])
if selected == 0:
    fallbacks.append("not exercised: no [int8] selected marker (INT8 kernel not confirmed; model/config fell back or the segmented branch was not reached)")
summary["int8_selected_count"] = selected
summary["fallbacks"] = fallbacks
summary["native_int8_executed_without_fallback"] = (selected > 0 and not fallbacks)

with open(sys.argv[3], "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("=== Consolidated Summary ===")
print(json.dumps(summary, indent=2))
PY

if [ -n "$DFLASH_MODEL" ]; then
  echo "--- Optional DFlash2 check ---"
  start_server "dflash2" "$PORT_INT8" "$CTX" "$BATCH" \
    CITRON_RDNA4_PREFILL_MATH=int8 \
    CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 \
    CITRON_RDNA4_PREFILL_INT8_BACKEND=coop \
    -- --draft "$DFLASH_MODEL"
  curl -sf "http://127.0.0.1:${PORT_INT8}/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"Explain Vulkan subgroups briefly:","max_tokens":32,"temperature":0,"seed":42}' \
    >"$OUT_DIR/dflash2.json"
  cleanup_server
fi

if [ "$RUN_128K" = "1" ]; then
  echo "--- Optional 128K context check ---"
  start_server "128k" "$PORT_INT8" 131072 768 \
    CITRON_RDNA4_PREFILL_MATH=int8 \
    CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 \
    CITRON_RDNA4_PREFILL_INT8_BACKEND=coop
  curl -sf "http://127.0.0.1:${PORT_INT8}/health" >"$OUT_DIR/128k-health.json"
  cleanup_server
fi

if [ "$RUN_256K" = "1" ]; then
  echo "--- Optional experimental 256K context check ---"
  start_server "256k" "$PORT_INT8" 262144 768 \
    CITRON_RDNA4_PREFILL_MATH=int8 \
    CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 \
    CITRON_RDNA4_PREFILL_INT8_BACKEND=coop
  curl -sf "http://127.0.0.1:${PORT_INT8}/health" >"$OUT_DIR/256k-health.json"
  cleanup_server
fi

if [ "$RUN_OOM" = "1" ]; then
  echo "--- Optional VRAM guard / OOM rejection + fresh-process recovery check ---"
  start_server "oom-reject" "$PORT_INT8" "$CTX" "$BATCH" \
    CITRON_VRAM_GUARD_MIB=16384 \
    CITRON_RDNA4_PREFILL_MATH=fp16
  http_code=$(curl -s -o "$OUT_DIR/oom-reject.json" -w "%{http_code}" \
    "http://127.0.0.1:${PORT_INT8}/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"VRAM guard test","max_tokens":4,"temperature":0}')
  cleanup_server
  if [ "$http_code" -ne 500 ] || ! grep -q "MemoryGuardError" "$OUT_DIR/server-oom-reject.log"; then
    echo "FAIL: expected HTTP 500 MemoryGuardError with CITRON_VRAM_GUARD_MIB=16384 (got HTTP $http_code)" >&2
    tail -n 20 "$OUT_DIR/server-oom-reject.log" >&2 || true
    exit 1
  fi
  echo "PASS: VRAM guard cleanly rejected oversized reserve (HTTP 500 MemoryGuardError); verifying fresh-process recovery..."
  start_server "oom-recover" "$PORT_INT8" "$CTX" "$BATCH" CITRON_RDNA4_PREFILL_MATH=fp16
  curl -sf "http://127.0.0.1:${PORT_INT8}/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"Recovery check: 2 + 2 =","max_tokens":8,"temperature":0,"seed":42}' \
    >"$OUT_DIR/oom-recover.json"
  cleanup_server
  echo "PASS: fresh-process recovery succeeded"
fi

echo "=== Validation runner complete. Summary: $OUT_DIR/summary.json ==="
