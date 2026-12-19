#!/usr/bin/env bash
# INT8 routed-prefill server validation (P8K).
#
# Root cause recorded 2026-12-19: the native INT8 coop/DP4A kernels support only
# IQ3_XXS/IQ3_S routed FFN gate/up (GGUF formats 18/21). The GSQ-RCO-IQ3_XXS and
# Swift variants ship IQ2_XXS gate/up (format 48), so PrefillPolicy.int8_routed_shader
# correctly declines and the segmented INT8 branch falls back to the routed WMMA.
# To exercise the coop kernel via the server, use a model with IQ3_XXS/IQ3_S
# gate/up (not present among the local variants) or extend the kernel to IQ2_XXS
# (out of scope; the shader explicitly supports IQ3_XXS/IQ3_S only).
#
# This harness uses the corrected launcher form (env VAR=... script CONTEXT BATCH PORT;
# no nested `env`) and fails hard when a server does not become healthy. It compares
# coop vs DP4A on the 32K/4096 profile. For the IQ2_XXS-gate/up models the outputs
# will be IDENTICAL via the routed-WMMA fallback, which is the correct behaviour, not
# a coop==DP4A equivalence result.
set -u
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
MODEL=${MODEL:-}
if [ -z "$MODEL" ]; then
  echo "set MODEL=/path/to/Qwen4-35B-A3B-*-00001-of-00002.gguf (do not commit local paths)" >&2
  exit 2
fi
PROMPT=${PROMPT:-$REPO/build/beta-current-fixtures/p32k.txt}
CTX=${CTX:-32768}; BATCH=${BATCH:-4096}; PORT=${PORT:-8212}

run() {
  name=$1; backend_env=$2; port=$3
  env CITRON_MODEL=$MODEL CITRON_GPU=1 \
      CITRON_RDNA4_PREFILL_MATH=int8 CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 \
      $backend_env \
      $REPO/deployment/rx9070/serve-ordinary.sh $CTX $BATCH $port > "/tmp/srv-$name.log" 2>&1 &
  local spid=$! ok=0
  for i in $(seq 1 150); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ok=1; break; }
    sleep 2
  done
  if [ "$ok" != 1 ]; then
    echo "$name: SERVER NOT HEALTHY"; tail -8 "/tmp/srv-$name.log"; kill $spid 2>/dev/null; exit 1
  fi
  python3 - "$PROMPT" "$port" "$name" <<'PY'
import json,sys,urllib.request
prompt=open(sys.argv[1]).read()
payload={"prompt":prompt,"max_tokens":16,"temperature":0,"seed":42}
req=urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/v1/completions",
    data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
r=json.load(urllib.request.urlopen(req,timeout=300))
open(f"/tmp/out-{sys.argv[3]}.txt","w").write(r["choices"][0]["text"])
print(sys.argv[3], "finish=", r["choices"][0]["finish_reason"],
      "prompt_tokens=", r["usage"]["prompt_tokens"],
      "pp_tok_s=", round(r["timings"]["prompt_per_second"],1))
PY
  kill $spid 2>/dev/null || true
  wait $spid 2>/dev/null || true
}

run coop "" 8212
run dp4a "CITRON_RDNA4_PREFILL_INT8_BACKEND=dp4a" 8213

echo "=== diff coop vs dp4a ==="
if diff -q /tmp/out-coop.txt /tmp/out-dp4a.txt >/dev/null; then echo IDENTICAL; else echo DIFFER; diff /tmp/out-coop.txt /tmp/out-dp4a.txt | head -20; fi
