# Validation, release gates and privacy

This is the normative acceptance contract. [State](STATE.md) records what has passed; CI is not physical GPU evidence. Do not publish until every mandatory gate is satisfied at the final immutable candidate.

## Mandatory gates before publication

| Gate | Acceptance evidence |
|---|---|
| R0 identity | New independent non-fork repo, default main from a sanitized source snapshot, Issues enabled; original repo unchanged. |
| R1 build | Clean recursive clone with LFS smudging disabled and only the pinned LangFix v4 build checkpoint explicitly fetched and hash-verified; rake release_check passes (native, portable, Ruby suite, every production SPIR-V validated); clean-machine headless install. |
| R2 correctness | Representative [functional checks, CPU-only isolation regression and risk disposition](#r2-correctness-and-priority); final ordinary smoke and reusable evidence as specified below. No material correctness defect or unexplained critical divergence. |
| R3 physical fit | 16K/32K/64K near capacity (input plus output within cap) at approved batch, measured >=512 MiB reserve, no unintended spill, guard rejection and recovery. 3 repeats, 4096-output generation where room allows. |
| R4 server | Standalone API: cold/warm/session-isolated cache parity, JSON and SSE errors, monitoring before/during/after inference, alias, cancellation and rewind/edited prompts, graceful shutdown/restart and GPU resource release. Final 30 min minimum soak + 50 requests; no OOM, stale state or sustained memory growth. llama-swap is optional. |
| R5 supply chain | Review pinned dependencies/notices, source-only tag, reproducible source checksum and commit pin, CI passed at candidate SHA, no weights/secrets, redacted evidence. |
| R6 publication | Maintainer verifies all prior gates on same immutable candidate SHA; create annotated v0.1.0-beta.1 tag; mark GitHub release prerelease. Do not tag if any gate failed or unknown. |

A 128K ordinary smoke is historical evidence only. No XTX physical validation is required for the RX 9070-only beta. See [project scope](PROJECT.md) for performance policy.

## P8K INT8 production validation status (2026-12-19)

The compiler/environment investigations are closed: the toolchain claims were
refuted (both compilers compile/validate; identical coop-mat SPIR-V), ENV01–ENV04
passed (12/12 fresh-process smoke on RADV+lavapipe with validation; 9/9 harness
integer/FP32 bit-exact), and no loader/driver defect was found. The native INT8
cooperative-matrix routed shader (`shaders/qwen4_routed_int8_coop.comp`) fixes
FIX01–FIX08 (staging bounds, per-subgroup scratch, row/column ownership,
single-projection guard, inactive tiles, accumulator) and is built/integrated;
FIX09 (device int8 coop-mat capability gate, `int8_capable?`) and FIX10 (explicit
warning instead of silent fallback for unsupported explicit INT8, with a reason)
are added and tested. Runtime hardware capability enforcement is wired end-to-end (`citron_int8_coop_capable`
in `src/compute.c`, `Compute.int8_coop_capable?` in `ext/citron/compute.c`, and
pre-submission FP16 fallback in `Graph#run` / `Qwen4#resolve_prompt_kernel`), the
integer mismatch pass/fail gate in `diagnostics/p8k-int8-wmma-correctness.c` is fixed
and verified with `--self-test-negative`, and `diagnostics/p8k-routed-int8-equivalence.c`
+ `diagnostics/p8k-rx9070-validate.sh` provide consolidated physical RX 9070 validation.
Portable geometry/policy/math/layout tests and C host self-tests pass. What remains OPEN
(no gate is closed or waived): physical RX 9070 execution of GPU routed-kernel
equivalence vs the independent CPU reference, wave32 dispatch verification on hardware,
the 8,000 tok/s cold 8K–16K target, and matched FP16 vs native INT8 server validation on a model with
IQ3_XXS/IQ3_S gate/up — the available GSQ-RCO/Swift models have mixed IQ2_*
gate/up (only blk.7 IQ3_S), so they correctly fall back (now explicitly warned).
These are production-candidate blockers, not beta R0–R6 gate changes.

## R2 correctness and priority

Prioritize user impact over numerical equivalence. This policy applies to the ordinary beta only.

| Priority | Meaning | Disposition |
|---|---|---|
| P0 | Critical safety, corruption, isolation or crash defect | Block; fix before release |
| P1 | Material inference or required functionality failure | Block; fix or explicitly narrow supported scope |
| P2 | Reproducible numerical difference or bounded limitation without demonstrated material failure in the supported scope | Focused validation and explicit maintainer risk acceptance; deeper work conditionally deferred |
| P3 | Optional universal parity, new engines or deeper numerical research | Post-beta |

**Required R2 validation (focused):**

- **Functional acceptance:** verify representative ordinary greedy expected output, valid sampled generation, expected UTF-8 text, JSON semantics, tool name/arguments and stop behavior with fixed synthetic fixtures and predeclared expected results. Include the implicated UTF-8/JSON functional cases where applicable. Run the full feature set on a representative supported profile; verify stable greedy/valid output and operation of all three supported ordinary profiles with existing R2/R3/R4 evidence. No new exhaustive feature-by-profile Cartesian matrix is required. A short final-candidate ordinary functional smoke (same-configuration greedy expected result and valid sampled output) remains mandatory; run any additional feature checks whose previous evidence is missing or invalidated.
- **CPU reference isolation:** verify actual CPU-only scheduling, not only a CPU configuration flag, using the existing structured auditor. If valid audit evidence is reusable, do not repeat it. Otherwise use the bounded isolation-only diagnostic; it retains the audited/unaudited reference check and strict greedy reference evidence without running GPU numerical comparisons. Set CITRON_MODEL to the validated first shard (not the PLE/second shard); the matching second shard must be alongside it. Build the pinned reference executables if not already built for the relevant source:

      : "${CITRON_MODEL:?Set the validated first GGUF shard ending in -00001-of-00002.gguf}"
      JOBS=8 rake reference
      python3 diagnostics/issue8/run.py --model "$CITRON_MODEL" --cpu-isolation-only

  Exit 0 from this mode verifies the CPU isolation regression only, not R2 acceptance or CPU/GPU parity. Use the exact pinned model and built source; retain diagnostics under ignored build directories. Portable control-flow tests: `python3 -B -m unittest discover -s test -p issue8_isolation_mode_test.py`.
- **Production dispatch coverage:** exercise actual ordinary widths 32 and 4096 where applicable, not just configured batch labels. Reuse final R3 near-capacity runs and applicable R4 cache/server schedule evidence rather than repeating a separate numeric parity sweep. If actual-width or relevant functional evidence is missing, run the smallest applicable representative fixture and record what it exercises.
- **Evidence reuse:** retain verifiable prior passing functional and CPU-isolation evidence when relevant inference/reference/API code, dependencies, model/PLE, driver, configuration, fixtures and test criteria are unchanged. Record the original source/evidence and justification on the final candidate; rerun affected checks for meaningful changes or missing provenance. Do not repeat expensive diagnostics solely for documentation or reporting changes. Do not treat short smoke as evidence for unexercised wide-batch or cache paths.
- Retain all known [#6](https://github.com/tmasabari/citron-rdna4/issues/6) GPU scalar/batch and [#8](https://github.com/tmasabari/citron-rdna4/issues/8) CPU/GPU numerical comparisons (historically 20/23 top-1 matches; positions 2, 14, 19 differ). No mandatory rerun of the full comparison, dense/sparse or layer trace merely to reproduce known discrepancies. Rerun only targeted diagnostics if relevant code/reference changes invalidate the risk evidence, or focused functional tests expose a possible material failure. Strict optional numerical diagnostics retain their failure reporting; preserve exact parity for required deterministic fixtures, cache reuse and explicitly lossless paths. A changed valid token across different arithmetic paths is not itself a critical defect; small margins and other engines are not acceptance evidence.

**Conditional disposition:** #6 and #8 remain open, provisional P2. After the mandatory focused checks and evidence-reuse review, record the remaining numerical differences and limitations, evidence-based severity and explicit maintainer risk acceptance. Only then is the deferred numerical research non-blocking. Any material failure, unexplained critical divergence or missing required evidence blocks R2. Do not relax existing tests, thresholds or guards or claim universal CPU/GPU or cross-batch parity. The full issue8 comparison remains available as an optional research/defect diagnostic.

## Conditional post-beta deferrals

For 0.1.0-beta.1, the maintainer has selected the following remaining research/hardening for conditional post-beta deferral. Selection is not final residual-risk acceptance. Record the candidate evidence and explicit acceptance in [STATE.md](STATE.md) before closing the applicable gate.

| Tracking | Deferred work | Mandatory before beta |
|---|---|---|
| [#6](https://github.com/tmasabari/citron-rdna4/issues/6) (P2 provisional) | Full scalar/batch numerical root cause and universal batch invariance | Focused functional and actual-width coverage above; reuse known discrepancy evidence if applicable. Keep issue open. |
| [#8](https://github.com/tmasabari/citron-rdna4/issues/8) (P2 provisional) | Exhaustive CPU/GPU layer-by-layer numerical equivalence | CPU-only isolation regression and focused functional checks above; reuse comparison evidence where applicable. Keep issue open. Full comparison/deep capture is optional unless needed to diagnose a blocker. |
| [PR #11](https://github.com/tmasabari/citron-rdna4/pull/11) residual hardening (P2 provisional within trusted-local scope) | Aggregate HTTP body-memory budgeting and slow/long-client slot fairness | Preserve 128 MiB per-request and eight-client limits, rejection/error handling, local-only security boundary, HTTP regression coverage, monitoring/disconnect recovery and R4 soak; complete R5 security review. Accept documented residual risk only for trusted loopback, single-user use. PR stays merged. |

Any P0/P1 defect, material failure or missing mandatory evidence blocks release. Do not make numeric diagnostic failures pass, weaken existing tests or request/memory guards, or widen the supported security boundary. The [security policy](../SECURITY.md) remains in effect. [#19](https://github.com/tmasabari/citron-rdna4/issues/19) is mandatory R3 work, not a deferral.

## Native CI dependency provisioning

The native CI checkout disables LFS hydration (`lfs: false` and `GIT_LFS_SKIP_SMUDGE=1`) for the parent and recursive submodules. Git LFS is initialized locally in the LangFix submodule with smudging and hook installation disabled. The sole build-dependency exception to the no-automatic-model-download policy is the explicit, root-relative pull of `/langfix_v4.pt` in the pinned `deps/qwen4-langfix` submodule, with an empty exclude filter. The checkout leaves other LFS objects, including the older LangFix v3c checkpoint, unhydrated. CI verifies the v4 SHA-256 before running the unchanged `JOBS=4 rake release_check`; `ext/citron/langfix.rb` verifies it again before packing. A missing or incorrect checkpoint fails the job. Portable CI and source-only packaging do not need the checkpoint; no runtime GGUF weights are downloaded.

## Local execution

From clean clone, fetch the pinned LangFix LFS object (`git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt`), stop all other GPU engines. Set CITRON_MODEL and CITRON_GPU to verified values. Capture git rev-parse HEAD, git submodule status --recursive, ruby -v, glslc --version, vulkaninfo --summary, lspci, model SHA256, DRM card and idle VRAM/GTT. Run JOBS=8 rake release_check and diagnostics/rx9070-matrix.rb --help before using pinned exact CLI. Run ordinary matrix at 16/32/64K with batch 32/4096/4096; use distinct fixed synthetic near-limit fixtures plus stable reference oracle. Include 22K/4096-output at 32K or 64K, 3 warmup-excluded repeats per configuration.

Start each profile sequentially via deployment/rx9070/serve-ordinary.sh; run ruby diagnostics/rx9070-api-smoke.rb and ruby diagnostics/beta-api-smoke.rb. Test genuine disconnected SSE, prompt edits, context overrun, competing GPU allocation guard with safe controlled limits, sampled generation and repeated requests. Capture actual peak VRAM/GTT, process RSS and per-request counters. Stop each owned standalone server gracefully; verify exit, resource release and fresh-process restart/smoke. Run llama-swap config validation and actual switching only if choosing to validate that optional integration. Record failure details rather than masking errors.

Run security review of network surface, GGUF trust boundary, logs, HTTP request validation, and dependency licenses; fix critical findings before publishing. CI is not GPU evidence. Record exact commands, source hash, model hashes, driver, fixture hashes, outcomes and redacted logs in docs/STATE.md or linked evidence. For unresolved correctness, apply the R2 disposition above; narrow supported mode with owner approval or keep release blocked if material risk remains.

## Physical validation and reproduction

### 1. Verify build and source

```sh
git lfs install --skip-repo
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt
git rev-parse HEAD
JOBS=8 rake release_check
ruby diagnostics/check-public-tree.rb
ruby diagnostics/check-public-history.rb
```

No GPU inference is needed for build CI. Record actual driver/device properties locally. Set CITRON_MODEL, CITRON_GPU and CITRON_DRM_CARD (matching selected GPU sysfs directory) using local enumeration. Stop other GPU engines. Use a clean shell with ordinary flags.

### 2. Run a reproducible ordinary benchmark

Set PROMPT to a preformatted synthetic raw prompt file, actual length within context minus generation. Do not pass private chats. With explicit context/batch and mode, the matrix avoids historical experimental defaults:

```sh
export CITRON_HOST_STAGING=1 CITRON_VRAM_GUARD_MIB=512 CITRON_VRAM_RESERVE_MIB=512
ruby diagnostics/rx9070-matrix.rb --modes ordinary \
  --model "$CITRON_MODEL" --gpu "$CITRON_GPU" --drm-card "$CITRON_DRM_CARD" \
  --prompt "$PROMPT" --contexts 32768 --batches 4096 \
  --limit 256 --warmups 1 --repeats 3 --temperature 0 --seed 42 --hash-models
```

Use --dry-run to inspect the planned commands. Run separately at 16384/32 and 65536/4096 with matching prompt fixtures. Use explicit --experimental on both the matrix and direct benchmark wrapper for research modes; inspect --dry-run first. Ordinary acceptance does not opt in. The historical default matrix includes experiments, so specify --modes ordinary and explicit context/batch or explicitly opt in. For the full gate driver set CITRON_PROMPT_16K, CITRON_PROMPT_32K, CITRON_PROMPT_64K, CITRON_PROMPT_22K to synthetic fixtures sized by the actual tokenizer (near-capacity within 2048 tokens and leave 256 output; 20K–24K fixture allows 4096 output).

```sh
bash diagnostics/beta-acceptance.sh
```

The driver checks model hashes, builds/tests, sequential matrix, exact output count and sampled VRAM reserve, API and soak. Output stays under ignored build directories. Early EOS is not a sustained generation pass.

### Issue #7: Prefix-cache schedule parity

The ordinary server binds graphs with `prompt_tokens: nil` (issue #5).
That does not make incremental execution batch invariant: for example,
64 prefetched tokens dispatch as `[32,32]` from cold state, whereas
23 scalar tokens followed by a 41-token extension dispatch as
`[1 × 23,32,1 × 9]`. This occurs with the ordinary default tails
(reusable experimental tails are not required). The boundary excludes the
scalar completion head. The portable cache tests now track ordered recurrent
lineage separately from attention rows, including parked sessions, edits,
checkpoint eviction, and zero host budget. They establish the scheduling
difference, not a numerical defect in the GPU kernels.

On the reviewed, clean, built candidate, stop other GPU engines and explicitly
confirm the Vulkan index and DRM card refer to the same RX 9070:

```sh
# Set CITRON_MODEL, CITRON_GPU, CITRON_DRM_CARD as above.
ruby diagnostics/check-prefix-cache-parity.rb --confirm-exclusive-gpu
```

The diagnostic runs the same ordinary `PromptCache` used by the HTTP server,
with exact synthetic token IDs rather than lossy detokenized text. It uses
all three supported profiles, standard checkpoint span 8192, two sessions,
4096 MiB host budget and 512 MiB guard/reserve. For each profile and each of two synthetic fixtures (prose and structured UTF-8) it compares
33 cold versus live/parked/edited paths (198 comparisons total), with prefixes around
31/32/33, 511/512/513, 4095/4096/4097 and 8191/8192/8193, including
23→64 and an actual generated-primer case. Cold means forced no-reuse
and verified zero cached tokens, on a resident graph initially opened
fresh for that profile. Exact emitted token IDs and length/EOG termination
must match; an empty completion, missed restoration, incomplete trace,
wrong cache count, or sampled headroom below reserve invalidates the run.
Parity is exact emitted token IDs plus length/EOG termination. Candidate-head
byte hashes are separately compared as numerical evidence: equal tokens do not
imply equal logits, and hash differences are recorded but do not by themselves
fail a run. Any parity mismatch is recorded and returns nonzero; no parity
threshold is relaxed.

For rapid screening, use the explicit smoke mode on the same clean candidate:

```sh
ruby diagnostics/check-prefix-cache-parity.rb --confirm-exclusive-gpu --smoke
```

Smoke runs one 32K/4096 ordinary profile and the structured UTF-8 fixture:
11 exact-token comparisons across the 23→64 counterexample, 4095 and 4097
physical batch boundaries, edits before and after checkpoint 8192, live and
parked restore paths, and a generated-primer extension. It retains the
512 MiB sampled reserve, exact termination and trace checks, and records
the mode and planned/completed counts in the evidence. A smoke pass is
only a screening result, not full Issue #7 or release-gate acceptance.
Use the default full matrix before final closure.

Evidence under ignored `build/issue7/` includes source/submodule and model
hashes, selected Vulkan driver/device, exact cache counts, ordered dispatch
and rewind/transfer events, emitted IDs, diagnostic request elapsed time (not a throughput benchmark), and boundary
VRAM/GTT/RSS samples. The samples are not continuous peak measurements or
an allocation ledger. Inspect them with the ordinary physical memory/soak
checks; do not publish raw paths or logs. This directly tests the server
cache engine, not HTTP serialization/SSE, DFlash2, independent reference
logits, sustained generation, or R2/R4 closure. Experimental DFlash2 has
portable control-flow coverage only.

If cache-induced output divergence is reproduced, isolate the first
incompatible dispatch and restore only a checkpoint whose complete
dispatch lineage equals the corresponding cold prefix; otherwise replay
from zero. Alignment alone is insufficient (multiple dispatch widths and
non-aligned checkpoints). Validate the resulting candidate against this
matrix without relaxing acceptance; measure matched prefill/cache/decode
throughput and memory before enabling any production replay policy.
Until physical evidence exists, keep production reuse and its memory
guards unchanged.

### Verified results (2026-12-17, source fe7167a)

Smoke run 20261217T201123-876937: 11/11 comparisons, 0 mismatches, one
profile closed. Full run 20261217T201454-877431: 198/198 comparisons across
the three profiles (16384/32, 32768/4096, 65536/4096) and both fixtures
(prose, structured), 0 mismatches, three profile closures; both runs exited 0
with status lines whose planned and completed counts match. Environment: clean
committed source at fe7167a, pinned submodule checkouts, model SHA-256
6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 and
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4, Mesa 26.2.4
RADV GFX1201 (Vulkan 1.4.354), 512 MiB guard sampled intact, 4096 MiB host
budget, two sessions. No parity mismatch was observed, so no production fix,
replay policy, or performance trade-off was introduced; production inference
code, performance, and memory guards are unchanged. The documentation-only
commits after fe7167a do not alter the verified code SHA. An intermediate
partial run (20261217T200138-874990: 61 comparisons, 0 mismatches, incomplete)
and an empty aborted run (20261217T195607-874265) are retained for provenance
but are not final evidence. Scope and limitations: exact PromptCache engine
parity with synthetic token IDs on this candidate only; not HTTP/SSE, not
sustained generation, not independent reference-logit certification, and not
R2/R4 closure (#5 and #7 are closed; #6 and #8 remain open). Re-run the full matrix if
code, model, driver, profile, or guard configuration changes; smoke is
screening only.

### 3. Required acceptance

- Complete the R2 functional checks and recorded disposition for #6/#8 above; do not claim full numerical parity. Record the separate trusted-local residual-risk disposition for PR #11 under R4/R5.
- Near-limit actual inference at all three ordinary profiles, three repetitions, headroom at least configured 512 MiB, guard rejection/recovery, no silent fallback.
- JSON/SSE, cache edit/rewind/isolation, stop, sampled generation, real disconnect and recovery, standalone graceful shutdown/restart and resource release; at least 30 minutes and 50 requests on long profile, memory trend review. llama-swap switching is optional compatibility validation.
- Final clean install and CI, security/license/source-only release checks.

Use [beta gate contract](#mandatory-gates-before-publication) for exact release criteria. Use [comparison protocol](#benchmark-comparison-methodology) for matched engine workloads. Historical experimental diagnostics are in [PF08](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/PF08-CORRECTNESS.md), [DFlash2](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/DFLASH-RDNA4-PARITY.md) and [prefill](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/PF06-PF08-OPTIMIZATION.md); no relaxed thresholds or active KV streaming claims.

Publish only anonymized compact evidence: source, model and fixture hashes; backend/driver, actual input/output, timing boundaries, median/range, memory counters and correctness. Keep raw logs outside Git.

Replay current-format soak evidence with `ruby diagnostics/soak-validation.rb SOAK.jsonl`. Legacy logs lacking boundary metrics are partial only. See [remediation](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/release/REMEDIATION.md) for the targeted hardware closure sequence.

## Final release closure

Keep raw evidence under ignored `build/` directories. Do not publish until all mandatory gates in [this document](#mandatory-gates-before-publication) pass. No repeat full soak solely for documentation or shell-tool changes; retain exact evidence and prove the production inference source is unchanged. If it changes materially, repeat relevant physical gates.

### Local checks

1. Verify clean source and approved public Git identity. Fetch the pinned LangFix LFS object (`git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt`), then run `rake policy_test`, `JOBS=8 rake release_check`, public tree/history checks, and record the commit and submodule pins. A clean recursive checkout on a target machine is still required for R1.
2. R4 standalone lifecycle: in a clean ordinary environment, run the 16K launcher on a dedicated port and both API smoke tests. Verify status context 16384 and draft disabled. Record pre-launch idle board memory, the owned PID, active client memory and a fixed greedy response. Gracefully stop that process (TERM and wait; never kill unrelated processes); verify exit, port release and no unexplained retained GPU memory after settling. Restart the same standalone profile, repeat smoke and verify the fixed response. Reuse valid existing evidence for these lifecycle assertions; otherwise perform the missing checks. The final 30-minute/50-request soak is still mandatory under the evidence-reuse policy.
3. R2: complete [focused functional correctness and priority](#r2-correctness-and-priority). Reuse applicable previous passing evidence, run the final smoke and any missing CPU isolation/functional checks, and record #6/#8 residual-risk disposition. Full numeric reruns are not mandatory unless relevant changes or material failures require investigation.
4. R0: historical unreachable objects/workflow metadata require GitHub-side review; local guards cannot erase prior disclosure. Do not import legacy history. Review source, network boundary and dependency notices. Never distribute weights or binaries with this beta.

### Optional llama-swap compatibility

Citron's standalone local API does not depend on a proxy. The supplied
llama-swap configuration and diagnostic remain available; their execution
is not a beta release gate. Do not claim proxy compatibility for untested
versions and configurations. If validating it, stop any standalone backend,
export `CITRON_ROOT="$PWD"` plus verified model and GPU, launch
`llama-swap -listen 127.0.0.1:8090 -config deployment/rx9070/llama-swap.yaml`,
obtain its actual PID from `ss -lptn 'sport = :8090'` and run
`ruby diagnostics/beta-swap-smoke.rb http://127.0.0.1:8090 PROXY_PID`.
The test checks 16K→32K→64K→16K switching, prior backend exit and equal
first/final 16K messages. It assumes Linux /proc and direct descendant
ownership; inspect different topologies manually rather than claiming an
unsupported pass. Stop the dedicated proxy after testing. A defect in core
standalone functionality discovered through any integration still blocks
release when P0/P1.

### Source package (not publication)

After committing the reviewed source, run `bash diagnostics/package-beta-source.sh`. It validates the clean tree, public metadata, pinned initialized submodules, checks for common tracked model/binary/archive extensions, and writes an unapproved source archive, COMMIT, SUBMODULES and SHA256SUMS under `build/release-source/`. The archive intentionally excludes submodule contents; clone the exact commit recursively. The same script is used by the manually triggered beta-source workflow. Recheck CI for the exact final commit. Archive checks are guardrails, not a comprehensive legal or secret audit.

Only after all gates pass and approval is recorded, create the annotated `v0.1.0-beta.1` tag at the verified commit and publish as a prerelease with the checked source archive and checksums. No automatic tag or release.

## Benchmark comparison methodology

### Historical Strata reference on RX 9070

Anonymized maintainer-reported measurements from Dec 8–12, 2026. These are physical observations on the same RX 9070 class and test board as Citron, not a new controlled comparison. Raw logs and local identities are not included. Strata uses HIP, a prepared target/PLE representation, and native MTP; Citron uses Vulkan GGUF and DFlash2. Both are Qwen4-35B-A3B GSQ-RCO IQ3_XXS-family configurations, not guaranteed byte-identical effective weights.

| Parameter | Earlier Strata INT8 | Newer Strata Q4_0 |
|---|---|---|
| Engine | Q4 Lite HIP 0.1.76 | Q4 Lite HIP 0.1.78 / patched |
| Allocated context | 131072 | 131072 |
| KV | int8 | q4_0 |
| Resident KV | 24576 (batch-3 configuration) | 16384 |
| Physical prefill | Automatic historical configuration | 16384 |
| Server batch | 3 for recorded 4653.5 PP | 1 |
| MTP / spec | 4 | 5 |
| Suffix draft / lookup max / chain | 8 / 32 / 5 | 5 / 16 / 5 |
| Spec min p / lookup chain min | 0.5 / 3 | 0.5 / 3 |
| VRAM reserve | 348 MiB | 348 MiB |
| PLE | Historical prepared checkpoint | mmap |
| Expert residency | 8871 slots reported in batch-3 run | 10240/10240 |
| Physical measured fresh PP | 21,198 tokens: 4653.5 tok/s (batch 3); separate single-slot 4928.5 | 22,325 tokens: 4081.3 tok/s |
| Physical measured TG | 41 tokens at 107.2; separate long segment 22,436 at 139.6 | 6,441 at 197.3; 4930/5707 proposals accepted (86.38%) |

Separate observations: earlier 46-input/4096-output HTTP benchmark ~139–140 tok/s end-to-end; Q4_0 peak segment 4164 tokens in 20.765 s (~200.5 tok/s). These are not matched to the Citron live segments. The older INT8 baseline must not be used alone to represent tuned Strata.

The upstream XTX reference comes from [original base revision](https://github.com/kazuho/citron/blob/1dae5ce55c21ef3165d47774005605222fc0f6f6/benchmark.md), measurement revision 96819db, 65,024 fresh input, 256 generated, 256K allocated context, greedy, batch4096, adaptive width-8 Q8_0 DFlash2 in draft mode. XTX has 24 GiB; the upstream DFlash2 report lists peak 17.06 GiB. That allocation is beyond the nominal 16 GiB RX 9070 capacity. Do not transfer XTX capacity assumptions.

### Matched comparison plan

A new matched three-engine run is outstanding. First compare Citron and Strata on RX 9070 using only one resident engine at a time. Repeat on XTX if available; otherwise use published XTX context separately. Record exact source/build, backend, GPU, driver, target and PLE hashes or explicit pack differences, KV precision, context allocation, resident KV and headroom. Use an identical frozen synthetic prompt, tokenizer, preformatted token IDs and generation constraints where supported. If packing changes or token sequences cannot be matched, label the comparison observational.

| Fixture | Context | Output target | Purpose |
|---|---:|---:|---|
| Short deterministic | 16K | 256 | Stable token and reference correctness |
| Short throughput | 16K | 4096 | Sustained decode |
| 20–24K synthetic | 32K | 4096 | Fresh prefill and decode |
| 65,024-token English/Python | 64K | 256 | Same upstream fixture with common fitting context |
| Fixed cached append | 64K | 256 | Reuse, rewind, state parity |

Original XTX used 256K for its headline; 64K allocation changes memory/schedule behavior. Publish common-context runs separately from original headline rates. A 65,024-input fixture plus 256 generated fits 65,536 only if the actual tokenizer count and all template tokens are included. Do not force 128K or 256K speculative execution past memory guard.

For each mode: one warmup, at least three measured repetitions, alternating engine order, cold/warm file cache and session cache reported separately. Fix temperature, seed, penalties, output cap and reasoning setting. For different speculative methods measure actual emitted tokens/seconds, accepted/proposed, time-to-first-token and correctness; acceptance ratios alone are not equivalent. Record early EOS as an incomplete test, do not hide it. Report medians and ranges. Include board-wide VRAM/GTT, RSS and memory sampling interval. Treat CPU-reference logits, exact stable fixtures, cache parity and sampled distribution tests as separate quality criteria.

Citron PP is full prompt-evaluation time; TG excludes the first emitted token. Strata prefill, engine decode and HTTP end-to-end timings may use different boundaries. Preserve those labels. Use [validation guide](#physical-validation-and-reproduction) and [benchmark](../benchmark.md). Do not publish raw personal prompts, paths, or identifiers.

## Public repository portability and privacy

The repository must contain portable implementation and instructions, not an operator's workstation configuration. Provide model paths and the discrete Vulkan index explicitly; obtain the DRM card from local enumeration. Relative build paths and loopback URLs are portable. External comparison engines inherit device selection from the environment. Do not commit local environment files, private IPs, usernames or home/storage paths, device PCI addresses, serial numbers, credentials, raw logs, prompts or weights.

Keep anonymous hardware class, OS/driver versions, memory sizes, model hashes and aggregate benchmark timings as historical test evidence, not required configuration. Historical benchmark metadata deliberately omits local GPU enumeration. Compact evidence is allowlisted by the collector; review it before committing. Logs and metadata emitted during normal tests can contain local paths and must stay under ignored build directories until reviewed.

Run:

    ruby diagnostics/check-public-tree.rb
    ruby test/public_tree_test.rb

CI and release_check run the guard. It checks common textual patterns in the tracked working tree only; it does not prove absence of secrets, scan submodule contents, or erase existing Git history. Review any historical Git commits and external copies separately before representing the whole repository history as sanitized.

### Clean history policy

Do not merge or fetch legacy development history into this public repository. New publication starts from a root snapshot with upstream MIT attribution and pinned submodule links. Configure Git to use a GitHub-provided noreply email (or approved project bot identity). Never publish personal contact details or local author metadata. Keep legacy commit references as evidence labels only, not links to private work or old public objects. A history reset removes reachable ancestry from branch history, but cannot erase existing external clones, cached objects or old Actions metadata; verify hosting-side cleanup separately.

The CI public-history guard checks every ancestor of the candidate HEAD for a GitHub noreply author and committer address. It deliberately refuses shallow history. A noreply address does not conceal the public GitHub account or guarantee anonymity. This guard does not audit other branches, tags, GitHub caches, or third-party submodule histories.

### Pre-push protection

Enable the checked-in hook per checkout with `git config --local core.hooksPath .githooks`. Verify configured author and committer names are public GitHub logins matching their GitHub noreply addresses (not personal display names). The hook checks exact new commit trees and reachable metadata, including annotated tagger identity, commit messages and symlink text, before Git sends refs. Do not bypass it. It remains a pattern-based guard, not a complete secret scanner; direct REST writes and --no-verify bypass local hooks. Old unreachable objects and CI logs require separate hosting-side remediation. No raw private data or legacy ancestry should be imported.

## Third-party provenance and redistribution

- Citron: https://github.com/kazuho/citron ; MIT; copyright Kazuho Oku 2026, retain LICENSE and all relevant notices. Independent changes remain MIT.
- Optimized source baseline: independent sanitized snapshot of the RDNA4 development work; original MIT notice retained.
- llama.cpp submodule (including ggml and optional UI): https://github.com/ggml-org/llama.cpp ; pinned by gitlink. Native extension statically links llama/ggml. Audit all relevant pinned notices, including nested dependencies, before shipping binaries.
- LangFix submodule: https://github.com/yi-sudo/qwen4-langfix ; pinned by gitlink. Verify exact pinned repository license and bundled langfix_v4.pt redistribution terms before packaging. Do not distribute either binary or weights until confirmed.
- System dependencies: Ruby, WEBrick, Rake, Minitest, Vulkan loader/headers, shaderc/glslc, SPIR-V Tools, compiler and OpenMP. Not bundled by source-only release.
- Target GGUF, PLE shard and optional drafter have separate model licenses; users obtain independently. No weights, third-party binary artifacts or UI assets distributed in initial source-only beta.

Record actual git submodule status --recursive, license paths and hashes in release evidence. This inventory is not a completed legal audit. Source release links to the tagged sanitized snapshot and pinned submodules; a GitHub auto-generated archive alone does not contain the submodule contents. Clone the tagged commit recursively.

### Verified root notices at pinned gitlinks (2026-12-14)

| Dependency | Exact gitlink | Root LICENSE | Git blob |
|---|---|---|---|
| llama.cpp | 7258196bf3df9cd7d78e8a00111f5412cf8c55da | [MIT](https://github.com/ggml-org/llama.cpp/blob/7258196bf3df9cd7d78e8a00111f5412cf8c55da/LICENSE) | e7dca554bcb802f98408383a864404e3aa4eacca |
| qwen4-langfix | 437916421358627f2f0c8b4d43002bdb8feaa6a9 | [Apache-2.0](https://github.com/yi-sudo/qwen4-langfix/blob/437916421358627f2f0c8b4d43002bdb8feaa6a9/LICENSE) | 57bc88a15a0ee8266c259b2667e64608d3f7e292 |

Both gitlinks and LICENSE contents were read at these exact revisions. Keep dependencies as separate submodules; no redistribution of their compiled artifacts, model weights, or downloaded UI in the initial source-only beta. Nested notices and specific LangFix weight terms still require inspection if redistribution is proposed.

The pinned llama.cpp tree also retains `licenses/LICENSE-jsonhpp` (MIT), `vendor/cpp-httplib/LICENSE` (MIT), `vendor/hash/rotate-bits/LICENSE.md` (MIT), `vendor/hash/sha256/LICENSE` (public-domain declaration), and `vendor/hash/xxhash/LICENSE` (BSD-2-Clause), among other component notices. These are not an exhaustive dependency or legal review; retain the notices in the pinned submodule and review applicable terms before distributing additional artifacts. The LangFix repository license alone does not establish checkpoint redistribution rights.


## Automated local gate driver inputs

Set CITRON_MODEL, CITRON_GPU, CITRON_DRM_CARD, CITRON_PROMPT_16K, CITRON_PROMPT_32K, CITRON_PROMPT_64K and CITRON_PROMPT_22K. Use synthetic raw fixtures sized by the actual tokenizer; each near-limit fixture must be within 2048 tokens of its configured capacity while leaving 256 output tokens. The 22K fixture must leave 4096 output tokens and force sustained generation (early EOS does not pass). Stop other GPU engines; use a dedicated local port and install curl, vulkaninfo and lspci.

    bash diagnostics/beta-acceptance.sh

The driver verifies the exact model hashes, builds/tests, runs sequential matrix and strict emitted-count/VRAM checks, then exercises API/cache/SSE and a minimum 30-minute/50-request soak on 64K. Evidence stays under build/beta-evidence (ignored); review memory trend and actual cancellation metrics. Remaining manual checks: focused R2 evidence review, final functional smoke, any missing CPU isolation/actual-width coverage and #6/#8 disposition; review of applicable R3 GTT attribution and guard/recovery evidence (rerun if invalidated), plus standalone shutdown/restart/resource-release evidence; PR #11 residual-risk disposition, clean install, exact-candidate CI, privacy, security and notice review. llama-swap is an optional compatibility diagnostic. Never tag merely because this script exits zero.

## Issue 10: same-process GPU recovery validation

This opt-in Linux diagnostic complements R3; it does not change production graph
code, default settings, public APIs or the guard. Run only on the dedicated
RX 9070 after PR 17 is merged, with the reviewed diagnostic commit and native
build from that same immutable source. Stop other GPU engines and verify that
the selected Vulkan index and DRM card are the same physical device. Use the
ordinary model pair already verified by the acceptance driver. Never allocate
additional GPU memory merely to force a physical OOM.

    python3 -B -m unittest discover -s test -p gpu_recovery_test.py
    JOBS=8 rake release_check
    python3 diagnostics/gpu_recovery.py --model "$CITRON_MODEL" \
        --gpu "$CITRON_GPU" --drm-card "$CITRON_DRM_CARD" --confirm-exclusive-gpu

Requires Python 3.9+, C compiler, Vulkan development headers/loader and
vulkaninfo; no additional Python packages or model downloads. The driver
builds the diagnostic-only interposer under ignored `build/gpu-recovery/`
and preloads it only into its own loopback child. No root privileges, GPU reset,
system-wide loader configuration or external memory stress process is used.
The 32K/4096 ordinary graph uses cache sessions 1 and host cache budget 0 to
avoid parked-session effects and explicitly disables prompt reuse. Guard and
reserve remain 512 MiB; the only altered budget is a single intercepted query.

The synthetic greedy baseline and alternate sampling configuration calibrate
the native allocation order. Each failure changes the graph configuration
to trigger a real rebuild; a one-shot arm intercepts one actual Vulkan call.
The five groups are 10 local guard rejections (synthetic exhausted budget),
10 device allocation failures (injected Vulkan -2), 5 host allocation
failures (injected -1), 5 resident buffer binding failures (injected -2), and
5 mapped buffer mapping failures (injected -5). A successful allocation
must precede a bind/map failure. A stage that cannot be reached is a failed
test, not a skip. Each failure must produce the expected HTTP 500 code/status,
one fault marker, a balanced allocation/free trace, idle server with graph
not ready, and matching failure metrics. Each immediate subsequent request
must rebuild the graph in the same PID, produce identical greedy text,
finish reason and completion count (not token-ID equivalence), and restore
readiness and success counters. Shutdown must release all traced allocations.

Evidence includes exact Git/model hashes, device/driver details, per-cycle
classification, allocation heap/type/size/budget, board VRAM/GTT and
process RSS plus deduplicated DRM fdinfo clients sampled every 100 ms.
Inspect the selected physical device's fdinfo and phase-tagged high-water
and boundary trends; trace accounting is label/size-based, not handle-based.
Board usage includes other clients and sampling can miss transient peaks;
neither a balanced trace nor a passing sample proves absence of driver leaks,
VRAM migration or unintended GTT spill. Compare failed/recovered boundaries
and idle state against calibration; investigate persistent growth or unexplained
GTT. Keep raw logs and metadata private; publish only redacted aggregate
evidence after review. The script exits nonzero for an unmet assertion,
unclean source, missing budget telemetry, missing selected DRM client,
failure to consume an arm, trace imbalance or sampled reserve violation.

A pass demonstrates **controlled native fault paths and same-process recovery**,
not real driver OOM, device loss, GPU reset or successful physical memory
pressure testing. Run the existing `diagnostics/beta-acceptance.sh` R3 matrix
on the exact same candidate/model pair after the recovery harness, without
preload or synthetic fault settings. Preserve the 16K/32K/64K near-limit
fixtures (three measured repeats) and 22K prompt/4096 emitted-token test.
Review both evidence sets and document physically untested conditions; do
not mark R3 or issue 10 fully closed solely on injected failure results.

**Validated (2026-12-17, commit 404ac28, PR #18):** the harness passed 35/35
controlled cycles with same-process recovery and the guard intact. Issue #10 is
closed as narrowed - the failure/recovery component is validated; GTT
staging-vs-migration attribution and the immutable-candidate near-capacity/
4096-output rerun were tracked separately in
[#19](https://github.com/tmasabari/citron-rdna4/issues/19). R3 was not closed on
injected-failure results alone; see [STATE.md](STATE.md) for the subsequent
physical evidence and disposition.

## Issue #19: ordinary memory attribution

The existing 35/35 controlled recovery result covers failure/recovery, not
resident-memory migration. Do not repeat fault injection unless relevant
code, dependencies or configuration change. Never force physical OOM.

Run the opt-in collector with Python 3.9+ (standard library only). On a clean,
built immutable candidate, verify the Vulkan index and DRM card refer to the
same dedicated RX 9070, stop other GPU engines, and set the model and synthetic
fixtures as described above. The normal memory trace and the recovery
diagnostic's DRM fdinfo sampler/ledger are reused; no preload or extra GPU
allocations are added. First screen with one near-capacity 64K run:

    (
      source deployment/rx9070/ordinary-env.sh
      citron_ordinary_environment CITRON_MODEL CITRON_GPU CITRON_DRM_CARD CITRON_PROMPT_64K
      ruby diagnostics/rx9070-matrix.rb --modes ordinary --contexts 65536 --batches 4096 \
        --model "$CITRON_MODEL" --gpu "$CITRON_GPU" --drm-card "$CITRON_DRM_CARD" \
        --prompt "$CITRON_PROMPT_64K" --limit 256 --seed 42 --temperature 0 \
        --warmups 0 --repeats 1 --hash-models --memory-attribution
    )

This is screening only. If attribution is reliable, run
`bash diagnostics/beta-acceptance.sh` with all four fixtures. It now requests
attribution on every matrix trial (one warmup and three measured runs per
profile, including 20K–24K/4096), then performs existing API/soak checks. For
direct comparisons without instrumentation, omit `--memory-attribution`.
The ordinary launcher/default inference path is unchanged; diagnostic phase
logging is enabled only for the collector's child.

Fixture note: the checked-in `p22k.txt` ends with a complete passage and the
model emits EOS at 196 tokens, so it cannot satisfy the 4096-output criterion.
Use `p22k-long.txt` (the same passage plus a continuation instruction; 21,782
tokens, sha256 `2ccb39a3bc04e363863925d4ad6b821de5bcf6653464339a501993168b389feb`)
for the 22K/4096 gate.

Each matrix row references private `build/iterate/<label>.r3/` evidence:

- `samples.jsonl`: baseline, load, prefill, decode, cleanup and post-exit board
  usage, process RSS and deduplicated selected-device DRM clients (100 ms
  sampled; transition samples marked).
- `events.jsonl` and `allocations.jsonl`: phase/trace receipt timestamps,
  native allocation outcomes and frees, heap/type, live local/host bytes.
- `correlation.jsonl`: samples aligned to the latest observed trace event,
  normalized resident VRAM/GTT and live traced allocation totals.
- `summary.json`: active-phase headroom (the acceptance reserve), separately
  reported post-exit headroom, phase ranges, post-exit deltas and simultaneous
  resident VRAM drop/GTT rise hints during stable decode allocation lifetimes.
  Hints are not proofs of migration.

Missing selected-client resident counters during active phases, failed
allocations, unexpected heap placement, unbalanced/ambiguous traces, missing
phases, sampler failure or sampled headroom below 512 MiB invalidate the
run. The collector reports `REVIEW_REQUIRED` on successful collection, never
automatic absence of spill. Compare phase-correlated resident counts with
explicit host staging/transfer lifetimes; account for other clients, driver
buffers, asynchronous trace receipt, shared buffers across distinct clients and sampling
gaps. Board peaks and
Vulkan allocation flags alone cannot establish physical residency. Inspect
any unexplained GTT growth or resident-memory shift; if still ambiguous, use
a focused driver buffer-residency/migration diagnostic before closing #19.
No arbitrary GTT-zero threshold or automatic tolerance is introduced.

Require all matrix output counts, three measured repetitions, sampled
reserve, stable memory boundaries without unintended spill, and matched
performance review. Investigate regressions using uninstrumented matched
runs if necessary. Review post-exit and subsequent idle baselines plus the
mandatory R4 soak for persistent growth. Reuse valid recovery evidence only
if relevant production source/configuration is unchanged. Pin source, model,
driver, submodules and fixture hashes; publish only sanitized aggregates,
not raw traces, paths, device identifiers or prompts.

Portable regression tests (no GPU):

    python3 -B -m unittest discover -s test -p r3_memory_test.py
    python3 -B -m unittest discover -s test -p gpu_recovery_test.py

The R3 collector collects evidence; physical acceptance and maintainer
review remain required.
