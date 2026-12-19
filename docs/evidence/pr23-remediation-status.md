# PR 23 remediation status

This record supersedes any claim in STATE.md or benchmark.md that the experimental DP4A implementation has uniform barriers or validated output. Historical measurements remain unchanged: 3181 tok/s best DP4A versus 3854 FP16, with divergent output before remediation. No post-remediation GPU result is available.

Keep FP16 as default. The acknowledgement variable is an experimental opt-in, not a device capability check or validation certificate. Do not promote DP4A to auto. Native INT8 WMMA, feature enforcement, shader compiler compatibility and adaptive geometry remain open. Do not claim the P8K target has been achieved.

Local acceptance: build and validate SPIR-V; exercise single and paired projections, partial expert tiles and multiple row workgroups; compare packed output and scales to independent reference; run matched cold prefill and decode, API and memory regression checks. Reject on incorrect output. Record actual INT8 dispatch coverage. Avoid further DP4A tuning unless measured results justify it.
