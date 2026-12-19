# PR 23 INT8 review

Reviewed ff31b4017ddbc56886f396438d47fd2a8cf59faf. The DP4A path is experimental, not native WMMA. Existing divergence and slower throughput remain unresolved until GPU retesting.

Corrections: expert lookup through job ID, single-matrix staging and accumulation guard, complete Q8 block ownership, row offset, consecutive signed byte packing, removal of divergent barriers, precision policy validation order.

Portable layout tests exercise partial tiles and multiple row workgroups. These are reference tests, not GPU execution. Keep FP16 default. Do not treat the validation environment variable as capability or correctness evidence.

Pending: compile and validate SPIR-V, test single and paired matrices on RX 9070, compare against independent quantized reference, verify integer dot feature enablement, benchmark matched cold prompts. Native INT8 WMMA remains the primary P8K objective; FP8 deferred.
