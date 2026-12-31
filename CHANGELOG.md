# Changelog

All notable changes to `radoxv/compute` are documented in this file.

## [Unreleased]

- Require 60% line coverage per executable library source file in Linux CI.

## 0.2.2

- Split execution-plan compilation into private fusion, placement, workspace, and cache phases without changing behavior.
- Adopt vlint 0.5.4 and DRIFT 0.19.0, and use stack scratch for small graph schedules and one atomic workspace for larger ones.
- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).

## 0.2.1
- Harden `compute` (`buffer.v`, `backend.v`, `cost.v`, `compute_backend_abi.h`):
  - Check cumulative `allocated_bytes` for `u64` overflow in `DeviceContext.allocate_aligned` (`err_overflow`).
  - Never invoke custom `BackendVTable.free_fn` for a returned handle with `raw == nil`, and reject half-configured async vtables (`fence_poll_fn != nil` with `fence_destroy_fn == nil`).
  - Reject non-finite `DirectOpOptions.scalar_f64` under `kernels.NanPolicy.reject` before custom backend launch for `.scale` and `.axpy`.
  - Support explicit `.allow_overlap` atomically in host CPU direct `.matmul` via temporary staging.
  - Allocate checked destination `DeviceBuffer` before host staging in `copy_tensor_to_device_f64` so oversized zero-stride broadcast views fail closed without unbounded host staging.
  - Fail closed with `err_overflow` when Roofline `ridge_point` overflows `f64` to infinity in `estimate_cost`.
  - Eliminate TSan scheduler starvation in `test_concurrent_opposing_copy_between_devices` with synchronized startup, bounded contention yielding, and payload integrity checks.
- Harden `compute.plan` (`plan/plan.v`, `plan/kernel_cache.v`, `plan/execution_plan.v`):
  - Preserve `err_overflow` (`67109`) on `.add` broadcast and `.matmul` shape `numel` overflow in `ComputeGraph` inference.
  - Enforce `compute.cap_elementwise` on `.fused_matmul_add` so operator fusion never bypasses device capability checks.
  - Compute exact per-op `KernelSignature.is_broadcast` metadata so non-broadcast `[M, N]` and broadcast `[N]`/`[1, N]` fused matmul biases do not collide in `KernelCache`.
  - Short-circuit zero-column (`n == 0`) `fused_matmul_add` epilogues in O(1), saturate `KernelCache` `use_count` at `max_u64`, and reject closed or uninitialized `resources.Budget` handles in `execute_f64_with_budget` even when `peak_workspace_bytes() == 0`.

## 0.2.0

- Enable CI ThreadSanitizer (`run_tsan: true`) for concurrent test suites.
- Add opt-in `plan.ReusePolicy.greedy_best_fit` aligned best-fit hole planner
  (O(N log N) size-descending sort + strict O(N^2) maintained-sorted coalesced
  hole sweep with deterministic lowest-offset tie-breaking), and optimize
  existing `plan.ReusePolicy.greedy_first_fit` from O(N^3) to strict O(N^2)
  with bit-exact offset parity.
- Add opt-in `plan.SchedulingPolicy` (`.min_id_topological` default,
  `.min_peak_memory` memory-releasing topological scheduler prioritizing inputs
  before ops and maximizing net freed bytes with deterministic node-ID
  tie-breaking and fail-closed `.unset`) across
  `plan.topological_order_with_policy` /
  `ComputeGraph.topological_order_with_policy_into` (unaligned payload bytes on
  the pre-fusion graph), `plan.plan_memory_with_schedule` (alignment-rounded
  workspace bytes in executable-step coordinates matching unfused
  `ExecutionPlan`), `plan.CompileConfig.scheduling_policy` (post-fusion
  alignment-rounded schedule), and `ExecutionPlan.scheduling_policy()`.
- Add independent liveness + coalesced-free-hole, O(N^3) first-fit parity, and
  memory-releasing schedule differential oracles, multi-threaded TSan
  concurrency coverage, and 4 new DRIFT cases (`5 contracts / 58 cases`).
- Enable `attach_drift_evidence: true` in `.github/workflows/release.yml`.

## 0.1.0

- Initial release of `radoxv/compute` (Phase 06 of the `radoxv` V6 ecosystem),
  built on `radoxv/base`, `radoxv/memory`, `radoxv/kernels`, and
  `radoxv/tensor` with full default-GC, `-gc none` ASan/LSan/UBSan, and TSan
  verification.
- Root module `compute`: real host CPU capability discovery via `kernels.cpu`,
  bounded `DeviceRegistry`, versioned C99 `compute_backend_abi.h` and
  `BackendVTable`, budgeted `DeviceBuffer` with explicit `.row_major`/
  `.col_major` Host/Device and Device/Device transfers, DLPack v1.0 borrow
  export, lifetime-pinning `Fence` with cooperative `base.context.Context`
  waits and FFI quiesce-before-free teardown, direct single-op execution, and
  Roofline cost estimation / `select_device`.
- Submodule `compute.plan`: acyclic `ComputeGraph` with shape/dtype inference
  and error-atomic cycle detection + descendant re-inference, liveness
  interval-reusing `plan_memory` / `MemoryPlan`, full-signature
  content-addressed `KernelCache`, and operator-fusing reusable `ExecutionPlan`
  with whole-graph error atomicity.
- Native unit, boundary, C-ABI provider conformance, and fixed-seed law test
  suites, runnable examples, and 5 owner-approved DRIFT contracts (54 verified
  cases with contract-mutant discrimination).
