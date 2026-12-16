# Changelog

All notable changes to `radoxv/compute` are documented in this file.

## [Unreleased]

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
