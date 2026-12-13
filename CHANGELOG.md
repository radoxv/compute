# Changelog

All notable changes to `radoxv/compute` are documented in this file.

## [Unreleased]

- Enable CI ThreadSanitizer (`run_tsan: true`) for concurrent test suites.
- Implement root module `compute` (real host CPU capability discovery via
  `kernels.cpu`, bounded `DeviceRegistry`, versioned C99 `compute_backend_abi.h`
  and `BackendVTable`, budgeted `DeviceBuffer` with explicit `.row_major`/
  `.col_major` Host/Device and Device/Device transfers, DLPack v1.0 borrow
  export, lifetime-pinning `Fence` with cooperative `base.context.Context`
  waits and FFI quiesce-before-free teardown, direct single-op execution, and
  Roofline cost estimation / `select_device`).
- Implement submodule `compute.plan` (acyclic `ComputeGraph` with shape/dtype
  inference and error-atomic cycle detection + descendant re-inference,
  liveness interval-reusing `plan_memory` / `MemoryPlan`, full-signature
  content-addressed `KernelCache`, and operator-fusing reusable `ExecutionPlan`
  with whole-graph error atomicity).
- Add native unit, boundary, C-ABI provider conformance, multi-threaded TSan
  concurrency, and fixed-seed law test suites, runnable examples, and 5
  owner-approved DRIFT contracts (54 verified cases with contract-mutant
  discrimination).

## 0.1.0

- Initial release of `radoxv/compute` (Phase 06 of the `radoxv` V6 ecosystem),
  built on `radoxv/base`, `radoxv/memory`, `radoxv/kernels`, and
  `radoxv/tensor` with full default-GC, `-gc none` ASan/LSan/UBSan, and TSan
  verification.
