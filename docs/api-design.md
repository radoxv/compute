# API Design Standard

`radoxv/compute` implements V6 Design Standard 0.2 consistently with
`radoxv/base`, `radoxv/memory`, `radoxv/kernels`, and `radoxv/tensor`.

## Core Principles

1. **Native first:** use V's `?T`, `!T`, `IError`, `[]T`, and concrete structs.
   No custom `Result[T]` wrappers, global device singletons, global kernel
   caches, or V interface parameters that box under `-gc none`.
2. **Mechanism separated from policy:** every behavioral choice is an explicit
   parameter whose zero value is `.unset` and fails closed:
   - `compute`: `SelectionPolicy` (paired with `SelectionOptions.target_device`
     for `.strict_device`), `TransferDirection`, `TransferPolicy`, `WaitPolicy`,
     `DirectOp`, plus explicit `DeviceConfig` limits/alignment/polling and
     constructor-validated `DeviceCostProfile` throughput/bandwidth/provenance
     (`base.resources.CostKind`).
   - `compute.plan`: `OpKind`, `FusionPolicy`, `ReusePolicy`,
     `SchedulingPolicy`, `CacheEvictionPolicy`, plus explicit
     `GraphConfig.max_nodes`, `MemoryPlannerConfig.alignment` /
     `workspace_limit` (`base.resources.Limit`), and
     `KernelCacheConfig.max_entries`.
   - Reused lower-layer policies: `tensor.DType`, `tensor.DeviceType`,
     `tensor.MemoryOrder`, `kernels.FpMode`, `kernels.NanPolicy`,
     `kernels.KernelBackend`, `memory.AliasPolicy`.
3. **Visible costs and explicit transfers:**
   - Zero-alloc stack descriptors and views: `host_cpu_descriptor()`,
     `estimate_cost()`, `device_buffer_view_f64()`, `device_buffer_mut_view_f64()`.
   - Explicit allocations and transfers: `allocate`, `allocate_aligned`,
     `allocate_tensor`, `copy_bytes_to_device`, `copy_bytes_to_host`,
     `copy_tensor_to_device_f64`, `copy_tensor_to_host_f64`,
     `copy_between_devices`.
   - Zero-alloc graph building helpers: `add_unary`, `add_binary`,
     `add_transfer`, `set_unary_input`, `set_binary_inputs` alongside general
     slice-taking `add_op` and `set_node_inputs` (preventing anonymous slice
     literal leaks under `-gc none`).
4. **Absence vs failure distinction:**
   - `KernelCache.get(sig)` and `DeviceRegistry.find(dev)` return `?T` because
     cache miss and lookup absence are ordinary outcomes.
   - Invalid signatures (`put`, `get_or_insert`), cycles, missing
     capabilities, pinned-buffer mutations, and canceled waits return `!T` with
     stable numeric error codes.
5. **Error atomicity:**
   - Failed `DeviceRegistry.register`, `DeviceBuffer.release`, `copy_*`,
     `ComputeGraph.set_node_inputs`, `KernelCache.put`, and
     `ExecutionPlan.execute_f64` leave live state and caller output buffers
     bit-for-bit unchanged.

## Disjoint Stable Error Codes & Lower-Layer Translation

All errors are constructed with `base.errors.new_literal(code, category, msg)`
so control flow inspects `errors.code_of(err)` and `errors.category_of(err)`.
`radoxv/compute` occupies `67000..67199`, strictly disjoint from `base`
(`1000..8099`), `memory` (`10000..10599`), `kernels` (`20000..20999`), and
`tensor` (`66000..66199`).

**Lower-layer translation invariant:** whenever `compute` or `compute.plan`
catches an error from `base.context`, `base.resources`, `memory`, `kernels`,
or `tensor`, it translates the error into its local range and releases the
caught lower-layer `IError` with `base.errors.destroy_error(err)` before
returning the new `errors.new_literal(...)` (0 leaked error boxes under
`-gc none`).

| Module | Code range | Constants |
| --- | --- | --- |
| `compute` | `67000..67099` | `err_invalid_policy` (67001), `err_uninitialized` (67002), `err_unsupported_device` (67003), `err_device_mismatch` (67004), `err_capability_missing` (67005), `err_invalid_size` (67006), `err_overflow` (67007), `err_limit_exceeded` (67008), `err_out_of_bounds` (67009), `err_buffer_in_use` (67010), `err_fence_closed` (67011), `err_fence_failed` (67012), `err_canceled` (67013), `err_timeout` (67014), `err_overlap_denied` (67015), `err_shape_mismatch` (67016), `err_dtype_mismatch` (67017), `err_nan_or_inf` (67018), `err_allocation_failed` (67019), `err_conflict` (67020), `err_not_found` (67021), `err_provider_failed` (67022) |
| `compute.plan` | `67100..67199` | `err_invalid_policy` (67101), `err_uninitialized` (67102), `err_cycle_detected` (67103), `err_invalid_node` (67104), `err_shape_mismatch` (67105), `err_dtype_mismatch` (67106), `err_device_mismatch` (67107), `err_limit_exceeded` (67108), `err_overflow` (67109), `err_empty_graph` (67110), `err_invalid_alignment` (67111), `err_capability_missing` (67112), `err_invalid_key` (67113), `err_execution_failed` (67114), `err_nan_or_inf` (67115), `err_invalid_input` (67116), `err_overlap_denied` (67117), `err_canceled` (67118), `err_timeout` (67119), `err_unsupported_device` (67120) |

## API Review Checklist

- [ ] Every public verb follows Design Standard 0.2 (`new_*`, `find`, `get`,
      `put`, `allocate`, `copy_*`, `run_*`, `wait`, `poll`, `signal`, `release`,
      `compile`, `execute_*`, `destroy`).
- [ ] Zero-value structs and `.unset` policies fail closed.
- [ ] No global mutable device or kernel-cache singletons exist.
- [ ] Fence-pinned buffers reject mutation and `release()` until completion.
- [ ] All mutating operations and compiled graph executions preserve error
      atomicity on every rejection path.
- [ ] Ownership, lifetime invalidation, C-ABI layout, and `-gc none` teardown
      are documented and verified under ASan/LSan/UBSan.
