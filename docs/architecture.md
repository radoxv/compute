# Architecture and Import DAG

`radoxv/compute` occupies Phase 06 of the `radoxv` V6 library ecosystem. It is
the canonical owner of capability-based compute device descriptors, explicit
host/device memory transfers, fence-pinned buffer lifetimes, C-ABI backend
provider vtables, Roofline cost-model device selection (`compute`), and
reusable DAG execution planning with operator fusion, interval memory reuse,
and content-addressed kernel caching (`compute.plan`).

It deliberately **does not** duplicate `DType`, `Device`, `Shape`,
`Tensor[T]`, raw buffers, aligned allocators, CPU ISA probes, resource budgets,
or cooperative contexts. Instead, it composes them directly from the verified
lower layers. Pure `tensor` and `kernels` operations remain completely
scheduler-free.

## Module Graph (Strictly Acyclic)

```text
                    compute.plan
         (ComputeGraph, MemoryPlanner, KernelCache,
          ExecutionPlan, operator fusion, placement)
                          |
                          v
                       compute
         (DeviceDescriptor, DeviceRegistry, BackendVTable,
          DeviceContext, DeviceBuffer, Fence, CostModel)
               /      |        |        \
              v       v        v         v
          tensor   kernels   memory     base
         (Device,  (FpMode,  (Buffer,   (errors,
          DType,    NanPolicy Aligned,   resources,
          Shape,    cpu,      Alias,     context)
          Tensor,   bits)     align_up)
          DLTensor)
```

Enforced by `python3 tools/check_imports.py` (`make check-imports`):

| Module | Allowed runtime imports | Forbidden in production |
| --- | --- | --- |
| `compute` | `base.context`, `base.errors`, `base.resources`, `memory`, `kernels`, `kernels.cpu`, `tensor`, `math`, `sync`, `time` | `compute.plan`, `drift_v`, `log`, `os`, higher/lateral ecosystem repos |
| `compute.plan` | `compute`, `base.context`, `base.errors`, `base.resources`, `memory`, `kernels`, `kernels.bits`, `kernels.cpu`, `tensor`, `math`, `sync` | `drift_v`, `log`, `os`, higher/lateral ecosystem repos |

`tools/drift/tests/` is a separate dev-only test plane importing the vendored
`drift_v` bridge (`tools/drift/bridges/drift_v/`). No production module imports
DRIFT or testing frameworks.

## Internal File Organization

- Root module `compute` (`module compute`, error codes `67000..67099`):
  - `compute.v`: `version`, disjoint error codes (`67000..67099`), explicit
    policies (`SelectionPolicy`, `TransferDirection`, `TransferPolicy`,
    `WaitPolicy`, `DirectOp`, `FenceState`), and capability bitmasks (`cap_*`,
    with `cap_unified_memory` as the single authoritative unified-memory bit).
  - `compute_backend_abi.h` & `backend.v`: 64-bit C99 ABI provider header and
    matching V definitions (`BackendAbiVersion`, `BackendBufferHandle`,
    `BackendTransferReq`, `BackendLaunchReq` reusing `tensor.DLTensor`, stable
    `backend_op_*` / `backend_dtype_*` / `backend_fp_*` / `backend_nan_*` wire
    codes, and plain function pointer `BackendVTable` with `user_data` — zero V
    interface boxing).
  - `device.v`: constructor-validated `DeviceDescriptor` (private validity and
    `host_verified` flags), honest host discovery (`host_cpu_descriptor()`,
    `devices()`, `devices_into()`), and bounded single-owner `DeviceRegistry`.
  - `fence.v`: reference-counted thread-safe `Fence` (`FenceState`, `wait(ctx)`,
    `poll()`, `signal()`, `fail()`, `pin_buffer()`) enforcing buffer lifetime
    pinning until completion, rejecting manual `signal()`/`fail()` on FFI
    fences, and quiescing FFI fences via `fence_destroy_fn` before unpinning.
  - `buffer.v`: `DeviceConfig`, `DirectOpOptions`, `DeviceContext` (host CPU
    via `memory.AlignedBuffer`/`memory.Buffer` + optional hierarchical child
    `base.resources.Budget`, or custom FFI `BackendVTable`), `DeviceBuffer`,
    explicit transfers (`TransferReceipt`), host CPU zero-copy views, DLPack
    borrow export, lower-layer error translators, and single-op execution
    (`run_unary_f64`, `run_binary_f64`).
  - `cost.v`: constructor-validated `DeviceCostProfile` (private fields,
    explicit Roofline throughput/bandwidth/overhead tagged with
    `base.resources.CostKind`), `WorkloadSpec`, `SelectionOptions`,
    `CostEstimate`, `SelectionDecision`, `estimate_cost()`, and
    `select_device()`.
- Submodule `compute.plan` (`plan/`, `module plan`, error codes `67100..67199`):
  - `plan/plan.v`: disjoint error codes (`67100..67199`), explicit policies
    (`OpKind`, `FusionPolicy`, `ReusePolicy`, `SchedulingPolicy`,
    `CacheEvictionPolicy`), `OpParams`, `GraphConfig`, acyclic `ComputeGraph`
    with shape/dtype inference, error-atomic `set_node_inputs` cycle rejection
    and descendant re-inference, and deterministic Kahn / memory-releasing
    topological scheduling (`schedule_nodes_into` with atomic staging on `dst`).
  - `plan/memory_planner.v`: `MemoryPlannerConfig`, `BufferAssignment`,
    `MemoryPlan`, liveness analysis, `.no_reuse` vs `.greedy_first_fit` vs
    `.greedy_best_fit` aligned interval coloring (`memory.align_up`,
    `base.resources.Limit`), `plan_memory_with_schedule`, and independent
    overlap verification (`verify_non_overlapping()`).
  - `plan/kernel_cache.v`: `KernelSignature` (including `op`, `dtype`, `order`,
    `fp_mode`, `nan_policy`, `fusion`, `device_kind`, `device_id`, `backend`,
    `isa_mask`, `rank`, `is_broadcast`, `simd_compiled`), canonical FNV-1a +
    `kernels.bits.crc32c` content addressing, `KernelEntry`, `CacheStats`, and
    bounded metadata `KernelCache` (`.reject_full` / `.lru`).
  - `plan/execution_plan.v`: `CompileConfig`, `PlanStep`, `ExecutionPlan`,
    `ExecutionReport`, operator fusion (`fused_scale_add`, `fused_matmul_add`),
    cost-model placement with explicit `.insert_transfer_steps` handling, and
    reusable host CPU `execute_f64` / `execute_f64_with_budget` over a single
    aligned scratch workspace with whole-graph error atomicity.

## Architectural Boundaries

1. **No scheduler required for pure math:** callers performing standalone
   `tensor` or `kernels` math call those modules directly in one line.
2. **No fabricated hardware:** `compute.devices()` reports only host CPU
   capabilities verified by `kernels.cpu`. Non-CPU devices enter the system
   only via explicit caller registration (`DeviceRegistry`,
   `DeviceCostProfile`, or `new_custom_device`).
3. **Explicit transfers only:** cross-device operations never silently copy
   memory. `DeviceContext.run_*` rejects mismatched buffer devices with
   `err_device_mismatch`; `plan.compile` either rejects cross-device edges
   (`.forbid_implicit`) or inserts inspectable `.transfer` steps
   (`.explicit_copy`).
4. **C-ABI without interface boxing:** external backends plug into
   `BackendVTable` via plain C-compatible function pointers and `user_data`,
   eliminating V 0.5.3 interface-box `memdup` leaks under `-gc none`.
