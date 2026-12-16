# Module `compute.plan` Specification

Import: `import compute.plan`

Submodule of `radoxv/compute` (V6 `compute.plan` P2 surface). Provides acyclic
compute DAG construction with shape/dtype inference and error-atomic cycle
rejection (`ComputeGraph`), liveness-based interval-reusing scratch memory
planning (`MemoryPlanner`), ISA+precision content-addressed kernel caching
(`KernelCache`), and operator-fusing reusable execution plans (`ExecutionPlan`).

## Error Codes (`67100..67199`)

All errors use `base.errors.new_literal(code, category, msg)` (disjoint from
`compute` `67000..67099` and all lower layers). Caught errors from `compute`,
`tensor`, `kernels`, `memory`, `base.context`, or `base.resources` are
translated into this range and freed via `base.errors.destroy_error(err)`:

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `67101` | `invalid_input` | `.unset` enum policy or invalid config/limit |
| `err_uninitialized` | `67102` | `invalid_input` | Zero-value or destroyed `ComputeGraph`, `MemoryPlan`, `KernelCache`, `ExecutionPlan`, or `Context` |
| `err_cycle_detected` | `67103` | `conflict` | DAG cycle detected during `set_node_inputs` or graph validation |
| `err_invalid_node` | `67104` | `invalid_input` | Unknown node ID, invalid input arity, rewiring an `.input` leaf, or duplicate output mark |
| `err_shape_mismatch` | `67105` | `invalid_input` | Incompatible input shapes for op or mismatched runtime execution tensor shapes |
| `err_dtype_mismatch` | `67106` | `invalid_input` | Incompatible input dtypes for op or unsupported dtype for execution |
| `err_device_mismatch` | `67107` | `invalid_input` | Cross-device edge rejected under `compute.TransferPolicy.forbid_implicit` or runtime device mismatch |
| `err_limit_exceeded` | `67108` | `limit_exceeded` | `max_nodes`, finite `workspace_limit`, `KernelCache` capacity under `.reject_full`, or execution `Budget` exceeded |
| `err_overflow` | `67109` | `invalid_input` | Checked shape `numel`, byte size, aligned offset, or FLOP count overflow |
| `err_empty_graph` | `67110` | `invalid_input` | Graph has zero nodes or zero marked outputs when compiling or planning memory |
| `err_invalid_alignment` | `67111` | `invalid_input` | Non-power-of-two, `< 8`, or `> memory.max_alignment` workspace alignment |
| `err_capability_missing` | `67112` | `unsupported` | No candidate device satisfies required capabilities or working-set capacity |
| `err_invalid_key` | `67113` | `invalid_input` | Invalid or `.unset` field in `KernelSignature` |
| `err_execution_failed` | `67114` | `unavailable` | Runtime execution failure from underlying `tensor`/`compute` operation or closed/uninitialized execution `Budget` |
| `err_nan_or_inf` | `67115` | `invalid_input` | Non-finite scalar parameter or non-finite value under `kernels.NanPolicy.reject` |
| `err_invalid_input` | `67116` | `invalid_input` | Runtime input/output slice count mismatch |
| `err_overlap_denied` | `67117` | `conflict` | Overlapping caller output views or output aliasing input view |
| `err_canceled` | `67118` | `canceled` | `base.context.Context` canceled before or during `execute_f64` |
| `err_timeout` | `67119` | `timeout` | `base.context.Context` monotonic deadline expired during `execute_f64` |
| `err_unsupported_device` | `67120` | `unsupported` | Compiled plan targets a non-CPU device unsupported by built-in host `execute_f64` |

## Explicit Policies (`plan/plan.v`)

- `OpKind`:
  - User-callable ops for `add_op` / `add_unary` / `add_binary`: `.add`, `.scale`,
    `.axpy`, `.matmul`, `.relu`, `.sum`, `.dot`.
  - Dedicated/internal ops (rejected by `add_op` with `err_invalid_node`):
    `.input` (via `add_input`), `.transfer` (via `add_transfer`),
    `.fused_scale_add` and `.fused_matmul_add` (emitted only by `compile`).
- `FusionPolicy`: `.unset`, `.none`, `.preserve_numerics` (eliminates
  intermediate memory traffic while preserving bit-for-bit IEEE-754 identity,
  using unfused multiply-add for `fused_scale_add`),
  `.allow_fma_contraction` (contracts `fused_scale_add` to exact `math.fma`).
- `ReusePolicy`: `.unset`, `.no_reuse`, `.greedy_first_fit` (chronological
  lowest-offset first-fit over maintained-sorted coalesced spans in strict
  O(N^2) worst-case time, preserving exact v0.1.0 offsets), `.greedy_best_fit`
  (opt-in size-descending placement selecting the smallest compatible coalesced
  aligned free hole with deterministic lowest-offset tie-breaking, strict
  O(N^2) worst-case time and O(N) space).
- `SchedulingPolicy`: `.unset` (fails closed), `.min_id_topological`
  (deterministic min-ID Kahn topological order; default for backward
  compatibility), `.min_peak_memory` (opt-in memory-releasing topological order
  scheduling `.input` nodes before ops and prioritizing ready ops maximizing
  net freed bytes `freed_bytes - alloc_bytes` with deterministic node-ID
  tie-breaking).
  - `topological_order_with_policy` and `topological_order_with_policy_into`
    rank ready ops by unaligned `payload_size` on the pre-fusion graph (error-atomic
    on `dst`).
  - `plan_memory_with_schedule` ranks ready ops by `cfg.alignment`-rounded
    workspace sizes on the pre-fusion graph and records `first_step`/`last_step`
    in executable-step coordinates (`0..exec_steps-1` for non-input ops,
    `exec_steps` for pinned outputs), matching unfused single-device `compile()`.
  - `compile` under `.min_id_topological` filters the original min-ID Kahn
    order after fusion (zero v0.1.0 drift); under `.min_peak_memory`, it
    schedules the surviving post-fusion DAG using `cfg.memory_config.alignment`-
    rounded workspace sizes.
- `CacheEvictionPolicy`: `.unset`, `.reject_full`, `.lru`
- `OpParams { scalar_f64 f64, target_device tensor.Device }`:
  `scalar_f64` must be finite for `.scale`/`.axpy` (rejected with `err_nan_or_inf`);
  `target_device` is validated on `add_transfer`.

## `ComputeGraph` (`plan/plan.v`)

Single owner; idempotent `destroy()` under `-gc none`.
- `new_graph(cfg GraphConfig) !ComputeGraph` (`cfg.max_nodes > 0`, fail-closed zero value)
- `(mut g ComputeGraph) add_input(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder, dev tensor.Device) !int`
- `(mut g ComputeGraph) add_op(op OpKind, inputs []int, params OpParams) !int`
- Zero-alloc convenience builders: `add_unary`, `add_binary`, `add_transfer`.
- Error-atomic rewiring with full Kahn cycle detection and descendant re-inference:
  - `(mut g ComputeGraph) set_node_inputs(node_id int, inputs []int) !`
  - `(mut g ComputeGraph) set_unary_input(node_id int, input int) !`
  - `(mut g ComputeGraph) set_binary_inputs(node_id int, lhs int, rhs int) !`
  - Validates arity, node IDs, cycles (`err_cycle_detected`), and re-infers all
    affected downstream shapes, dtypes, and byte sizes in tentative topological
    order before committing; on any error, `g` remains bit-for-bit unchanged.
- `(mut g ComputeGraph) mark_output(node_id int) !`
- Queries & validation:
  - `(g &ComputeGraph) is_valid() bool`, `node_count() int`, `input_count() int`,
    `output_count() int`, `node_info(node_id int) !GraphNodeInfo`,
    `validate() !`, `topological_order_into(mut dst []int) !int`,
    `topological_order_with_policy_into(policy SchedulingPolicy, mut dst []int) !int`,
    and free functions `topological_order(g &ComputeGraph) ![]int`,
    `topological_order_with_policy(g &ComputeGraph, policy SchedulingPolicy) ![]int`.

## Memory Planning (`plan/memory_planner.v`)

- `MemoryPlannerConfig { alignment u64, reuse_policy ReusePolicy, workspace_limit resources.Limit }` + `validate() !`
- `plan_memory(graph &ComputeGraph, cfg MemoryPlannerConfig) !MemoryPlan`
  (uses `.min_id_topological`) and
  `plan_memory_with_schedule(graph &ComputeGraph, cfg MemoryPlannerConfig, policy SchedulingPolicy) !MemoryPlan`
  (explicit `SchedulingPolicy`; fails closed on `.unset`)
- `MemoryPlan` (single owner; idempotent `destroy()`):
  - `is_valid() bool`, `alignment() u64`, `assignment_count() int`,
    `assignment_for(node_id int) ?BufferAssignment`,
    `assignment_at(index int) !BufferAssignment`,
    `peak_bytes() u64`, `unoptimized_bytes() u64`, `reuse_savings_bytes() u64`,
    `verify_non_overlapping() bool` (independent O(N^2) check that every pair
    of simultaneously live non-empty workspace slots is byte-disjoint and
    aligned; zero-byte tensors occupy no workspace span; all marked outputs
    stay live through the final commit step).

## `KernelCache` and `KernelSignature` (`plan/kernel_cache.v`)

- `KernelSignature { op OpKind, dtype tensor.DType, order tensor.MemoryOrder, fp_mode kernels.FpMode, nan_policy kernels.NanPolicy, fusion FusionPolicy, device_kind tensor.DeviceType, device_id i32, backend kernels.KernelBackend, isa_mask u64, rank int, is_broadcast bool, simd_compiled bool }`:
  - `validate() !`, `equals(other KernelSignature) bool`,
    `content_hash() !u64` (deterministic canonical digest combining 64-bit
    FNV-1a mixing and `kernels.bits.crc32c` over every field).
- `KernelEntry { signature KernelSignature, content_hash u64, backend kernels.KernelBackend, compiled_tag u64, use_count u64 }`
- `KernelCacheConfig { max_entries int, eviction CacheEvictionPolicy }` + `validate() !`
- `KernelCache` (single owner; idempotent `destroy()`; metadata descriptor cache only, no JIT codegen in `v0.1.0`):
  - `new_kernel_cache(cfg KernelCacheConfig) !KernelCache`
  - `(mut c KernelCache) get(sig KernelSignature) ?KernelEntry` (ordinary miss -> `none`, updates `CacheStats` and LRU clock on hit)
  - `(mut c KernelCache) put(entry KernelEntry) !` (validates `entry.signature`, `entry.content_hash`, and `entry.backend == entry.signature.backend`; under `.reject_full` fails closed with `err_limit_exceeded` atomically; under `.lru` evicts least recently used entry)
  - `(mut c KernelCache) get_or_insert(sig KernelSignature) !KernelEntry`
  - `(mut c KernelCache) invalidate(sig KernelSignature) bool`, `clear()`
  - `(c &KernelCache) is_valid() bool`, `len() int`, `cap() int`, `stats() CacheStats`

## `ExecutionPlan` (`plan/execution_plan.v`)

- `CompileConfig { fp_mode kernels.FpMode, nan_policy kernels.NanPolicy, fusion_policy FusionPolicy, transfer_policy compute.TransferPolicy, selection compute.SelectionOptions, memory_config MemoryPlannerConfig, scheduling_policy SchedulingPolicy = .min_id_topological }` + `validate() !`
  (`scheduling_policy` defaults to `.min_id_topological` for v0.1.0 backward
  compatibility and fails closed with `err_invalid_policy` when explicitly
  `.unset`)
- **Deterministic placement & transfer algorithm:**
  1. Each `.input` node carries its explicit `device`.
  2. Eligible single-use intermediates (`scale+add` in either operand order,
     and `matmul+add` with `[M,N]`, `[N]`, or `[1,N]` bias) are fused when
     `fusion_policy != .none`, the producer is not a graph output, `use_count == 1`,
     and operands share dtype `.f64`.
  3. Surviving post-fusion nodes are scheduled according to
     `cfg.scheduling_policy`: `.min_id_topological` preserves the exact min-ID
     Kahn order, while `.min_peak_memory` computes a memory-releasing
     topological order over the surviving post-fusion DAG using
     `cfg.memory_config.alignment`.
  4. Each surviving op node is placed in scheduled order by calling
     `compute.select_device(profiles, node_workload, cfg.selection)` using a
     deterministic per-node FLOPs/memory/transfer Roofline workload heuristic
     (with input-0 device locality for `input_device`, `tensor.cpu_device()`
     for `output_device`, total input payload for `transfer_in_bytes`, and
     output payload for `transfer_out_bytes`).
  5. User-added `.transfer` nodes (`add_transfer`) are always preserved.
  6. For every non-transfer op operand whose producer device differs from the
     consumer op's placed device:
     - Under `compute.TransferPolicy.forbid_implicit`: fails closed with
       `err_device_mismatch` (`67107`).
     - Under `compute.TransferPolicy.insert_transfer_steps`: emits an explicit
       `.transfer` `PlanStep` (deduplicated per `(src_node, target_device)`)
       before the consumer step and increments `transfer_step_count()`.
  7. Memory planning computes liveness over the final post-fusion,
     post-transfer `steps` sequence before `KernelCache` commits; `compile`
     validates all step signatures and `.reject_full` capacity before inserting
     into `cache` so a failed `compile` leaves `cache` unchanged.
- Compilation:
  - `compile(graph &ComputeGraph, profiles []compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan`
  - `compile_for_device(graph &ComputeGraph, profile compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan`
- `ExecutionPlan` (single owner; idempotent `destroy()`; reusable across runs):
  - Queries: `is_valid()`, `step_count()`, `step_at(index)`, `fused_op_count()`,
    `eliminated_intermediate_count()`, `transfer_step_count()`,
    `peak_workspace_bytes()`, `unoptimized_workspace_bytes()`,
    `estimated_total_ns()`, `input_count()`, `output_count()`,
    `memory_plan_non_overlapping()`, `is_cpu_executable()`,
    `scheduling_policy()`.
  - Host CPU execution (whole-graph error atomic on `outputs`; rejects non-`.f64`
    bindings/steps with `err_dtype_mismatch`, skips workspace allocation when
    `peak == 0`, checks pass-through values under `.reject` before committing,
    preflights input/output overlap, and fails closed with
    `err_unsupported_device` if `!is_cpu_executable()`):
    - `(p &ExecutionPlan) execute_f64(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64]) !ExecutionReport`
    - `(p &ExecutionPlan) execute_f64_with_budget(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64], mut budget resources.Budget) !ExecutionReport`
