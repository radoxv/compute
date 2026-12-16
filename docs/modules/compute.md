# Module `compute` Specification

Import: `import compute`

Root module of `radoxv/compute` (V6 `compute` P1 surface). Provides real host
capability discovery backed by `kernels.cpu`, bounded `DeviceRegistry`,
fixed-width C-ABI `BackendVTable`, budgeted `DeviceBuffer` with explicit
Host/Device and Device/Device transfers, DLPack borrow export, lifetime-pinning
`Fence` with cooperative `base.context.Context` waits, direct single-op device
execution, and an explicit Roofline `CostModel` / `select_device`.

## Error Codes (`67000..67099`)

All errors use `base.errors.new_literal(code, category, msg)` (disjoint from
`base`, `memory`, `kernels`, and `tensor`). Lower-layer errors from
`base.context`, `base.resources`, `memory`, `kernels`, or `tensor` are
translated into this range and the caught `IError` is freed via
`base.errors.destroy_error(err)`:

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `67001` | `invalid_input` | `.unset` enum policy or invalid profile/config policy field |
| `err_uninitialized` | `67002` | `invalid_input` | Zero-value or destroyed struct/handle (`DeviceContext`, `DeviceBuffer`, `Fence`, `DeviceRegistry`, `Context`, etc.) |
| `err_unsupported_device` | `67003` | `unsupported` | Non-CPU device passed to CPU-only view/execution or invalid device descriptor |
| `err_device_mismatch` | `67004` | `invalid_input` | Operand or buffer resides on a different device than the target `DeviceContext` (no implicit transfer) |
| `err_capability_missing` | `67005` | `unsupported` | Device lacks required capability bit(s) or working-set capacity |
| `err_invalid_size` | `67006` | `invalid_input` | Zero/invalid allocation size, alignment, or transfer length mismatch |
| `err_overflow` | `67007` | `invalid_input` | Checked byte, cumulative allocation, offset, or Roofline `u64`/`f64` cost overflow |
| `err_limit_exceeded` | `67008` | `limit_exceeded` | `max_buffer_bytes`, `max_live_buffers`, `max_pins_per_fence`, `DeviceRegistry` cap, or `base.resources.Budget` exhausted |
| `err_out_of_bounds` | `67009` | `invalid_input` | Out-of-bounds offset, byte span, or device index |
| `err_buffer_in_use` | `67010` | `conflict` | Operation rejected because `DeviceBuffer` is pinned by at least one pending `Fence` |
| `err_fence_closed` | `67011` | `closed` | `Fence` is already signaled, failed, or destroyed when mutating/pinning |
| `err_fence_failed` | `67012` | `unavailable` | `Fence` completed in `.failed` state with a non-zero backend status code |
| `err_canceled` | `67013` | `canceled` | `base.context.Context` canceled before or during `wait`/`run` |
| `err_timeout` | `67014` | `timeout` | `base.context.Context` monotonic deadline expired during `wait` |
| `err_overlap_denied` | `67015` | `conflict` | Disallowed buffer aliasing/overlap under `memory.AliasPolicy` |
| `err_shape_mismatch` | `67016` | `invalid_input` | Incompatible tensor shape or rank for transfer or op |
| `err_dtype_mismatch` | `67017` | `invalid_input` | Incompatible or missing `tensor.DType` on typed buffer operation |
| `err_nan_or_inf` | `67018` | `invalid_input` | Non-finite parameter in cost profile or non-finite value under `kernels.NanPolicy.reject` |
| `err_allocation_failed` | `67019` | `unavailable` | Backing `memory` or FFI provider allocation failed |
| `err_conflict` | `67020` | `conflict` | Duplicate device registration or duplicate buffer pin |
| `err_not_found` | `67021` | `not_found` | Requested device not present in candidate set |
| `err_provider_failed` | `67022` | `unavailable` | External C-ABI `BackendVTable` callback returned non-zero status |

## Constants, Capability Bits, and Policies

- `pub const version = '0.2.0'`
- `pub const max_devices = 64`
- `pub const max_transfer_alignment = memory.max_alignment`
- Capability bitmasks (`u64`):
  `cap_f64`, `cap_f32`, `cap_i64`, `cap_i32`, `cap_i8`, `cap_fma`, `cap_matmul`,
  `cap_elementwise`, `cap_reduction`, `cap_dlpack_interop`, `cap_async_fence`,
  `cap_unified_memory` (sole unified-memory source of truth), and
  `known_capability_mask`.
- Explicit fail-closed policies (`.unset` always rejected):
  - `SelectionPolicy { unset, min_total_cost, min_compute_cost, prefer_host, strict_device }`
  - `TransferDirection { unset, host_to_device, device_to_host, device_to_device }`
  - `TransferPolicy { unset, forbid_implicit, insert_transfer_steps }`
  - `WaitPolicy { unset, yield_only, sleep_ns }`
  - `DirectOp { unset, add, scale, axpy, matmul, relu, sum, dot }`
  - `FenceState { unset, pending, signaled, failed }`

## Device Discovery and `DeviceRegistry` (`device.v`)

- `DeviceDescriptor` (pure stack value with private fields enforcing constructor
  validation; callers cannot forge `valid` or `host_verified` via struct literals):
  - Accessors: `is_valid() bool`, `device() tensor.Device`, `capabilities() u64`,
    `isa_mask() u64`, `arch() cpu.Arch`, `simd_compiled() bool`,
    `topology() cpu.Topology`, `cache_info() cpu.CacheInfo`,
    `max_buffer_bytes() u64`, `min_alignment() u64`, `is_unified_memory() bool`,
    `is_host_verified() bool`, `supports(mask u64) bool`, `validate() !`.
- Discovery & construction:
  - `host_cpu_descriptor() DeviceDescriptor`: probes live host CPU via
    `kernels.cpu.features()`, `topology()`, `cache_info()`, `simd_compiled()`.
    `is_host_verified() == true`, `device() == tensor.cpu_device()`, 0 heap allocs.
  - `devices() []DeviceDescriptor`: returns live discovered devices on this
    host (host CPU only; never fabricates GPUs). Caller frees slice under `-gc none`.
  - `devices_into(mut dst []DeviceDescriptor) !int`: zero-alloc variant writing
    into caller slice.
  - `new_device_descriptor(dev tensor.Device, capabilities u64, isa_mask u64, max_buffer_bytes u64, min_alignment u64) !DeviceDescriptor`:
    builds a validated synthetic/external descriptor (`is_host_verified() == false`;
    unified memory encoded via `cap_unified_memory` in `capabilities`).
- `DeviceRegistry` (single owner; `destroy()` under `-gc none`):
  - `new_device_registry(max_entries int) !DeviceRegistry` (`1..max_devices`)
  - `(mut r DeviceRegistry) register(desc DeviceDescriptor) !` (runs full `desc.validate()`, rejects duplicate `tensor.Device` -> `err_conflict`, full -> `err_limit_exceeded`)
  - `(r &DeviceRegistry) find(dev tensor.Device) ?DeviceDescriptor`
  - `(r &DeviceRegistry) at(index int) !DeviceDescriptor`
  - `(r &DeviceRegistry) len() int`, `cap() int`, `is_valid() bool`
  - `(mut r DeviceRegistry) destroy()`

## C-ABI Backend Provider Boundary (`compute_backend_abi.h`, `backend.v`)

64-bit little-endian verified fixed-width structs mirroring
`compute_backend_abi.h` (`i32`, `u32`, `u64`, `f64`, `voidptr`,
`&tensor.DLTensor`; never V enum ordinals on the wire):
- `pub const backend_abi_major = u32(1)`, `pub const backend_abi_minor = u32(0)`
- Fence poll states: `backend_fence_pending` (1), `backend_fence_signaled` (2), `backend_fence_failed` (3)
- Transfer directions: `backend_transfer_h2d` (1: `src`=host, `dst`=`handle.raw`),
  `backend_transfer_d2h` (2: `src`=`handle.raw`, `dst`=host),
  `backend_transfer_d2d` (3: both `handle.raw` on same provider)
- Stable wire codes: `backend_op_{add,scale,axpy,matmul,relu,sum,dot}`,
  `backend_dtype_{f64,f32,i64,i32,i16,i8,u64,u32,u16,u8,bool}`,
  `backend_fp_mode_{strict,approx}`, `backend_nan_policy_{propagate,reject}`,
  plus conversion helpers `direct_op_to_abi`, `dtype_to_abi`, `fp_mode_to_abi`,
  `nan_policy_to_abi`. `BackendBufferHandle.device_type` uses DLPack v1.0
  `DLDeviceType` codes via `tensor.Device.to_dlpack()`.
- `BackendAbiVersion` (8 B), `BackendBufferHandle` (32 B),
  `BackendTransferReq` (32 B, `flags == 0`), `BackendLaunchReq` (56 B; offsets
  `inputs=24, outputs=32, scalar_f64=40, flags=48`; `inputs`/`outputs` and
  `DLTensor.shape`/`strides` are valid only during `launch_fn`; returning `0`
  with `*out_fence == nil` means synchronous completion).
- Plain function pointers (zero V interface boxing):
  `BackendAllocFn`, infallible `BackendFreeFn` (`void`), `BackendTransferFn`,
  `BackendLaunchFn`, `BackendFencePollFn`, infallible quiescing
  `BackendFenceDestroyFn` (`void`).
- `BackendVTable` with `(v BackendVTable) validate(desc DeviceDescriptor) !`.

## `DeviceContext`, `DeviceBuffer`, Explicit Transfers, and `Fence` (`buffer.v`, `fence.v`)

- `DeviceConfig { max_buffer_bytes u64, default_alignment u64, max_live_buffers int, max_pins_per_fence int, wait_policy WaitPolicy, poll_interval_ns u64 }` + `validate() !`
  (`max_pins_per_fence` bounded to `1..4096`; `poll_interval_ns == 0` mandatory
  for `.yield_only`, `1..max_i64` mandatory for `.sleep_ns`; `min_alignment()`
  on `DeviceDescriptor` is advisory descriptor metadata while allocations enforce
  power-of-two alignments in `[8, max_transfer_alignment]`).
- `DeviceContext` (single owner per handle; idempotent `destroy()`):
  - `new_host_cpu_device(cfg DeviceConfig) !DeviceContext`
  - `new_host_cpu_device_with_budget(cfg DeviceConfig, mut parent resources.Budget) !DeviceContext`
    (owns a hierarchical child `Budget` with `unlimited` child limit so `parent`
    governs cumulative bytes while `cfg.max_buffer_bytes` governs per-buffer size;
    note that `memory.aligned_with_budget` reserves `payload + align - 1` bytes
    per aligned allocation)
  - `new_custom_device(desc DeviceDescriptor, vtable BackendVTable, cfg DeviceConfig) !DeviceContext`
  - Queries: `is_valid()`, `device() tensor.Device`, `descriptor() DeviceDescriptor`, `live_buffers() int`, `allocated_bytes() u64`
  - Allocation: `allocate(bytes u64) !DeviceBuffer`, `allocate_aligned(bytes u64, align u64) !DeviceBuffer`, `allocate_tensor(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder) !DeviceBuffer`
  - Explicit Fences: `new_pending_fence() !Fence`, `new_signaled_fence() !Fence`
  - Direct Single-Op Execution (`ctx` first after receiver):
    - `(mut d DeviceContext) run_unary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, src &DeviceBuffer, opts DirectOpOptions) !Fence`
    - `(mut d DeviceContext) run_binary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, a &DeviceBuffer, b &DeviceBuffer, opts DirectOpOptions) !Fence`
- `DeviceBuffer`:
  - Explicit transfers (reject pinned buffers with `err_buffer_in_use`; support
    both `.row_major` and `.col_major` tensor round-trips; D2H custom transfers
    stage through a temporary buffer before committing to caller memory; H2D/D2D
    custom providers must leave destination untouched on non-zero return per
    `compute_backend_abi.h`):
    `copy_bytes_to_device`, `copy_bytes_to_host`, `copy_tensor_to_device_f64`,
    `copy_tensor_to_host_f64`, `copy_tensor_into_device_f64`,
    `copy_tensor_into_host_f64`, `copy_between_devices` (checks matching
    `dtype`, `shape`, and `order` when both buffers are typed; direct `d2d` on
    same provider or explicit bounded host staging across distinct providers,
    always reporting `TransferDirection.device_to_device` in `TransferReceipt`).
  - Host CPU zero-copy views & DLPack borrow export:
    `device_buffer_view_f64`, `device_buffer_mut_view_f64`,
    `export_buffer_dlpack_f64` (borrow remains active until the exported
    descriptor's `deleter` executes).
- `Fence`:
  - `is_valid()`, `state()`, `is_signaled()`, `is_failed()`, `error_code()`, `pinned_count()`
  - `pin_buffer(mut buf DeviceBuffer) !`, `poll() !`, `wait(ctx &bctx.Context) !` (pins survive `err_canceled` / `err_timeout`)
  - `signal() !` and `fail(code i32) !` (host-managed pending fences only; fail closed with `err_invalid_policy` on FFI fences and `err_fence_closed` once terminal)
  - `destroy()` (quiesces pending FFI fences via `fence_destroy_fn` strictly before unpinning/freeing pinned buffers).

## Roofline Cost Estimation & Device Selection (`cost.v`)

- `DeviceCostProfile` (private fields, constructor-validated via `new_cost_profile`):
  - `new_cost_profile(desc DeviceDescriptor, peak_gflops f64, memory_bandwidth_gbps f64, transfer_bandwidth_gbps f64, launch_overhead_ns u64, transfer_overhead_ns u64, provenance resources.CostKind) !DeviceCostProfile`
  - Unified memory is read exclusively from `desc.is_unified_memory()` (`cap_unified_memory`).
  - Accessors: `is_valid()`, `descriptor()`, `device()`, `peak_gflops()`, `memory_bandwidth_gbps()`, `transfer_bandwidth_gbps()`, `launch_overhead_ns()`, `transfer_overhead_ns()`, `is_unified_memory()`, `provenance()`, `validate() !`.
- `WorkloadSpec` + `validate() !`, `SelectionOptions { policy SelectionPolicy, target_device tensor.Device }` + `validate() !`.
- `estimate_cost(profile DeviceCostProfile, workload WorkloadSpec) !CostEstimate`
- `select_device(profiles []DeviceCostProfile, workload WorkloadSpec, opts SelectionOptions) !SelectionDecision`:
  - `.min_total_cost`: minimizes `total_time_ns` (tie-break: CPU first, lower `DeviceType`, lower `device.id`)
  - `.min_compute_cost`: minimizes `launch_overhead_ns + roofline_exec_ns`
  - `.prefer_host`: selects eligible host CPU; fails closed with `err_capability_missing` if no eligible CPU exists
  - `.strict_device`: selects `opts.target_device` if present (`err_not_found` if absent) and eligible (`err_capability_missing` if ineligible).
