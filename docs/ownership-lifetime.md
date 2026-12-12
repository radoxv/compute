# Ownership, Lifetime, and `-gc none` Safety

`radoxv/compute` supports both V's default GC and `-gc none` manual memory
management. V does not enforce compile-time borrow lifetimes; every public
type therefore declares explicit ownership, pin-lifetime, invalidation, and
teardown contracts verified under ASan/LSan/UBSan (`make lsan`).

## Ownership Classification

| Type | Ownership | Backing storage | Teardown under `-gc none` |
| --- | --- | --- | --- |
| `DeviceDescriptor`, `DeviceConfig`, `DeviceCostProfile`, `WorkloadSpec`, `CostEstimate`, `SelectionDecision`, `TransferReceipt`, `DirectOpOptions`, `BackendAbiVersion`, `BackendBufferHandle`, `BackendTransferReq`, `BackendLaunchReq`, `BackendVTable`, `OpParams`, `GraphConfig`, `MemoryPlannerConfig`, `BufferAssignment`, `KernelSignature`, `KernelEntry`, `CacheStats`, `CompileConfig`, `PlanStep`, `ExecutionReport` | Pure value (stack only) | Inline scalar fields and fixed-width C-ABI descriptors | None required; freely copyable |
| `DeviceRegistry` | Single owner | Bounded `[]DeviceDescriptor` | Call `mut r.destroy()` once (idempotent) |
| `DeviceContext` | Single owner per handle | Reference-counted `DeviceCore` (`sync.Mutex`, live buffer count, optional `base.resources.Budget` reference, optional FFI `BackendVTable`) | Call `mut d.destroy()` (idempotent); backing `DeviceCore` stays alive until all live `DeviceBuffer`s and `Fence`s drop their references |
| `DeviceBuffer` | Single owner per handle | Reference-counted `BufferCore` (`sync.Mutex`, `active_pins`, host `memory.Buffer[u8]` or FFI `BackendBufferHandle`) | Call `mut b.release()!` (fails closed if pinned) or `mut b.destroy()` (idempotent; defers physical free while pinned by an active `Fence`) |
| `Fence` | Single owner per handle | Reference-counted `FenceCore` (`sync.Mutex`, state, error code, fixed-cap pinned `&BufferCore` slice, optional FFI fence handle) | Call `mut f.destroy()` (idempotent; unpins any remaining buffers and calls FFI `fence_destroy_fn` once when last ref drops) |
| `ComputeGraph` | Single owner | Node metadata, input-edge arrays, and output ID list | Call `mut g.destroy()` once (idempotent) |
| `MemoryPlan` | Single owner | Per-node `BufferAssignment` slice | Call `mut mp.destroy()` once (idempotent) |
| `KernelCache` | Single owner | Fixed-capacity slot table with LRU timestamps | Call `mut c.destroy()` once (idempotent) |
| `ExecutionPlan` | Single owner | Compiled `[]PlanStep`, embedded `MemoryPlan`, input/output specs | Call `mut ep.destroy()` once (idempotent) |

## Fence-Pinned Buffer Lifetime Protocol

`DeviceBuffer` and `Fence` enforce the V6 invariant **"ownership fino a fence"**
without relying on static borrow checking:

1. **Pinning:** submitting an asynchronous operation or calling
   `fence.pin_buffer(mut buf)!` atomically increments `buf.core.active_pins`
   and `buf.core.ref_count` under `buf.core.mtx` (after confirming the fence is
   `.pending` and pin capacity `max_pins_per_fence` is not exceeded).
2. **Fail-closed exclusion while pinned:** while `buf.is_pinned()` is `true`:
   - `buf.release()` fails closed with `err_buffer_in_use` leaving `buf` live.
   - `copy_bytes_to_device`, `copy_bytes_to_host`, `copy_tensor_into_device_f64`,
     `copy_tensor_into_host_f64`, `copy_between_devices`,
     `device_buffer_view_f64`, `device_buffer_mut_view_f64`, and
     `export_buffer_dlpack_f64` all fail closed with `err_buffer_in_use`.
3. **Unpinning on terminal completion only:**
   - Pins **survive** `fence.wait(ctx)` returning `err_canceled` (`67013`) or
     `err_timeout` (`67014`); the backend may still be accessing pinned buffers.
   - `fence.signal()` and `fence.fail(code)` are valid **only** on host-managed
     fences (`new_pending_fence()`); calling them on an FFI backend-owned fence
     fails closed with `err_invalid_policy` so callers cannot unpin buffers
     while an external backend is still writing.
   - When a fence transitions out of `.pending` (via `signal()`, `fail(code)`,
     or `poll()`/`wait(ctx)` observing `backend_fence_signaled`/`failed`), all
     pinned `BufferCore`s are atomically unpinned (`active_pins--`) and their
     extra references are released.
4. **Pending-fence quiescence & destructor safety on early unwind (`defer`):**
   - If a caller invokes `buf.destroy()` on an early error return while a
     `Fence` still pins `buf`, `buf`'s handle becomes invalid immediately
     (`is_valid() == false`), while physical memory deallocation (and
     `DeviceContext` live-buffer accounting decrement) is deferred until the
     pinning `Fence` completes or quiesces and drops the final `ref_count`.
   - When `fence.destroy()` runs on an FFI backend-owned fence that is still
     `.pending` (for example after `wait(ctx)` timed out), `FenceCore` **first**
     invokes `vtable.fence_destroy_fn(user_data, ffi_fence)` outside core locks
     (whose C-ABI contract in `compute_backend_abi.h` requires synchronous
     quiescence of pending work before returning), and **only after**
     `fence_destroy_fn` returns does it unpin buffers and release their
     `BufferCore` references (invoking `free_fn` on any deferred-destroyed
     buffer strictly *after* quiescence).

## Host-Owned Views & DLPack Borrow Export

- `device_buffer_view_f64(src &DeviceBuffer)` and
  `device_buffer_mut_view_f64(mut dst DeviceBuffer)` return non-owning
  `tensor.TensorView[f64]` / `tensor.TensorMutView[f64]` backed directly by
  `dst`'s aligned CPU `memory.Buffer[u8]` (constructed via checked
  `memory.unsafe_view_from_ptr[f64]` / `memory.unsafe_mut_view_from_ptr[f64]`).
  They fail closed on non-CPU devices (`err_unsupported_device`), untyped or
  non-f64 buffers (`err_dtype_mismatch`), and pinned buffers
  (`err_buffer_in_use`). **Borrow discipline:** because V lacks compile-time
  borrow checking, callers MUST NOT pin, release, destroy, or alias-mutate the
  backing `DeviceBuffer` while a returned `TensorView`/`TensorMutView` is live.
- `export_buffer_dlpack_f64(src &DeviceBuffer)` produces a read-only
  `tensor.DLPackCapsule` via `tensor.export_dlpack_borrowed`. **Borrow end
  rule:** calling `cap.take_managed_ptr()` transfers ownership of the descriptor
  to a foreign consumer — it does **not** end the data borrow. `src` MUST remain
  alive, unpinned, and unmutated until the exported descriptor's `deleter` has
  actually executed (either via `cap.destroy()` if unconsumed, or via the
  foreign consumer invoking `managed.deleter(managed)` after
  `take_managed_ptr()`).

## C-ABI Provider (`BackendVTable`) Lifetime Rules

- `BackendVTable` mirrors `compute_backend_abi.h` (verified on 64-bit
  little-endian targets). `user_data` is a borrowed opaque pointer owned by the
  caller; the backing provider context MUST outlive `DeviceContext` and every
  `DeviceBuffer` / `Fence` allocated from it.
- `BackendLaunchReq.inputs`, `.outputs`, and each `DLTensor.shape` / `.strides`
  are borrowed strictly for the duration of the `launch_fn` call; asynchronous
  backends MUST copy needed descriptor metadata before returning.
- `BackendFreeFn` and `BackendFenceDestroyFn` are infallible teardown consumers
  (`void` return) invoked at most once per live handle when the final internal
  reference count reaches `0`. `BackendFenceDestroyFn` MUST synchronously
  quiesce pending backend work before returning.
- `BackendVTable` uses plain C function pointers only, eliminating V 0.5.3
  interface-box `memdup` leaks (`vlang/v#33855`).

## Lock Ordering, Concurrency & `-gc none` Discipline

- **Global lock hierarchy (deadlock-free):**
  1. `FenceCore.mtx` -> `BufferCore.mtx` -> `DeviceCore.mtx` (strictly
     top-down; never acquire an earlier tier while holding a later tier).
  2. Operations acquiring two or more `BufferCore`s (such as
     `copy_between_devices` or `run_binary_f64`) deduplicate cores by
     `u64(voidptr(core))`, acquire their mutexes in strictly ascending address
     order, verify `active_pins == 0`, increment a transient in-flight pin
     count before unlocking, and execute all byte copies and external provider
     callbacks **outside** every core mutex (preventing both AB-BA deadlocks,
     self-deadlocks on aliased handles, and pin/use races).
  3. Always compare `&Struct` pointers via `voidptr(a) == voidptr(b)`
     (`vlang/v#33854`).
  4. Handle destruction (`buf.destroy()`, `fence.destroy()`, `dev.destroy()`)
     must not race concurrently with another thread using the *same* mutable
     handle variable; distinct handles sharing underlying cores are thread-safe
     via reference counting and the lock hierarchy above.
- `ComputeGraph`, `MemoryPlan`, `KernelCache`, `DeviceRegistry`, and
  `ExecutionPlan` are single-owner containers; external synchronization is
  required if mutated across threads (immutable `ExecutionPlan` metadata may be
  read concurrently, and distinct `execute_f64` calls allocate independent
  scratch workspaces).
- Always free returned `IError` values on handled error branches via
  `base.errors.destroy_error(err)` under `-gc none`.
- Every multi-step constructor guards partial allocations with
  `mut ok := false; defer { if !ok { ... } }` so error returns leak 0 bytes.
