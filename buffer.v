module compute

import base.context as bctx
import base.resources
import kernels
import memory
import sync
import tensor

// DeviceConfig explicitly configures limits, alignment, and fence waiting for a DeviceContext.
// Zero value DeviceConfig{} fails closed on validate().
// Validation rules: max_buffer_bytes > 0 (<= max_int), default_alignment power-of-two in [8, max_transfer_alignment],
// max_live_buffers > 0, max_pins_per_fence > 0, wait_policy != .unset,
// poll_interval_ns == 0 when wait_policy == .yield_only and poll_interval_ns > 0 when wait_policy == .sleep_ns.
pub struct DeviceConfig {
pub:
	max_buffer_bytes   u64
	default_alignment  u64
	max_live_buffers   int
	max_pins_per_fence int
	wait_policy        WaitPolicy
	poll_interval_ns   u64
}

// validate verifies that all DeviceConfig fields are explicit, positive, and consistent.
pub fn (c DeviceConfig) validate() ! {
	return unimplemented_err()
}

// DirectOpOptions configures explicit numeric and aliasing policies for DeviceContext.run_*_f64.
pub struct DirectOpOptions {
pub:
	fp_mode      kernels.FpMode
	nan_policy   kernels.NanPolicy
	alias_policy memory.AliasPolicy
	scalar_f64   f64
}

// validate verifies that all policy fields in DirectOpOptions are set.
pub fn (o DirectOpOptions) validate() ! {
	return unimplemented_err()
}

// TransferReceipt records the observed outcome of an explicit copy_between_devices transfer.
pub struct TransferReceipt {
pub:
	src_device        tensor.Device
	dst_device        tensor.Device
	direction         TransferDirection
	bytes_transferred u64
}

struct DeviceCore {
mut:
	mtx             &sync.Mutex = unsafe { nil }
	desc            DeviceDescriptor
	cfg             DeviceConfig
	is_custom       bool
	vtable          BackendVTable
	has_budget      bool
	budget          resources.Budget
	live_buffers    int
	allocated_bytes u64
	ref_count       u64
}

struct BufferCore {
mut:
	mtx         &sync.Mutex = unsafe { nil }
	dev_core    &DeviceCore = unsafe { nil }
	size_bytes  u64
	align_bytes u64
	is_custom   bool
	host_buf    memory.Buffer[u8]
	has_buf     bool
	ffi_handle  BackendBufferHandle
	typed       bool
	dt          tensor.DType
	shp         tensor.Shape
	order       tensor.MemoryOrder
	active_pins u64
	ref_count   u64
}

// DeviceContext owns a configured host CPU or C-ABI custom compute device context.
// Single owner per handle; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct DeviceContext {
mut:
	core &DeviceCore = unsafe { nil }
}

// DeviceBuffer owns an explicit byte or typed tensor allocation bound to one DeviceContext.
// Call release()! to enforce unpinned teardown, or destroy() idempotently under -gc none
// (deferring physical deallocation until any pinning Fence completes). Zero value fails closed.
pub struct DeviceBuffer {
mut:
	core &BufferCore = unsafe { nil }
}

// new_host_cpu_device constructs a configured host CPU DeviceContext using real host capabilities.
pub fn new_host_cpu_device(cfg DeviceConfig) !DeviceContext {
	return unimplemented_err()
}

// new_host_cpu_device_with_budget constructs a host CPU DeviceContext whose allocations charge a child
// budget hierarchically bound to parent (parent stays alive via ref-counting even if destroyed first).
pub fn new_host_cpu_device_with_budget(cfg DeviceConfig, mut parent resources.Budget) !DeviceContext {
	return unimplemented_err()
}

// new_custom_device constructs a DeviceContext backed by an explicit C-ABI BackendVTable.
pub fn new_custom_device(desc DeviceDescriptor, vtable BackendVTable, cfg DeviceConfig) !DeviceContext {
	return unimplemented_err()
}

// is_valid reports whether d references a live DeviceContext.
pub fn (d &DeviceContext) is_valid() bool {
	return d.core != unsafe { nil }
}

// device returns the tensor.Device identity of d (invalid Device{} if uninitialized).
pub fn (d &DeviceContext) device() tensor.Device {
	return tensor.Device{}
}

// descriptor returns the DeviceDescriptor of d (invalid DeviceDescriptor{} if uninitialized).
pub fn (d &DeviceContext) descriptor() DeviceDescriptor {
	return DeviceDescriptor{}
}

// live_buffers returns the current number of live buffers owned by d.
pub fn (d &DeviceContext) live_buffers() int {
	return 0
}

// allocated_bytes returns the total live payload bytes currently allocated on d.
pub fn (d &DeviceContext) allocated_bytes() u64 {
	return 0
}

// allocate allocates bytes on d using cfg.default_alignment.
pub fn (mut d DeviceContext) allocate(bytes u64) !DeviceBuffer {
	return unimplemented_err()
}

// allocate_aligned allocates bytes on d aligned to power-of-two align.
pub fn (mut d DeviceContext) allocate_aligned(bytes u64, align u64) !DeviceBuffer {
	return unimplemented_err()
}

// allocate_tensor allocates a typed contiguous tensor buffer on d with checked byte size.
pub fn (mut d DeviceContext) allocate_tensor(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder) !DeviceBuffer {
	return unimplemented_err()
}

// new_pending_fence creates a pending Fence bound to d's wait and pin configuration.
pub fn (mut d DeviceContext) new_pending_fence() !Fence {
	return unimplemented_err()
}

// new_signaled_fence creates an already-signaled Fence bound to d.
pub fn (mut d DeviceContext) new_signaled_fence() !Fence {
	return unimplemented_err()
}

// run_unary_f64 submits or executes a single unary f64 op on d, returning its completion Fence.
// Context is the first parameter after receiver (Design Standard 0.2).
// Rejects cross-device buffers (err_device_mismatch), pinned buffers (err_buffer_in_use), and missing caps.
pub fn (mut d DeviceContext) run_unary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, src &DeviceBuffer, opts DirectOpOptions) !Fence {
	return unimplemented_err()
}

// run_binary_f64 submits or executes a single binary f64 op on d, returning its completion Fence.
// Context is the first parameter after receiver (Design Standard 0.2).
// Rejects cross-device buffers (err_device_mismatch), pinned buffers (err_buffer_in_use), and missing caps.
pub fn (mut d DeviceContext) run_binary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, a &DeviceBuffer, b &DeviceBuffer, opts DirectOpOptions) !Fence {
	return unimplemented_err()
}

// destroy drops this DeviceContext handle's reference idempotently under -gc none.
pub fn (mut d DeviceContext) destroy() {
	d = DeviceContext{}
}

// is_valid reports whether b references a live DeviceBuffer.
pub fn (b &DeviceBuffer) is_valid() bool {
	return b.core != unsafe { nil }
}

// device returns the tensor.Device owning b.
pub fn (b &DeviceBuffer) device() tensor.Device {
	return tensor.Device{}
}

// size_bytes returns the logical byte size of b.
pub fn (b &DeviceBuffer) size_bytes() u64 {
	return 0
}

// alignment returns the guaranteed alignment of b in bytes.
pub fn (b &DeviceBuffer) alignment() u64 {
	return 0
}

// is_typed reports whether b was allocated with tensor shape/dtype/order metadata.
pub fn (b &DeviceBuffer) is_typed() bool {
	return false
}

// dtype returns b's tensor.DType (.unset if untyped or invalid).
pub fn (b &DeviceBuffer) dtype() tensor.DType {
	return .unset
}

// shape returns b's tensor.Shape (invalid Shape{} if untyped or invalid).
pub fn (b &DeviceBuffer) shape() tensor.Shape {
	return tensor.Shape{}
}

// memory_order returns b's tensor.MemoryOrder (.unset if untyped or invalid).
pub fn (b &DeviceBuffer) memory_order() tensor.MemoryOrder {
	return .unset
}

// is_pinned reports whether at least one active Fence currently pins b.
pub fn (b &DeviceBuffer) is_pinned() bool {
	return false
}

// pin_count returns the number of active Fences currently pinning b.
pub fn (b &DeviceBuffer) pin_count() u64 {
	return 0
}

// release fails closed with err_buffer_in_use if b is pinned, otherwise frees b immediately.
pub fn (mut b DeviceBuffer) release() ! {
	return unimplemented_err()
}

// destroy drops the caller's ownership handle idempotently under -gc none.
// If b is pinned by an active Fence, physical deallocation is deferred until the fence unpins it.
pub fn (mut b DeviceBuffer) destroy() {
	b = DeviceBuffer{}
}

// copy_bytes_to_device explicitly copies host bytes src into dst; fails closed if pinned or size mismatch.
pub fn copy_bytes_to_device(mut dst DeviceBuffer, src []u8) ! {
	return unimplemented_err()
}

// copy_bytes_to_host explicitly copies device bytes from src into host dst; fails closed if pinned or size mismatch.
pub fn copy_bytes_to_host(mut dst []u8, src &DeviceBuffer) ! {
	return unimplemented_err()
}

// copy_tensor_to_device_f64 allocates a typed DeviceBuffer on dev and explicitly copies src into it.
pub fn copy_tensor_to_device_f64(mut dev DeviceContext, src tensor.TensorView[f64], order tensor.MemoryOrder) !DeviceBuffer {
	return unimplemented_err()
}

// copy_tensor_to_host_f64 allocates an owned host tensor.Tensor[f64] and explicitly copies src into it.
pub fn copy_tensor_to_host_f64(src &DeviceBuffer, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	return unimplemented_err()
}

// copy_tensor_into_device_f64 explicitly copies src into a pre-allocated typed f64 DeviceBuffer dst.
pub fn copy_tensor_into_device_f64(mut dst DeviceBuffer, src tensor.TensorView[f64]) ! {
	return unimplemented_err()
}

// copy_tensor_into_host_f64 explicitly copies typed f64 DeviceBuffer src into caller-provided host view dst.
pub fn copy_tensor_into_host_f64(mut dst tensor.TensorMutView[f64], src &DeviceBuffer) ! {
	return unimplemented_err()
}

// copy_between_devices explicitly copies bytes between src and dst buffers, returning a TransferReceipt.
pub fn copy_between_devices(mut dst_dev DeviceContext, mut dst DeviceBuffer, src_dev &DeviceContext, src &DeviceBuffer) !TransferReceipt {
	return unimplemented_err()
}

// device_buffer_view_f64 returns a zero-copy read-only tensor.TensorView[f64] over an unpinned host CPU buffer.
pub fn device_buffer_view_f64(src &DeviceBuffer) !tensor.TensorView[f64] {
	return unimplemented_err()
}

// device_buffer_mut_view_f64 returns a zero-copy mutable tensor.TensorMutView[f64] over an unpinned host CPU buffer.
pub fn device_buffer_mut_view_f64(mut dst DeviceBuffer) !tensor.TensorMutView[f64] {
	return unimplemented_err()
}

// export_buffer_dlpack_f64 exports a read-only DLPack v1.0 capsule borrowing an unpinned host CPU f64 buffer.
pub fn export_buffer_dlpack_f64(src &DeviceBuffer) !tensor.DLPackCapsule {
	return unimplemented_err()
}
