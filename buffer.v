module compute

import base.context as bctx
import base.errors
import base.resources
import kernels
import math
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
	if c.max_buffer_bytes == 0 || c.max_buffer_bytes > u64(max_int) {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_buffer_bytes must be in 1..max_int')
	}
	if !memory.is_power_of_two(c.default_alignment) || c.default_alignment < 8
		|| c.default_alignment > max_transfer_alignment {
		return errors.new_literal(err_invalid_size, .invalid_input, 'default_alignment must be power-of-two in [8, max_transfer_alignment]')
	}
	if c.max_live_buffers <= 0 || c.max_pins_per_fence <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_live_buffers and max_pins_per_fence must be positive')
	}
	if c.max_pins_per_fence > 4096 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_pins_per_fence exceeds 4096')
	}
	match c.wait_policy {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset wait_policy')
		}
		.yield_only {
			if c.poll_interval_ns != 0 {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'poll_interval_ns must be 0 for yield_only')
			}
		}
		.sleep_ns {
			if c.poll_interval_ns == 0 || c.poll_interval_ns > u64(max_i64) {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'poll_interval_ns must be in 1..max_i64 for sleep_ns')
			}
		}
	}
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
	if o.fp_mode == .unset || o.nan_policy == .unset || o.alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in DirectOpOptions')
	}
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

fn release_device_core(mut dc &DeviceCore) {
	if dc == unsafe { nil } {
		return
	}
	dc.mtx.lock()
	if dc.ref_count > 0 {
		dc.ref_count--
	}
	zero := dc.ref_count == 0
	dc.mtx.unlock()
	if !zero {
		return
	}
	if dc.has_budget {
		dc.budget.destroy()
	}
	unsafe {
		free(voidptr(dc.mtx))
		free(voidptr(dc))
	}
}

fn release_buffer_core(mut bc &BufferCore) {
	if bc == unsafe { nil } {
		return
	}
	bc.mtx.lock()
	if bc.ref_count > 0 {
		bc.ref_count--
	}
	zero := bc.ref_count == 0
	bc.mtx.unlock()
	if !zero {
		return
	}
	mut dc := bc.dev_core
	if bc.is_custom {
		if dc != unsafe { nil } && dc.vtable.free_fn != unsafe { nil } {
			dc.vtable.free_fn(dc.vtable.user_data, bc.ffi_handle)
		}
	} else if bc.has_buf {
		bc.host_buf.destroy()
		bc.has_buf = false
	}
	if dc != unsafe { nil } {
		dc.mtx.lock()
		if dc.live_buffers > 0 {
			dc.live_buffers--
		}
		if dc.allocated_bytes >= bc.size_bytes {
			dc.allocated_bytes -= bc.size_bytes
		} else {
			dc.allocated_bytes = 0
		}
		dc.mtx.unlock()
		release_device_core(mut dc)
	}
	unsafe {
		free(voidptr(bc.mtx))
		free(voidptr(bc))
	}
}

struct TransientPins {
mut:
	cores [3]&BufferCore
	count int
}

fn buffer_core_ptr(bc &BufferCore) !voidptr {
	if bc.is_custom {
		return bc.ffi_handle.raw
	}
	addr := bc.host_buf.address() or { return translate_memory_error(err, false) }
	return voidptr(addr)
}

fn acquire_transient_pins(c0 &BufferCore, c1 &BufferCore, c2 &BufferCore) !TransientPins {
	mut uniq := [3]&BufferCore{init: unsafe { nil }}
	mut n := 0
	candidates := [c0, c1, c2]!
	for c in candidates {
		if c == unsafe { nil } {
			continue
		}
		mut seen := false
		for i := 0; i < n; i++ {
			if voidptr(uniq[i]) == voidptr(c) {
				seen = true
				break
			}
		}
		if !seen {
			uniq[n] = unsafe { c }
			n++
		}
	}
	// Sort strictly by ascending address to enforce deadlock-free lock order.
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if u64(voidptr(uniq[j])) < u64(voidptr(uniq[i])) {
				tmp := uniq[i]
				uniq[i] = uniq[j]
				uniq[j] = tmp
			}
		}
	}
	for i := 0; i < n; i++ {
		uniq[i].mtx.lock()
	}
	for i := 0; i < n; i++ {
		if uniq[i].active_pins > 0 {
			for k := n - 1; k >= 0; k-- {
				uniq[k].mtx.unlock()
			}
			return errors.new_literal(err_buffer_in_use, .conflict, 'buffer is pinned by active fence')
		}
	}
	for i := 0; i < n; i++ {
		uniq[i].active_pins++
		uniq[i].ref_count++
	}
	for k := n - 1; k >= 0; k-- {
		uniq[k].mtx.unlock()
	}
	return TransientPins{
		cores: uniq
		count: n
	}
}

fn release_transient_pins(tp TransientPins) {
	for i := 0; i < tp.count; i++ {
		mut bc := tp.cores[i]
		if bc == unsafe { nil } {
			continue
		}
		bc.mtx.lock()
		if bc.active_pins > 0 {
			bc.active_pins--
		}
		bc.mtx.unlock()
		release_buffer_core(mut bc)
	}
}

// new_host_cpu_device constructs a configured host CPU DeviceContext using real host capabilities.
pub fn new_host_cpu_device(cfg DeviceConfig) !DeviceContext {
	cfg.validate()!
	mtx := sync.new_mutex()
	core := &DeviceCore{
		mtx:        mtx
		desc:       host_cpu_descriptor()
		cfg:        cfg
		is_custom:  false
		has_budget: false
		ref_count:  1
	}
	return DeviceContext{
		core: core
	}
}

// new_host_cpu_device_with_budget constructs a host CPU DeviceContext whose allocations charge a child
// budget hierarchically bound to parent (parent stays alive via ref-counting even if destroyed first).
pub fn new_host_cpu_device_with_budget(cfg DeviceConfig, mut parent resources.Budget) !DeviceContext {
	cfg.validate()!
	mut child := resources.new_child_budget(mut parent, resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.unlimited_limit()
			hard: resources.unlimited_limit()
		}
		max_active_leases: cfg.max_live_buffers
	}) or { return translate_resources_error(err, false) }
	mtx := sync.new_mutex()
	core := &DeviceCore{
		mtx:        mtx
		desc:       host_cpu_descriptor()
		cfg:        cfg
		is_custom:  false
		has_budget: true
		budget:     child
		ref_count:  1
	}
	return DeviceContext{
		core: core
	}
}

// new_custom_device constructs a DeviceContext backed by an explicit C-ABI BackendVTable.
pub fn new_custom_device(desc DeviceDescriptor, vtable BackendVTable, cfg DeviceConfig) !DeviceContext {
	desc.validate()!
	vtable.validate(desc)!
	cfg.validate()!
	mtx := sync.new_mutex()
	core := &DeviceCore{
		mtx:       mtx
		desc:      desc
		cfg:       cfg
		is_custom: true
		vtable:    vtable
		ref_count: 1
	}
	return DeviceContext{
		core: core
	}
}

// is_valid reports whether d references a live DeviceContext.
pub fn (d &DeviceContext) is_valid() bool {
	return d.core != unsafe { nil }
}

// device returns the tensor.Device identity of d (invalid Device{} if uninitialized).
pub fn (d &DeviceContext) device() tensor.Device {
	if d.core == unsafe { nil } {
		return tensor.Device{}
	}
	d.core.mtx.lock()
	dev := d.core.desc.device()
	d.core.mtx.unlock()
	return dev
}

// descriptor returns the DeviceDescriptor of d (invalid DeviceDescriptor{} if uninitialized).
pub fn (d &DeviceContext) descriptor() DeviceDescriptor {
	if d.core == unsafe { nil } {
		return DeviceDescriptor{}
	}
	d.core.mtx.lock()
	desc := d.core.desc
	d.core.mtx.unlock()
	return desc
}

// live_buffers returns the current number of live buffers owned by d.
pub fn (d &DeviceContext) live_buffers() int {
	if d.core == unsafe { nil } {
		return 0
	}
	d.core.mtx.lock()
	n := d.core.live_buffers
	d.core.mtx.unlock()
	return n
}

// allocated_bytes returns the total live payload bytes currently allocated on d.
pub fn (d &DeviceContext) allocated_bytes() u64 {
	if d.core == unsafe { nil } {
		return 0
	}
	d.core.mtx.lock()
	b := d.core.allocated_bytes
	d.core.mtx.unlock()
	return b
}

// allocate allocates bytes on d using cfg.default_alignment.
pub fn (mut d DeviceContext) allocate(bytes u64) !DeviceBuffer {
	if d.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	d.core.mtx.lock()
	align := d.core.cfg.default_alignment
	d.core.mtx.unlock()
	return d.allocate_aligned(bytes, align)
}

// allocate_aligned allocates bytes on d aligned to power-of-two align.
pub fn (mut d DeviceContext) allocate_aligned(bytes u64, align u64) !DeviceBuffer {
	if d.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	if bytes == 0 || bytes > u64(max_int) {
		return errors.new_literal(err_invalid_size, .invalid_input, 'allocation bytes must be in 1..max_int')
	}
	if !memory.is_power_of_two(align) || align < 8 || align > max_transfer_alignment {
		return errors.new_literal(err_invalid_size, .invalid_input, 'alignment must be power-of-two in [8, max_transfer_alignment]')
	}

	d.core.mtx.lock()
	if bytes > d.core.cfg.max_buffer_bytes || bytes > d.core.desc.max_buffer_bytes() {
		d.core.mtx.unlock()
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'allocation exceeds max_buffer_bytes')
	}
	if d.core.live_buffers >= d.core.cfg.max_live_buffers {
		d.core.mtx.unlock()
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_live_buffers exceeded')
	}
	if d.core.allocated_bytes > max_u64 - bytes {
		d.core.mtx.unlock()
		return errors.new_literal(err_overflow, .invalid_input, 'total allocated_bytes u64 overflow')
	}
	is_custom := d.core.is_custom
	vtable := d.core.vtable
	has_budget := d.core.has_budget
	expected_dl := d.core.desc.device().to_dlpack() or {
		d.core.mtx.unlock()
		return translate_tensor_error(err)
	}
	d.core.live_buffers++
	d.core.allocated_bytes += bytes
	d.core.ref_count++
	d.core.mtx.unlock()

	mut committed := false
	defer {
		if !committed {
			d.core.mtx.lock()
			if d.core.live_buffers > 0 {
				d.core.live_buffers--
			}
			if d.core.allocated_bytes >= bytes {
				d.core.allocated_bytes -= bytes
			} else {
				d.core.allocated_bytes = 0
			}
			d.core.mtx.unlock()
			release_device_core(mut d.core)
		}
	}

	mut host_buf := memory.Buffer[u8]{}
	mut has_buf := false
	mut ffi_handle := BackendBufferHandle{}

	if is_custom {
		rc := vtable.alloc_fn(vtable.user_data, bytes, align, &ffi_handle)
		if rc != 0 {
			return errors.new_literal(err_allocation_failed, .unavailable, 'backend alloc_fn failed')
		}
		if ffi_handle.raw == unsafe { nil } || ffi_handle.size_bytes < bytes
			|| !memory.is_power_of_two(ffi_handle.align_bytes)
			|| ffi_handle.align_bytes < align
			|| ffi_handle.device_type != expected_dl.device_type
			|| ffi_handle.device_id != expected_dl.device_id {
			if ffi_handle.raw != unsafe { nil } {
				vtable.free_fn(vtable.user_data, ffi_handle)
			}
			return errors.new_literal(err_provider_failed, .unavailable, 'backend alloc_fn returned invalid buffer handle')
		}
	} else {
		if has_budget {
			mut abuf := memory.aligned_with_budget[u8](int(bytes), align, mut d.core.budget) or {
				return translate_memory_error(err, true)
			}
			host_buf = abuf.into_buffer() or {
				abuf.destroy()
				return translate_memory_error(err, true)
			}
		} else {
			mut abuf := memory.aligned[u8](int(bytes), align) or {
				return translate_memory_error(err, false)
			}
			host_buf = abuf.into_buffer() or {
				abuf.destroy()
				return translate_memory_error(err, false)
			}
		}
		has_buf = true
	}

	bc_mtx := sync.new_mutex()
	bc := &BufferCore{
		mtx:         bc_mtx
		dev_core:    d.core
		size_bytes:  bytes
		align_bytes: align
		is_custom:   is_custom
		host_buf:    host_buf
		has_buf:     has_buf
		ffi_handle:  ffi_handle
		ref_count:   1
	}
	committed = true
	return DeviceBuffer{
		core: bc
	}
}

// allocate_tensor allocates a typed contiguous tensor buffer on d with checked byte size.
pub fn (mut d DeviceContext) allocate_tensor(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder) !DeviceBuffer {
	if d.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	if !shape.is_valid() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid tensor shape')
	}
	if dtype == .unset || order == .unset {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'unset tensor dtype or memory order')
	}
	elem_sz := dtype.byte_size() or { return translate_tensor_error(err) }
	total_bytes := memory.checked_mul_u64(u64(shape.numel()), elem_sz) or {
		return translate_memory_error(err, false)
	}
	mut buf := d.allocate(total_bytes)!
	buf.core.mtx.lock()
	buf.core.typed = true
	buf.core.dt = dtype
	buf.core.shp = shape
	buf.core.order = order
	buf.core.mtx.unlock()
	return buf
}

// new_pending_fence creates a pending Fence bound to d's wait and pin configuration.
pub fn (mut d DeviceContext) new_pending_fence() !Fence {
	if d.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	d.core.mtx.lock()
	max_pins := d.core.cfg.max_pins_per_fence
	wp := d.core.cfg.wait_policy
	iv := d.core.cfg.poll_interval_ns
	d.core.ref_count++
	d.core.mtx.unlock()

	fc_mtx := sync.new_mutex()
	fc := &FenceCore{
		mtx:              fc_mtx
		dev_core:         d.core
		state:            .pending
		ref_count:        1
		max_pins:         max_pins
		pinned:           []&BufferCore{cap: max_pins}
		wait_policy:      wp
		poll_interval_ns: iv
	}
	return Fence{
		core: fc
	}
}

// new_signaled_fence creates an already-signaled Fence bound to d.
pub fn (mut d DeviceContext) new_signaled_fence() !Fence {
	if d.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	d.core.mtx.lock()
	max_pins := d.core.cfg.max_pins_per_fence
	wp := d.core.cfg.wait_policy
	iv := d.core.cfg.poll_interval_ns
	d.core.ref_count++
	d.core.mtx.unlock()

	fc_mtx := sync.new_mutex()
	fc := &FenceCore{
		mtx:              fc_mtx
		dev_core:         d.core
		state:            .signaled
		ref_count:        1
		max_pins:         max_pins
		pinned:           []&BufferCore{}
		wait_policy:      wp
		poll_interval_ns: iv
	}
	return Fence{
		core: fc
	}
}

fn op_required_caps(op DirectOp) !u64 {
	return match op {
		.add, .scale, .axpy, .relu { cap_f64 | cap_elementwise }
		.matmul { cap_f64 | cap_matmul }
		.sum, .dot { cap_f64 | cap_reduction }
		.unset { errors.new_literal(err_invalid_policy, .invalid_input, 'unset direct op') }
	}
}

struct CustomLaunchWorkspace {
mut:
	in_shapes   [2][16]i64
	in_strides  [2][16]i64
	out_shapes  [16]i64
	out_strides [16]i64
	in_dls      [2]tensor.DLTensor
	out_dl      tensor.DLTensor
	req         BackendLaunchReq
	raw_fence   voidptr
}

fn fill_dltensor_for_buffer(bc &BufferCore, shape_ptr &i64, stride_ptr &i64, mut out_dl tensor.DLTensor) ! {
	layout := tensor.contiguous_layout(bc.shp, bc.order) or {
		return translate_tensor_error(err)
	}
	rank := bc.shp.rank()
	for i := 0; i < rank; i++ {
		d := bc.shp.dim(i) or { return translate_tensor_error(err) }
		s := layout.stride(i) or { return translate_tensor_error(err) }
		unsafe {
			shape_ptr[i] = d
			stride_ptr[i] = s
		}
	}
	dl_dev := bc.dev_core.desc.device().to_dlpack() or { return translate_tensor_error(err) }
	dl_dt := bc.dt.to_dlpack() or { return translate_tensor_error(err) }
	data_ptr := buffer_core_ptr(bc)!
	out_dl = tensor.DLTensor{
		data:        data_ptr
		device:      dl_dev
		ndim:        i32(rank)
		dtype:       dl_dt
		shape:       if rank > 0 { shape_ptr } else { unsafe { nil } }
		strides:     if rank > 0 { stride_ptr } else { unsafe { nil } }
		byte_offset: 0
	}
}

fn view_from_buffer_core_f64(bc &BufferCore) !tensor.TensorView[f64] {
	n := int(bc.shp.numel())
	ptr := buffer_core_ptr(bc)!
	mv := unsafe {
		memory.unsafe_view_from_ptr[f64](ptr, n, u64(sizeof(f64))) or {
			return translate_memory_error(err, false)
		}
	}
	return tensor.reshape_view_memory[f64](mv, bc.shp, bc.order) or {
		return translate_tensor_error(err)
	}
}

fn mut_view_from_buffer_core_f64(bc &BufferCore) !tensor.TensorMutView[f64] {
	n := int(bc.shp.numel())
	ptr := buffer_core_ptr(bc)!
	mv := unsafe {
		memory.unsafe_mut_view_from_ptr[f64](ptr, n, u64(sizeof(f64))) or {
			return translate_memory_error(err, false)
		}
	}
	layout := tensor.contiguous_layout(bc.shp, bc.order) or {
		return translate_tensor_error(err)
	}
	return tensor.mut_view_from_memory[f64](mv, layout) or {
		return translate_tensor_error(err)
	}
}

fn transfer_transient_pins_to_fence(mut fc &FenceCore, tpins TransientPins) ! {
	fc.mtx.lock()
	if fc.state != .pending {
		fc.mtx.unlock()
		return errors.new_literal(err_fence_closed, .closed, 'cannot pin buffer to non-pending fence')
	}
	if fc.pinned.len + tpins.count > fc.max_pins {
		fc.mtx.unlock()
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fence pin capacity exceeded')
	}
	for i := 0; i < tpins.count; i++ {
		fc.pinned << tpins.cores[i]
	}
	fc.mtx.unlock()
}

fn validate_unary_op_shapes(op DirectOp, out_shp tensor.Shape, src_shp tensor.Shape) ! {
	match op {
		.scale, .relu {
			if !out_shp.equals(src_shp) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'unary op output shape mismatch')
			}
		}
		.sum {
			if out_shp.numel() != 1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'sum output must have numel == 1')
			}
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported unary op')
		}
	}
}

fn validate_binary_op_shapes(op DirectOp, out_shp tensor.Shape, a_shp tensor.Shape, b_shp tensor.Shape) ! {
	match op {
		.add {
			bshape := a_shp.broadcast(b_shp) or { return translate_tensor_error(err) }
			if !bshape.equals(out_shp) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'add output shape does not match broadcast shape')
			}
		}
		.axpy {
			if !out_shp.equals(a_shp) || !out_shp.equals(b_shp) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'axpy shape mismatch')
			}
		}
		.matmul {
			if a_shp.rank() != 2 || b_shp.rank() != 2 || out_shp.rank() != 2 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul requires rank-2 tensors')
			}
			am := a_shp.dim(0) or { return translate_tensor_error(err) }
			ak := a_shp.dim(1) or { return translate_tensor_error(err) }
			bk := b_shp.dim(0) or { return translate_tensor_error(err) }
			bn := b_shp.dim(1) or { return translate_tensor_error(err) }
			om := out_shp.dim(0) or { return translate_tensor_error(err) }
			on := out_shp.dim(1) or { return translate_tensor_error(err) }
			if ak != bk || om != am || on != bn {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul dimension mismatch')
			}
		}
		.dot {
			if a_shp.rank() != 1 || b_shp.rank() != 1 || !a_shp.equals(b_shp) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot requires equal-length 1D tensors')
			}
			if out_shp.numel() != 1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot output must have numel == 1')
			}
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported binary op')
		}
	}
}

fn run_unary_custom_f64(mut d DeviceContext, vtable BackendVTable, op DirectOp, mut out DeviceBuffer, src &DeviceBuffer, opts DirectOpOptions) !Fence {
	tpins := acquire_transient_pins(out.core, src.core, unsafe { nil })!
	mut fence := d.new_pending_fence() or {
		release_transient_pins(tpins)
		return err
	}
	mut fc := fence.core
	fc_ptr := voidptr(fc)
	transfer_transient_pins_to_fence(mut fc, tpins) or {
		release_transient_pins(tpins)
		release_fence_core_ptr(fc_ptr)
		return err
	}
	mut ws := unsafe { &CustomLaunchWorkspace(vcalloc(int(sizeof(CustomLaunchWorkspace)))) }
	if ws == unsafe { nil } {
		release_fence_core_ptr(fc_ptr)
		return errors.new_literal(err_allocation_failed, .unavailable, 'workspace allocation failed')
	}
	fill_dltensor_for_buffer(src.core, unsafe { &ws.in_shapes[0][0] }, unsafe { &ws.in_strides[0][0] }, mut
		ws.in_dls[0]) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	fill_dltensor_for_buffer(out.core, unsafe { &ws.out_shapes[0] }, unsafe { &ws.out_strides[0] }, mut
		ws.out_dl) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	op_c := direct_op_to_abi(op) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	dt_c := dtype_to_abi(.f64) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	fp_c := fp_mode_to_abi(opts.fp_mode) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	nan_c := nan_policy_to_abi(opts.nan_policy) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	ws.req = BackendLaunchReq{
		op_code:     op_c
		dtype_code:  dt_c
		fp_mode:     fp_c
		nan_policy:  nan_c
		num_inputs:  1
		num_outputs: 1
		inputs:      unsafe { &ws.in_dls[0] }
		outputs:     unsafe { &ws.out_dl }
		scalar_f64:  opts.scalar_f64
		flags:       0
	}
	ws.raw_fence = unsafe { nil }
	rc := vtable.launch_fn(vtable.user_data, unsafe { &ws.req }, unsafe { &ws.raw_fence })
	raw_fence := ws.raw_fence
	unsafe { free(voidptr(ws)) }
	if rc != 0 {
		if raw_fence != unsafe { nil } && vtable.fence_destroy_fn != unsafe { nil } {
			vtable.fence_destroy_fn(vtable.user_data, raw_fence)
		}
		release_fence_core_ptr(fc_ptr)
		return errors.new_literal(err_provider_failed, .unavailable, 'backend launch_fn failed')
	}
	if raw_fence == unsafe { nil } {
		fence.signal() or {
			release_fence_core_ptr(fc_ptr)
			return err
		}
	} else {
		if vtable.fence_poll_fn == unsafe { nil } || vtable.fence_destroy_fn == unsafe { nil } {
			if vtable.fence_destroy_fn != unsafe { nil } {
				vtable.fence_destroy_fn(vtable.user_data, raw_fence)
			}
			release_fence_core_ptr(fc_ptr)
			return errors.new_literal(err_provider_failed, .unavailable, 'backend returned async fence without poll/destroy callbacks')
		}
		fence.core.mtx.lock()
		fence.core.has_ffi_fence = true
		fence.core.ffi_fence = raw_fence
		fence.core.ffi_poll_fn = vtable.fence_poll_fn
		fence.core.ffi_destroy_fn = vtable.fence_destroy_fn
		fence.core.ffi_user_data = vtable.user_data
		fence.core.mtx.unlock()
	}
	return fence
}

fn run_unary_cpu_f64(op DirectOp, mut out DeviceBuffer, src &DeviceBuffer, opts DirectOpOptions) ! {
	mut out_v := mut_view_from_buffer_core_f64(out.core)!
	src_v := view_from_buffer_core_f64(src.core)!
	match op {
		.scale {
			tensor.scale_into_f64(mut out_v, src_v, opts.scalar_f64, opts.alias_policy,
				opts.nan_policy) or { return translate_tensor_error(err) }
		}
		.relu {
			if !out_v.shape().equals(src_v.shape()) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'relu shape mismatch')
			}
			n := int(src_v.numel())
			src_p := &f64(buffer_core_ptr(src.core)!)
			out_p := &f64(buffer_core_ptr(out.core)!)
			if opts.nan_policy == .reject {
				for i := 0; i < n; i++ {
					if !math.is_finite(unsafe { src_p[i] }) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
					}
				}
			}
			if out.core.order == src.core.order {
				for i := 0; i < n; i++ {
					val := unsafe { src_p[i] }
					unsafe {
						out_p[i] = if math.is_nan(val) {
							val
						} else if val > 0.0 {
							val
						} else {
							0.0
						}
					}
				}
			} else {
				mut tmp := tensor.zeros[f64](src.core.shp, src.core.order) or {
					return translate_tensor_error(err)
				}
				tmp_mv := tmp.as_memory_mut_view() or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp_addr := tmp_mv.address() or {
					tmp.destroy()
					return translate_memory_error(err, false)
				}
				tmp_p := unsafe { &f64(voidptr(tmp_addr)) }
				for i := 0; i < n; i++ {
					val := unsafe { src_p[i] }
					unsafe {
						tmp_p[i] = if math.is_nan(val) {
							val
						} else if val > 0.0 {
							val
						} else {
							0.0
						}
					}
				}
				tmp_v := tmp.as_view() or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp_v.copy_into(mut out_v, opts.alias_policy) or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp.destroy()
			}
		}
		.sum {
			if out_v.numel() != 1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'sum output must have numel == 1')
			}
			s := tensor.sum_f64(src_v, opts.fp_mode, opts.nan_policy) or {
				return translate_tensor_error(err)
			}
			out_p := &f64(buffer_core_ptr(out.core)!)
			unsafe {
				out_p[0] = s
			}
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported unary op')
		}
	}
}

// run_unary_f64 submits or executes a single unary f64 op on d, returning its completion Fence.
// Context is the first parameter after receiver (Design Standard 0.2).
// Rejects cross-device buffers (err_device_mismatch), pinned buffers (err_buffer_in_use), and missing caps.
pub fn (mut d DeviceContext) run_unary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, src &DeviceBuffer, opts DirectOpOptions) !Fence {
	if d.core == unsafe { nil } || out.core == unsafe { nil } || src.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device or buffer')
	}
	ctx.check() or { return translate_bctx_error(err) }
	opts.validate()!
	if op != .scale && op != .relu && op != .sum {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported unary DirectOp')
	}
	req_caps := op_required_caps(op)!
	d.core.mtx.lock()
	desc := d.core.desc
	is_custom := d.core.is_custom
	vtable := d.core.vtable
	d.core.mtx.unlock()
	if !desc.supports(req_caps) {
		return errors.new_literal(err_capability_missing, .unsupported, 'device lacks required op capability')
	}
	if voidptr(out.core.dev_core) != voidptr(d.core)
		|| voidptr(src.core.dev_core) != voidptr(d.core) {
		return errors.new_literal(err_device_mismatch, .invalid_input, 'buffer resides on a different device')
	}
	if !out.core.typed || out.core.dt != .f64 || !src.core.typed || src.core.dt != .f64 {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'run_unary_f64 requires typed f64 buffers')
	}
	validate_unary_op_shapes(op, out.core.shp, src.core.shp)!
	if opts.alias_policy == .forbid_overlap && voidptr(out.core) == voidptr(src.core) {
		return errors.new_literal(err_overlap_denied, .conflict, 'output aliases input under forbid_overlap')
	}
	if op == .scale && opts.nan_policy == .reject && !math.is_finite(opts.scalar_f64) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scalar_f64 under reject policy')
	}
	if is_custom {
		return run_unary_custom_f64(mut d, vtable, op, mut out, src, opts)
	}
	pins := acquire_transient_pins(out.core, src.core, unsafe { nil })!
	run_unary_cpu_f64(op, mut out, src, opts) or {
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
	return d.new_signaled_fence()
}

fn run_binary_custom_f64(mut d DeviceContext, vtable BackendVTable, op DirectOp, mut out DeviceBuffer, a &DeviceBuffer, b &DeviceBuffer, opts DirectOpOptions) !Fence {
	tpins := acquire_transient_pins(out.core, a.core, b.core)!
	mut fence := d.new_pending_fence() or {
		release_transient_pins(tpins)
		return err
	}
	mut fc := fence.core
	fc_ptr := voidptr(fc)
	transfer_transient_pins_to_fence(mut fc, tpins) or {
		release_transient_pins(tpins)
		release_fence_core_ptr(fc_ptr)
		return err
	}
	mut ws := unsafe { &CustomLaunchWorkspace(vcalloc(int(sizeof(CustomLaunchWorkspace)))) }
	if ws == unsafe { nil } {
		release_fence_core_ptr(fc_ptr)
		return errors.new_literal(err_allocation_failed, .unavailable, 'workspace allocation failed')
	}
	fill_dltensor_for_buffer(a.core, unsafe { &ws.in_shapes[0][0] }, unsafe { &ws.in_strides[0][0] }, mut
		ws.in_dls[0]) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	fill_dltensor_for_buffer(b.core, unsafe { &ws.in_shapes[1][0] }, unsafe { &ws.in_strides[1][0] }, mut
		ws.in_dls[1]) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	fill_dltensor_for_buffer(out.core, unsafe { &ws.out_shapes[0] }, unsafe { &ws.out_strides[0] }, mut
		ws.out_dl) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	op_c := direct_op_to_abi(op) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	dt_c := dtype_to_abi(.f64) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	fp_c := fp_mode_to_abi(opts.fp_mode) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	nan_c := nan_policy_to_abi(opts.nan_policy) or {
		unsafe { free(voidptr(ws)) }
		release_fence_core_ptr(fc_ptr)
		return err
	}
	ws.req = BackendLaunchReq{
		op_code:     op_c
		dtype_code:  dt_c
		fp_mode:     fp_c
		nan_policy:  nan_c
		num_inputs:  2
		num_outputs: 1
		inputs:      unsafe { &ws.in_dls[0] }
		outputs:     unsafe { &ws.out_dl }
		scalar_f64:  opts.scalar_f64
		flags:       0
	}
	ws.raw_fence = unsafe { nil }
	rc := vtable.launch_fn(vtable.user_data, unsafe { &ws.req }, unsafe { &ws.raw_fence })
	raw_fence := ws.raw_fence
	unsafe { free(voidptr(ws)) }
	if rc != 0 {
		if raw_fence != unsafe { nil } && vtable.fence_destroy_fn != unsafe { nil } {
			vtable.fence_destroy_fn(vtable.user_data, raw_fence)
		}
		release_fence_core_ptr(fc_ptr)
		return errors.new_literal(err_provider_failed, .unavailable, 'backend launch_fn failed')
	}
	if raw_fence == unsafe { nil } {
		fence.signal() or {
			release_fence_core_ptr(fc_ptr)
			return err
		}
	} else {
		if vtable.fence_poll_fn == unsafe { nil } || vtable.fence_destroy_fn == unsafe { nil } {
			if vtable.fence_destroy_fn != unsafe { nil } {
				vtable.fence_destroy_fn(vtable.user_data, raw_fence)
			}
			release_fence_core_ptr(fc_ptr)
			return errors.new_literal(err_provider_failed, .unavailable, 'backend returned async fence without poll/destroy callbacks')
		}
		fence.core.mtx.lock()
		fence.core.has_ffi_fence = true
		fence.core.ffi_fence = raw_fence
		fence.core.ffi_poll_fn = vtable.fence_poll_fn
		fence.core.ffi_destroy_fn = vtable.fence_destroy_fn
		fence.core.ffi_user_data = vtable.user_data
		fence.core.mtx.unlock()
	}
	return fence
}

fn run_binary_cpu_f64(op DirectOp, mut out DeviceBuffer, a &DeviceBuffer, b &DeviceBuffer, opts DirectOpOptions) ! {
	mut out_v := mut_view_from_buffer_core_f64(out.core)!
	a_v := view_from_buffer_core_f64(a.core)!
	b_v := view_from_buffer_core_f64(b.core)!
	match op {
		.add {
			tensor.add_into_f64(mut out_v, a_v, b_v, opts.alias_policy, opts.nan_policy) or {
				return translate_tensor_error(err)
			}
		}
		.axpy {
			mut tmp := tensor.zeros[f64](out_v.shape(), out.core.order) or {
				return translate_tensor_error(err)
			}
			mut tmp_mv := tmp.as_mut_view() or {
				tmp.destroy()
				return translate_tensor_error(err)
			}
			b_v.copy_into(mut tmp_mv, .forbid_overlap) or {
				tmp.destroy()
				return translate_tensor_error(err)
			}
			tensor.axpy_into_f64(mut tmp_mv, opts.scalar_f64, a_v, opts.fp_mode, .forbid_overlap,
				opts.nan_policy) or {
				tmp.destroy()
				return translate_tensor_error(err)
			}
			tmp_v := tmp.as_view() or {
				tmp.destroy()
				return translate_tensor_error(err)
			}
			tmp_v.copy_into(mut out_v, opts.alias_policy) or {
				tmp.destroy()
				return translate_tensor_error(err)
			}
			tmp.destroy()
		}
		.matmul {
			if voidptr(out.core) == voidptr(a.core) || voidptr(out.core) == voidptr(b.core) {
				mut tmp := tensor.zeros[f64](out_v.shape(), out.core.order) or {
					return translate_tensor_error(err)
				}
				mut tmp_mv := tmp.as_mut_view() or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tensor.matmul_into_f64(mut tmp_mv, a_v, b_v, opts.fp_mode, opts.nan_policy) or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp_v := tmp.as_view() or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp_v.copy_into(mut out_v, .forbid_overlap) or {
					tmp.destroy()
					return translate_tensor_error(err)
				}
				tmp.destroy()
			} else {
				tensor.matmul_into_f64(mut out_v, a_v, b_v, opts.fp_mode, opts.nan_policy) or {
					return translate_tensor_error(err)
				}
			}
		}
		.dot {
			if out_v.numel() != 1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot output must have numel == 1')
			}
			dval := tensor.dot_f64(a_v, b_v, opts.fp_mode, opts.nan_policy) or {
				return translate_tensor_error(err)
			}
			out_p := &f64(buffer_core_ptr(out.core)!)
			unsafe {
				out_p[0] = dval
			}
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported binary op')
		}
	}
}

// run_binary_f64 submits or executes a single binary f64 op on d, returning its completion Fence.
// Context is the first parameter after receiver (Design Standard 0.2).
// Rejects cross-device buffers (err_device_mismatch), pinned buffers (err_buffer_in_use), and missing caps.
pub fn (mut d DeviceContext) run_binary_f64(ctx &bctx.Context, op DirectOp, mut out DeviceBuffer, a &DeviceBuffer, b &DeviceBuffer, opts DirectOpOptions) !Fence {
	if d.core == unsafe { nil } || out.core == unsafe { nil } || a.core == unsafe { nil }
		|| b.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device or buffer')
	}
	ctx.check() or { return translate_bctx_error(err) }
	opts.validate()!
	if op != .add && op != .axpy && op != .matmul && op != .dot {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported binary DirectOp')
	}
	req_caps := op_required_caps(op)!
	d.core.mtx.lock()
	desc := d.core.desc
	is_custom := d.core.is_custom
	vtable := d.core.vtable
	d.core.mtx.unlock()
	if !desc.supports(req_caps) {
		return errors.new_literal(err_capability_missing, .unsupported, 'device lacks required op capability')
	}
	if voidptr(out.core.dev_core) != voidptr(d.core)
		|| voidptr(a.core.dev_core) != voidptr(d.core)
		|| voidptr(b.core.dev_core) != voidptr(d.core) {
		return errors.new_literal(err_device_mismatch, .invalid_input, 'buffer resides on a different device')
	}
	if !out.core.typed || out.core.dt != .f64 || !a.core.typed || a.core.dt != .f64
		|| !b.core.typed || b.core.dt != .f64 {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'run_binary_f64 requires typed f64 buffers')
	}
	validate_binary_op_shapes(op, out.core.shp, a.core.shp, b.core.shp)!
	if opts.alias_policy == .forbid_overlap
		&& (voidptr(out.core) == voidptr(a.core) || voidptr(out.core) == voidptr(b.core)) {
		return errors.new_literal(err_overlap_denied, .conflict, 'output aliases input under forbid_overlap')
	}
	if op == .axpy && opts.nan_policy == .reject && !math.is_finite(opts.scalar_f64) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scalar_f64 under reject policy')
	}
	if is_custom {
		return run_binary_custom_f64(mut d, vtable, op, mut out, a, b, opts)
	}
	pins := acquire_transient_pins(out.core, a.core, b.core)!
	run_binary_cpu_f64(op, mut out, a, b, opts) or {
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
	return d.new_signaled_fence()
}

// destroy drops this DeviceContext handle's reference idempotently under -gc none.
pub fn (mut d DeviceContext) destroy() {
	if d.core == unsafe { nil } {
		return
	}
	mut dc := d.core
	d.core = unsafe { nil }
	release_device_core(mut dc)
}

// is_valid reports whether b references a live DeviceBuffer.
pub fn (b &DeviceBuffer) is_valid() bool {
	return b.core != unsafe { nil }
}

// device returns the tensor.Device owning b.
pub fn (b &DeviceBuffer) device() tensor.Device {
	if b.core == unsafe { nil } {
		return tensor.Device{}
	}
	b.core.mtx.lock()
	dc := b.core.dev_core
	b.core.mtx.unlock()
	if dc == unsafe { nil } {
		return tensor.Device{}
	}
	dc.mtx.lock()
	dev := dc.desc.device()
	dc.mtx.unlock()
	return dev
}

// size_bytes returns the logical byte size of b.
pub fn (b &DeviceBuffer) size_bytes() u64 {
	if b.core == unsafe { nil } {
		return 0
	}
	b.core.mtx.lock()
	sz := b.core.size_bytes
	b.core.mtx.unlock()
	return sz
}

// alignment returns the guaranteed alignment of b in bytes.
pub fn (b &DeviceBuffer) alignment() u64 {
	if b.core == unsafe { nil } {
		return 0
	}
	b.core.mtx.lock()
	al := b.core.align_bytes
	b.core.mtx.unlock()
	return al
}

// is_typed reports whether b was allocated with tensor shape/dtype/order metadata.
pub fn (b &DeviceBuffer) is_typed() bool {
	if b.core == unsafe { nil } {
		return false
	}
	b.core.mtx.lock()
	t := b.core.typed
	b.core.mtx.unlock()
	return t
}

// dtype returns b's tensor.DType (.unset if untyped or invalid).
pub fn (b &DeviceBuffer) dtype() tensor.DType {
	if b.core == unsafe { nil } {
		return .unset
	}
	b.core.mtx.lock()
	dt := if b.core.typed { b.core.dt } else { tensor.DType.unset }
	b.core.mtx.unlock()
	return dt
}

// shape returns b's tensor.Shape (invalid Shape{} if untyped or invalid).
pub fn (b &DeviceBuffer) shape() tensor.Shape {
	if b.core == unsafe { nil } {
		return tensor.Shape{}
	}
	b.core.mtx.lock()
	shp := if b.core.typed { b.core.shp } else { tensor.Shape{} }
	b.core.mtx.unlock()
	return shp
}

// memory_order returns b's tensor.MemoryOrder (.unset if untyped or invalid).
pub fn (b &DeviceBuffer) memory_order() tensor.MemoryOrder {
	if b.core == unsafe { nil } {
		return .unset
	}
	b.core.mtx.lock()
	ord := if b.core.typed { b.core.order } else { tensor.MemoryOrder.unset }
	b.core.mtx.unlock()
	return ord
}

// is_pinned reports whether at least one active Fence currently pins b.
pub fn (b &DeviceBuffer) is_pinned() bool {
	return b.pin_count() > 0
}

// pin_count returns the number of active Fences currently pinning b.
pub fn (b &DeviceBuffer) pin_count() u64 {
	if b.core == unsafe { nil } {
		return 0
	}
	b.core.mtx.lock()
	cnt := b.core.active_pins
	b.core.mtx.unlock()
	return cnt
}

// release fails closed with err_buffer_in_use if b is pinned, otherwise frees b immediately.
pub fn (mut b DeviceBuffer) release() ! {
	if b.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device buffer')
	}
	b.core.mtx.lock()
	pinned := b.core.active_pins > 0
	b.core.mtx.unlock()
	if pinned {
		return errors.new_literal(err_buffer_in_use, .conflict, 'cannot release pinned buffer')
	}
	mut bc := b.core
	b.core = unsafe { nil }
	release_buffer_core(mut bc)
}

// destroy drops the caller's ownership handle idempotently under -gc none.
// If b is pinned by an active Fence, physical deallocation is deferred until the fence unpins it.
pub fn (mut b DeviceBuffer) destroy() {
	if b.core == unsafe { nil } {
		return
	}
	mut bc := b.core
	b.core = unsafe { nil }
	release_buffer_core(mut bc)
}

fn copy_raw_to_buffer_core(bc &BufferCore, host_ptr voidptr, len_bytes u64) ! {
	if bc.is_custom {
		bc.dev_core.mtx.lock()
		vt := bc.dev_core.vtable
		bc.dev_core.mtx.unlock()
		req := BackendTransferReq{
			src:        host_ptr
			dst:        bc.ffi_handle.raw
			size_bytes: len_bytes
			direction:  backend_transfer_h2d
			flags:      0
		}
		rc := vt.transfer_fn(vt.user_data, &req)
		if rc != 0 {
			return errors.new_literal(err_provider_failed, .unavailable, 'backend H2D transfer_fn failed')
		}
	} else {
		dst_ptr := buffer_core_ptr(bc)!
		unsafe {
			vmemcpy(dst_ptr, host_ptr, int(len_bytes))
		}
	}
}

fn copy_raw_from_buffer_core(host_ptr voidptr, bc &BufferCore, len_bytes u64) ! {
	if bc.is_custom {
		bc.dev_core.mtx.lock()
		vt := bc.dev_core.vtable
		bc.dev_core.mtx.unlock()
		req := BackendTransferReq{
			src:        bc.ffi_handle.raw
			dst:        host_ptr
			size_bytes: len_bytes
			direction:  backend_transfer_d2h
			flags:      0
		}
		rc := vt.transfer_fn(vt.user_data, &req)
		if rc != 0 {
			return errors.new_literal(err_provider_failed, .unavailable, 'backend D2H transfer_fn failed')
		}
	} else {
		src_ptr := buffer_core_ptr(bc)!
		unsafe {
			vmemcpy(host_ptr, src_ptr, int(len_bytes))
		}
	}
}

// copy_bytes_to_device explicitly copies host bytes src into dst; fails closed if pinned or size mismatch.
pub fn copy_bytes_to_device(mut dst DeviceBuffer, src []u8) ! {
	if dst.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized destination buffer')
	}
	pins := acquire_transient_pins(dst.core, unsafe { nil }, unsafe { nil })!
	if u64(src.len) != dst.core.size_bytes {
		release_transient_pins(pins)
		return errors.new_literal(err_invalid_size, .invalid_input, 'source byte length does not match buffer size')
	}
	copy_raw_to_buffer_core(dst.core, src.data, dst.core.size_bytes) or {
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
}

fn buf_linear_to_coords(idx u64, shape tensor.Shape, mut coords []int) {
	rk := shape.rank()
	mut rem := idx
	for d := rk - 1; d >= 0; d-- {
		dim_len := u64(shape.dim(d) or {
			errors.destroy_error(err)
			1
		})
		if dim_len > 0 {
			coords[d] = int(rem % dim_len)
			rem /= dim_len
		} else {
			coords[d] = 0
		}
	}
}

fn pack_tensor_view_f64(src tensor.TensorView[f64], order tensor.MemoryOrder) ![]f64 {
	shp := src.shape()
	n := int(shp.numel())
	layout := tensor.contiguous_layout(shp, order) or { return translate_tensor_error(err) }
	mut packed := []f64{len: n, cap: if n > 0 { n } else { 1 }}
	mut ok := false
	defer {
		if !ok {
			unsafe { packed.free() }
		}
	}
	rk := shp.rank()
	mut coords := []int{len: rk, cap: if rk > 0 { rk } else { 1 }, init: 0}
	defer {
		unsafe { coords.free() }
	}
	for idx := u64(0); idx < u64(n); idx++ {
		buf_linear_to_coords(idx, shp, mut coords)
		val := src.at(coords) or { return translate_tensor_error(err) }
		off := layout.offset_of(coords) or { return translate_tensor_error(err) }
		packed[int(off)] = val
	}
	ok = true
	return packed
}

fn unpack_to_tensor_mut_view_f64(mut dst tensor.TensorMutView[f64], packed []f64, src_order tensor.MemoryOrder) ! {
	shp := dst.shape()
	n := int(shp.numel())
	layout := tensor.contiguous_layout(shp, src_order) or { return translate_tensor_error(err) }
	rk := shp.rank()
	mut coords := []int{len: rk, cap: if rk > 0 { rk } else { 1 }, init: 0}
	defer {
		unsafe { coords.free() }
	}
	for idx := u64(0); idx < u64(n); idx++ {
		buf_linear_to_coords(idx, shp, mut coords)
		off := layout.offset_of(coords) or { return translate_tensor_error(err) }
		dst.set(coords, packed[int(off)]) or { return translate_tensor_error(err) }
	}
}

// copy_bytes_to_host explicitly copies device bytes from src into host dst; fails closed if pinned or size mismatch.
pub fn copy_bytes_to_host(mut dst []u8, src &DeviceBuffer) ! {
	if src.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized source buffer')
	}
	pins := acquire_transient_pins(src.core, unsafe { nil }, unsafe { nil })!
	if u64(dst.len) != src.core.size_bytes {
		release_transient_pins(pins)
		return errors.new_literal(err_invalid_size, .invalid_input, 'destination byte length does not match buffer size')
	}
	if src.core.is_custom {
		sz := int(src.core.size_bytes)
		mut stage := []u8{len: sz, cap: if sz > 0 { sz } else { 1 }}
		defer {
			unsafe { stage.free() }
		}
		copy_raw_from_buffer_core(stage.data, src.core, src.core.size_bytes) or {
			release_transient_pins(pins)
			return err
		}
		if sz > 0 {
			unsafe {
				vmemcpy(dst.data, stage.data, sz)
			}
		}
	} else {
		copy_raw_from_buffer_core(dst.data, src.core, src.core.size_bytes) or {
			release_transient_pins(pins)
			return err
		}
	}
	release_transient_pins(pins)
}

// copy_tensor_to_device_f64 allocates a typed DeviceBuffer on dev and explicitly copies src into it.
pub fn copy_tensor_to_device_f64(mut dev DeviceContext, src tensor.TensorView[f64], order tensor.MemoryOrder) !DeviceBuffer {
	if dev.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device context')
	}
	if !src.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized source tensor view')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	// Enforce checked byte-size, device ceiling, and budget limits before staging host packing.
	mut buf := dev.allocate_tensor(src.shape(), .f64, order)!
	packed := pack_tensor_view_f64(src, order) or {
		buf.destroy()
		return err
	}
	defer {
		unsafe { packed.free() }
	}
	pins := acquire_transient_pins(buf.core, unsafe { nil }, unsafe { nil }) or {
		buf.destroy()
		return err
	}
	copy_raw_to_buffer_core(buf.core, packed.data, buf.core.size_bytes) or {
		release_transient_pins(pins)
		buf.destroy()
		return err
	}
	release_transient_pins(pins)
	return buf
}

// copy_tensor_to_host_f64 allocates an owned host tensor.Tensor[f64] and explicitly copies src into it.
pub fn copy_tensor_to_host_f64(src &DeviceBuffer, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	if src.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized source buffer')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	pins := acquire_transient_pins(src.core, unsafe { nil }, unsafe { nil })!
	if !src.core.typed || src.core.dt != .f64 {
		release_transient_pins(pins)
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'source buffer is not typed f64')
	}
	n := int(src.core.shp.numel())
	mut packed := []f64{len: n, cap: if n > 0 { n } else { 1 }}
	defer {
		unsafe { packed.free() }
	}
	copy_raw_from_buffer_core(packed.data, src.core, src.core.size_bytes) or {
		release_transient_pins(pins)
		return err
	}
	mut out := tensor.zeros[f64](src.core.shp, order) or {
		release_transient_pins(pins)
		return translate_tensor_error(err)
	}
	mut out_mv := out.as_mut_view() or {
		out.destroy()
		release_transient_pins(pins)
		return translate_tensor_error(err)
	}
	unpack_to_tensor_mut_view_f64(mut out_mv, packed, src.core.order) or {
		out.destroy()
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
	return out
}

// copy_tensor_into_device_f64 explicitly copies src into a pre-allocated typed f64 DeviceBuffer dst.
pub fn copy_tensor_into_device_f64(mut dst DeviceBuffer, src tensor.TensorView[f64]) ! {
	if dst.core == unsafe { nil } || !src.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer or tensor view')
	}
	pins := acquire_transient_pins(dst.core, unsafe { nil }, unsafe { nil })!
	if !dst.core.typed || dst.core.dt != .f64 {
		release_transient_pins(pins)
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'destination buffer is not typed f64')
	}
	if !dst.core.shp.equals(src.shape()) {
		release_transient_pins(pins)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'shape mismatch in copy_tensor_into_device_f64')
	}
	packed := pack_tensor_view_f64(src, dst.core.order) or {
		release_transient_pins(pins)
		return err
	}
	defer {
		unsafe { packed.free() }
	}
	copy_raw_to_buffer_core(dst.core, packed.data, dst.core.size_bytes) or {
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
}

// copy_tensor_into_host_f64 explicitly copies typed f64 DeviceBuffer src into caller-provided host view dst.
pub fn copy_tensor_into_host_f64(mut dst tensor.TensorMutView[f64], src &DeviceBuffer) ! {
	if src.core == unsafe { nil } || !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer or destination view')
	}
	pins := acquire_transient_pins(src.core, unsafe { nil }, unsafe { nil })!
	if !src.core.typed || src.core.dt != .f64 {
		release_transient_pins(pins)
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'source buffer is not typed f64')
	}
	if !src.core.shp.equals(dst.shape()) {
		release_transient_pins(pins)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'shape mismatch in copy_tensor_into_host_f64')
	}
	n := int(src.core.shp.numel())
	mut packed := []f64{len: n, cap: if n > 0 { n } else { 1 }}
	defer {
		unsafe { packed.free() }
	}
	copy_raw_from_buffer_core(packed.data, src.core, src.core.size_bytes) or {
		release_transient_pins(pins)
		return err
	}
	unpack_to_tensor_mut_view_f64(mut dst, packed, src.core.order) or {
		release_transient_pins(pins)
		return err
	}
	release_transient_pins(pins)
}

// copy_between_devices explicitly copies bytes between src and dst buffers, returning a TransferReceipt.
pub fn copy_between_devices(mut dst_dev DeviceContext, mut dst DeviceBuffer, src_dev &DeviceContext, src &DeviceBuffer) !TransferReceipt {
	if dst_dev.core == unsafe { nil } || dst.core == unsafe { nil }
		|| src_dev.core == unsafe { nil } || src.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device or buffer')
	}
	if voidptr(dst.core.dev_core) != voidptr(dst_dev.core)
		|| voidptr(src.core.dev_core) != voidptr(src_dev.core) {
		return errors.new_literal(err_device_mismatch, .invalid_input, 'buffer does not belong to specified device context')
	}
	if dst.core.size_bytes != src.core.size_bytes {
		return errors.new_literal(err_invalid_size, .invalid_input, 'source and destination buffer sizes differ')
	}
	if src.core.typed && dst.core.typed {
		if src.core.dt != dst.core.dt {
			return errors.new_literal(err_dtype_mismatch, .invalid_input, 'typed device copy dtype mismatch')
		}
		if !src.core.shp.equals(dst.core.shp) || src.core.order != dst.core.order {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'typed device copy shape or order mismatch')
		}
	}
	pins := acquire_transient_pins(dst.core, src.core, unsafe { nil })!
	sz := src.core.size_bytes
	if voidptr(dst.core) != voidptr(src.core) {
		if !src.core.is_custom && !dst.core.is_custom {
			dst_ptr := buffer_core_ptr(dst.core) or {
				release_transient_pins(pins)
				return err
			}
			src_ptr := buffer_core_ptr(src.core) or {
				release_transient_pins(pins)
				return err
			}
			unsafe {
				vmemcpy(dst_ptr, src_ptr, int(sz))
			}
		} else if src.core.is_custom && dst.core.is_custom
			&& voidptr(src_dev.core.vtable.transfer_fn) == voidptr(dst_dev.core.vtable.transfer_fn)
			&& src_dev.core.vtable.user_data == dst_dev.core.vtable.user_data {
			src_dev.core.mtx.lock()
			vt := src_dev.core.vtable
			src_dev.core.mtx.unlock()
			req := BackendTransferReq{
				src:        src.core.ffi_handle.raw
				dst:        dst.core.ffi_handle.raw
				size_bytes: sz
				direction:  backend_transfer_d2d
				flags:      0
			}
			rc := vt.transfer_fn(vt.user_data, &req)
			if rc != 0 {
				release_transient_pins(pins)
				return errors.new_literal(err_provider_failed, .unavailable, 'backend D2D transfer_fn failed')
			}
		} else {
			mut stage := memory.aligned[u8](int(sz), 64) or {
				release_transient_pins(pins)
				return translate_memory_error(err, false)
			}
			stage_addr := stage.address() or {
				stage.destroy()
				release_transient_pins(pins)
				return translate_memory_error(err, false)
			}
			copy_raw_from_buffer_core(voidptr(stage_addr), src.core, sz) or {
				stage.destroy()
				release_transient_pins(pins)
				return err
			}
			copy_raw_to_buffer_core(dst.core, voidptr(stage_addr), sz) or {
				stage.destroy()
				release_transient_pins(pins)
				return err
			}
			stage.destroy()
		}
	}
	release_transient_pins(pins)
	return TransferReceipt{
		src_device:        src_dev.device()
		dst_device:        dst_dev.device()
		direction:         .device_to_device
		bytes_transferred: sz
	}
}

// device_buffer_view_f64 returns a zero-copy read-only tensor.TensorView[f64] over an unpinned host CPU buffer.
pub fn device_buffer_view_f64(src &DeviceBuffer) !tensor.TensorView[f64] {
	if src.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized source buffer')
	}
	if src.core.is_custom || !src.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'zero-copy view only supported on host CPU buffers')
	}
	if !src.core.typed || src.core.dt != .f64 {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'device_buffer_view_f64 requires typed f64 buffer')
	}
	src.core.mtx.lock()
	pinned := src.core.active_pins > 0
	src.core.mtx.unlock()
	if pinned {
		return errors.new_literal(err_buffer_in_use, .conflict, 'cannot create view of pinned buffer')
	}
	return view_from_buffer_core_f64(src.core)
}

// device_buffer_mut_view_f64 returns a zero-copy mutable tensor.TensorMutView[f64] over an unpinned host CPU buffer.
pub fn device_buffer_mut_view_f64(mut dst DeviceBuffer) !tensor.TensorMutView[f64] {
	if dst.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized destination buffer')
	}
	if dst.core.is_custom || !dst.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'zero-copy mut view only supported on host CPU buffers')
	}
	if !dst.core.typed || dst.core.dt != .f64 {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'device_buffer_mut_view_f64 requires typed f64 buffer')
	}
	dst.core.mtx.lock()
	pinned := dst.core.active_pins > 0
	dst.core.mtx.unlock()
	if pinned {
		return errors.new_literal(err_buffer_in_use, .conflict, 'cannot create mut view of pinned buffer')
	}
	return mut_view_from_buffer_core_f64(dst.core)
}

// export_buffer_dlpack_f64 exports a read-only DLPack v1.0 capsule borrowing an unpinned host CPU f64 buffer.
pub fn export_buffer_dlpack_f64(src &DeviceBuffer) !tensor.DLPackCapsule {
	v := device_buffer_view_f64(src)!
	return tensor.export_dlpack_borrowed[f64](v) or { return translate_tensor_error(err) }
}
