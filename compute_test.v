module compute

import base.context as bctx
import base.errors
import base.resources
import kernels.cpu
import math
import sync
import tensor
import time

fn assert_err_code(err IError, expected int) {
	actual := errors.code_of(err)
	errors.destroy_error(err)
	assert actual == expected
}

// --- Fake C-ABI BackendVTable provider for conformance & quiescence tests ---

struct FakeProviderState {
mut:
	mtx                  &sync.Mutex = unsafe { nil }
	alloc_count          int
	free_count           int
	transfer_count       int
	launch_count         int
	poll_count           int
	fence_destroy_count  int
	fail_alloc           bool
	fail_launch          bool
	async_mode           bool
	poll_ticks_to_signal int
	fail_fence_code      i32
	quiesced_before_free bool
	free_before_quiesce  bool
	saw_fence_destroy    bool
	saw_free_after_dest  bool
}

struct FakeFence {
mut:
	ticks int
}

fn fake_alloc(ud voidptr, sz u64, al u64, out &BackendBufferHandle) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.fail_alloc {
		return -10
	}
	ptr := unsafe { vcalloc(int(sz)) }
	if ptr == unsafe { nil } {
		return -11
	}
	st.alloc_count++
	unsafe {
		*out = BackendBufferHandle{
			raw:         ptr
			size_bytes:  sz
			align_bytes: al
			device_type: tensor.dl_device_cuda
			device_id:   0
		}
	}
	return 0
}

fn fake_free(ud voidptr, h BackendBufferHandle) {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.free_count++
	if st.saw_fence_destroy {
		st.saw_free_after_dest = true
		st.quiesced_before_free = true
	} else {
		st.free_before_quiesce = true
	}
	st.mtx.unlock()
	if h.raw != unsafe { nil } {
		unsafe { free(h.raw) }
	}
}

fn fake_transfer(ud voidptr, req &BackendTransferReq) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.transfer_count++
	st.mtx.unlock()
	if req == unsafe { nil } || req.flags != 0 || req.src == unsafe { nil }
		|| req.dst == unsafe { nil } {
		return -12
	}
	if req.size_bytes > 0 {
		unsafe {
			vmemcpy(req.dst, req.src, int(req.size_bytes))
		}
	}
	return 0
}

fn fake_launch(ud voidptr, req &BackendLaunchReq, out_fence &voidptr) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.launch_count++
	fail_l := st.fail_launch
	async_m := st.async_mode
	st.mtx.unlock()
	if fail_l {
		return -20
	}
	if req == unsafe { nil } || req.num_inputs < 1 || req.num_outputs != 1 {
		return -21
	}
	// Execute scale or add on host memory backing the fake device handles.
	in0 := unsafe { req.inputs[0] }
	out0 := unsafe { req.outputs[0] }
	n := if in0.ndim > 0 && in0.shape != unsafe { nil } {
		mut p := i64(1)
		for i := 0; i < int(in0.ndim); i++ {
			p *= unsafe { in0.shape[i] }
		}
		int(p)
	} else {
		1
	}
	if req.op_code == backend_op_scale {
		sp := unsafe { &f64(in0.data) }
		dp := unsafe { &f64(out0.data) }
		for i := 0; i < n; i++ {
			unsafe {
				dp[i] = sp[i] * req.scalar_f64
			}
		}
	} else if req.op_code == backend_op_add && req.num_inputs == 2 {
		in1 := unsafe { req.inputs[1] }
		ap := unsafe { &f64(in0.data) }
		bp := unsafe { &f64(in1.data) }
		dp := unsafe { &f64(out0.data) }
		for i := 0; i < n; i++ {
			unsafe {
				dp[i] = ap[i] + bp[i]
			}
		}
	}
	if async_m {
		ff := unsafe { &FakeFence(vcalloc(int(sizeof(FakeFence)))) }
		if ff == unsafe { nil } {
			return -22
		}
		unsafe {
			*out_fence = voidptr(ff)
		}
	} else {
		unsafe {
			*out_fence = unsafe { nil }
		}
	}
	return 0
}

fn fake_fence_poll(ud voidptr, fh voidptr, out_state &u32, out_err &i32) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	mut ff := unsafe { &FakeFence(fh) }
	st.mtx.lock()
	st.poll_count++
	target := st.poll_ticks_to_signal
	fcode := st.fail_fence_code
	st.mtx.unlock()
	ff.ticks++
	if fcode != 0 && ff.ticks >= target {
		unsafe {
			*out_state = backend_fence_failed
			*out_err = fcode
		}
		return 0
	}
	if ff.ticks >= target {
		unsafe {
			*out_state = backend_fence_signaled
			*out_err = 0
		}
	} else {
		unsafe {
			*out_state = backend_fence_pending
			*out_err = 0
		}
	}
	return 0
}

fn fake_fence_destroy(ud voidptr, fh voidptr) {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.fence_destroy_count++
	st.saw_fence_destroy = true
	st.mtx.unlock()
	if fh != unsafe { nil } {
		unsafe { free(fh) }
	}
}

fn make_fake_vtable(mut st FakeProviderState) BackendVTable {
	return BackendVTable{
		abi_version:      BackendAbiVersion{
			major: backend_abi_major
			minor: backend_abi_minor
		}
		user_data:        voidptr(&st)
		alloc_fn:         fake_alloc
		free_fn:          fake_free
		transfer_fn:      fake_transfer
		launch_fn:        fake_launch
		fence_poll_fn:    fake_fence_poll
		fence_destroy_fn: fake_fence_destroy
	}
}

fn test_host_discovery_and_device_registry() {
	desc := host_cpu_descriptor()
	assert desc.is_valid()
	assert desc.is_host_verified()
	assert desc.device().equals(tensor.cpu_device())
	assert desc.is_unified_memory()
	assert desc.isa_mask() == cpu.features().bits()
	assert desc.supports(cap_f64 | cap_matmul | cap_elementwise | cap_reduction | cap_dlpack_interop | cap_unified_memory)

	devs := devices()
	defer {
		unsafe { devs.free() }
	}
	assert devs.len == 1
	assert devs[0].is_host_verified()

	mut buf := []DeviceDescriptor{len: 2}
	defer {
		unsafe { buf.free() }
	}
	n := devices_into(mut buf) or { panic('devices_into failed') }
	assert n == 1
	assert buf[0].device().is_cpu()

	mut empty_buf := []DeviceDescriptor{}
	if _ := devices_into(mut empty_buf) {
		assert false
	} else {
		assert_err_code(err, err_invalid_size)
	}

	// Registry bounds, duplicate, and zero-value rejection
	mut zero_reg := DeviceRegistry{}
	if _ := zero_reg.register(desc) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
	if _ := new_device_registry(0) {
		assert false
	} else {
		assert_err_code(err, err_invalid_size)
	}
	if _ := new_device_registry(max_devices + 1) {
		assert false
	} else {
		assert_err_code(err, err_invalid_size)
	}

	mut reg := new_device_registry(2) or { panic('new_device_registry failed') }
	defer {
		reg.destroy()
	}
	reg.register(desc) or { panic('register cpu failed') }
	cuda_dev := tensor.Device{
		kind: .cuda
		id:   0
	}
	cuda_desc := new_device_descriptor(cuda_dev, cap_f64 | cap_matmul, 0, 1024 * 1024, 64) or {
		panic('new_device_descriptor failed')
	}
	assert !cuda_desc.is_host_verified()
	assert !cuda_desc.is_unified_memory()
	reg.register(cuda_desc) or { panic('register cuda failed') }

	if _ := reg.register(cuda_desc) {
		assert false
	} else {
		assert_err_code(err, err_conflict)
	}
	vk_desc := new_device_descriptor(tensor.Device{ kind: .vulkan, id: 0 }, cap_f64, 0, 1024, 64) or {
		panic('vk desc failed')
	}
	if _ := reg.register(vk_desc) {
		assert false
	} else {
		assert_err_code(err, err_limit_exceeded)
	}
	assert reg.find(cuda_dev) != none
	assert reg.find(tensor.Device{ kind: .vulkan, id: 0 }) == none
	if _ := reg.at(2) {
		assert false
	} else {
		assert_err_code(err, err_out_of_bounds)
	}
}

fn test_c_abi_struct_layouts_and_enums() {
	assert sizeof(BackendAbiVersion) == 8
	assert sizeof(BackendBufferHandle) == 32
	assert sizeof(BackendTransferReq) == 32
	assert sizeof(BackendLaunchReq) == 56
	assert __offsetof(BackendLaunchReq, inputs) == 24
	assert __offsetof(BackendLaunchReq, outputs) == 32
	assert __offsetof(BackendLaunchReq, scalar_f64) == 40
	assert __offsetof(BackendLaunchReq, flags) == 48

	assert (direct_op_to_abi(.add) or { 0 }) == backend_op_add
	assert (direct_op_to_abi(.dot) or { 0 }) == backend_op_dot
	assert (dtype_to_abi(.f64) or { 0 }) == backend_dtype_f64
	assert (dtype_to_abi(.boolean) or { 0 }) == backend_dtype_bool
	assert (fp_mode_to_abi(.strict) or { 0 }) == backend_fp_mode_strict
	assert (nan_policy_to_abi(.reject) or { 0 }) == backend_nan_policy_reject

	if _ := direct_op_to_abi(.unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := dtype_to_abi(.unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := fp_mode_to_abi(.unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := nan_policy_to_abi(.unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
}

fn test_roofline_cost_and_selection() {
	cpu_desc := host_cpu_descriptor()
	gpu_desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_matmul | cap_elementwise,
		0, 1024 * 1024 * 1024, 256) or { panic('gpu desc') }

	if _ := new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .unavailable) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := new_cost_profile(cpu_desc, math.nan(), 40.0, 40.0, 200, 0, .estimated) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}

	cpu_prof := new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated) or {
		panic('cpu prof')
	}
	gpu_prof := new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000, 15000, .estimated) or {
		panic('gpu prof')
	}

	mut profs := []DeviceCostProfile{cap: 2}
	defer {
		unsafe { profs.free() }
	}
	profs << cpu_prof
	profs << gpu_prof

	small_w := WorkloadSpec{
		flops:                 4000
		memory_bytes:          8000
		transfer_in_bytes:     4096
		transfer_out_bytes:    4096
		required_capabilities: cap_f64 | cap_elementwise
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     8192
	}
	small_dec := select_device(profs, small_w, SelectionOptions{
		policy: .min_total_cost
	}) or { panic('small select') }
	assert small_dec.chosen_device.is_cpu()
	assert small_dec.estimate.transfer_in_ns == 0
	assert small_dec.estimate.total_time_ns == 400

	large_w := WorkloadSpec{
		flops:                 2000000000
		memory_bytes:          16000000
		transfer_in_bytes:     8000000
		transfer_out_bytes:    4000000
		required_capabilities: cap_f64 | cap_matmul
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     16000000
	}
	large_dec := select_device(profs, large_w, SelectionOptions{
		policy: .min_total_cost
	}) or { panic('large select') }
	assert large_dec.chosen_device.equals(gpu_desc.device())
	assert large_dec.estimate.total_time_ns == 1790000
}

fn test_host_budget_and_deferred_fence_free() {
	cfg := DeviceConfig{
		max_buffer_bytes:   4096
		default_alignment:  64
		max_live_buffers:   4
		max_pins_per_fence: 4
		wait_policy:        .yield_only
	}
	mut parent := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(150)
			hard: resources.finite_limit(150)
		}
		max_active_leases: 8
	}) or { panic('parent budget') }
	mut parent_closed := false
	defer {
		if !parent_closed {
			parent.destroy()
		}
	}

	mut dev := new_host_cpu_device_with_budget(cfg, mut parent) or { panic('budgeted dev') }
	defer {
		dev.destroy()
	}
	mut b1 := dev.allocate(64) or { panic('alloc 64') }
	assert parent.used() == 127
	if _ := dev.allocate(64) {
		assert false
	} else {
		assert_err_code(err, err_limit_exceeded)
	}
	assert parent.used() == 127

	// Pin b1, then destroy b1 handle while pinned -> live_buffers stays 1 until fence signals.
	mut fence := dev.new_pending_fence() or { panic('pending fence') }
	defer {
		fence.destroy()
	}
	fence.pin_buffer(mut b1) or { panic('pin b1') }
	assert b1.is_pinned()
	if _ := b1.release() {
		assert false
	} else {
		assert_err_code(err, err_buffer_in_use)
	}
	b1.destroy()
	assert !b1.is_valid()
	assert dev.live_buffers() == 1
	fence.signal() or { panic('signal') }
	assert dev.live_buffers() == 0
	assert parent.used() == 0

	parent.close()
	parent.destroy()
	parent_closed = true
	if _ := dev.allocate(64) {
		assert false
	} else {
		assert_err_code(err, err_limit_exceeded)
	}
}

fn test_host_direct_ops_and_dlpack_borrow() {
	cfg := DeviceConfig{
		max_buffer_bytes:   1024 * 1024
		default_alignment:  64
		max_live_buffers:   16
		max_pins_per_fence: 8
		wait_policy:        .yield_only
	}
	mut dev := new_host_cpu_device(cfg) or { panic('host dev') }
	defer {
		dev.destroy()
	}
	s := tensor.shape_1d(4) or { panic('shape') }
	mut a_vals := []f64{cap: 4}
	a_vals << 2.0
	a_vals << 4.0
	a_vals << -6.0
	a_vals << 8.0
	defer {
		unsafe { a_vals.free() }
	}
	mut ta := tensor.from_slice[f64](a_vals, s, .row_major) or { panic('ta') }
	defer {
		ta.destroy()
	}
	mut da := copy_tensor_to_device_f64(mut dev, ta.as_view() or { panic('av') }, .row_major) or {
		panic('da')
	}
	defer {
		da.destroy()
	}
	mut dout := dev.allocate_tensor(s, .f64, .row_major) or { panic('dout') }
	defer {
		dout.destroy()
	}
	ctx := bctx.background()
	mut f := dev.run_unary_f64(&ctx, .relu, mut dout, &da, DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
	}) or { panic('relu') }
	defer {
		f.destroy()
	}
	f.wait(&ctx) or { panic('wait') }
	mut cap := export_buffer_dlpack_f64(&dout) or { panic('dlpack') }
	defer {
		cap.destroy()
	}
	assert (cap.flags() & tensor.dlpack_flag_bitmask_read_only) != 0
	mut mv := device_buffer_mut_view_f64(mut dout) or { panic('mv') }
	assert (mv.at_1d(0) or { 0.0 }) == 2.0
	assert (mv.at_1d(2) or { -1.0 }) == 0.0
	assert (mv.at_1d(3) or { 0.0 }) == 8.0
}

fn test_ffi_custom_backend_conformance_and_quiesce() {
	mut st := FakeProviderState{
		mtx:                  sync.new_mutex()
		async_mode:           true
		poll_ticks_to_signal: 1_000_000_000
	}
	defer {
		unsafe { free(voidptr(st.mtx)) }
	}
	vt := make_fake_vtable(mut st)
	desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise | cap_async_fence,
		0, 65536, 64) or { panic('desc') }
	cfg := DeviceConfig{
		max_buffer_bytes:   65536
		default_alignment:  64
		max_live_buffers:   8
		max_pins_per_fence: 4
		wait_policy:        .sleep_ns
		poll_interval_ns:   1_000_000
	}
	mut dev := new_custom_device(desc, vt, cfg) or { panic('custom dev') }
	defer {
		dev.destroy()
	}
	s := tensor.shape_1d(4) or { panic('shape') }
	mut vals := []f64{cap: 4}
	vals << 1.0
	vals << 2.0
	vals << 3.0
	vals << 4.0
	defer {
		unsafe { vals.free() }
	}
	mut t := tensor.from_slice[f64](vals, s, .row_major) or { panic('t') }
	defer {
		t.destroy()
	}
	mut din := copy_tensor_to_device_f64(mut dev, t.as_view() or { panic('tv') }, .row_major) or {
		panic('din')
	}
	mut dout := dev.allocate_tensor(s, .f64, .row_major) or { panic('dout') }

	mut bg := bctx.background()
	mut cctx, mut cancel := bctx.with_timeout(mut bg, 5_000_000, bctx.ContextOptions{
		max_callbacks: 2
		max_children:  2
	}) or { panic('cctx') }
	defer {
		cancel.close()
		cctx.destroy()
	}
	mut fence := dev.run_unary_f64(&cctx, .scale, mut dout, &din, DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		scalar_f64:   3.0
	}) or { panic('launch') }
	assert din.is_pinned()
	assert dout.is_pinned()
	if _ := fence.wait(&cctx) {
		assert false
	} else {
		assert_err_code(err, err_timeout)
	}
	// Destroy buffers while pinned, then destroy fence -> fence_destroy_fn must run BEFORE free_fn.
	din.destroy()
	dout.destroy()
	fence.destroy()
	assert !st.free_before_quiesce
	assert st.quiesced_before_free
	assert st.free_count == 2
	assert dev.live_buffers() == 0
}

// --- Multi-threaded concurrency & deadlock-freedom tests (TSan verified) ---

struct StartBarrier {
mut:
	mtx   &sync.Mutex = unsafe { nil }
	ready int
	go    bool
}

struct CopyWorkerArgs {
mut:
	barrier         &StartBarrier
	dev_a           &DeviceContext
	buf_a           &DeviceBuffer
	dev_b           &DeviceContext
	buf_b           &DeviceBuffer
	target_ok       int
	max_attempts    int
	ok_count        int
	errs            int
	unexpected_errs int
}

fn copy_worker(w_ptr voidptr) {
	mut args := unsafe { &CopyWorkerArgs(w_ptr) }
	args.barrier.mtx.lock()
	args.barrier.ready++
	if args.barrier.ready >= 2 {
		args.barrier.go = true
	}
	args.barrier.mtx.unlock()
	for {
		args.barrier.mtx.lock()
		started := args.barrier.go
		args.barrier.mtx.unlock()
		if started {
			break
		}
		time.sleep(time.Duration(1000))
	}
	for attempts := 0; args.ok_count < args.target_ok && attempts < args.max_attempts; attempts++ {
		if rec := copy_between_devices(mut args.dev_b, mut args.buf_b, args.dev_a, args.buf_a) {
			if rec.direction != .device_to_device || rec.bytes_transferred != 64 {
				args.unexpected_errs++
				break
			}
			args.ok_count++
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			args.errs++
			if code != err_buffer_in_use {
				args.unexpected_errs++
				break
			}
			// Yield briefly on contention so neither worker starves under arbitrary OS/TSan scheduling.
			time.sleep(time.Duration(10_000))
		}
	}
}

fn test_concurrent_opposing_copy_between_devices() {
	cfg := DeviceConfig{
		max_buffer_bytes:   4096
		default_alignment:  64
		max_live_buffers:   8
		max_pins_per_fence: 4
		wait_policy:        .yield_only
	}
	mut dev_a := new_host_cpu_device(cfg) or { panic('dev_a') }
	defer {
		dev_a.destroy()
	}
	mut dev_b := new_host_cpu_device(cfg) or { panic('dev_b') }
	defer {
		dev_b.destroy()
	}
	mut buf_a := dev_a.allocate(64) or { panic('buf_a') }
	defer {
		buf_a.destroy()
	}
	mut buf_b := dev_b.allocate(64) or { panic('buf_b') }
	defer {
		buf_b.destroy()
	}
	mut init_a := []u8{len: 64, cap: 64, init: u8(0x11)}
	mut init_b := []u8{len: 64, cap: 64, init: u8(0x22)}
	defer {
		unsafe {
			init_a.free()
			init_b.free()
		}
	}
	copy_bytes_to_device(mut buf_a, init_a) or { panic('init buf_a') }
	copy_bytes_to_device(mut buf_b, init_b) or { panic('init buf_b') }

	mut barrier := &StartBarrier{
		mtx: sync.new_mutex()
	}
	defer {
		unsafe {
			free(voidptr(barrier.mtx))
			free(voidptr(barrier))
		}
	}
	mut w1 := &CopyWorkerArgs{
		barrier:      barrier
		dev_a:        &dev_a
		buf_a:        &buf_a
		dev_b:        &dev_b
		buf_b:        &buf_b
		target_ok:    40
		max_attempts: 100000
	}
	defer {
		unsafe { free(voidptr(w1)) }
	}
	mut w2 := &CopyWorkerArgs{
		barrier:      barrier
		dev_a:        &dev_b
		buf_a:        &buf_b
		dev_b:        &dev_a
		buf_b:        &buf_a
		target_ok:    40
		max_attempts: 100000
	}
	defer {
		unsafe { free(voidptr(w2)) }
	}
	t1 := spawn copy_worker(voidptr(w1))
	t2 := spawn copy_worker(voidptr(w2))
	t1.wait()
	t2.wait()
	assert w1.ok_count == 40 && w2.ok_count == 40
	assert w1.unexpected_errs == 0 && w2.unexpected_errs == 0
	assert buf_a.pin_count() == 0 && buf_b.pin_count() == 0

	// Both buffers must contain an intact, untorn original payload (all 0x11 or all 0x22).
	mut out_a := []u8{len: 64, cap: 64}
	mut out_b := []u8{len: 64, cap: 64}
	defer {
		unsafe {
			out_a.free()
			out_b.free()
		}
	}
	copy_bytes_to_host(mut out_a, &buf_a) or { panic('read buf_a') }
	copy_bytes_to_host(mut out_b, &buf_b) or { panic('read buf_b') }
	fa := out_a[0]
	fb := out_b[0]
	assert fa == u8(0x11) || fa == u8(0x22)
	assert fa == fb
	for i := 0; i < 64; i++ {
		assert out_a[i] == fa
		assert out_b[i] == fb
	}
}

fn signal_worker(f_ptr voidptr) {
	mut f := unsafe { &Fence(f_ptr) }
	time.sleep(time.Duration(200000))
	f.signal() or { errors.destroy_error(err) }
}

fn test_concurrent_fence_wait_and_signal() {
	cfg := DeviceConfig{
		max_buffer_bytes:   4096
		default_alignment:  64
		max_live_buffers:   8
		max_pins_per_fence: 4
		wait_policy:        .yield_only
	}
	mut dev := new_host_cpu_device(cfg) or { panic('dev') }
	defer {
		dev.destroy()
	}
	mut buf := dev.allocate(64) or { panic('buf') }
	defer {
		buf.destroy()
	}
	mut fence := dev.new_pending_fence() or { panic('fence') }
	defer {
		fence.destroy()
	}
	fence.pin_buffer(mut buf) or { panic('pin') }
	mut f_copy := &Fence{
		core: fence.core
	}
	f_copy.core.mtx.lock()
	f_copy.core.ref_count++
	f_copy.core.mtx.unlock()
	defer {
		f_copy.destroy()
		unsafe { free(voidptr(f_copy)) }
	}
	t := spawn signal_worker(voidptr(f_copy))
	ctx := bctx.background()
	fence.wait(&ctx) or { panic('wait') }
	// Immediately after wait() returns (before t.wait()), buffer must already be unpinned & releasable.
	assert fence.is_signaled()
	assert !buf.is_pinned()
	buf.release() or { panic('release immediately after wait') }
	t.wait()
}

fn fake_alloc_misaligned(ud voidptr, sz u64, al u64, out &BackendBufferHandle) i32 {
	_ = al
	mut st := unsafe { &FakeProviderState(ud) }
	ptr := unsafe { vcalloc(int(sz)) }
	if ptr == unsafe { nil } {
		return -11
	}
	st.mtx.lock()
	st.alloc_count++
	st.mtx.unlock()
	unsafe {
		*out = BackendBufferHandle{
			raw:         ptr
			size_bytes:  sz
			align_bytes: 12 // invalid: not power-of-two and < align
			device_type: tensor.dl_device_cuda
			device_id:   0
		}
	}
	return 0
}

fn fake_transfer_fail_d2h(ud voidptr, req &BackendTransferReq) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.transfer_count++
	st.mtx.unlock()
	if req.direction == backend_transfer_d2h {
		// Intentionally clobber dst before failing to verify host staging atomicity!
		if req.dst != unsafe { nil } && req.size_bytes > 0 {
			unsafe {
				mut p := &u8(req.dst)
				p[0] = 0xAA
			}
		}
		return -55
	}
	return fake_transfer(ud, req)
}

fn test_col_major_roundtrip_and_relu_nan_and_budget_full() {
	cfg := DeviceConfig{
		max_buffer_bytes:   512
		default_alignment:  64
		max_live_buffers:   8
		max_pins_per_fence: 4
		wait_policy:        .yield_only
	}
	mut dev := new_host_cpu_device(cfg) or { panic('dev') }
	defer {
		dev.destroy()
	}

	// 2x3 col_major round-trip with distinct values across all 4 transfer functions.
	s23 := tensor.shape_2d(2, 3) or { panic('s23') }
	mut vals := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	defer {
		unsafe { vals.free() }
	}
	mut t_rm := tensor.from_slice[f64](vals, s23, .row_major) or { panic('t_rm') }
	defer {
		t_rm.destroy()
	}
	mut db_cm := copy_tensor_to_device_f64(mut dev, t_rm.as_view() or { panic('v') }, .col_major) or {
		panic('to_dev_cm')
	}
	defer {
		db_cm.destroy()
	}
	mut t_cm_back := copy_tensor_to_host_f64(&db_cm, .col_major) or { panic('to_host_cm') }
	defer {
		t_cm_back.destroy()
	}
	for r := i64(0); r < 2; r++ {
		for c := i64(0); c < 3; c++ {
			assert (t_cm_back.at_2d(r, c) or { -1.0 }) == vals[int(r * 3 + c)]
		}
	}

	mut db_cm2 := dev.allocate_tensor(s23, .f64, .col_major) or { panic('alloc_cm2') }
	defer {
		db_cm2.destroy()
	}
	copy_tensor_into_device_f64(mut db_cm2, t_cm_back.as_view() or { panic('v2') }) or {
		panic('into_dev_cm')
	}
	mut t_out := tensor.zeros[f64](s23, .col_major) or { panic('t_out') }
	defer {
		t_out.destroy()
	}
	mut t_out_mv := t_out.as_mut_view() or { panic('mv') }
	copy_tensor_into_host_f64(mut t_out_mv, &db_cm2) or { panic('into_host_cm') }
	for r := i64(0); r < 2; r++ {
		for c := i64(0); c < 3; c++ {
			assert (t_out.at_2d(r, c) or { -1.0 }) == vals[int(r * 3 + c)]
		}
	}

	// Direct CPU relu preserves NaN under .propagate (both same-order and cross-order).
	s4 := tensor.shape_1d(4) or { panic('s4') }
	mut rvals := [-2.0, 0.0, 3.5, math.nan()]
	defer {
		unsafe { rvals.free() }
	}
	mut rt := tensor.from_slice[f64](rvals, s4, .row_major) or { panic('rt') }
	defer {
		rt.destroy()
	}
	mut r_in := copy_tensor_to_device_f64(mut dev, rt.as_view() or { panic('rv') }, .row_major) or {
		panic('r_in')
	}
	defer {
		r_in.destroy()
	}
	mut r_out := dev.allocate_tensor(s4, .f64, .row_major) or { panic('r_out') }
	defer {
		r_out.destroy()
	}
	ctx := bctx.background()
	mut rf := dev.run_unary_f64(&ctx, .relu, mut r_out, &r_in, DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .propagate
		alias_policy: .forbid_overlap
	}) or { panic('relu') }
	rf.destroy()
	mut r_host := copy_tensor_to_host_f64(&r_out, .row_major) or { panic('r_host') }
	defer {
		r_host.destroy()
	}
	assert (r_host.at_1d(0) or { -1.0 }) == 0.0
	assert (r_host.at_1d(1) or { -1.0 }) == 0.0
	assert (r_host.at_1d(2) or { -1.0 }) == 3.5
	assert math.is_nan(r_host.at_1d(3) or { 0.0 })

	// Budgeted device allows allocating full cfg.max_buffer_bytes when parent permits payload + align - 1.
	lim := resources.finite_limit(512 + 63)
	mut parent := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: lim
			hard: lim
		}
		max_active_leases: 4
	}) or { panic('parent') }
	defer {
		parent.destroy()
	}
	mut bdev := new_host_cpu_device_with_budget(cfg, mut parent) or { panic('bdev') }
	defer {
		bdev.destroy()
	}
	mut full_buf := bdev.allocate(512) or { panic('full_buf') }
	defer {
		full_buf.destroy()
	}
	assert full_buf.size_bytes() == 512

	// Typed copy_between_devices rejects dtype and order mismatches.
	mut db_rm := dev.allocate_tensor(s23, .f64, .row_major) or { panic('db_rm') }
	defer {
		db_rm.destroy()
	}
	if _ := copy_between_devices(mut dev, mut db_rm, &dev, &db_cm) {
		assert false
	} else {
		assert_err_code(err, err_shape_mismatch)
	}
	mut db_i64 := dev.allocate_tensor(s23, .i64, .row_major) or { panic('db_i64') }
	defer {
		db_i64.destroy()
	}
	if _ := copy_between_devices(mut dev, mut db_i64, &dev, &db_rm) {
		assert false
	} else {
		assert_err_code(err, err_dtype_mismatch)
	}
}

fn test_custom_backend_validation_and_d2h_atomicity() {
	desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise,
		0, 4096, 64) or { panic('desc') }
	cfg := DeviceConfig{
		max_buffer_bytes:   4096
		default_alignment:  64
		max_live_buffers:   8
		max_pins_per_fence: 4
		wait_policy:        .yield_only
	}
	ctx := bctx.background()

	// 1. Misaligned handle from alloc_fn is rejected & freed immediately.
	mut st1 := FakeProviderState{
		mtx: sync.new_mutex()
	}
	defer {
		unsafe { free(voidptr(st1.mtx)) }
	}
	vt1 := BackendVTable{
		...make_fake_vtable(mut st1)
		alloc_fn: fake_alloc_misaligned
	}
	mut dev1 := new_custom_device(desc, vt1, cfg) or { panic('dev1') }
	defer {
		dev1.destroy()
	}
	if _ := dev1.allocate(64) {
		assert false
	} else {
		assert_err_code(err, err_provider_failed)
	}
	assert st1.alloc_count == 1 && st1.free_count == 1

	// 2. Shape mismatch rejected before launch_fn; D2H failure leaves host dst untouched; missing fence_poll_fn fails closed.
	mut st2 := FakeProviderState{
		mtx: sync.new_mutex()
	}
	defer {
		unsafe { free(voidptr(st2.mtx)) }
	}
	vt2 := BackendVTable{
		...make_fake_vtable(mut st2)
		transfer_fn:   fake_transfer_fail_d2h
		fence_poll_fn: unsafe { nil }
	}
	mut dev2 := new_custom_device(desc, vt2, cfg) or { panic('dev2') }
	defer {
		dev2.destroy()
	}
	s4 := tensor.shape_1d(4) or { panic('s4') }
	s2 := tensor.shape_1d(2) or { panic('s2') }
	mut b4 := dev2.allocate_tensor(s4, .f64, .row_major) or { panic('b4') }
	defer {
		b4.destroy()
	}
	mut b2 := dev2.allocate_tensor(s2, .f64, .row_major) or { panic('b2') }
	defer {
		b2.destroy()
	}
	if _ := dev2.run_unary_f64(&ctx, .scale, mut b2, &b4, DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		scalar_f64:   2.0
	}) {
		assert false
	} else {
		assert_err_code(err, err_shape_mismatch)
	}
	assert st2.launch_count == 0

	// D2H staging atomicity: dst remains all 0x55 on transfer_fn failure.
	mut host_dst := []u8{len: 16, cap: 16, init: u8(0x55)}
	defer {
		unsafe { host_dst.free() }
	}
	if _ := copy_bytes_to_host(mut host_dst, &b2) {
		assert false
	} else {
		assert_err_code(err, err_provider_failed)
	}
	for byte_val in host_dst {
		assert byte_val == u8(0x55)
	}

	// Non-nil fence when fence_poll_fn == nil fails closed and destroys returned raw_fence.
	st2.async_mode = true
	mut b2_out := dev2.allocate_tensor(s2, .f64, .row_major) or { panic('b2_out') }
	defer {
		b2_out.destroy()
	}
	if _ := dev2.run_unary_f64(&ctx, .scale, mut b2_out, &b2, DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		scalar_f64:   2.0
	}) {
		assert false
	} else {
		assert_err_code(err, err_provider_failed)
	}
	assert st2.fence_destroy_count == 1
	assert !b2.is_pinned() && !b2_out.is_pinned()
}

fn test_direct_op_forbid_and_allow_overlap_atomicity() {
	cfg := DeviceConfig{
		max_buffer_bytes:   1024 * 1024
		default_alignment:  64
		max_live_buffers:   16
		max_pins_per_fence: 8
		wait_policy:        .yield_only
	}
	mut dev := new_host_cpu_device(cfg) or { panic('dev') }
	defer {
		dev.destroy()
	}
	s := tensor.shape_1d(4) or { panic('s') }
	vals_a := [-3.0, 2.0, -1.0, 4.0]
	vals_b := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe {
			vals_a.free()
			vals_b.free()
		}
	}
	mut ta := tensor.from_slice[f64](vals_a, s, .row_major) or { panic('ta') }
	defer {
		ta.destroy()
	}
	mut tb := tensor.from_slice[f64](vals_b, s, .row_major) or { panic('tb') }
	defer {
		tb.destroy()
	}
	mut buf_a := copy_tensor_to_device_f64(mut dev, ta.as_view() or { panic('va') }, .row_major) or {
		panic('buf_a')
	}
	defer {
		buf_a.destroy()
	}
	mut buf_b := copy_tensor_to_device_f64(mut dev, tb.as_view() or { panic('vb') }, .row_major) or {
		panic('buf_b')
	}
	defer {
		buf_b.destroy()
	}
	ctx := bctx.background()
	forbid_opts := DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		scalar_f64:   2.0
	}
	if mut f := dev.run_unary_f64(&ctx, .relu, mut buf_a, &buf_a, forbid_opts) {
		f.destroy()
		assert false
	} else {
		assert_err_code(err, err_overlap_denied)
	}
	if mut f := dev.run_binary_f64(&ctx, .axpy, mut buf_a, &buf_a, &buf_b, forbid_opts) {
		f.destroy()
		assert false
	} else {
		assert_err_code(err, err_overlap_denied)
	}
	if mut f := dev.run_binary_f64(&ctx, .axpy, mut buf_a, &buf_b, &buf_a, forbid_opts) {
		f.destroy()
		assert false
	} else {
		assert_err_code(err, err_overlap_denied)
	}
	// Rejected aliased ops must leave buf_a bit-for-bit unchanged.
	mut unchanged := copy_tensor_to_host_f64(&buf_a, .row_major) or { panic('unchanged') }
	defer {
		unchanged.destroy()
	}
	for i := i64(0); i < 4; i++ {
		assert (unchanged.at_1d(i) or { panic('at') }) == vals_a[i]
	}

	// Explicit .allow_overlap succeeds in-place for both unary .relu and binary .axpy.
	allow_opts := DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .allow_overlap
		scalar_f64:   2.0
	}
	mut f_relu := dev.run_unary_f64(&ctx, .relu, mut buf_a, &buf_a, allow_opts) or {
		panic('relu allow')
	}
	defer {
		f_relu.destroy()
	}
	mut f_axpy := dev.run_binary_f64(&ctx, .axpy, mut buf_a, &buf_a, &buf_b, allow_opts) or {
		panic('axpy allow')
	}
	defer {
		f_axpy.destroy()
	}
	mut after := copy_tensor_to_host_f64(&buf_a, .row_major) or { panic('after') }
	defer {
		after.destroy()
	}
	// relu([-3, 2, -1, 4]) = [0, 2, 0, 4]; axpy(2.0, [0, 2, 0, 4], [1, 1, 1, 1]) = [1, 5, 1, 9]
	assert (after.at_1d(0) or { panic('0') }) == 1.0
	assert (after.at_1d(1) or { panic('1') }) == 5.0
	assert (after.at_1d(2) or { panic('2') }) == 1.0
	assert (after.at_1d(3) or { panic('3') }) == 9.0
}

fn fake_alloc_null_raw(ud voidptr, sz u64, al u64, out &BackendBufferHandle) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.alloc_count++
	st.mtx.unlock()
	unsafe {
		*out = BackendBufferHandle{
			raw:         unsafe { nil }
			size_bytes:  sz
			align_bytes: al
			device_type: tensor.dl_device_cuda
			device_id:   0
		}
	}
	return 0
}

fn fake_alloc_virtual(ud voidptr, sz u64, al u64, out &BackendBufferHandle) i32 {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.alloc_count++
	id := st.alloc_count
	st.mtx.unlock()
	unsafe {
		*out = BackendBufferHandle{
			raw:         voidptr(uint(0x1000 * id))
			size_bytes:  sz
			align_bytes: al
			device_type: tensor.dl_device_cuda
			device_id:   0
		}
	}
	return 0
}

fn fake_free_virtual(ud voidptr, _ BackendBufferHandle) {
	mut st := unsafe { &FakeProviderState(ud) }
	st.mtx.lock()
	st.free_count++
	st.mtx.unlock()
}

fn test_hardening_null_handle_alloc_overflow_custom_nan_scalar_and_matmul_overlap() {
	ctx := bctx.background()
	// 1. Custom alloc_fn returning rc==0 with raw==nil must NOT invoke free_fn with nil.
	{
		desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise,
			0, 4096, 64) or { panic('desc') }
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   4
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut st := FakeProviderState{
			mtx: sync.new_mutex()
		}
		defer {
			unsafe { free(voidptr(st.mtx)) }
		}
		vt := BackendVTable{
			...make_fake_vtable(mut st)
			alloc_fn: fake_alloc_null_raw
		}
		mut dev := new_custom_device(desc, vt, cfg) or { panic('dev') }
		defer {
			dev.destroy()
		}
		if _ := dev.allocate(64) {
			assert false
		} else {
			assert_err_code(err, err_provider_failed)
		}
		assert st.alloc_count == 1
		assert st.free_count == 0
		assert dev.live_buffers() == 0
		assert dev.allocated_bytes() == 0
	}

	// 2. Cumulative allocated_bytes u64 overflow fails closed with err_overflow and preserves accounting (64-bit int).
	if u64(max_int) > max_u64 / 3 {
		big := u64(max_int)
		desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise,
			0, big, 64) or { panic('desc') }
		cfg := DeviceConfig{
			max_buffer_bytes:   big
			default_alignment:  64
			max_live_buffers:   4
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut st := FakeProviderState{
			mtx: sync.new_mutex()
		}
		defer {
			unsafe { free(voidptr(st.mtx)) }
		}
		vt := BackendVTable{
			...make_fake_vtable(mut st)
			alloc_fn: fake_alloc_virtual
			free_fn:  fake_free_virtual
		}
		mut dev := new_custom_device(desc, vt, cfg) or { panic('dev') }
		defer {
			dev.destroy()
		}
		mut b1 := dev.allocate(big) or { panic('b1') }
		defer {
			b1.destroy()
		}
		mut b2 := dev.allocate(big) or { panic('b2') }
		defer {
			b2.destroy()
		}
		assert dev.live_buffers() == 2
		assert dev.allocated_bytes() == big + big
		if mut b3 := dev.allocate(big) {
			b3.destroy()
			assert false
		} else {
			assert_err_code(err, err_overflow)
		}
		assert dev.live_buffers() == 2
		assert dev.allocated_bytes() == big + big
		assert st.alloc_count == 2
	}

	// 3. Custom backend run_unary_f64(.scale) and run_binary_f64(.axpy) reject non-finite scalar_f64 under .reject.
	{
		desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise,
			0, 4096, 64) or { panic('desc') }
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   8
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut st := FakeProviderState{
			mtx: sync.new_mutex()
		}
		defer {
			unsafe { free(voidptr(st.mtx)) }
		}
		vt := make_fake_vtable(mut st)
		mut dev := new_custom_device(desc, vt, cfg) or { panic('dev') }
		defer {
			dev.destroy()
		}
		s := tensor.shape_1d(4) or { panic('s') }
		mut din := dev.allocate_tensor(s, .f64, .row_major) or { panic('din') }
		defer {
			din.destroy()
		}
		mut dout := dev.allocate_tensor(s, .f64, .row_major) or { panic('dout') }
		defer {
			dout.destroy()
		}
		if mut f := dev.run_unary_f64(&ctx, .scale, mut dout, &din, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
			scalar_f64:   math.nan()
		}) {
			f.destroy()
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		if mut f := dev.run_unary_f64(&ctx, .scale, mut dout, &din, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
			scalar_f64:   math.inf(1)
		}) {
			f.destroy()
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		if mut f := dev.run_binary_f64(&ctx, .axpy, mut dout, &din, &din, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
			scalar_f64:   math.inf(-1)
		}) {
			f.destroy()
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		assert st.launch_count == 0
		assert !din.is_pinned() && !dout.is_pinned()
	}

	// 4. Host CPU direct .matmul honors .forbid_overlap and supports .allow_overlap atomically.
	{
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   8
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut dev := new_host_cpu_device(cfg) or { panic('dev') }
		defer {
			dev.destroy()
		}
		s22 := tensor.shape_2d(2, 2) or { panic('s22') }
		va := [1.0, 2.0, 3.0, 4.0]
		vb := [2.0, 0.0, 1.0, 2.0]
		defer {
			unsafe {
				va.free()
				vb.free()
			}
		}
		mut ta := tensor.from_slice[f64](va, s22, .row_major) or { panic('ta') }
		defer {
			ta.destroy()
		}
		mut tb := tensor.from_slice[f64](vb, s22, .row_major) or { panic('tb') }
		defer {
			tb.destroy()
		}
		mut ba := copy_tensor_to_device_f64(mut dev, ta.as_view() or { panic('va') }, .row_major) or {
			panic('ba')
		}
		defer {
			ba.destroy()
		}
		mut bb := copy_tensor_to_device_f64(mut dev, tb.as_view() or { panic('vb') }, .row_major) or {
			panic('bb')
		}
		defer {
			bb.destroy()
		}
		if mut f := dev.run_binary_f64(&ctx, .matmul, mut ba, &ba, &bb, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
		}) {
			f.destroy()
			assert false
		} else {
			assert_err_code(err, err_overlap_denied)
		}
		mut fm := dev.run_binary_f64(&ctx, .matmul, mut ba, &ba, &bb, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .allow_overlap
		}) or { panic('matmul allow_overlap') }
		fm.destroy()
		mut host := copy_tensor_to_host_f64(&ba, .row_major) or { panic('host') }
		defer {
			host.destroy()
		}
		// [[1,2],[3,4]] @ [[2,0],[1,2]] = [[4,4],[10,8]]
		assert (host.at_2d(0, 0) or { panic('00') }) == 4.0
		assert (host.at_2d(0, 1) or { panic('01') }) == 4.0
		assert (host.at_2d(1, 0) or { panic('10') }) == 10.0
		assert (host.at_2d(1, 1) or { panic('11') }) == 8.0

		// Right-hand aliasing (out == b) and self-squaring (out == a == b), plus col_major and NaN atomicity.
		mut fm_rhs := dev.run_binary_f64(&ctx, .matmul, mut bb, &ba, &bb, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .allow_overlap
		}) or { panic('matmul out==b') }
		fm_rhs.destroy()
		mut host_rhs := copy_tensor_to_host_f64(&bb, .row_major) or { panic('host_rhs') }
		defer {
			host_rhs.destroy()
		}
		// [[4,4],[10,8]] @ [[2,0],[1,2]] = [[12,8],[28,16]]
		assert (host_rhs.at_2d(0, 0) or { panic('r00') }) == 12.0
		assert (host_rhs.at_2d(0, 1) or { panic('r01') }) == 8.0
		assert (host_rhs.at_2d(1, 0) or { panic('r10') }) == 28.0
		assert (host_rhs.at_2d(1, 1) or { panic('r11') }) == 16.0

		mut ba_cm := copy_tensor_to_device_f64(mut dev, ta.as_view() or { panic('va_cm') },
			.col_major) or { panic('ba_cm') }
		defer {
			ba_cm.destroy()
		}
		mut fm_sq := dev.run_binary_f64(&ctx, .matmul, mut ba_cm, &ba_cm, &ba_cm, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .allow_overlap
		}) or { panic('matmul self col_major') }
		fm_sq.destroy()
		mut host_sq := copy_tensor_to_host_f64(&ba_cm, .row_major) or { panic('host_sq') }
		defer {
			host_sq.destroy()
		}
		// [[1,2],[3,4]]^2 = [[7,10],[15,22]]
		assert (host_sq.at_2d(0, 0) or { panic('s00') }) == 7.0
		assert (host_sq.at_2d(0, 1) or { panic('s01') }) == 10.0
		assert (host_sq.at_2d(1, 0) or { panic('s10') }) == 15.0
		assert (host_sq.at_2d(1, 1) or { panic('s11') }) == 22.0

		vnan := [1.0, math.nan(), 1.0, 1.0]
		defer {
			unsafe { vnan.free() }
		}
		mut tnan := tensor.from_slice[f64](vnan, s22, .row_major) or { panic('tnan') }
		defer {
			tnan.destroy()
		}
		mut bnan := copy_tensor_to_device_f64(mut dev, tnan.as_view() or { panic('vnan') },
			.row_major) or { panic('bnan') }
		defer {
			bnan.destroy()
		}
		if mut f := dev.run_binary_f64(&ctx, .matmul, mut ba, &ba, &bnan, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .allow_overlap
		}) {
			f.destroy()
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		mut host_after_nan := copy_tensor_to_host_f64(&ba, .row_major) or { panic('after_nan') }
		defer {
			host_after_nan.destroy()
		}
		assert (host_after_nan.at_2d(0, 0) or { panic('n00') }) == 4.0
		assert (host_after_nan.at_2d(0, 1) or { panic('n01') }) == 4.0
		assert (host_after_nan.at_2d(1, 0) or { panic('n10') }) == 10.0
		assert (host_after_nan.at_2d(1, 1) or { panic('n11') }) == 8.0
	}

	// 5. Out-of-order refcount teardown (dev.destroy() before pinned buf.destroy() before fence.destroy()) under -gc none.
	{
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   4
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut parent := resources.new_budget(resources.BudgetOptions{
			limits:            resources.Limits{
				soft: resources.finite_limit(4096)
				hard: resources.finite_limit(4096)
			}
			max_active_leases: 4
		}) or { panic('parent') }
		defer {
			parent.destroy()
		}
		mut dev := new_host_cpu_device_with_budget(cfg, mut parent) or { panic('dev') }
		mut buf := dev.allocate(64) or { panic('buf') }
		mut fence := dev.new_pending_fence() or { panic('fence') }
		fence.pin_buffer(mut buf) or { panic('pin') }
		dev.destroy()
		assert !dev.is_valid()
		assert parent.used() > 0
		buf.destroy()
		assert !buf.is_valid()
		assert parent.used() > 0
		fence.destroy()
		assert !fence.is_valid()
		assert parent.used() == 0
	}
	{
		desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise | cap_async_fence,
			0, 4096, 64) or { panic('desc') }
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   4
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut st := FakeProviderState{
			mtx:                  sync.new_mutex()
			async_mode:           true
			poll_ticks_to_signal: 100
		}
		defer {
			unsafe { free(voidptr(st.mtx)) }
		}
		vt := make_fake_vtable(mut st)
		mut dev := new_custom_device(desc, vt, cfg) or { panic('dev') }
		s := tensor.shape_1d(4) or { panic('s') }
		mut din := dev.allocate_tensor(s, .f64, .row_major) or { panic('din') }
		mut dout := dev.allocate_tensor(s, .f64, .row_major) or { panic('dout') }
		mut fence := dev.run_unary_f64(&ctx, .scale, mut dout, &din, DirectOpOptions{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
			scalar_f64:   2.0
		}) or { panic('launch') }
		dev.destroy()
		din.destroy()
		dout.destroy()
		assert st.free_count == 0
		fence.destroy()
		assert !st.free_before_quiesce
		assert st.quiesced_before_free
		assert st.free_count == 2
		assert st.fence_destroy_count == 1
	}

	// 6. Oversized zero-stride broadcast view fails closed BEFORE staging allocation in copy_tensor_to_device_f64.
	{
		cfg := DeviceConfig{
			max_buffer_bytes:   4096
			default_alignment:  64
			max_live_buffers:   4
			max_pins_per_fence: 4
			wait_policy:        .yield_only
		}
		mut dev := new_host_cpu_device(cfg) or { panic('dev') }
		defer {
			dev.destroy()
		}
		s1 := tensor.shape_1d(1) or { panic('s1') }
		mut t1 := tensor.full[f64](s1, 1.0, .row_major) or { panic('t1') }
		defer {
			t1.destroy()
		}
		v1 := t1.as_view() or { panic('v1') }
		huge_bcast := v1.broadcast_to(tensor.shape_1d(i64(1) << 60) or { panic('huge_shape') }) or {
			panic('bcast')
		}
		if mut b := copy_tensor_to_device_f64(mut dev, huge_bcast, .row_major) {
			b.destroy()
			assert false
		} else {
			assert_err_code(err, err_invalid_size)
		}
		over_limit_bcast := v1.broadcast_to(tensor.shape_1d(1024) or { panic('s1024') }) or {
			panic('bcast2')
		}
		if mut b := copy_tensor_to_device_f64(mut dev, over_limit_bcast, .row_major) {
			b.destroy()
			assert false
		} else {
			assert_err_code(err, err_limit_exceeded)
		}
		assert dev.live_buffers() == 0
	}

	// 7. Extreme finite Roofline rates whose ridge_point overflows f64 to +Inf fail closed with err_overflow.
	{
		desc := host_cpu_descriptor()
		prof := new_cost_profile(desc, 1e308, 0.1, 1.0, 0, 0, .estimated) or { panic('prof') }
		w := WorkloadSpec{
			flops:                 1
			memory_bytes:          1
			required_capabilities: cap_f64
			input_device:          tensor.cpu_device()
			output_device:         tensor.cpu_device()
			working_set_bytes:     8
		}
		if _ := estimate_cost(prof, w) {
			assert false
		} else {
			assert_err_code(err, err_overflow)
		}
	}

	// 8. Half-configured async BackendVTable (fence_poll_fn without fence_destroy_fn) fails closed.
	{
		desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_elementwise,
			0, 4096, 64) or { panic('desc') }
		mut st := FakeProviderState{
			mtx: sync.new_mutex()
		}
		defer {
			unsafe { free(voidptr(st.mtx)) }
		}
		bad_vt := BackendVTable{
			...make_fake_vtable(mut st)
			fence_destroy_fn: unsafe { nil }
		}
		if _ := bad_vt.validate(desc) {
			assert false
		} else {
			assert_err_code(err, err_invalid_policy)
		}
	}
}
