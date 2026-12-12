module compute

import base.errors
import kernels.cpu
import math
import tensor

// Independent fixed-seed LCG PRNG for deterministic law tests.
struct LawRng {
mut:
	state u64
}

fn (mut r LawRng) next_u64() u64 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	return r.state
}

fn (mut r LawRng) next_range(lo u64, hi u64) u64 {
	span := hi - lo + 1
	return lo + (r.next_u64() % span)
}

// Independent reference oracle for Roofline ceil division.
fn ref_ceil_div(n u64, rate f64) !u64 {
	if n == 0 {
		return 0
	}
	if rate == 1.0 {
		return n
	}
	q := math.ceil(f64(n) / rate)
	if !math.is_finite(q) || q < 0.0 || q >= 18446744073709551616.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow')
	}
	return u64(q)
}

fn test_law_honest_host_discovery() {
	d := host_cpu_descriptor()
	assert d.is_valid()
	assert d.is_host_verified()
	assert d.device().is_cpu()
	assert d.isa_mask() == cpu.features().bits()
	devs := devices()
	defer {
		unsafe { devs.free() }
	}
	assert devs.len == 1
	for item in devs {
		assert item.device().is_cpu()
		assert item.is_host_verified()
	}
}

fn test_law_roofline_bound_soundness_and_53bit_precision() {
	desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_matmul,
		0, 1 << 30, 64) or { panic('desc') }
	// 2^53 + 1 with rate == 1.0 must preserve exact integer without f64 53-bit loss.
	p1 := new_cost_profile(desc, 1.0, 1.0, 1.0, 0, 0, .estimated) or { panic('p1') }
	val_53 := (u64(1) << 53) + 1
	w53 := WorkloadSpec{
		flops:                 val_53
		memory_bytes:          val_53
		transfer_in_bytes:     0
		transfer_out_bytes:    0
		required_capabilities: cap_f64
		input_device:          tensor.Device{
			kind: .cuda
			id:   0
		}
		output_device:         tensor.Device{
			kind: .cuda
			id:   0
		}
		working_set_bytes:     64
	}
	e53 := estimate_cost(p1, w53) or { panic('e53') }
	assert e53.compute_time_ns == val_53
	assert e53.memory_time_ns == val_53
	assert e53.total_time_ns == val_53

	// Document IEEE f64 behavior at rate == 2.0: f64(2^53 + 1) rounds to 2^53, so ceil(f64(2^53+1)/2.0) == 2^52.
	p2 := new_cost_profile(desc, 2.0, 2.0, 1.0, 0, 0, .estimated) or { panic('p2') }
	e53_r2 := estimate_cost(p2, w53) or { panic('e53_r2') }
	assert e53_r2.compute_time_ns == (u64(1) << 52)
	assert e53_r2.memory_time_ns == (u64(1) << 52)

	// Overflow check when rate < 1.0 pushes result >= 2^64.
	p_slow := new_cost_profile(desc, 0.25, 1.0, 1.0, 0, 0, .estimated) or { panic('p_slow') }
	w_ovf := WorkloadSpec{
		flops:                 u64(1) << 63
		memory_bytes:          64
		required_capabilities: cap_f64
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     64
	}
	if _ := estimate_cost(p_slow, w_ovf) {
		assert false
	} else {
		code := errors.code_of(err)
		errors.destroy_error(err)
		assert code == err_overflow
	}

	// Fractional ceiling trials with fixed-seed PRNG.
	mut rng := LawRng{
		state: 0x5eed1234
	}
	p_frac := new_cost_profile(desc, 3.0, 7.0, 5.0, 11, 13, .measured) or { panic('p_frac') }
	for _ in 0 .. 50 {
		fl := rng.next_range(0, 100000)
		mb := rng.next_range(0, 100000)
		ti := rng.next_range(0, 10000)
		to := rng.next_range(0, 10000)
		w := WorkloadSpec{
			flops:                 fl
			memory_bytes:          mb
			transfer_in_bytes:     ti
			transfer_out_bytes:    to
			required_capabilities: cap_f64
			input_device:          tensor.cpu_device()
			output_device:         tensor.cpu_device()
			working_set_bytes:     1024
		}
		est := estimate_cost(p_frac, w) or { panic('est') }
		rc := ref_ceil_div(fl, 3.0) or { panic('rc') }
		rm := ref_ceil_div(mb, 7.0) or { panic('rm') }
		re := if rc >= rm { rc } else { rm }
		r_in := if ti == 0 { u64(0) } else { 13 + (ref_ceil_div(ti, 5.0) or { panic('ri') }) }
		r_out := if to == 0 { u64(0) } else { 13 + (ref_ceil_div(to, 5.0) or { panic('ro') }) }
		assert est.compute_time_ns == rc
		assert est.memory_time_ns == rm
		assert est.roofline_exec_ns == re
		assert est.transfer_in_ns == r_in
		assert est.transfer_out_ns == r_out
		assert est.total_time_ns == 11 + re + r_in + r_out
		assert est.is_memory_bound == (rm >= rc)
	}
}

fn test_law_unified_memory_and_monotonic_selection() {
	cpu_desc := host_cpu_descriptor()
	gpu_desc := new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, cap_f64 | cap_matmul | cap_elementwise,
		0, 1 << 30, 64) or { panic('gpu') }
	cpu_p := new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 9999, .estimated) or {
		panic('cpu_p')
	}
	gpu_p := new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000, 15000, .estimated) or {
		panic('gpu_p')
	}
	mut profs := []DeviceCostProfile{cap: 2}
	defer {
		unsafe { profs.free() }
	}
	profs << cpu_p
	profs << gpu_p

	// Unified memory zeroes transfer_in/out even with large transfer_overhead_ns.
	w_small := WorkloadSpec{
		flops:                 2000
		memory_bytes:          4000
		transfer_in_bytes:     4096
		transfer_out_bytes:    4096
		required_capabilities: cap_f64
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     4096
	}
	cpu_est := estimate_cost(cpu_p, w_small) or { panic('cpu_est') }
	assert cpu_est.transfer_in_ns == 0 && cpu_est.transfer_out_ns == 0

	// Monotonicity: increasing flops/bytes never decreases total_time_ns.
	w_bigger := WorkloadSpec{
		flops:                 200000
		memory_bytes:          400000
		transfer_in_bytes:     8192
		transfer_out_bytes:    8192
		required_capabilities: cap_f64
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     4096
	}
	gpu_small := estimate_cost(gpu_p, w_small) or { panic('gs') }
	gpu_big := estimate_cost(gpu_p, w_bigger) or { panic('gb') }
	assert gpu_big.total_time_ns >= gpu_small.total_time_ns

	// Small host workload selects CPU; heavy compute selects GPU.
	d_small := select_device(profs, w_small, SelectionOptions{ policy: .min_total_cost }) or {
		panic('ds')
	}
	assert d_small.chosen_device.is_cpu()
	w_heavy := WorkloadSpec{
		flops:                 1000000000
		memory_bytes:          8000000
		transfer_in_bytes:     4000000
		transfer_out_bytes:    4000000
		required_capabilities: cap_f64 | cap_matmul
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     8000000
	}
	d_heavy := select_device(profs, w_heavy, SelectionOptions{ policy: .min_total_cost }) or {
		panic('dh')
	}
	assert d_heavy.chosen_device.equals(gpu_desc.device())
}

fn test_law_transfer_roundtrip_bit_exact() {
	cfg := DeviceConfig{
		max_buffer_bytes:   1024 * 1024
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
	s := tensor.shape_2d(2, 3) or { panic('shape') }
	mut vals := []f64{cap: 6}
	vals << -0.0
	vals << 1.25
	vals << -3.5
	vals << 42.0
	vals << 1e-12
	vals << 999.75
	defer {
		unsafe { vals.free() }
	}
	mut t := tensor.from_slice[f64](vals, s, .row_major) or { panic('t') }
	defer {
		t.destroy()
	}
	mut ba := copy_tensor_to_device_f64(mut dev_a, t.as_view() or { panic('tv') }, .row_major) or {
		panic('ba')
	}
	defer {
		ba.destroy()
	}
	mut bb := dev_b.allocate_tensor(s, .f64, .row_major) or { panic('bb') }
	defer {
		bb.destroy()
	}
	rec := copy_between_devices(mut dev_b, mut bb, &dev_a, &ba) or { panic('d2d') }
	assert rec.direction == .device_to_device
	assert rec.bytes_transferred == u64(6 * 8)

	mut rt := copy_tensor_to_host_f64(&bb, .row_major) or { panic('rt') }
	defer {
		rt.destroy()
	}
	for r := i64(0); r < 2; r++ {
		for c := i64(0); c < 3; c++ {
			assert (rt.at_2d(r, c) or { 0.0 }) == vals[int(r * 3 + c)]
		}
	}
}
