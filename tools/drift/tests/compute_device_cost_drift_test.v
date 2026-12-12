module main

import base.errors
import compute
import drift_v
import kernels.cpu
import math
import tensor
import x.json2

fn decode_f64_arr(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	mut ok := false
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	ok = true
	return out
}

fn fmt_dev(d tensor.Device) string {
	return match d.kind {
		.cpu { 'cpu:${d.id}' }
		.cuda { 'cuda:${d.id}' }
		.vulkan { 'vulkan:${d.id}' }
		else { 'other:${d.id}' }
	}
}

fn run_device_cost_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut text_out := ''
	mut observed_writes := []string{}
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
		}
	}

	match op {
		'host_discovery' {
			desc := compute.host_cpu_descriptor()
			devs := compute.devices()
			defer {
				unsafe { devs.free() }
			}
			int_out = i64(devs.len)
			is_cpu := desc.device().is_cpu()
			host_ver := desc.is_host_verified()
			caps_core := desc.supports(compute.cap_f64 | compute.cap_matmul | compute.cap_elementwise | compute.cap_reduction | compute.cap_dlpack_interop | compute.cap_unified_memory)
			isa_match := desc.isa_mask() == cpu.features().bits()
			bool_out = is_cpu && host_ver && caps_core && isa_match
			text_out = 'cpu=${is_cpu}|host_verified=${host_ver}|caps_core=${caps_core}|isa_match=${isa_match}'
		}
		'registry_basic' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut reg := compute.new_device_registry(lim)!
			defer {
				reg.destroy()
			}
			cpu_desc := compute.host_cpu_descriptor()
			cuda_dev := tensor.Device{
				kind: .cuda
				id:   0
			}
			cuda_desc := compute.new_device_descriptor(cuda_dev, compute.cap_f64 | compute.cap_matmul,
				0, 1024 * 1024, 64)!
			reg.register(cpu_desc)!
			reg.register(cuda_desc)!
			int_out = i64(reg.len())
			found_cuda := reg.find(cuda_dev) != none
			missing_vk := reg.find(tensor.Device{ kind: .vulkan, id: 0 }) == none
			mut oob_code := ''
			if _ := reg.at(lim) {
			} else {
				oob_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'found_cuda=${found_cuda}|missing_vk=${missing_vk}|oob=${oob_code}'
			unsafe { oob_code.free() }
		}
		'registry_errors' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut reg := compute.new_device_registry(lim)!
			defer {
				reg.destroy()
			}
			cpu_desc := compute.host_cpu_descriptor()
			cuda_desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f64, 0, 4096, 64)!
			reg.register(cpu_desc)!
			reg.register(cuda_desc)!
			mut dup_code := ''
			if _ := reg.register(cuda_desc) {
			} else {
				dup_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut zero_code := ''
			mut zero_reg := compute.DeviceRegistry{}
			if _ := zero_reg.register(cpu_desc) {
			} else {
				zero_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bad_cap_code := ''
			if _ := compute.new_device_descriptor(tensor.Device{ kind: .vulkan, id: 0 },
				compute.cap_f64, 0, 0, 64)
			{
			} else {
				bad_cap_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			vk_desc := compute.new_device_descriptor(tensor.Device{ kind: .vulkan, id: 0 },
				compute.cap_f64, 0, 4096, 64)!
			if _ := reg.register(vk_desc) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(reg.len())
			text_out = 'dup=${dup_code}|zero=${zero_code}|bad_cap=${bad_cap_code}'
			unsafe {
				dup_code.free()
				zero_code.free()
				bad_cap_code.free()
			}
		}
		'cost_profile_invalid' {
			cpu_desc := compute.host_cpu_descriptor()
			mut unavail_code := ''
			if _ := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .unavailable) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				unavail_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut zg_code := ''
			if _ := compute.new_cost_profile(cpu_desc, 0.0, 40.0, 40.0, 200, 0, .estimated) {
			} else {
				zg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nan_code := ''
			if _ := compute.new_cost_profile(cpu_desc, 20.0, math.nan(), 40.0, 200, 0,
				.estimated)
			{
			} else {
				nan_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'unavail=${unavail_code}|zero_gflops=${zg_code}|nan_bw=${nan_code}'
			unsafe {
				unavail_code.free()
				zg_code.free()
				nan_code.free()
			}
		}
		'roofline_bounds' {
			s1 := decode_f64_arr(ctx.when_any(case_id, 'samples')!)!
			s2 := decode_f64_arr(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					s1.free()
					s2.free()
				}
			}
			cuda_dev := tensor.Device{
				kind: .cuda
				id:   0
			}
			cuda_desc := compute.new_device_descriptor(cuda_dev, compute.cap_f64 | compute.cap_matmul,
				0, 1 << 30, 64)!
			prof := compute.new_cost_profile(cuda_desc, s1[0], s1[1], s1[2], u64(s1[3]),
				u64(s1[4]), .estimated)!
			cb_w := compute.WorkloadSpec{
				flops:                 u64(s2[0])
				memory_bytes:          u64(s2[1])
				transfer_in_bytes:     0
				transfer_out_bytes:    0
				required_capabilities: compute.cap_f64
				input_device:          cuda_dev
				output_device:         cuda_dev
				working_set_bytes:     1024
			}
			mb_w := compute.WorkloadSpec{
				flops:                 u64(s2[2])
				memory_bytes:          u64(s2[3])
				transfer_in_bytes:     u64(s2[4])
				transfer_out_bytes:    u64(s2[5])
				required_capabilities: compute.cap_f64
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     1024
			}
			cb_est := compute.estimate_cost(prof, cb_w)!
			mb_est := compute.estimate_cost(prof, mb_w)!
			int_out = i64(cb_est.total_time_ns)
			int_sec = i64(mb_est.total_time_ns)
			ridge_i := i64(cb_est.ridge_point)
			prov_str := if cb_est.total_cost.kind() == .estimated { 'estimated' } else { 'other' }
			text_out = 'cb_mem=${cb_est.is_memory_bound}|mb_mem=${mb_est.is_memory_bound}|ridge=${ridge_i}|prov=${prov_str}'
		}
		'roofline_unified' {
			ti := u64(ctx.when_int(case_id, 'int_input')!)
			to := u64(ctx.when_int(case_id, 'int_arg')!)
			cpu_desc := compute.host_cpu_descriptor()
			prof := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 9999, .estimated)!
			w := compute.WorkloadSpec{
				flops:                 2000
				memory_bytes:          4000
				transfer_in_bytes:     ti
				transfer_out_bytes:    to
				required_capabilities: compute.cap_f64
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     4096
			}
			est := compute.estimate_cost(prof, w)!
			int_out = i64(est.transfer_in_ns)
			int_sec = i64(est.transfer_out_ns)
			bool_out = prof.is_unified_memory()
		}
		'select_small_host' {
			s := decode_f64_arr(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { s.free() }
			}
			cpu_desc := compute.host_cpu_descriptor()
			gpu_desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f64 | compute.cap_matmul, 0, 1 << 30, 64)!
			cpu_p := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
			gpu_p := compute.new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000,
				15000, .estimated)!
			mut profs := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { profs.free() }
			}
			profs << cpu_p
			profs << gpu_p
			w := compute.WorkloadSpec{
				flops:                 u64(s[0])
				memory_bytes:          u64(s[1])
				transfer_in_bytes:     u64(s[2])
				transfer_out_bytes:    u64(s[3])
				required_capabilities: compute.cap_f64
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     u64(s[4])
			}
			dec := compute.select_device(profs, w, compute.SelectionOptions{
				policy: .min_total_cost
			})!
			int_out = i64(dec.chosen_index)
			int_sec = i64(dec.estimate.total_time_ns)
			chosen_s := fmt_dev(dec.chosen_device)
			defer {
				unsafe { chosen_s.free() }
			}
			text_out = 'chosen=${chosen_s}|eligible=${dec.eligible_count}'
		}
		'select_large_compute' {
			s := decode_f64_arr(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { s.free() }
			}
			cpu_desc := compute.host_cpu_descriptor()
			gpu_desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f64 | compute.cap_matmul, 0, 1 << 30, 64)!
			cpu_p := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
			gpu_p := compute.new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000,
				15000, .estimated)!
			mut profs := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { profs.free() }
			}
			profs << cpu_p
			profs << gpu_p
			w := compute.WorkloadSpec{
				flops:                 u64(s[0])
				memory_bytes:          u64(s[1])
				transfer_in_bytes:     u64(s[2])
				transfer_out_bytes:    u64(s[3])
				required_capabilities: compute.cap_f64 | compute.cap_matmul
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     u64(s[4])
			}
			dec := compute.select_device(profs, w, compute.SelectionOptions{
				policy: .min_total_cost
			})!
			int_out = i64(dec.chosen_index)
			int_sec = i64(dec.estimate.total_time_ns)
			chosen_s := fmt_dev(dec.chosen_device)
			defer {
				unsafe { chosen_s.free() }
			}
			text_out = 'chosen=${chosen_s}|eligible=${dec.eligible_count}'
		}
		'select_exclusions' {
			cpu_desc := compute.host_cpu_descriptor()
			gpu_no_f64 := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f32 | compute.cap_matmul, 0, 1 << 30, 64)!
			gpu_small_mem := compute.new_device_descriptor(tensor.Device{ kind: .vulkan, id: 0 },
				compute.cap_f64 | compute.cap_matmul, 0, 512, 64)!
			cpu_p := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
			gpu1_p := compute.new_cost_profile(gpu_no_f64, 2000.0, 500.0, 16.0, 100,
				0, .estimated)!
			gpu2_p := compute.new_cost_profile(gpu_small_mem, 2000.0, 500.0, 16.0, 100,
				0, .estimated)!

			mut c_cap := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { c_cap.free() }
			}
			c_cap << cpu_p
			c_cap << gpu1_p
			w_cap := compute.WorkloadSpec{
				flops:                 1000000
				memory_bytes:          1024
				required_capabilities: compute.cap_f64 | compute.cap_matmul
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     256
			}
			d_cap := compute.select_device(c_cap, w_cap, compute.SelectionOptions{
				policy: .min_total_cost
			})!
			cap_fb := d_cap.chosen_device.is_cpu() && d_cap.excluded_cap_count == 1

			mut c_mem := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { c_mem.free() }
			}
			c_mem << cpu_p
			c_mem << gpu2_p
			w_mem := compute.WorkloadSpec{
				flops:                 1000000
				memory_bytes:          1024
				required_capabilities: compute.cap_f64 | compute.cap_matmul
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     4096
			}
			d_mem := compute.select_device(c_mem, w_mem, compute.SelectionOptions{
				policy: .min_total_cost
			})!
			mem_fb := d_mem.chosen_device.is_cpu() && d_mem.excluded_mem_count == 1

			mut c_none := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { c_none.free() }
			}
			c_none << gpu1_p
			c_none << gpu2_p
			mut none_code := ''
			if _ := compute.select_device(c_none, w_mem, compute.SelectionOptions{
				policy: .min_total_cost
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				none_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'cap_fallback_cpu=${cap_fb}|mem_fallback_cpu=${mem_fb}|none_eligible=${none_code}'
			unsafe { none_code.free() }
		}
		'select_policies' {
			cpu_desc := compute.host_cpu_descriptor()
			cuda_dev := tensor.Device{
				kind: .cuda
				id:   0
			}
			gpu_desc := compute.new_device_descriptor(cuda_dev, compute.cap_f64 | compute.cap_matmul,
				0, 1 << 30, 64)!
			cpu_p := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
			gpu_p := compute.new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000,
				15000, .estimated)!
			mut profs := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { profs.free() }
			}
			profs << cpu_p
			profs << gpu_p
			w := compute.WorkloadSpec{
				flops:                 100000000
				memory_bytes:          1024
				transfer_in_bytes:     10000000
				transfer_out_bytes:    10000000
				required_capabilities: compute.cap_f64
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     1024
			}
			d_ph := compute.select_device(profs, w, compute.SelectionOptions{
				policy: .prefer_host
			})!
			d_mc := compute.select_device(profs, w, compute.SelectionOptions{
				policy: .min_compute_cost
			})!
			d_sc := compute.select_device(profs, w, compute.SelectionOptions{
				policy:        .strict_device
				target_device: cuda_dev
			})!
			mut miss_code := ''
			if _ := compute.select_device(profs, w, compute.SelectionOptions{
				policy:        .strict_device
				target_device: tensor.Device{
					kind: .vulkan
					id:   0
				}
			})
			{
			} else {
				miss_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s_ph := fmt_dev(d_ph.chosen_device)
			s_mc := fmt_dev(d_mc.chosen_device)
			s_sc := fmt_dev(d_sc.chosen_device)
			text_out = 'prefer_host=${s_ph}|min_compute=${s_mc}|strict_cuda=${s_sc}|strict_missing=${miss_code}'
			unsafe {
				s_ph.free()
				s_mc.free()
				s_sc.free()
				miss_code.free()
			}
		}
		'select_invalid' {
			cpu_desc := compute.host_cpu_descriptor()
			cpu_p := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
			mut one := []compute.DeviceCostProfile{cap: 1}
			defer {
				unsafe { one.free() }
			}
			one << cpu_p
			w := compute.WorkloadSpec{
				flops:                 100
				memory_bytes:          100
				required_capabilities: compute.cap_f64
				input_device:          tensor.cpu_device()
				output_device:         tensor.cpu_device()
				working_set_bytes:     64
			}
			mut unset_code := ''
			if _ := compute.select_device(one, w, compute.SelectionOptions{}) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				unset_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			empty_profs := []compute.DeviceCostProfile{}
			mut empty_code := ''
			if _ := compute.select_device(empty_profs, w, compute.SelectionOptions{
				policy: .min_total_cost
			})
			{
			} else {
				empty_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut dup_profs := []compute.DeviceCostProfile{cap: 2}
			defer {
				unsafe { dup_profs.free() }
			}
			dup_profs << cpu_p
			dup_profs << cpu_p
			mut dup_code := ''
			if _ := compute.select_device(dup_profs, w, compute.SelectionOptions{
				policy: .min_total_cost
			})
			{
			} else {
				dup_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut snt_code := ''
			if _ := compute.select_device(one, w, compute.SelectionOptions{
				policy: .strict_device
			})
			{
			} else {
				snt_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'unset=${unset_code}|empty=${empty_code}|dup=${dup_code}|strict_no_target=${snt_code}'
			unsafe {
				unset_code.free()
				empty_code.free()
				dup_code.free()
				snt_code.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
			if err_code.len > 0 {
				err_code.free()
			}
			if text_out.len > 0 {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_compute_device_cost_contract() ! {
	cases := [
		'host-cpu-discovery-real-capabilities',
		'registry-register-find-and-bounds',
		'registry-duplicate-full-and-zero-rejected',
		'cost-profile-invalid-provenance-and-rates',
		'roofline-compute-bound-vs-memory-bound',
		'roofline-unified-memory-zero-transfer',
		'select-small-host-workload-chooses-cpu-not-gpu',
		'select-large-compute-workload-chooses-gpu',
		'select-capability-and-memory-exclusion',
		'select-prefer-host-min-compute-and-strict-device',
		'select-unset-policy-and-duplicate-devices-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'compute-device-cost'
		test:     'tools.drift.tests.compute_device_cost_drift_test#test_compute_device_cost_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_device_cost_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
