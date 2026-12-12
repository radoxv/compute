module main

import base.context as bctx
import base.errors
import base.resources
import compute
import tensor

fn run() ! {
	// 1. Real host CPU discovery and Roofline CPU-vs-GPU selection.
	desc := compute.host_cpu_descriptor()
	assert desc.is_valid() && desc.device().is_cpu()
	gpu_desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 }, compute.cap_f64 | compute.cap_matmul,
		0, 1 << 30, 64)!
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	gpu_prof := compute.new_cost_profile(gpu_desc, 2000.0, 500.0, 16.0, 10000, 15000,
		.estimated)!
	mut profs := []compute.DeviceCostProfile{cap: 2}
	defer {
		unsafe { profs.free() }
	}
	profs << cpu_prof
	profs << gpu_prof
	small_dec := compute.select_device(profs, compute.WorkloadSpec{
		flops:                 4000
		memory_bytes:          8000
		transfer_in_bytes:     4096
		transfer_out_bytes:    4096
		required_capabilities: compute.cap_f64
		input_device:          tensor.cpu_device()
		output_device:         tensor.cpu_device()
		working_set_bytes:     8192
	}, compute.SelectionOptions{
		policy: .min_total_cost
	})!
	assert small_dec.chosen_device.is_cpu()

	// 2. Budgeted host DeviceContext, explicit transfers, and direct op execution.
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(65536)
			hard: resources.finite_limit(65536)
		}
		max_active_leases: 16
	})!
	defer {
		budget.destroy()
	}
	cfg := compute.DeviceConfig{
		max_buffer_bytes:   32768
		default_alignment:  64
		max_live_buffers:   16
		max_pins_per_fence: 8
		wait_policy:        .yield_only
	}
	mut dev := compute.new_host_cpu_device_with_budget(cfg, mut budget)!
	defer {
		dev.destroy()
	}

	shape := tensor.shape_1d(4)!
	mut src_t := tensor.full[f64](shape, 2.5, .row_major)!
	defer {
		src_t.destroy()
	}
	mut dev_a := compute.copy_tensor_to_device_f64(mut dev, src_t.as_view()!, .row_major)!
	defer {
		dev_a.destroy()
	}
	mut dev_out := dev.allocate_tensor(shape, .f64, .row_major)!
	defer {
		dev_out.destroy()
	}
	ctx := bctx.background()
	mut fence := dev.run_unary_f64(&ctx, .scale, mut dev_out, &dev_a, compute.DirectOpOptions{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		scalar_f64:   4.0
	})!
	defer {
		fence.destroy()
	}
	fence.wait(&ctx)!

	// 3. Fence pinning and DLPack borrow export.
	mut pin_fence := dev.new_pending_fence()!
	defer {
		pin_fence.destroy()
	}
	pin_fence.pin_buffer(mut dev_out)!
	assert dev_out.is_pinned()
	pin_fence.signal()!
	assert !dev_out.is_pinned()

	mut cap := compute.export_buffer_dlpack_f64(&dev_out)!
	defer {
		cap.destroy()
	}
	assert (cap.flags() & tensor.dlpack_flag_bitmask_read_only) != 0

	mut host_out := compute.copy_tensor_to_host_f64(&dev_out, .row_major)!
	defer {
		host_out.destroy()
	}
	assert host_out.at_1d(0)! == 10.0
	println('compute basic example ok')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('compute basic example failed')
		exit(1)
	}
}
