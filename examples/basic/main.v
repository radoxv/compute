module main

import base.context as bctx
import base.errors
import compute
import tensor

fn run() ! {
	desc := compute.host_cpu_descriptor()
	assert desc.is_valid() && desc.device().is_cpu()
	cfg := compute.DeviceConfig{
		max_buffer_bytes:   1024 * 1024
		default_alignment:  64
		max_live_buffers:   16
		max_pins_per_fence: 8
		wait_policy:        .yield_only
	}
	mut dev := compute.new_host_cpu_device(cfg)!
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
