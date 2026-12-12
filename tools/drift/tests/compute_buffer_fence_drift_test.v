module main

import base.context as bctx
import base.errors
import base.resources
import compute
import drift_v
import math
import sync
import tensor
import x.json2

struct DriftFakeState {
mut:
	mtx                  &sync.Mutex = unsafe { nil }
	free_count           int
	fail_launch          bool
	async_mode           bool
	poll_ticks_to_signal int
	saw_fence_destroy    bool
	quiesced_before_free bool
}

struct DriftFakeFence {
mut:
	ticks int
}

fn dfake_alloc(_ voidptr, sz u64, al u64, out &compute.BackendBufferHandle) i32 {
	ptr := unsafe { vcalloc(int(sz)) }
	if ptr == unsafe { nil } {
		return -1
	}
	unsafe {
		*out = compute.BackendBufferHandle{
			raw:         ptr
			size_bytes:  sz
			align_bytes: al
			device_type: tensor.dl_device_cuda
			device_id:   0
		}
	}
	return 0
}

fn dfake_free(ud voidptr, h compute.BackendBufferHandle) {
	mut st := unsafe { &DriftFakeState(ud) }
	st.mtx.lock()
	st.free_count++
	if st.saw_fence_destroy {
		st.quiesced_before_free = true
	}
	st.mtx.unlock()
	if h.raw != unsafe { nil } {
		unsafe { free(h.raw) }
	}
}

fn dfake_transfer(_ voidptr, req &compute.BackendTransferReq) i32 {
	if req == unsafe { nil } || req.src == unsafe { nil } || req.dst == unsafe { nil } {
		return -1
	}
	if req.size_bytes > 0 {
		unsafe { vmemcpy(req.dst, req.src, int(req.size_bytes)) }
	}
	return 0
}

fn dfake_launch(ud voidptr, req &compute.BackendLaunchReq, out_fence &voidptr) i32 {
	mut st := unsafe { &DriftFakeState(ud) }
	st.mtx.lock()
	fl := st.fail_launch
	am := st.async_mode
	st.mtx.unlock()
	if fl {
		return -9
	}
	in0 := unsafe { req.inputs[0] }
	out0 := unsafe { req.outputs[0] }
	n := if in0.ndim > 0 && in0.shape != unsafe { nil } { int(unsafe { in0.shape[0] }) } else { 1 }
	if req.op_code == compute.backend_op_scale {
		sp := unsafe { &f64(in0.data) }
		dp := unsafe { &f64(out0.data) }
		for i := 0; i < n; i++ {
			unsafe {
				dp[i] = sp[i] * req.scalar_f64
			}
		}
	}
	if am {
		ff := unsafe { &DriftFakeFence(vcalloc(int(sizeof(DriftFakeFence)))) }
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

fn dfake_poll(ud voidptr, fh voidptr, out_state &u32, out_err &i32) i32 {
	st := unsafe { &DriftFakeState(ud) }
	mut ff := unsafe { &DriftFakeFence(fh) }
	st.mtx.lock()
	target := st.poll_ticks_to_signal
	st.mtx.unlock()
	ff.ticks++
	if ff.ticks >= target {
		unsafe {
			*out_state = compute.backend_fence_signaled
			*out_err = 0
		}
	} else {
		unsafe {
			*out_state = compute.backend_fence_pending
			*out_err = 0
		}
	}
	return 0
}

fn dfake_fence_destroy(ud voidptr, fh voidptr) {
	mut st := unsafe { &DriftFakeState(ud) }
	st.mtx.lock()
	st.saw_fence_destroy = true
	st.mtx.unlock()
	if fh != unsafe { nil } {
		unsafe { free(fh) }
	}
}

fn dfake_vtable(mut st DriftFakeState) compute.BackendVTable {
	return compute.BackendVTable{
		abi_version:      compute.BackendAbiVersion{
			major: compute.backend_abi_major
			minor: compute.backend_abi_minor
		}
		user_data:        voidptr(&st)
		alloc_fn:         dfake_alloc
		free_fn:          dfake_free
		transfer_fn:      dfake_transfer
		launch_fn:        dfake_launch
		fence_poll_fn:    dfake_poll
		fence_destroy_fn: dfake_fence_destroy
	}
}

fn decode_f64_bf(any_val json2.Any) ![]f64 {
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

fn fmt_f64_bf(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		if v == math.trunc(v) && math.abs(v) < 9e15 {
			parts << '${i64(v)}'
		} else {
			parts << '${v}'
		}
	}
	return parts.join(',')
}

fn run_buffer_fence_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut text_out := ''
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut dev_before := 'empty'
	mut dev_after := 'empty'
	mut budget_before := '0'
	mut budget_after := '0'
	mut out_before := 'empty'
	mut out_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if dev_before != 'empty' {
				dev_before.free()
			}
			if dev_after != 'empty' {
				dev_after.free()
			}
			if budget_before != '0' {
				budget_before.free()
			}
			if budget_after != '0' {
				budget_after.free()
			}
			if out_before != 'empty' {
				out_before.free()
			}
			if out_after != 'empty' {
				out_after.free()
			}
		}
	}

	match op {
		'device_config_invalid' {
			mut zc := ''
			if _ := (compute.DeviceConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				zc = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bac := ''
			if _ := (compute.DeviceConfig{
				max_buffer_bytes:   1024
				default_alignment:  12
				max_live_buffers:   4
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}).validate()
			{
			} else {
				bac = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut szc := ''
			if _ := (compute.DeviceConfig{
				max_buffer_bytes:   1024
				default_alignment:  64
				max_live_buffers:   4
				max_pins_per_fence: 4
				wait_policy:        .sleep_ns
				poll_interval_ns:   0
			}).validate()
			{
			} else {
				szc = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut ync := ''
			if _ := (compute.DeviceConfig{
				max_buffer_bytes:   1024
				default_alignment:  64
				max_live_buffers:   4
				max_pins_per_fence: 4
				wait_policy:        .yield_only
				poll_interval_ns:   10
			}).validate()
			{
			} else {
				ync = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'zero=${zc}|bad_align=${bac}|sleep_zero=${szc}|yield_nonzero=${ync}'
			unsafe {
				zc.free()
				bac.free()
				szc.free()
				ync.free()
			}
		}
		'host_alloc_limits' {
			check_frame_needed = true
			observed_writes = ['device']
			lim := u64(ctx.when_int(case_id, 'int_limit')!)
			al := u64(ctx.when_int(case_id, 'int_arg')!)
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   lim
				default_alignment:  64
				max_live_buffers:   2
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			dev_before = '${dev.live_buffers()}'
			mut b1 := dev.allocate_aligned(64, al)!
			aligned128 := b1.alignment() == al
			mut b2 := dev.allocate(64)!
			mut tb := ''
			if _ := dev.allocate(lim + 1) {
			} else {
				tb = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut tm := ''
			if _ := dev.allocate(64) {
			} else {
				tm = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			b1.release()!
			b2.release()!
			final_b := dev.allocated_bytes()
			int_out = i64(final_b)
			dev_after = '${dev.live_buffers()}'
			text_out = 'aligned128=${aligned128}|too_big=${tb}|too_many=${tm}|final_bytes=${final_b}'
			unsafe {
				tb.free()
				tm.free()
			}
		}
		'host_budget_hierarchy' {
			check_frame_needed = true
			observed_writes = ['device', 'budget']
			hard_lim := u64(ctx.when_int(case_id, 'int_limit')!)
			pay := u64(ctx.when_int(case_id, 'int_input')!)
			al := u64(ctx.when_int(case_id, 'int_arg')!)
			mut parent := resources.new_budget(resources.BudgetOptions{
				limits:            resources.Limits{
					soft: resources.finite_limit(hard_lim)
					hard: resources.finite_limit(hard_lim)
				}
				max_active_leases: 8
			})!
			mut parent_closed := false
			defer {
				if !parent_closed {
					parent.destroy()
				}
			}
			budget_before = '${parent.used()}'
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  al
				max_live_buffers:   4
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device_with_budget(cfg, mut parent)!
			defer {
				dev.destroy()
			}
			dev_before = '${dev.live_buffers()}'
			mut b1 := dev.allocate(pay)!
			charged := parent.used()
			int_out = i64(charged)
			if _ := dev.allocate(pay) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			b1.release()!
			rel_live := dev.live_buffers()
			budget_after = '${parent.used()}'
			parent.close()
			parent.destroy()
			parent_closed = true
			mut pclose := ''
			if _ := dev.allocate(pay) {
			} else {
				pclose = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			dev_after = '${dev.live_buffers()}'
			text_out = 'payload=${pay}|charged=${charged}|post_parent_close_err=${pclose}|released_live=${rel_live}'
			unsafe { pclose.free() }
		}
		'explicit_h2d_d2h' {
			check_frame_needed = true
			observed_writes = ['device', 'out']
			samples := decode_f64_bf(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			dev_before = '0'
			mut raw_in := []u8{len: 8, init: u8(index + 1)}
			mut raw_out := []u8{len: 8, init: u8(0)}
			defer {
				unsafe {
					raw_in.free()
					raw_out.free()
				}
			}
			mut rb := dev.allocate(8)!
			defer {
				rb.destroy()
			}
			compute.copy_bytes_to_device(mut rb, raw_in)!
			compute.copy_bytes_to_host(mut raw_out, &rb)!
			mut bytes_eq := true
			for i := 0; i < 8; i++ {
				if raw_in[i] != raw_out[i] {
					bytes_eq = false
				}
			}
			mut bad_bytes := []u8{len: 4}
			defer {
				unsafe { bad_bytes.free() }
			}
			mut bad_len_c := ''
			if _ := compute.copy_bytes_to_device(mut rb, bad_bytes) {
			} else {
				bad_len_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut rb_chk := []u8{len: 8}
			defer {
				unsafe { rb_chk.free() }
			}
			compute.copy_bytes_to_host(mut rb_chk, &rb)!
			mut atomic_ok := true
			for i := 0; i < 8; i++ {
				if rb_chk[i] != raw_in[i] {
					atomic_ok = false
				}
			}

			s := tensor.shape_1d(samples.len)!
			mut ht := tensor.from_slice[f64](samples, s, .row_major)!
			defer {
				ht.destroy()
			}
			mut tb := compute.copy_tensor_to_device_f64(mut dev, ht.as_view()!, .row_major)!
			defer {
				tb.destroy()
			}
			mut rt := compute.copy_tensor_to_host_f64(&tb, .row_major)!
			defer {
				rt.destroy()
			}
			mut rt_vals := []f64{cap: samples.len}
			defer {
				unsafe { rt_vals.free() }
			}
			for i := 0; i < samples.len; i++ {
				rt_vals << rt.at_1d(i64(i))!
			}
			t_str := fmt_f64_bf(rt_vals)
			out_before = '0,0,0,0'
			out_after = t_str.clone()
			dev_after = '${dev.live_buffers()}'
			text_out = 'bytes_eq=${bytes_eq}|tensor=${t_str}|bad_len=${bad_len_c}|atomic=${atomic_ok}'
			unsafe {
				t_str.free()
				bad_len_c.free()
			}
		}
		'explicit_d2d' {
			check_frame_needed = true
			observed_writes = ['device', 'out']
			samples := decode_f64_bf(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev_a := compute.new_host_cpu_device(cfg)!
			defer {
				dev_a.destroy()
			}
			mut dev_b := compute.new_host_cpu_device(cfg)!
			defer {
				dev_b.destroy()
			}
			s := tensor.shape_1d(samples.len)!
			mut ht := tensor.from_slice[f64](samples, s, .row_major)!
			defer {
				ht.destroy()
			}
			mut ba := compute.copy_tensor_to_device_f64(mut dev_a, ht.as_view()!, .row_major)!
			defer {
				ba.destroy()
			}
			mut bb := dev_b.allocate_tensor(s, .f64, .row_major)!
			defer {
				bb.destroy()
			}
			dev_before = '1'
			out_before = '0,0,0,0'
			rec := compute.copy_between_devices(mut dev_b, mut bb, &dev_a, &ba)!
			int_out = i64(rec.bytes_transferred)
			mut rt := compute.copy_tensor_to_host_f64(&bb, .row_major)!
			defer {
				rt.destroy()
			}
			mut rt_vals := []f64{cap: samples.len}
			defer {
				unsafe { rt_vals.free() }
			}
			for i := 0; i < samples.len; i++ {
				rt_vals << rt.at_1d(i64(i))!
			}
			v_str := fmt_f64_bf(rt_vals)
			out_after = v_str.clone()
			dev_after = '2'
			dir_s := if rec.direction == .device_to_device { 'device_to_device' } else { 'other' }
			text_out = 'vals=${v_str}|dir=${dir_s}'
			unsafe { v_str.free() }
		}
		'cross_device_op_rejected' {
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev_a := compute.new_host_cpu_device(cfg)!
			defer {
				dev_a.destroy()
			}
			mut dev_b := compute.new_host_cpu_device(cfg)!
			defer {
				dev_b.destroy()
			}
			s := tensor.shape_1d(4)!
			mut t_ones := tensor.full[f64](s, 1.0, .row_major)!
			defer {
				t_ones.destroy()
			}
			mut t_zeros := tensor.zeros[f64](s, .row_major)!
			defer {
				t_zeros.destroy()
			}
			mut ba := compute.copy_tensor_to_device_f64(mut dev_b, t_ones.as_view()!,
				.row_major)!
			defer {
				ba.destroy()
			}
			mut bout := compute.copy_tensor_to_device_f64(mut dev_a, t_zeros.as_view()!,
				.row_major)!
			defer {
				bout.destroy()
			}
			bg := bctx.background()
			if _ := dev_a.run_unary_f64(&bg, .scale, mut bout, &ba, compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				scalar_f64:   5.0
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut rt := compute.copy_tensor_to_host_f64(&bout, .row_major)!
			defer {
				rt.destroy()
			}
			mut unchanged := true
			for i := 0; i < 4; i++ {
				if rt.at_1d(i64(i))! != 0.0 {
					unchanged = false
				}
			}
			text_out = 'out_unchanged=${unchanged}'
		}
		'fence_pin_lifecycle' {
			check_frame_needed = true
			observed_writes = ['device']
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			s := tensor.shape_1d(2)!
			mut b := dev.allocate_tensor(s, .f64, .row_major)!
			mut b_destroyed := false
			defer {
				if !b_destroyed {
					b.destroy()
				}
			}
			dev_before = '${dev.live_buffers()}'
			mut f := dev.new_pending_fence()!
			defer {
				f.destroy()
			}
			f.pin_buffer(mut b)!
			pin1 := b.is_pinned() && b.pin_count() == 1
			mut rel_e := ''
			if _ := b.release() {
			} else {
				rel_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut raw := []u8{len: 16}
			defer {
				unsafe { raw.free() }
			}
			mut w_e := ''
			if _ := compute.copy_bytes_to_device(mut b, raw) {
			} else {
				w_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut r_e := ''
			if _ := compute.copy_bytes_to_host(mut raw, &b) {
			} else {
				r_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut mv_e := ''
			if _ := compute.device_buffer_mut_view_f64(mut b) {
			} else {
				mv_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			f.signal()!
			after_sig_pin0 := !b.is_pinned() && b.pin_count() == 0
			mut dsig := ''
			if _ := f.signal() {
			} else {
				dsig = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			b.release()!
			b_destroyed = true
			int_out = i64(dev.live_buffers())
			dev_after = '${dev.live_buffers()}'
			text_out = 'pin1=${pin1}|rel_err=${rel_e}|w_err=${w_e}|r_err=${r_e}|mv_err=${mv_e}|after_sig_pin0=${after_sig_pin0}|double_sig=${dsig}|rel_ok=true'
			unsafe {
				rel_e.free()
				w_e.free()
				r_e.free()
				mv_e.free()
				dsig.free()
			}
		}
		'fence_deferred_free' {
			check_frame_needed = true
			observed_writes = ['device']
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			mut b := dev.allocate(64)!
			dev_before = '${dev.live_buffers()}'
			mut f := dev.new_pending_fence()!
			defer {
				f.destroy()
			}
			f.pin_buffer(mut b)!
			b.destroy()
			handle_invalid := !b.is_valid()
			live_during := dev.live_buffers()
			f.signal()!
			live_after := dev.live_buffers()
			int_out = i64(live_after)
			dev_after = '${live_after}'
			text_out = 'handle_invalid=${handle_invalid}|live_during_pin=${live_during}|live_after_signal=${live_after}'
		}
		'fence_wait_outcomes' {
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .sleep_ns
				poll_interval_ns:   100000
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			bg := bctx.background()
			mut fs := dev.new_signaled_fence()!
			defer {
				fs.destroy()
			}
			fs.wait(&bg)!

			mut b := dev.allocate(64)!
			defer {
				b.destroy()
			}
			mut fc := dev.new_pending_fence()!
			defer {
				fc.destroy()
			}
			fc.pin_buffer(mut b)!
			mut bg_mut := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
				max_callbacks: 2
				max_children:  2
			})!
			defer {
				cancel.close()
				cctx.destroy()
			}
			cancel.cancel()
			mut cancel_e := ''
			if _ := fc.wait(&cctx) {
			} else {
				cancel_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			cancel_pin := b.is_pinned()
			fc.signal()!

			mut ft := dev.new_pending_fence()!
			defer {
				ft.destroy()
			}
			ft.pin_buffer(mut b)!
			mut tctx, mut tcancel := bctx.with_timeout(mut bg_mut, 200000, bctx.ContextOptions{
				max_callbacks: 2
				max_children:  2
			})!
			defer {
				tcancel.close()
				tctx.destroy()
			}
			mut timeout_e := ''
			if _ := ft.wait(&tctx) {
			} else {
				timeout_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			timeout_pin := b.is_pinned()
			ft.signal()!

			mut ff := dev.new_pending_fence()!
			defer {
				ff.destroy()
			}
			ff.fail(-7)!
			mut fail_e := ''
			if _ := ff.wait(&bg) {
			} else {
				fail_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			fail_code := ff.error_code()

			uninit_ctx := bctx.Context{}
			mut uninit_e := ''
			if _ := fs.wait(&uninit_ctx) {
			} else {
				uninit_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'sig_ok=true|cancel=${cancel_e}|cancel_pin_kept=${cancel_pin}|timeout=${timeout_e}|timeout_pin_kept=${timeout_pin}|failed=${fail_e}|fail_code=${fail_code}|uninit_ctx=${uninit_e}'
			unsafe {
				cancel_e.free()
				timeout_e.free()
				fail_e.free()
				uninit_e.free()
			}
		}
		'host_direct_op_dlpack' {
			check_frame_needed = true
			observed_writes = ['device', 'out']
			sa := decode_f64_bf(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_bf(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   4096
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .yield_only
			}
			mut dev := compute.new_host_cpu_device(cfg)!
			defer {
				dev.destroy()
			}
			shp := tensor.shape_1d(sa.len)!
			mut ta := tensor.from_slice[f64](sa, shp, .row_major)!
			defer {
				ta.destroy()
			}
			mut tb := tensor.from_slice[f64](sb, shp, .row_major)!
			defer {
				tb.destroy()
			}
			mut da := compute.copy_tensor_to_device_f64(mut dev, ta.as_view()!, .row_major)!
			defer {
				da.destroy()
			}
			mut db := compute.copy_tensor_to_device_f64(mut dev, tb.as_view()!, .row_major)!
			defer {
				db.destroy()
			}
			mut dsum := dev.allocate_tensor(shp, .f64, .row_major)!
			defer {
				dsum.destroy()
			}
			mut dscaled := dev.allocate_tensor(shp, .f64, .row_major)!
			defer {
				dscaled.destroy()
			}
			dev_before = '2'
			out_before = '0,0,0,0'
			bg := bctx.background()
			opts_add := compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
			}
			mut f1 := dev.run_binary_f64(&bg, .add, mut dsum, &da, &db, opts_add)!
			defer {
				f1.destroy()
			}
			f1.wait(&bg)!
			mut f2 := dev.run_unary_f64(&bg, .scale, mut dscaled, &dsum, compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				scalar_f64:   2.0
			})!
			defer {
				f2.destroy()
			}
			f2.wait(&bg)!

			v_add := compute.device_buffer_view_f64(&dsum)!
			v_sc := compute.device_buffer_view_f64(&dscaled)!
			mut add_vals := []f64{cap: sa.len}
			mut sc_vals := []f64{cap: sa.len}
			defer {
				unsafe {
					add_vals.free()
					sc_vals.free()
				}
			}
			for i := 0; i < sa.len; i++ {
				add_vals << v_add.at_1d(i64(i))!
				sc_vals << v_sc.at_1d(i64(i))!
			}
			mut cap := compute.export_buffer_dlpack_f64(&dscaled)!
			defer {
				cap.destroy()
			}
			dl_ro := (cap.flags() & tensor.dlpack_flag_bitmask_read_only) != 0
			dl_v := cap.as_view[f64]()!
			mut dl_eq := true
			for i := 0; i < sa.len; i++ {
				if dl_v.at_1d(i64(i))! != sc_vals[i] {
					dl_eq = false
				}
			}
			s_add := fmt_f64_bf(add_vals)
			s_sc := fmt_f64_bf(sc_vals)
			out_after = s_sc.clone()
			dev_after = '${dev.live_buffers()}'
			text_out = 'add=${s_add}|scale=${s_sc}|dlpack_ro=${dl_ro}|dlpack_eq=${dl_eq}'
			unsafe {
				s_add.free()
				s_sc.free()
			}
		}
		'ffi_vtable_validation' {
			desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f64 | compute.cap_elementwise | compute.cap_async_fence, 0,
				65536, 64)!
			mut st := DriftFakeState{
				mtx: sync.new_mutex()
			}
			defer {
				unsafe { free(voidptr(st.mtx)) }
			}
			mut vt := dfake_vtable(mut st)
			bad_abi_vt := compute.BackendVTable{
				abi_version:      compute.BackendAbiVersion{
					major: 2
					minor: 0
				}
				user_data:        vt.user_data
				alloc_fn:         vt.alloc_fn
				free_fn:          vt.free_fn
				transfer_fn:      vt.transfer_fn
				launch_fn:        vt.launch_fn
				fence_poll_fn:    vt.fence_poll_fn
				fence_destroy_fn: vt.fence_destroy_fn
			}
			mut bad_abi_c := ''
			if _ := bad_abi_vt.validate(desc) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				bad_abi_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			no_poll_vt := compute.BackendVTable{
				abi_version:      vt.abi_version
				user_data:        vt.user_data
				alloc_fn:         vt.alloc_fn
				free_fn:          vt.free_fn
				transfer_fn:      vt.transfer_fn
				launch_fn:        vt.launch_fn
				fence_poll_fn:    unsafe { nil }
				fence_destroy_fn: vt.fence_destroy_fn
			}
			mut miss_poll_c := ''
			if _ := no_poll_vt.validate(desc) {
			} else {
				miss_poll_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			sz_ver := sizeof(compute.BackendAbiVersion)
			sz_buf := sizeof(compute.BackendBufferHandle)
			sz_xfer := sizeof(compute.BackendTransferReq)
			sz_launch := sizeof(compute.BackendLaunchReq)
			off_in := __offsetof(compute.BackendLaunchReq, inputs)
			off_out := __offsetof(compute.BackendLaunchReq, outputs)
			off_sc := __offsetof(compute.BackendLaunchReq, scalar_f64)
			text_out = 'sz_ver=${sz_ver}|sz_buf=${sz_buf}|sz_xfer=${sz_xfer}|sz_launch=${sz_launch}|off_in=${off_in}|off_out=${off_out}|off_sc=${off_sc}|bad_abi=${bad_abi_c}|missing_poll=${miss_poll_c}'
			unsafe {
				bad_abi_c.free()
				miss_poll_c.free()
			}
		}
		'ffi_custom_conformance' {
			check_frame_needed = true
			observed_writes = ['device', 'out']
			samples := decode_f64_bf(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			scale_val := f64(ctx.when_int(case_id, 'int_arg')!)
			mut st := DriftFakeState{
				mtx:                  sync.new_mutex()
				async_mode:           true
				poll_ticks_to_signal: 2
			}
			defer {
				unsafe { free(voidptr(st.mtx)) }
			}
			vt := dfake_vtable(mut st)
			desc := compute.new_device_descriptor(tensor.Device{ kind: .cuda, id: 0 },
				compute.cap_f64 | compute.cap_elementwise | compute.cap_async_fence, 0,
				65536, 64)!
			cfg := compute.DeviceConfig{
				max_buffer_bytes:   65536
				default_alignment:  64
				max_live_buffers:   8
				max_pins_per_fence: 4
				wait_policy:        .sleep_ns
				poll_interval_ns:   10000
			}
			mut dev := compute.new_custom_device(desc, vt, cfg)!
			defer {
				dev.destroy()
			}
			s := tensor.shape_1d(samples.len)!
			mut ht := tensor.from_slice[f64](samples, s, .row_major)!
			defer {
				ht.destroy()
			}
			mut din := compute.copy_tensor_to_device_f64(mut dev, ht.as_view()!, .row_major)!
			mut dout := dev.allocate_tensor(s, .f64, .row_major)!
			dev_before = '2'
			out_before = '0,0,0,0'
			bg := bctx.background()
			mut f := dev.run_unary_f64(&bg, .scale, mut dout, &din, compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				scalar_f64:   scale_val
			})!
			mut msig_e := ''
			if _ := f.signal() {
			} else {
				msig_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			pin_before := din.is_pinned() && dout.is_pinned()
			f.wait(&bg)!
			after_unpin := !din.is_pinned() && !dout.is_pinned()
			f.destroy()

			mut rt := compute.copy_tensor_to_host_f64(&dout, .row_major)!
			defer {
				rt.destroy()
			}
			mut rt_vals := []f64{cap: samples.len}
			defer {
				unsafe { rt_vals.free() }
			}
			for i := 0; i < samples.len; i++ {
				rt_vals << rt.at_1d(i64(i))!
			}
			out_after = fmt_f64_bf(rt_vals)

			// Test pending quiesce before free (reset flags so f2 verifies its OWN fence_destroy_fn -> free_fn order)
			st.mtx.lock()
			st.saw_fence_destroy = false
			st.quiesced_before_free = false
			st.mtx.unlock()
			st.poll_ticks_to_signal = 100
			mut f2 := dev.run_unary_f64(&bg, .scale, mut dout, &din, compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				scalar_f64:   scale_val
			})!
			din.destroy()
			dout.destroy()
			f2.destroy()
			quiesce_ok := st.quiesced_before_free
			int_out = i64(st.free_count)

			// Test faulted launch leaves 0 pins
			mut df := dev.allocate_tensor(s, .f64, .row_major)!
			defer {
				df.destroy()
			}
			st.fail_launch = true
			mut fault_e := ''
			if _ := dev.run_unary_f64(&bg, .scale, mut df, &df, compute.DirectOpOptions{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .allow_overlap
				scalar_f64:   scale_val
			})
			{
			} else {
				fault_e = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			fault_pins := df.pin_count()
			df.release()!
			live_end := dev.live_buffers()
			dev_after = '${live_end}'
			text_out = 'manual_sig_err=${msig_e}|pinned_before_wait=${pin_before}|after_wait_unpinned=${after_unpin}|quiesce_before_free=${quiesce_ok}|fault=${fault_e}|fault_pins=${fault_pins}|live=${live_end}'
			unsafe {
				msig_e.free()
				fault_e.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if check_frame_needed {
		mut dev_frame := map[string]json2.Any{}
		dev_frame['before'] = json2.Any(dev_before)
		dev_frame['after'] = json2.Any(dev_after)
		mut budget_frame := map[string]json2.Any{}
		budget_frame['before'] = json2.Any(budget_before)
		budget_frame['after'] = json2.Any(budget_after)
		mut out_frame := map[string]json2.Any{}
		out_frame['before'] = json2.Any(out_before)
		out_frame['after'] = json2.Any(out_after)
		mut frame_map := map[string]json2.Any{}
		frame_map['device'] = json2.Any(dev_frame)
		frame_map['budget'] = json2.Any(budget_frame)
		frame_map['out'] = json2.Any(out_frame)
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe {
				frame_json.free()
				dev_frame.free()
				budget_frame.free()
				out_frame.free()
				frame_map.free()
			}
		}
		ctx.check_frame(case_id, frame_json)!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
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

fn test_compute_buffer_fence_contract() ! {
	cases := [
		'device-config-zero-and-invalid-rejected',
		'host-allocate-aligned-and-limits',
		'host-budget-enforcement-and-parent-teardown',
		'explicit-host-device-byte-and-tensor-roundtrip',
		'explicit-device-to-device-transfer-receipt',
		'cross-device-direct-op-rejected-no-implicit-copy',
		'fence-pinning-blocks-mutation-and-release-until-signal',
		'fence-destroy-buffer-while-pinned-defers-free',
		'fence-wait-context-cancel-timeout-and-failure',
		'host-direct-op-execution-and-dlpack-borrow',
		'ffi-backend-vtable-abi-and-callback-validation',
		'ffi-custom-backend-conformance-async-quiesce-and-fault',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'compute-buffer-fence'
		test:     'tools.drift.tests.compute_buffer_fence_drift_test#test_compute_buffer_fence_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_buffer_fence_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
