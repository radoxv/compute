module main

import base.context as bctx
import base.errors
import base.resources
import compute
import compute.plan
import drift_v
import math
import tensor
import x.json2

fn decode_f64_exec(any_val json2.Any) ![]f64 {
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

fn fmt_f64_compact(v f64) string {
	iv := i64(v)
	if f64(iv) == v {
		return '${iv}'
	}
	return '${v}'
}

fn fmt_f64_slice_compact(vals []f64) string {
	if vals.len == 0 {
		return ''
	}
	mut out := fmt_f64_compact(vals[0])
	for i := 1; i < vals.len; i++ {
		s := fmt_f64_compact(vals[i])
		next := '${out},${s}'
		unsafe {
			s.free()
			out.free()
		}
		out = next
	}
	return out
}

fn make_tensor_from_slice(s tensor.Shape, vals []f64) !tensor.Tensor[f64] {
	return tensor.from_slice[f64](vals, s, .row_major)
}

fn base_compile_cfg(fusion plan.FusionPolicy, xfer compute.TransferPolicy) plan.CompileConfig {
	return plan.CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   fusion
		transfer_policy: xfer
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   plan.MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.unlimited_limit()
		}
	}
}

fn run_plan_exec_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut text_out := ''
	mut has_real_frame := false
	mut real_cache_before := ''
	mut real_cache_after := ''
	mut real_out_before := ''
	mut real_out_after := ''
	mut observed_writes := []string{}
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
		}
	}

	cpu_desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(cpu_desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	dev := tensor.cpu_device()

	match op {
		'compile_config_invalid' {
			c_fp := plan.CompileConfig{
				...base_compile_cfg(.preserve_numerics, .forbid_implicit)
				fp_mode: .unset
			}
			mut unset_fp := ''
			if _ := c_fp.validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				unset_fp = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			c_fu := base_compile_cfg(.unset, .forbid_implicit)
			mut unset_fu := ''
			if _ := c_fu.validate() {
			} else {
				unset_fu = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			c_xf := base_compile_cfg(.preserve_numerics, .unset)
			mut unset_xf := ''
			if _ := c_xf.validate() {
			} else {
				unset_xf = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			c_sel := plan.CompileConfig{
				...base_compile_cfg(.preserve_numerics, .forbid_implicit)
				selection: compute.SelectionOptions{}
			}
			mut unset_sel := ''
			if _ := c_sel.validate() {
			} else {
				unset_sel = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'unset_fp=${unset_fp}|unset_fusion=${unset_fu}|unset_xfer=${unset_xf}|unset_sel=${unset_sel}'
			unsafe {
				unset_fp.free()
				unset_fu.free()
				unset_xf.free()
				unset_sel.free()
			}
		}
		'exec_fuse_scale_add' {
			observed_writes = ['cache', 'out']
			sa := decode_f64_exec(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_exec(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			alpha_any := ctx.when_any(case_id, 'float_arg')!
			alpha := match alpha_any {
				f64 { alpha_any }
				i64 { f64(alpha_any) }
				int { f64(alpha_any) }
				else { return error('float_arg not numeric') }
			}
			s := tensor.shape_1d(sa.len)!

			mut g1 := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g1.destroy()
			}
			a1 := g1.add_input(s, .f64, .row_major, dev)!
			b1 := g1.add_input(s, .f64, .row_major, dev)!
			sc1 := g1.add_unary(.scale, a1, plan.OpParams{ scalar_f64: alpha })!
			out1 := g1.add_binary(.add, sc1, b1, plan.OpParams{})!
			g1.mark_output(out1)!

			mut g2 := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g2.destroy()
			}
			a2 := g2.add_input(s, .f64, .row_major, dev)!
			b2 := g2.add_input(s, .f64, .row_major, dev)!
			sc2 := g2.add_unary(.scale, a2, plan.OpParams{ scalar_f64: alpha })!
			out2 := g2.add_binary(.add, b2, sc2, plan.OpParams{})!
			g2.mark_output(out2)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep_un := plan.compile_for_device(&g1, cpu_prof, base_compile_cfg(.none,
				.forbid_implicit), mut cache)!
			defer {
				ep_un.destroy()
			}
			mut ep_fu := plan.compile_for_device(&g1, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_fu.destroy()
			}
			mut ep_cm := plan.compile_for_device(&g2, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_cm.destroy()
			}

			mut ta := make_tensor_from_slice(s, sa)!
			defer {
				ta.destroy()
			}
			mut tb := make_tensor_from_slice(s, sb)!
			defer {
				tb.destroy()
			}
			mut tu := tensor.zeros[f64](s, .row_major)!
			defer {
				tu.destroy()
			}
			mut tf := tensor.zeros[f64](s, .row_major)!
			defer {
				tf.destroy()
			}
			mut tc := tensor.zeros[f64](s, .row_major)!
			defer {
				tc.destroy()
			}

			bctx_root := bctx.background()
			ins := [ta.as_view()!, tb.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs_u := [tu.as_mut_view()!]
			defer {
				unsafe { outs_u.free() }
			}
			mut outs_f := [tf.as_mut_view()!]
			defer {
				unsafe { outs_f.free() }
			}
			mut outs_c := [tc.as_mut_view()!]
			defer {
				unsafe { outs_c.free() }
			}

			_ = ep_un.execute_f64(&bctx_root, ins, mut outs_u)!
			_ = ep_fu.execute_f64(&bctx_root, ins, mut outs_f)!
			_ = ep_cm.execute_f64(&bctx_root, ins, mut outs_c)!
			assert ep_fu.fused_op_count() == 1
			assert ep_cm.fused_op_count() == 1

			mut bit_exact := true
			mut commuted_exact := true
			mut out_vals := []f64{cap: sa.len}
			defer {
				unsafe { out_vals.free() }
			}
			for i := 0; i < sa.len; i++ {
				vu := tu.at_1d(i)!
				vf := tf.at_1d(i)!
				vc := tc.at_1d(i)!
				if math.f64_bits(vu) != math.f64_bits(vf) {
					bit_exact = false
				}
				if math.f64_bits(vu) != math.f64_bits(vc) {
					commuted_exact = false
				}
				out_vals << vf
			}

			// Cancellation discrimination: (1+2^-27)*(1-2^-27) + (-1) == 0.0 under .preserve_numerics
			d_alpha := 1.0 + math.ldexp(1.0, -27)
			d_x := 1.0 - math.ldexp(1.0, -27)
			d_y := -1.0
			s1 := tensor.shape_1d(1)!
			mut gd := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				gd.destroy()
			}
			da := gd.add_input(s1, .f64, .row_major, dev)!
			db := gd.add_input(s1, .f64, .row_major, dev)!
			dsc := gd.add_unary(.scale, da, plan.OpParams{ scalar_f64: d_alpha })!
			dout := gd.add_binary(.add, dsc, db, plan.OpParams{})!
			gd.mark_output(dout)!
			mut ep_d := plan.compile_for_device(&gd, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_d.destroy()
			}
			mut tda := tensor.full[f64](s1, d_x, .row_major)!
			defer {
				tda.destroy()
			}
			mut tdb := tensor.full[f64](s1, d_y, .row_major)!
			defer {
				tdb.destroy()
			}
			mut tdo := tensor.zeros[f64](s1, .row_major)!
			defer {
				tdo.destroy()
			}
			d_ins := [tda.as_view()!, tdb.as_view()!]
			defer {
				unsafe { d_ins.free() }
			}
			mut d_outs := [tdo.as_mut_view()!]
			defer {
				unsafe { d_outs.free() }
			}
			_ = ep_d.execute_f64(&bctx_root, d_ins, mut d_outs)!
			disc_exact_zero := tdo.at_1d(0)! == 0.0

			out_str := fmt_f64_slice_compact(out_vals)
			defer {
				unsafe { out_str.free() }
			}
			int_out = i64(ep_fu.step_count())
			int_sec = i64(ep_fu.fused_op_count())
			text_out = 'unfused_steps=${ep_un.step_count()}|fused_steps=${ep_fu.step_count()}|bit_exact=${bit_exact}|commuted_exact=${commuted_exact}|disc_exact_zero=${disc_exact_zero}|out=${out_str}'
		}
		'exec_fuse_matmul_add' {
			observed_writes = ['cache', 'out']
			sa := decode_f64_exec(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_exec(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			s22 := tensor.shape_2d(2, 2)!
			s1d := tensor.shape_1d(2)!

			mut g2d := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g2d.destroy()
			}
			a2d := g2d.add_input(s22, .f64, .row_major, dev)!
			b2d := g2d.add_input(s22, .f64, .row_major, dev)!
			c2d := g2d.add_input(s22, .f64, .row_major, dev)!
			mm2d := g2d.add_binary(.matmul, a2d, b2d, plan.OpParams{})!
			out2d := g2d.add_binary(.add, mm2d, c2d, plan.OpParams{})!
			g2d.mark_output(out2d)!

			mut g1d := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g1d.destroy()
			}
			a1d := g1d.add_input(s22, .f64, .row_major, dev)!
			b1d := g1d.add_input(s22, .f64, .row_major, dev)!
			c1d := g1d.add_input(s1d, .f64, .row_major, dev)!
			mm1d := g1d.add_binary(.matmul, a1d, b1d, plan.OpParams{})!
			out1d := g1d.add_binary(.add, mm1d, c1d, plan.OpParams{})!
			g1d.mark_output(out1d)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep_un := plan.compile_for_device(&g2d, cpu_prof, base_compile_cfg(.none,
				.forbid_implicit), mut cache)!
			defer {
				ep_un.destroy()
			}
			mut ep_fu := plan.compile_for_device(&g2d, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_fu.destroy()
			}
			mut ep_1d_un := plan.compile_for_device(&g1d, cpu_prof, base_compile_cfg(.none,
				.forbid_implicit), mut cache)!
			defer {
				ep_1d_un.destroy()
			}
			mut ep_1d_fu := plan.compile_for_device(&g1d, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_1d_fu.destroy()
			}

			mut ta := make_tensor_from_slice(s22, sa)!
			defer {
				ta.destroy()
			}
			mut tb := make_tensor_from_slice(s22, sb)!
			defer {
				tb.destroy()
			}
			mut tc2d := make_tensor_from_slice(s22, [1.0, 2.0, 3.0, 4.0])!
			defer {
				tc2d.destroy()
			}
			mut tc1d := make_tensor_from_slice(s1d, [1.0, 2.0])!
			defer {
				tc1d.destroy()
			}
			mut tu := tensor.zeros[f64](s22, .row_major)!
			defer {
				tu.destroy()
			}
			mut tf := tensor.zeros[f64](s22, .row_major)!
			defer {
				tf.destroy()
			}
			mut tu1 := tensor.zeros[f64](s22, .row_major)!
			defer {
				tu1.destroy()
			}
			mut tf1 := tensor.zeros[f64](s22, .row_major)!
			defer {
				tf1.destroy()
			}

			bctx_root := bctx.background()
			ins2 := [ta.as_view()!, tb.as_view()!, tc2d.as_view()!]
			defer {
				unsafe { ins2.free() }
			}
			mut outs_u := [tu.as_mut_view()!]
			defer {
				unsafe { outs_u.free() }
			}
			mut outs_f := [tf.as_mut_view()!]
			defer {
				unsafe { outs_f.free() }
			}
			_ = ep_un.execute_f64(&bctx_root, ins2, mut outs_u)!
			_ = ep_fu.execute_f64(&bctx_root, ins2, mut outs_f)!

			ins1 := [ta.as_view()!, tb.as_view()!, tc1d.as_view()!]
			defer {
				unsafe { ins1.free() }
			}
			mut outs_u1 := [tu1.as_mut_view()!]
			defer {
				unsafe { outs_u1.free() }
			}
			mut outs_f1 := [tf1.as_mut_view()!]
			defer {
				unsafe { outs_f1.free() }
			}
			_ = ep_1d_un.execute_f64(&bctx_root, ins1, mut outs_u1)!
			_ = ep_1d_fu.execute_f64(&bctx_root, ins1, mut outs_f1)!
			assert ep_fu.fused_op_count() == 1
			assert ep_1d_fu.fused_op_count() == 1

			mut bit_exact := true
			mut bias1d_exact := true
			mut out_vals := []f64{cap: 4}
			defer {
				unsafe { out_vals.free() }
			}
			for r := 0; r < 2; r++ {
				for c := 0; c < 2; c++ {
					vu := tu.at_2d(r, c)!
					vf := tf.at_2d(r, c)!
					vu1 := tu1.at_2d(r, c)!
					vf1 := tf1.at_2d(r, c)!
					if math.f64_bits(vu) != math.f64_bits(vf) {
						bit_exact = false
					}
					if math.f64_bits(vu1) != math.f64_bits(vf1) {
						bias1d_exact = false
					}
					out_vals << vf
				}
			}

			out_str := fmt_f64_slice_compact(out_vals)
			defer {
				unsafe { out_str.free() }
			}
			int_out = i64(ep_fu.step_count())
			int_sec = i64(ep_fu.fused_op_count())
			text_out = 'unfused_steps=${ep_un.step_count()}|fused_steps=${ep_fu.step_count()}|bit_exact=${bit_exact}|bias1d_exact=${bias1d_exact}|out=${out_str}'
		}
		'exec_no_fuse_shared_or_out' {
			observed_writes = ['cache', 'out']
			s := tensor.shape_1d(2)!
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}

			// 1. Multi-use intermediate (scale used by both add and relu)
			mut g_sh := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g_sh.destroy()
			}
			a_s := g_sh.add_input(s, .f64, .row_major, dev)!
			b_s := g_sh.add_input(s, .f64, .row_major, dev)!
			sc_s := g_sh.add_unary(.scale, a_s, plan.OpParams{ scalar_f64: 2.0 })!
			add_s := g_sh.add_binary(.add, sc_s, b_s, plan.OpParams{})!
			rel_s := g_sh.add_unary(.relu, sc_s, plan.OpParams{})!
			fin_s := g_sh.add_binary(.add, add_s, rel_s, plan.OpParams{})!
			g_sh.mark_output(fin_s)!
			mut ep_sh := plan.compile_for_device(&g_sh, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_sh.destroy()
			}

			// 2. Intermediate marked as output
			mut g_mo := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g_mo.destroy()
			}
			a_m := g_mo.add_input(s, .f64, .row_major, dev)!
			b_m := g_mo.add_input(s, .f64, .row_major, dev)!
			sc_m := g_mo.add_unary(.scale, a_m, plan.OpParams{ scalar_f64: 2.0 })!
			add_m := g_mo.add_binary(.add, sc_m, b_m, plan.OpParams{})!
			g_mo.mark_output(sc_m)!
			g_mo.mark_output(add_m)!
			mut ep_mo := plan.compile_for_device(&g_mo, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_mo.destroy()
			}

			mut ta := tensor.full[f64](s, 3.0, .row_major)!
			defer {
				ta.destroy()
			}
			mut tb := tensor.full[f64](s, 1.0, .row_major)!
			defer {
				tb.destroy()
			}
			mut to1 := tensor.zeros[f64](s, .row_major)!
			defer {
				to1.destroy()
			}
			mut to2 := tensor.zeros[f64](s, .row_major)!
			defer {
				to2.destroy()
			}
			bctx_root := bctx.background()
			ins := [ta.as_view()!, tb.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs_mo := [to1.as_mut_view()!, to2.as_mut_view()!]
			defer {
				unsafe { outs_mo.free() }
			}
			_ = ep_mo.execute_f64(&bctx_root, ins, mut outs_mo)!
			exact := to1.at_1d(0)! == 6.0 && to2.at_1d(0)! == 7.0

			int_out = i64(ep_sh.fused_op_count())
			int_sec = i64(ep_mo.fused_op_count())
			text_out = 'shared_fused=${ep_sh.fused_op_count()}|marked_out_fused=${ep_mo.fused_op_count()}|exact=${exact}'
		}
		'exec_fuse_fma' {
			observed_writes = ['cache', 'out']
			alpha := 1.0 + math.ldexp(1.0, -27)
			vx := 1.0 - math.ldexp(1.0, -27)
			vy := -1.0
			s := tensor.shape_1d(1)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			b := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: alpha })!
			out_n := g.add_binary(.add, sc, b, plan.OpParams{})!
			g.mark_output(out_n)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep_pn := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_pn.destroy()
			}
			mut ep_fma := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.allow_fma_contraction,
				.forbid_implicit), mut cache)!
			defer {
				ep_fma.destroy()
			}

			mut tx := tensor.full[f64](s, vx, .row_major)!
			defer {
				tx.destroy()
			}
			mut ty := tensor.full[f64](s, vy, .row_major)!
			defer {
				ty.destroy()
			}
			mut to_pn := tensor.zeros[f64](s, .row_major)!
			defer {
				to_pn.destroy()
			}
			mut to_fma := tensor.zeros[f64](s, .row_major)!
			defer {
				to_fma.destroy()
			}
			bctx_root := bctx.background()
			ins := [tx.as_view()!, ty.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs_pn := [to_pn.as_mut_view()!]
			defer {
				unsafe { outs_pn.free() }
			}
			mut outs_fma := [to_fma.as_mut_view()!]
			defer {
				unsafe { outs_fma.free() }
			}
			_ = ep_pn.execute_f64(&bctx_root, ins, mut outs_pn)!
			_ = ep_fma.execute_f64(&bctx_root, ins, mut outs_fma)!

			vf := to_fma.at_1d(0)!
			vp := to_pn.at_1d(0)!
			matches_fma := math.f64_bits(vf) == math.f64_bits(math.fma(alpha, vx, vy))
			differs_from_unfused := vf != vp && vp == 0.0
			int_out = i64(ep_fma.fused_op_count())
			bool_out = matches_fma && differs_from_unfused
			text_out = 'matches_fma=${matches_fma}|differs_from_unfused=${differs_from_unfused}'
		}
		'compile_cross_device_transfers' {
			observed_writes = ['cache']
			gpu_dev := tensor.Device{
				kind: .cuda
				id:   0
			}
			gpu_desc := compute.new_device_descriptor(gpu_dev, compute.cap_f64 | compute.cap_matmul,
				0, 1 << 30, 64)!
			gpu_prof := compute.new_cost_profile(gpu_desc, 5000.0, 900.0, 16.0, 100,
				100, .estimated)!
			mut profs := [cpu_prof, gpu_prof]
			defer {
				unsafe { profs.free() }
			}

			s64 := tensor.shape_2d(64, 64)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s64, .f64, .row_major, dev)!
			b := g.add_input(s64, .f64, .row_major, dev)!
			mm := g.add_binary(.matmul, a, b, plan.OpParams{})!
			g.mark_output(mm)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut forbid_code := ''
			if _ := plan.compile(&g, profs, base_compile_cfg(.none, .forbid_implicit), mut
				cache)
			{
			} else {
				forbid_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut ep := plan.compile(&g, profs, base_compile_cfg(.none, .insert_transfer_steps), mut
				cache)!
			defer {
				ep.destroy()
			}
			int_out = i64(ep.transfer_step_count())
			int_sec = i64(ep.step_count())
			cpu_exec := ep.is_cpu_executable()
			text_out = 'forbid_err=${forbid_code}|explicit_transfers=${int_out}|total_steps=${int_sec}|cpu_exec=${cpu_exec}'
			unsafe { forbid_code.free() }
		}
		'compile_cache_reuse' {
			observed_writes = ['cache']
			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			b := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			out_n := g.add_binary(.add, sc, b, plan.OpParams{})!
			g.mark_output(out_n)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			cfg := base_compile_cfg(.none, .forbid_implicit)
			mut ep1 := plan.compile_for_device(&g, cpu_prof, cfg, mut cache)!
			defer {
				ep1.destroy()
			}
			p1_misses := cache.stats().misses
			mut ep2 := plan.compile_for_device(&g, cpu_prof, cfg, mut cache)!
			defer {
				ep2.destroy()
			}
			p2_hits := cache.stats().hits
			bool_out = p1_misses == 2 && p2_hits == 2
			text_out = 'plan1_misses=${p1_misses}|plan2_hits=${p2_hits}'
		}
		'exec_reusable_plan' {
			observed_writes = ['cache', 'out']
			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			b := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			out_n := g.add_binary(.add, sc, b, plan.OpParams{})!
			g.mark_output(out_n)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep.destroy()
			}

			mut ta := tensor.full[f64](s, 3.0, .row_major)!
			defer {
				ta.destroy()
			}
			mut tb := tensor.full[f64](s, 1.0, .row_major)!
			defer {
				tb.destroy()
			}
			mut tout := tensor.zeros[f64](s, .row_major)!
			defer {
				tout.destroy()
			}
			bctx_root := bctx.background()
			ins := [ta.as_view()!, tb.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs := [tout.as_mut_view()!]
			defer {
				unsafe { outs.free() }
			}

			_ = ep.execute_f64(&bctx_root, ins, mut outs)!
			mut r1_vals := []f64{cap: 4}
			defer {
				unsafe { r1_vals.free() }
			}
			for i := 0; i < 4; i++ {
				r1_vals << tout.at_1d(i)!
			}
			r1_str := fmt_f64_slice_compact(r1_vals)
			defer {
				unsafe { r1_str.free() }
			}

			mut tamv := ta.as_mut_view()!
			tamv.fill(6.0)!
			mut tbmv := tb.as_mut_view()!
			tbmv.fill(2.0)!
			_ = ep.execute_f64(&bctx_root, ins, mut outs)!
			mut r2_vals := []f64{cap: 4}
			defer {
				unsafe { r2_vals.free() }
			}
			for i := 0; i < 4; i++ {
				r2_vals << tout.at_1d(i)!
			}
			r2_str := fmt_f64_slice_compact(r2_vals)
			defer {
				unsafe { r2_str.free() }
			}

			text_out = 'run1=${r1_str}|run2=${r2_str}'
		}
		'exec_budget_limit' {
			observed_writes = ['cache', 'budget']
			lim := u64(ctx.when_int(case_id, 'int_limit')!)
			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			out_n := g.add_unary(.relu, sc, plan.OpParams{})!
			g.mark_output(out_n)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.none, .forbid_implicit), mut
				cache)!
			defer {
				ep.destroy()
			}

			mut ta := tensor.full[f64](s, 3.0, .row_major)!
			defer {
				ta.destroy()
			}
			mut tout := tensor.full[f64](s, 77.0, .row_major)!
			defer {
				tout.destroy()
			}
			mut bdg := resources.new_budget(resources.BudgetOptions{
				limits:            resources.Limits{
					soft: resources.finite_limit(lim)
					hard: resources.finite_limit(lim)
				}
				max_active_leases: 8
			})!
			defer {
				bdg.destroy()
			}
			bctx_root := bctx.background()
			ins := [ta.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs := [tout.as_mut_view()!]
			defer {
				unsafe { outs.free() }
			}
			if _ := ep.execute_f64_with_budget(&bctx_root, ins, mut outs, mut bdg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			out_unchanged := tout.at_1d(0)! == 77.0
			text_out = 'out_unchanged=${out_unchanged}'
		}
		'exec_error_atomicity' {
			observed_writes = ['cache']
			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			b := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			out_n := g.add_binary(.add, sc, b, plan.OpParams{})!
			g.mark_output(sc)!
			g.mark_output(out_n)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.none, .forbid_implicit), mut
				cache)!
			defer {
				ep.destroy()
			}

			mut ta := tensor.full[f64](s, 3.0, .row_major)!
			defer {
				ta.destroy()
			}
			mut tb_vals := [1.0, 1.0, math.nan(), 1.0]
			defer {
				unsafe { tb_vals.free() }
			}
			mut tb_nan := make_tensor_from_slice(s, tb_vals)!
			defer {
				tb_nan.destroy()
			}
			mut tb := tensor.full[f64](s, 1.0, .row_major)!
			defer {
				tb.destroy()
			}
			mut tout_sc := tensor.full[f64](s, 123.0, .row_major)!
			defer {
				tout_sc.destroy()
			}
			mut tout := tensor.full[f64](s, 123.0, .row_major)!
			defer {
				tout.destroy()
			}
			bctx_root := bctx.background()
			ins_nan := [ta.as_view()!, tb_nan.as_view()!]
			defer {
				unsafe { ins_nan.free() }
			}
			ins_ok := [ta.as_view()!, tb.as_view()!]
			defer {
				unsafe { ins_ok.free() }
			}
			mut outs := [tout_sc.as_mut_view()!, tout.as_mut_view()!]
			defer {
				unsafe { outs.free() }
			}

			if _ := ep.execute_f64(&bctx_root, ins_nan, mut outs) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut nan_atomic := true
			sentinel_bits := math.f64_bits(123.0)
			for i := 0; i < 4; i++ {
				if math.f64_bits(tout_sc.at_1d(i)!) != sentinel_bits
					|| math.f64_bits(tout.at_1d(i)!) != sentinel_bits {
					nan_atomic = false
				}
			}

			mut root_ctx := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4)!
			defer {
				cancel.close()
				cctx.destroy()
			}
			cancel.cancel()
			mut cancel_code := ''
			if _ := ep.execute_f64(&cctx, ins_ok, mut outs) {
			} else {
				cancel_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cancel_atomic := true
			for i := 0; i < 4; i++ {
				if math.f64_bits(tout_sc.at_1d(i)!) != sentinel_bits
					|| math.f64_bits(tout.at_1d(i)!) != sentinel_bits {
					cancel_atomic = false
				}
			}

			mut g_ov := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g_ov.destroy()
			}
			ov_in := g_ov.add_input(s, .f64, .row_major, dev)!
			ov_out := g_ov.add_unary(.scale, ov_in, plan.OpParams{ scalar_f64: 2.0 })!
			g_ov.mark_output(ov_out)!
			mut ep_ov := plan.compile_for_device(&g_ov, cpu_prof, base_compile_cfg(.none,
				.forbid_implicit), mut cache)!
			defer {
				ep_ov.destroy()
			}
			ins_ov := [tout.as_view()!]
			defer {
				unsafe { ins_ov.free() }
			}
			mut outs_ov := [tout.as_mut_view()!]
			defer {
				unsafe { outs_ov.free() }
			}
			mut ov_code := ''
			if _ := ep_ov.execute_f64(&bctx_root, ins_ov, mut outs_ov) {
			} else {
				ov_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut overlap_atomic := true
			for i := 0; i < 4; i++ {
				if math.f64_bits(tout.at_1d(i)!) != sentinel_bits {
					overlap_atomic = false
				}
			}

			text_out = 'nan_atomic=${nan_atomic}|cancel_err=${cancel_code}|cancel_atomic=${cancel_atomic}|overlap_err=${ov_code}|overlap_atomic=${overlap_atomic}'
			unsafe {
				cancel_code.free()
				ov_code.free()
			}
		}
		'exec_non_cpu_rejected' {
			observed_writes = ['cache']
			gpu_dev := tensor.Device{
				kind: .cuda
				id:   0
			}
			gpu_desc := compute.new_device_descriptor(gpu_dev, compute.cap_f64 | compute.cap_elementwise,
				0, 1 << 30, 64)!
			gpu_prof := compute.new_cost_profile(gpu_desc, 5000.0, 900.0, 16.0, 100,
				100, .estimated)!

			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, gpu_dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			g.mark_output(sc)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			mut ep := plan.compile_for_device(&g, gpu_prof, base_compile_cfg(.none, .forbid_implicit), mut
				cache)!
			defer {
				ep.destroy()
			}

			mut ta := tensor.full[f64](s, 3.0, .row_major)!
			defer {
				ta.destroy()
			}
			mut tout := tensor.full[f64](s, 55.0, .row_major)!
			defer {
				tout.destroy()
			}
			bctx_root := bctx.background()
			ins := [ta.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut outs := [tout.as_mut_view()!]
			defer {
				unsafe { outs.free() }
			}
			if _ := ep.execute_f64(&bctx_root, ins, mut outs) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			out_unchanged := tout.at_1d(0)! == 55.0
			text_out = 'cpu_exec=${ep.is_cpu_executable()}|out_unchanged=${out_unchanged}'
		}
		'compile_scheduling_unset' {
			s := tensor.shape_1d(4)!
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			a := g.add_input(s, .f64, .row_major, dev)!
			sc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
			g.mark_output(sc)!
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			st_before := cache.stats()
			real_cache_before = 'len=${cache.len()},m=${st_before.misses},h=${st_before.hits}'
			real_out_before = 'none'
			bad_cfg := plan.CompileConfig{
				...base_compile_cfg(.preserve_numerics, .forbid_implicit)
				scheduling_policy: .unset
			}
			mut val_code := ''
			if _ := bad_cfg.validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				val_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut comp_code := ''
			if _ := plan.compile_for_device(&g, cpu_prof, bad_cfg, mut cache) {
			} else {
				comp_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			st_after := cache.stats()
			real_cache_after = 'len=${cache.len()},m=${st_after.misses},h=${st_after.hits}'
			real_out_after = 'none'
			has_real_frame = true
			if real_cache_after != real_cache_before {
				observed_writes << 'cache'
			}
			text_out = 'validate_err=${val_code}|compile_err=${comp_code}|cache_len=${cache.len()}'
			unsafe {
				val_code.free()
				comp_code.free()
			}
		}
		'exec_min_peak_best_fit' {
			num_b := int(ctx.when_int(case_id, 'int_input')!)
			elems := int(ctx.when_int(case_id, 'int_arg')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 64 })!
			defer {
				g.destroy()
			}
			s := tensor.shape_1d(elems)!
			x := g.add_input(s, .f64, .row_major, dev)!
			mut br := []int{len: num_b, cap: num_b}
			defer {
				unsafe { br.free() }
			}
			for b := 0; b < num_b; b++ {
				br[b] = g.add_unary(.scale, x, plan.OpParams{ scalar_f64: f64(b + 1) * 0.25 })!
			}
			for b := 0; b < num_b; b++ {
				br[b] = g.add_unary(.relu, br[b], plan.OpParams{})!
			}
			for b := 0; b < num_b; b++ {
				sc := g.add_unary(.scale, br[b], plan.OpParams{ scalar_f64: 0.5 })!
				br[b] = g.add_binary(.add, sc, x, plan.OpParams{})!
			}
			mut sums := []int{len: num_b, cap: num_b}
			defer {
				unsafe { sums.free() }
			}
			for b := 0; b < num_b; b++ {
				sums[b] = g.add_unary(.sum, br[b], plan.OpParams{})!
			}
			mut acc := sums[0]
			for b := 1; b < num_b; b++ {
				acc = g.add_binary(.add, acc, sums[b], plan.OpParams{})!
			}
			g.mark_output(acc)!

			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 64
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			st_before := cache.stats()
			real_cache_before = 'len=${cache.len()},m=${st_before.misses},h=${st_before.hits}'

			mut ep_def := plan.compile_for_device(&g, cpu_prof, base_compile_cfg(.preserve_numerics,
				.forbid_implicit), mut cache)!
			defer {
				ep_def.destroy()
			}
			mpm_cfg := plan.CompileConfig{
				fp_mode:           .strict
				nan_policy:        .reject
				fusion_policy:     .preserve_numerics
				transfer_policy:   .forbid_implicit
				selection:         compute.SelectionOptions{
					policy: .min_total_cost
				}
				memory_config:     plan.MemoryPlannerConfig{
					alignment:       64
					reuse_policy:    .greedy_best_fit
					workspace_limit: resources.unlimited_limit()
				}
				scheduling_policy: .min_peak_memory
			}
			mut ep_mpm := plan.compile_for_device(&g, cpu_prof, mpm_cfg, mut cache)!
			defer {
				ep_mpm.destroy()
			}
			assert ep_mpm.scheduling_policy() == .min_peak_memory
			assert ep_mpm.fused_op_count() == num_b

			// Also discriminate .greedy_best_fit < .greedy_first_fit inside compile() on a heterogeneous graph.
			mut gh := plan.new_graph(plan.GraphConfig{ max_nodes: 32 })!
			defer {
				gh.destroy()
			}
			w16_128 := gh.add_input(tensor.shape_2d(16, 128)!, .f64, .row_major, dev)!
			w128_16 := gh.add_input(tensor.shape_2d(128, 16)!, .f64, .row_major, dev)!
			w16_48 := gh.add_input(tensor.shape_2d(16, 48)!, .f64, .row_major, dev)!
			w48_16 := gh.add_input(tensor.shape_2d(48, 16)!, .f64, .row_major, dev)!
			mut cur_h := gh.add_input(tensor.shape_2d(4, 16)!, .f64, .row_major, dev)!
			for _ in 0 .. 2 {
				hb := gh.add_binary(.matmul, cur_h, w16_128, plan.OpParams{})!
				hm := gh.add_binary(.matmul, cur_h, w16_48, plan.OpParams{})!
				bo := gh.add_binary(.matmul, gh.add_unary(.relu, hb, plan.OpParams{})!, w128_16,
					plan.OpParams{})!
				mo := gh.add_binary(.matmul, gh.add_unary(.relu, hm, plan.OpParams{})!, w48_16,
					plan.OpParams{})!
				cur_h = gh.add_binary(.add, bo, mo, plan.OpParams{})!
			}
			gh.mark_output(cur_h)!
			mut ep_h_ff := plan.compile_for_device(&gh, cpu_prof, plan.CompileConfig{
				fp_mode:         .strict
				nan_policy:      .reject
				fusion_policy:   .none
				transfer_policy: .forbid_implicit
				selection:       compute.SelectionOptions{ policy: .min_total_cost }
				memory_config:   plan.MemoryPlannerConfig{
					alignment:       128
					reuse_policy:    .greedy_first_fit
					workspace_limit: resources.unlimited_limit()
				}
			}, mut cache)!
			defer {
				ep_h_ff.destroy()
			}
			mut ep_h_bf := plan.compile_for_device(&gh, cpu_prof, plan.CompileConfig{
				fp_mode:         .strict
				nan_policy:      .reject
				fusion_policy:   .none
				transfer_policy: .forbid_implicit
				selection:       compute.SelectionOptions{ policy: .min_total_cost }
				memory_config:   plan.MemoryPlannerConfig{
					alignment:       128
					reuse_policy:    .greedy_best_fit
					workspace_limit: resources.unlimited_limit()
				}
			}, mut cache)!
			defer {
				ep_h_bf.destroy()
			}
			bf_lt_ff := ep_h_bf.peak_workspace_bytes() < ep_h_ff.peak_workspace_bytes()

			mut step_seen := []bool{len: g.node_count(), cap: g.node_count(), init: false}
			defer {
				unsafe { step_seen.free() }
			}
			step_seen[x] = true
			mut topo_valid := true
			for si := 0; si < ep_mpm.step_count(); si++ {
				st := ep_mpm.step_at(si)!
				if (st.input_count >= 1 && !step_seen[st.in0])
					|| (st.input_count >= 2 && !step_seen[st.in1])
					|| (st.input_count >= 3 && !step_seen[st.in2]) {
					topo_valid = false
				}
				step_seen[st.node_id] = true
			}

			mut vals := []f64{len: elems, cap: elems}
			defer {
				unsafe { vals.free() }
			}
			for i := 0; i < elems; i++ {
				vals[i] = f64((i % 11) - 5) * 0.25
			}
			mut tx := tensor.from_slice[f64](vals, s, .row_major)!
			defer {
				tx.destroy()
			}
			mut o_def := tensor.full[f64](tensor.scalar_shape(), -1.0, .row_major)!
			defer {
				o_def.destroy()
			}
			mut o_mpm := tensor.full[f64](tensor.scalar_shape(), -1.0, .row_major)!
			defer {
				o_mpm.destroy()
			}
			out_before_bits := math.f64_bits(o_mpm.at([]int{})!)
			real_out_before = '${out_before_bits}'
			bctx_root := bctx.background()
			ins := [tx.as_view()!]
			defer {
				unsafe { ins.free() }
			}
			mut od := [o_def.as_mut_view()!]
			defer {
				unsafe { od.free() }
			}
			mut om := [o_mpm.as_mut_view()!]
			defer {
				unsafe { om.free() }
			}
			_ = ep_def.execute_f64(&bctx_root, ins, mut od)!
			_ = ep_mpm.execute_f64(&bctx_root, ins, mut om)!
			out_after_bits := math.f64_bits(o_mpm.at([]int{})!)
			real_out_after = '${out_after_bits}'
			bit_exact := math.f64_bits(o_def.at([]int{})!) == out_after_bits

			st_after := cache.stats()
			real_cache_after = 'len=${cache.len()},m=${st_after.misses},h=${st_after.hits}'
			has_real_frame = true
			if real_cache_after != real_cache_before {
				observed_writes << 'cache'
			}
			if real_out_after != real_out_before {
				observed_writes << 'out'
			}

			mut mv_om := o_mpm.as_mut_view()!
			mv_om.fill(99.0)!
			mut root_ctx := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4)!
			defer {
				cancel.close()
				cctx.destroy()
			}
			cancel.cancel()
			mut cancel_code := ''
			if _ := ep_mpm.execute_f64(&cctx, ins, mut om) {
			} else {
				cancel_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			cancel_atomic := o_mpm.at([]int{})! == 99.0

			non_ov := ep_mpm.memory_plan_non_overlapping()
			int_out = i64(ep_mpm.peak_workspace_bytes())
			int_sec = i64(ep_def.peak_workspace_bytes())
			bool_out = non_ov && topo_valid && bit_exact && bf_lt_ff && int_out < int_sec
			text_out = 'non_overlap=${non_ov}|topo_valid=${topo_valid}|bit_exact=${bit_exact}|bf_lt_ff=${bf_lt_ff}|cancel_err=${cancel_code}|cancel_atomic=${cancel_atomic}'
			unsafe { cancel_code.free() }
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut cache_frame := map[string]json2.Any{}
	cache_before := if has_real_frame { real_cache_before } else { '0' }
	cache_after := if has_real_frame {
		real_cache_after
	} else if 'cache' in observed_writes {
		'mutated:${int_out}'
	} else {
		'0'
	}
	cache_frame['before'] = json2.Any(cache_before)
	cache_frame['after'] = json2.Any(cache_after)
	mut out_frame := map[string]json2.Any{}
	out_before := if has_real_frame { real_out_before } else { '0' }
	out_after := if has_real_frame {
		real_out_after
	} else if 'out' in observed_writes {
		'mutated:${int_sec}'
	} else {
		'0'
	}
	out_frame['before'] = json2.Any(out_before)
	out_frame['after'] = json2.Any(out_after)
	mut budget_frame := map[string]json2.Any{}
	budget_frame['before'] = json2.Any('0')
	budget_after := if 'budget' in observed_writes { 'mutated:${int_out}' } else { '0' }
	budget_frame['after'] = json2.Any(budget_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['cache'] = json2.Any(cache_frame)
	frame_map['out'] = json2.Any(out_frame)
	frame_map['budget'] = json2.Any(budget_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			frame_json.free()
			if !has_real_frame {
				cache_after.free()
				out_after.free()
			}
			if real_cache_before.len > 0 {
				real_cache_before.free()
			}
			if real_cache_after.len > 0 {
				real_cache_after.free()
			}
			if real_out_before.len > 0 {
				real_out_before.free()
			}
			if real_out_after.len > 0 {
				real_out_after.free()
			}
			budget_after.free()
			cache_frame.free()
			out_frame.free()
			budget_frame.free()
			frame_map.free()
		}
	}
	ctx.check_frame(case_id, frame_json)!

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

fn test_compute_plan_exec_contract() ! {
	cases := [
		'compile-config-unset-policies-rejected',
		'compile-fuse-scale-add-exact-refinement',
		'compile-fuse-matmul-add-exact-refinement',
		'compile-no-fusion-when-multi-use-or-output',
		'compile-fma-contraction-policy',
		'compile-cross-device-forbid-implicit-vs-insert-transfers',
		'compile-reuses-kernel-cache-across-plans',
		'execute-plan-reusable-across-multiple-runs',
		'execute-plan-with-budget-limit-exceeded-atomic',
		'execute-plan-error-atomicity-nan-cancel-and-overlap',
		'execute-non-cpu-plan-fails-closed',
		'compile-scheduling-policy-unset-rejected',
		'compile-min-peak-memory-best-fit-reduces-peak-bit-exact',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'compute-plan-exec'
		test:     'tools.drift.tests.compute_plan_exec_drift_test#test_compute_plan_exec_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_plan_exec_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
