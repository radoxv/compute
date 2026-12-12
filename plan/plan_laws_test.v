module plan

import base.context as bctx
import base.errors
import base.resources
import compute
import math
import tensor

struct SplitMix64 {
mut:
	state u64
}

fn (mut r SplitMix64) next_u64() u64 {
	r.state += u64(0x9e3779b97f4a7c15)
	mut z := r.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut r SplitMix64) next_int(bound int) int {
	return int(r.next_u64() % u64(bound))
}

fn run_graph_law_trial(mut rng SplitMix64, s tensor.Shape, dev tensor.Device) ! {
	mut g := new_graph(GraphConfig{ max_nodes: 32 })!
	defer {
		g.destroy()
	}
	_ = g.add_input(s, .f64, .row_major, dev)!
	_ = g.add_input(s, .f64, .row_major, dev)!
	num_ops := 4 + rng.next_int(8)
	for _ in 0 .. num_ops {
		cur_n := g.node_count()
		if rng.next_int(2) == 0 {
			src := rng.next_int(cur_n)
			_ = g.add_unary(.scale, src, OpParams{ scalar_f64: 1.5 })!
		} else {
			lhs := rng.next_int(cur_n)
			rhs := rng.next_int(cur_n)
			_ = g.add_binary(.add, lhs, rhs, OpParams{})!
		}
	}
	last_id := g.node_count() - 1
	g.mark_output(last_id)!
	g.validate()!

	order := topological_order(&g)!
	defer {
		unsafe { order.free() }
	}
	mut pos := []int{len: g.node_count(), cap: g.node_count(), init: -1}
	defer {
		unsafe { pos.free() }
	}
	for idx, nid in order {
		pos[nid] = idx
	}
	for nid := 0; nid < g.node_count(); nid++ {
		info := g.node_info(nid)!
		if info.input_count >= 1 {
			assert pos[info.in0] < pos[nid]
		}
		if info.input_count >= 2 {
			assert pos[info.in1] < pos[nid]
		}
	}

	// Rewire node 2 to depend on itself -> guaranteed cycle!
	before := g.node_info(2)!
	if before.input_count == 1 {
		if _ := g.set_unary_input(2, 2) {
			assert false
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			assert code == err_cycle_detected
		}
	} else {
		if _ := g.set_binary_inputs(2, 2, before.in1) {
			assert false
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			assert code == err_cycle_detected
		}
	}
	after := g.node_info(2)!
	assert after.in0 == before.in0 && after.in1 == before.in1
}

// Law 1: DAG acyclicity & error atomicity on random DAGs and cycle/conflict rewires.
fn test_law_dag_acyclicity_and_rewire_atomicity() ! {
	mut rng := SplitMix64{
		state: u64(0x202612120001)
	}
	s := tensor.shape_1d(4)!
	dev := tensor.cpu_device()

	for trial := 0; trial < 20; trial++ {
		run_graph_law_trial(mut rng, s, dev)!
	}
}

// Law 2 & Law 3: Brute-force byte-interval overlap oracle + reuse boundedness.
fn oracle_verify_disjoint_and_aligned(mp &MemoryPlan) bool {
	align := mp.alignment()
	n := mp.assignment_count()
	for i := 0; i < n; i++ {
		a := mp.assignment_at(i) or {
			errors.destroy_error(err)
			return false
		}
		if a.size_bytes == 0 && a.is_workspace {
			return false
		}
		if !a.is_workspace {
			continue
		}
		if a.offset % align != 0 {
			return false
		}
		for j := i + 1; j < n; j++ {
			b := mp.assignment_at(j) or {
				errors.destroy_error(err)
				return false
			}
			if !b.is_workspace {
				continue
			}
			live_overlap := !(a.last_step < b.first_step || b.last_step < a.first_step)
			if live_overlap {
				a0 := a.offset
				a1 := a.offset + a.aligned_size
				b0 := b.offset
				b1 := b.offset + b.aligned_size
				if a0 < b1 && b0 < a1 {
					return false
				}
			}
		}
	}
	return true
}

fn test_law_memory_planner_safety_and_reuse_boundedness() ! {
	mut rng := SplitMix64{
		state: u64(0x202612120002)
	}
	s := tensor.shape_1d(8)!
	dev := tensor.cpu_device()

	for _ in 0 .. 15 {
		mut g := new_graph(GraphConfig{ max_nodes: 24 })!
		_ = g.add_input(s, .f64, .row_major, dev)!
		for _ in 0 .. 6 {
			cur := g.node_count()
			if rng.next_int(2) == 0 {
				_ = g.add_unary(.relu, rng.next_int(cur), OpParams{})!
			} else {
				_ = g.add_binary(.add, rng.next_int(cur), rng.next_int(cur), OpParams{})!
			}
		}
		g.mark_output(g.node_count() - 1)!

		mut mp_nr := plan_memory(&g, MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .no_reuse
			workspace_limit: resources.unlimited_limit()
		})!
		mut mp_ff := plan_memory(&g, MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(mp_nr.peak_bytes())
		})!

		assert oracle_verify_disjoint_and_aligned(&mp_nr)
		assert oracle_verify_disjoint_and_aligned(&mp_ff)
		assert mp_nr.peak_bytes() == mp_nr.unoptimized_bytes()
		assert mp_ff.peak_bytes() <= mp_nr.peak_bytes()

		mp_ff.destroy()
		mp_nr.destroy()
		g.destroy()
	}

	// Sequential chain of 4 non-empty intermediates -> strict <
	mut chain := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		chain.destroy()
	}
	x := chain.add_input(s, .f64, .row_major, dev)!
	c1 := chain.add_unary(.scale, x, OpParams{ scalar_f64: 1.0 })!
	c2 := chain.add_unary(.relu, c1, OpParams{})!
	c3 := chain.add_unary(.scale, c2, OpParams{ scalar_f64: 2.0 })!
	c4 := chain.add_unary(.relu, c3, OpParams{})!
	chain.mark_output(c4)!

	mut ch_nr := plan_memory(&chain, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .no_reuse
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		ch_nr.destroy()
	}
	mut ch_ff := plan_memory(&chain, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		ch_ff.destroy()
	}
	assert ch_ff.peak_bytes() < ch_nr.peak_bytes()
}

// Law 4: KernelCache full-signature 13-field isolation.
fn test_law_kernel_cache_full_signature_isolation() ! {
	base_sig := KernelSignature{
		op:            .add
		dtype:         .f64
		order:         .row_major
		fp_mode:       .strict
		nan_policy:    .reject
		fusion:        .preserve_numerics
		device_kind:   .cpu
		device_id:     0
		backend:       .sse2
		isa_mask:      0x1
		rank:          2
		is_broadcast:  false
		simd_compiled: true
	}
	mut variants := []KernelSignature{cap: 14}
	defer {
		unsafe { variants.free() }
	}
	variants << base_sig
	variants << KernelSignature{
		...base_sig
		op: .scale
	}
	variants << KernelSignature{
		...base_sig
		dtype: .f32
	}
	variants << KernelSignature{
		...base_sig
		order: .col_major
	}
	variants << KernelSignature{
		...base_sig
		fp_mode: .approx
	}
	variants << KernelSignature{
		...base_sig
		nan_policy: .propagate
	}
	variants << KernelSignature{
		...base_sig
		fusion: .allow_fma_contraction
	}
	variants << KernelSignature{
		...base_sig
		device_kind: .cuda
	}
	variants << KernelSignature{
		...base_sig
		device_kind: .cuda
		device_id:   1
	}
	variants << KernelSignature{
		...base_sig
		backend: .avx2
	}
	variants << KernelSignature{
		...base_sig
		isa_mask: 0x3
	}
	variants << KernelSignature{
		...base_sig
		rank: 3
	}
	variants << KernelSignature{
		...base_sig
		is_broadcast: true
	}
	variants << KernelSignature{
		...base_sig
		simd_compiled: false
	}

	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 32
		eviction:    .reject_full
	})!
	defer {
		cache.destroy()
	}
	for i, sig in variants {
		_ = cache.get_or_insert(sig)!
		assert cache.len() == i + 1
	}
	for i := 0; i < variants.len; i++ {
		e := cache.get(variants[i]) or {
			assert false
			return
		}
		assert e.signature.equals(variants[i])
	}
}

// Law 5 & Law 6: Fusion semantic refinement + whole-graph error atomicity.
fn test_law_fusion_refinement_and_whole_graph_atomicity() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 16
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}

	alpha := 1.0 + math.pow(2.0, -27.0)
	vx := 1.0 - math.pow(2.0, -27.0)
	vy := -1.0
	s := tensor.shape_1d(4)!

	mut g := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		g.destroy()
	}
	ix := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	iy := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	sc := g.add_unary(.scale, ix, OpParams{ scalar_f64: alpha })!
	ad := g.add_binary(.add, sc, iy, OpParams{})!
	g.mark_output(ad)!

	base_mem := MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.unlimited_limit()
	}
	mut ep_none := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .none
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   base_mem
	}, mut cache)!
	defer {
		ep_none.destroy()
	}
	mut ep_pn := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   base_mem
	}, mut cache)!
	defer {
		ep_pn.destroy()
	}

	mut tx := tensor.full[f64](s, vx, .row_major)!
	defer {
		tx.destroy()
	}
	mut ty := tensor.full[f64](s, vy, .row_major)!
	defer {
		ty.destroy()
	}
	mut out_none := tensor.zeros[f64](s, .row_major)!
	defer {
		out_none.destroy()
	}
	mut out_pn := tensor.zeros[f64](s, .row_major)!
	defer {
		out_pn.destroy()
	}

	ctx := bctx.background()
	mut ins := [tx.as_view()!, ty.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut o1 := [out_none.as_mut_view()!]
	defer {
		unsafe { o1.free() }
	}
	mut o2 := [out_pn.as_mut_view()!]
	defer {
		unsafe { o2.free() }
	}
	_ = ep_none.execute_f64(&ctx, ins, mut o1)!
	_ = ep_pn.execute_f64(&ctx, ins, mut o2)!
	for i := i64(0); i < 4; i++ {
		assert out_none.at_1d(i)! == out_pn.at_1d(i)!
		assert out_pn.at_1d(i)! == 0.0
	}

	// Budget exceeded atomicity
	mut out_pn_mv := out_pn.as_mut_view()!
	out_pn_mv.fill(77.0)!
	lim8 := resources.finite_limit(8)
	mut tiny_budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: lim8
			hard: lim8
		}
		max_active_leases: 4
	})!
	defer {
		tiny_budget.destroy()
	}
	if _ := ep_pn.execute_f64_with_budget(&ctx, ins, mut o2, mut tiny_budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert out_pn.at_1d(0)! == 77.0
}

fn run_differential_trial(trial int, cpu_prof compute.DeviceCostProfile, mut cache KernelCache, ctx &bctx.Context, mut rng SplitMix64) ! {
	s23 := tensor.shape_2d(2, 3)!
	s32 := tensor.shape_2d(3, 2)!
	s22 := tensor.shape_2d(2, 2)!

	mut g := new_graph(GraphConfig{ max_nodes: 24 })!
	defer {
		g.destroy()
	}
	a_id := g.add_input(s23, .f64, .row_major, tensor.cpu_device())!
	b_id := g.add_input(s32, .f64, .row_major, tensor.cpu_device())!
	c_id := g.add_input(s22, .f64, .row_major, tensor.cpu_device())!
	d_id := g.add_input(s22, .f64, .row_major, tensor.cpu_device())!

	// Build a 2x2 DAG mixing matmul+add (both operand orders), scale+add (both operand orders),
	// relu, scale, axpy, add.
	mm_id := g.add_binary(.matmul, a_id, b_id, OpParams{})!
	fma_id := if trial % 2 == 0 {
		g.add_binary(.add, mm_id, c_id, OpParams{})!
	} else {
		g.add_binary(.add, c_id, mm_id, OpParams{})!
	}
	sc_id := g.add_unary(.scale, d_id, OpParams{ scalar_f64: 1.5 })!
	fsa_id := if (trial / 2) % 2 == 0 {
		g.add_binary(.add, sc_id, fma_id, OpParams{})!
	} else {
		g.add_binary(.add, fma_id, sc_id, OpParams{})!
	}
	rel_id := g.add_unary(.relu, fsa_id, OpParams{})!
	ax_id := g.add_binary(.axpy, c_id, rel_id, OpParams{ scalar_f64: -0.25 })!
	g.mark_output(ax_id)!

	mut ep_base := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .none
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:   MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .no_reuse
			workspace_limit: resources.unlimited_limit()
		}
	}, mut cache)!
	defer {
		ep_base.destroy()
	}
	mut ep_opt := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:   MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.unlimited_limit()
		}
	}, mut cache)!
	defer {
		ep_opt.destroy()
	}

	mut va := []f64{len: 6, cap: 6}
	defer {
		unsafe { va.free() }
	}
	mut vb := []f64{len: 6, cap: 6}
	defer {
		unsafe { vb.free() }
	}
	mut vc := []f64{len: 4, cap: 4}
	defer {
		unsafe { vc.free() }
	}
	mut vd := []f64{len: 4, cap: 4}
	defer {
		unsafe { vd.free() }
	}
	for i := 0; i < 6; i++ {
		va[i] = f64(int(rng.next_int(11)) - 5) * 0.5
		vb[i] = f64(int(rng.next_int(11)) - 5) * 0.5
	}
	for i := 0; i < 4; i++ {
		vc[i] = f64(int(rng.next_int(11)) - 5) * 0.5
		vd[i] = f64(int(rng.next_int(11)) - 5) * 0.5
	}

	mut ta := tensor.from_slice[f64](va, s23, .row_major)!
	defer {
		ta.destroy()
	}
	mut tb := tensor.from_slice[f64](vb, s32, .row_major)!
	defer {
		tb.destroy()
	}
	mut tc := tensor.from_slice[f64](vc, s22, .row_major)!
	defer {
		tc.destroy()
	}
	mut td := tensor.from_slice[f64](vd, s22, .row_major)!
	defer {
		td.destroy()
	}
	mut out_base := tensor.zeros[f64](s22, .row_major)!
	defer {
		out_base.destroy()
	}
	mut out_opt := tensor.zeros[f64](s22, .row_major)!
	defer {
		out_opt.destroy()
	}

	mut ins := [ta.as_view()!, tb.as_view()!, tc.as_view()!, td.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut ob := [out_base.as_mut_view()!]
	defer {
		unsafe { ob.free() }
	}
	mut oo := [out_opt.as_mut_view()!]
	defer {
		unsafe { oo.free() }
	}

	_ = ep_base.execute_f64(ctx, ins, mut ob)!
	_ = ep_opt.execute_f64(ctx, ins, mut oo)!

	// Independent scalar reference evaluator:
	for r := 0; r < 2; r++ {
		for c := 0; c < 2; c++ {
			mut mm := 0.0
			for k := 0; k < 3; k++ {
				mm += va[r * 3 + k] * vb[k * 2 + c]
			}
			fma := if trial % 2 == 0 {
				mm + vc[r * 2 + c]
			} else {
				vc[r * 2 + c] + mm
			}
			sc := mul_f64_unfused(1.5, vd[r * 2 + c])
			fsa := if (trial / 2) % 2 == 0 { sc + fma } else { fma + sc }
			rel := if fsa > 0.0 { fsa } else { 0.0 }
			ax := rel + (-0.25) * vc[r * 2 + c]

			b_bits := math.f64_bits(out_base.at_2d(i64(r), i64(c))!)
			o_bits := math.f64_bits(out_opt.at_2d(i64(r), i64(c))!)
			r_bits := math.f64_bits(ax)
			assert b_bits == o_bits
			assert o_bits == r_bits
		}
	}
}

// Differential law test: mixed-op, mixed-shape DAGs comparing .none+.no_reuse vs
// .preserve_numerics+.greedy_first_fit vs an independent scalar evaluator bit-for-bit.
fn test_law_differential_mixed_ops_bit_exact() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 64
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}
	ctx := bctx.background()
	mut rng := SplitMix64{
		state: u64(0x202612120099)
	}

	for trial := 0; trial < 8; trial++ {
		run_differential_trial(trial, cpu_prof, mut cache, &ctx, mut rng)!
	}
}
