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

struct OracleFreeHole {
	start u64
	end   u64
}

fn oracle_align_up_u64(val u64, align u64) u64 {
	rem := val % align
	if rem == 0 {
		return val
	}
	return val + (align - rem)
}

// Independent O(N^3) first-fit reference oracle matching v0.1.0 semantics.
fn oracle_first_fit_n3(assignments []BufferAssignment) ([]u64, u64) {
	n := assignments.len
	mut offsets := []u64{len: n, cap: n, init: 0}
	mut ws := []int{cap: n}
	defer {
		unsafe { ws.free() }
	}
	for i := 0; i < n; i++ {
		if assignments[i].is_workspace && assignments[i].aligned_size > 0 {
			ws << i
		}
	}
	for i := 1; i < ws.len; i++ {
		key := ws[i]
		ka := assignments[key]
		mut j := i - 1
		for j >= 0 {
			jb := assignments[ws[j]]
			swap := jb.first_step > ka.first_step
				|| (jb.first_step == ka.first_step && jb.aligned_size < ka.aligned_size)
				|| (jb.first_step == ka.first_step && jb.aligned_size == ka.aligned_size
					&& jb.node_id > ka.node_id)
			if !swap {
				break
			}
			ws[j + 1] = ws[j]
			j--
		}
		ws[j + 1] = key
	}
	mut placed := []int{cap: ws.len}
	defer {
		unsafe { placed.free() }
	}
	mut cands := []u64{cap: ws.len + 1}
	defer {
		unsafe { cands.free() }
	}
	mut peak := u64(0)
	for idx in ws {
		cur := assignments[idx]
		cands.clear()
		cands << 0
		for p_idx in placed {
			p := assignments[p_idx]
			if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
				cands << offsets[p_idx] + p.aligned_size
			}
		}
		mut has_best := false
		mut best_off := u64(0)
		for cand in cands {
			cand_end := cand + cur.aligned_size
			mut ok_cand := true
			for p_idx in placed {
				p := assignments[p_idx]
				if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
					p_start := offsets[p_idx]
					p_end := p_start + p.aligned_size
					if !(cand_end <= p_start || p_end <= cand) {
						ok_cand = false
						break
					}
				}
			}
			if ok_cand && (!has_best || cand < best_off) {
				has_best = true
				best_off = cand
			}
		}
		offsets[idx] = best_off
		if best_off + cur.aligned_size > peak {
			peak = best_off + cur.aligned_size
		}
		placed << idx
	}
	return offsets, peak
}

// Independent coalesced-free-hole reference oracle for .greedy_best_fit.
// Explicitly constructs the complement free-hole list on [0, max_occ_end) via iterative
// interval subtraction (completely independent of SUT's OccupiedSpan sweep), verifies strict
// coalescing, and selects the smallest compatible aligned free hole with lowest-offset tie-break.
fn oracle_coalesced_best_fit(assignments []BufferAssignment, align u64) ([]u64, u64) {
	n := assignments.len
	mut offsets := []u64{len: n, cap: n, init: 0}
	mut ws := []int{cap: n}
	defer {
		unsafe { ws.free() }
	}
	for i := 0; i < n; i++ {
		if assignments[i].is_workspace && assignments[i].aligned_size > 0 {
			ws << i
		}
	}
	for i := 1; i < ws.len; i++ {
		key := ws[i]
		ka := assignments[key]
		ka_life := ka.last_step - ka.first_step
		mut j := i - 1
		for j >= 0 {
			jb := assignments[ws[j]]
			jb_life := jb.last_step - jb.first_step
			swap := jb.aligned_size < ka.aligned_size
				|| (jb.aligned_size == ka.aligned_size && jb_life < ka_life)
				|| (jb.aligned_size == ka.aligned_size && jb_life == ka_life
					&& jb.first_step > ka.first_step)
				|| (jb.aligned_size == ka.aligned_size && jb_life == ka_life
					&& jb.first_step == ka.first_step && jb.node_id > ka.node_id)
			if !swap {
				break
			}
			ws[j + 1] = ws[j]
			j--
		}
		ws[j + 1] = key
	}

	mut placed := []int{cap: ws.len}
	defer {
		unsafe { placed.free() }
	}
	mut peak := u64(0)
	for idx in ws {
		cur := assignments[idx]
		mut max_occ_end := u64(0)
		for p_idx in placed {
			p := assignments[p_idx]
			if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
				p_end := offsets[p_idx] + p.aligned_size
				if p_end > max_occ_end {
					max_occ_end = p_end
				}
			}
		}
		mut holes := []OracleFreeHole{cap: ws.len + 2}
		if max_occ_end > 0 {
			holes << OracleFreeHole{
				start: 0
				end:   max_occ_end
			}
			for p_idx in placed {
				p := assignments[p_idx]
				if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
					ps := offsets[p_idx]
					pe := ps + p.aligned_size
					mut next_holes := []OracleFreeHole{cap: holes.len + 2}
					for h in holes {
						if pe <= h.start || ps >= h.end {
							next_holes << h
						} else {
							if ps > h.start {
								next_holes << OracleFreeHole{
									start: h.start
									end:   ps
								}
							}
							if pe < h.end {
								next_holes << OracleFreeHole{
									start: pe
									end:   h.end
								}
							}
						}
					}
					unsafe {
						holes.free()
						holes = next_holes
					}
				}
			}
		}
		// Verify strict coalescing invariant of the independent free-hole list.
		for hi := 0; hi + 1 < holes.len; hi++ {
			assert holes[hi].end < holes[hi + 1].start
		}
		mut found := false
		mut best_sz := u64(0)
		mut best_off := u64(0)
		for h in holes {
			al_start := oracle_align_up_u64(h.start, align)
			if h.end > al_start {
				hsz := h.end - al_start
				if hsz >= cur.aligned_size {
					if !found || hsz < best_sz || (hsz == best_sz && al_start < best_off) {
						found = true
						best_sz = hsz
						best_off = al_start
					}
				}
			}
		}
		unsafe { holes.free() }
		if !found {
			best_off = oracle_align_up_u64(max_occ_end, align)
		}
		offsets[idx] = best_off
		if best_off + cur.aligned_size > peak {
			peak = best_off + cur.aligned_size
		}
		placed << idx
	}
	return offsets, peak
}

// Independent reference oracle for .min_peak_memory topological ordering (no CSR, no swap-remove).
fn oracle_min_peak_memory_order(g &ComputeGraph, align u64) ![]int {
	n := g.node_count()
	mut infos := []GraphNodeInfo{len: n, cap: n}
	defer {
		unsafe { infos.free() }
	}
	for i := 0; i < n; i++ {
		infos[i] = g.node_info(i)!
	}
	mut scheduled := []bool{len: n, cap: n, init: false}
	defer {
		unsafe { scheduled.free() }
	}
	mut rem_uses := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { rem_uses.free() }
	}
	for i := 0; i < n; i++ {
		nd := infos[i]
		if nd.input_count >= 1 {
			rem_uses[nd.in0]++
		}
		if nd.input_count >= 2 {
			rem_uses[nd.in1]++
		}
		if nd.input_count >= 3 {
			rem_uses[nd.in2]++
		}
	}
	mut order := []int{cap: n}
	for _ in 0 .. n {
		mut best_id := -1
		mut best_is_inp := false
		mut best_fr := u64(0)
		mut best_al := u64(0)
		for i := 0; i < n; i++ {
			if scheduled[i] {
				continue
			}
			nd := infos[i]
			mut ready := true
			if nd.input_count >= 1 && !scheduled[nd.in0] {
				ready = false
			}
			if nd.input_count >= 2 && !scheduled[nd.in1] {
				ready = false
			}
			if nd.input_count >= 3 && !scheduled[nd.in2] {
				ready = false
			}
			if !ready {
				continue
			}
			is_inp := nd.op == .input
			al := if is_inp || nd.payload_size == 0 {
				u64(0)
			} else if align <= 1 {
				nd.payload_size
			} else {
				oracle_align_up_u64(nd.payload_size, align)
			}
			mut fr := u64(0)
			if !is_inp {
				for p_idx := 0; p_idx < n; p_idx++ {
					if infos[p_idx].op == .input || infos[p_idx].is_output {
						continue
					}
					mut uses_here := 0
					if nd.input_count >= 1 && nd.in0 == p_idx {
						uses_here++
					}
					if nd.input_count >= 2 && nd.in1 == p_idx {
						uses_here++
					}
					if nd.input_count >= 3 && nd.in2 == p_idx {
						uses_here++
					}
					if uses_here > 0 && rem_uses[p_idx] == uses_here {
						p_sz := if infos[p_idx].payload_size == 0 {
							u64(0)
						} else if align <= 1 {
							infos[p_idx].payload_size
						} else {
							oracle_align_up_u64(infos[p_idx].payload_size, align)
						}
						fr += p_sz
					}
				}
			}
			mut better := false
			if best_id < 0 {
				better = true
			} else if is_inp != best_is_inp {
				better = is_inp
			} else if is_inp {
				better = i < best_id
			} else {
				c_nn := fr >= al
				b_nn := best_fr >= best_al
				if c_nn != b_nn {
					better = c_nn
				} else if c_nn {
					cn := fr - al
					bn := best_fr - best_al
					better = cn > bn || (cn == bn && i < best_id)
				} else {
					cg := al - fr
					bg := best_al - best_fr
					better = cg < bg || (cg == bg && i < best_id)
				}
			}
			if better {
				best_id = i
				best_is_inp = is_inp
				best_fr = fr
				best_al = al
			}
		}
		assert best_id >= 0
		scheduled[best_id] = true
		order << best_id
		nd := infos[best_id]
		if nd.input_count >= 1 {
			rem_uses[nd.in0]--
		}
		if nd.input_count >= 2 {
			rem_uses[nd.in1]--
		}
		if nd.input_count >= 3 {
			rem_uses[nd.in2]--
		}
	}
	return order
}

// Independent O(N^2) min-ID topological order oracle (no CSR, no swap-remove).
fn oracle_min_id_order(g &ComputeGraph) ![]int {
	n := g.node_count()
	mut infos := []GraphNodeInfo{len: n, cap: n}
	defer {
		unsafe { infos.free() }
	}
	for i := 0; i < n; i++ {
		infos[i] = g.node_info(i)!
	}
	mut done := []bool{len: n, cap: n, init: false}
	defer {
		unsafe { done.free() }
	}
	mut order := []int{cap: n}
	for _ in 0 .. n {
		mut pick := -1
		for i := 0; i < n; i++ {
			if done[i] {
				continue
			}
			nd := infos[i]
			mut ok := true
			if nd.input_count >= 1 && !done[nd.in0] {
				ok = false
			}
			if nd.input_count >= 2 && !done[nd.in1] {
				ok = false
			}
			if nd.input_count >= 3 && !done[nd.in2] {
				ok = false
			}
			if ok {
				pick = i
				break
			}
		}
		assert pick >= 0
		done[pick] = true
		order << pick
	}
	return order
}

// Completely independent liveness & aligned-size oracle builder from GraphNodeInfo + order
// (never inherits production MemoryPlan intervals). Uses executable-step coordinates.
fn oracle_build_assignments(g &ComputeGraph, order []int, align u64) ![]BufferAssignment {
	n := g.node_count()
	mut infos := []GraphNodeInfo{len: n, cap: n}
	defer {
		unsafe { infos.free() }
	}
	for i := 0; i < n; i++ {
		infos[i] = g.node_info(i)!
	}
	mut step_of := []int{len: n, cap: n, init: -1}
	defer {
		unsafe { step_of.free() }
	}
	mut exec_steps := 0
	for nid in order {
		if infos[nid].op != .input {
			step_of[nid] = exec_steps
			exec_steps++
		}
	}
	mut out := []BufferAssignment{len: n, cap: n}
	for i := 0; i < n; i++ {
		u := infos[i]
		if u.op == .input {
			out[i] = BufferAssignment{
				node_id:      u.id
				offset:       0
				size_bytes:   u.payload_size
				aligned_size: 0
				first_step:   -1
				last_step:    -1
				is_workspace: false
			}
			continue
		}
		sz := u.payload_size
		asz := if sz > 0 { oracle_align_up_u64(sz, align) } else { u64(0) }
		first := step_of[u.id]
		mut last := first
		if u.is_output {
			last = exec_steps
		} else {
			for j := 0; j < n; j++ {
				v := infos[j]
				if v.op == .input {
					continue
				}
				used := (v.input_count >= 1 && v.in0 == u.id)
					|| (v.input_count >= 2 && v.in1 == u.id)
					|| (v.input_count >= 3 && v.in2 == u.id)
				if used && step_of[v.id] > last {
					last = step_of[v.id]
				}
			}
		}
		out[i] = BufferAssignment{
			node_id:      u.id
			offset:       0
			size_bytes:   sz
			aligned_size: asz
			first_step:   first
			last_step:    last
			is_workspace: sz > 0
		}
	}
	return out
}

fn populate_hetero_law_graph(mut g ComputeGraph, mut rng SplitMix64, n_ops int) ! {
	dev := tensor.cpu_device()
	widths := [4, 12, 32, 64]!
	mut proj := []int{len: 16, cap: 16, init: -1}
	defer {
		unsafe { proj.free() }
	}
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			proj[r * 4 + c] = g.add_input(tensor.shape_2d(widths[r], widths[c])!, .f64,
				.row_major, dev)!
		}
	}
	mut w0 := []int{cap: n_ops + 4}
	mut w1 := []int{cap: n_ops + 4}
	mut w2 := []int{cap: n_ops + 4}
	mut w3 := []int{cap: n_ops + 4}
	defer {
		unsafe {
			w0.free()
			w1.free()
			w2.free()
			w3.free()
		}
	}
	w0 << g.add_input(tensor.shape_2d(2, widths[0])!, .f64, .row_major, dev)!
	w1 << g.add_input(tensor.shape_2d(2, widths[1])!, .f64, .row_major, dev)!
	w2 << g.add_input(tensor.shape_2d(2, widths[2])!, .f64, .row_major, dev)!
	w3 << g.add_input(tensor.shape_2d(2, widths[3])!, .f64, .row_major, dev)!

	for _ in 0 .. n_ops {
		kind := rng.next_int(4)
		wc := rng.next_int(4)
		if kind == 0 {
			swc := rng.next_int(4)
			src := match swc {
				0 { w0[rng.next_int(w0.len)] }
				1 { w1[rng.next_int(w1.len)] }
				2 { w2[rng.next_int(w2.len)] }
				else { w3[rng.next_int(w3.len)] }
			}
			nid := g.add_binary(.matmul, src, proj[swc * 4 + wc], OpParams{})!
			match wc {
				0 { w0 << nid }
				1 { w1 << nid }
				2 { w2 << nid }
				else { w3 << nid }
			}
		} else if kind == 1 {
			p0, p1 := match wc {
				0 { w0[w0.len - 1], w0[rng.next_int(w0.len)] }
				1 { w1[w1.len - 1], w1[rng.next_int(w1.len)] }
				2 { w2[w2.len - 1], w2[rng.next_int(w2.len)] }
				else { w3[w3.len - 1], w3[rng.next_int(w3.len)] }
			}
			nid := g.add_binary(.add, p0, p1, OpParams{})!
			match wc {
				0 { w0 << nid }
				1 { w1 << nid }
				2 { w2 << nid }
				else { w3 << nid }
			}
		} else if kind == 2 {
			src := match wc {
				0 { w0[w0.len - 1] }
				1 { w1[w1.len - 1] }
				2 { w2[w2.len - 1] }
				else { w3[w3.len - 1] }
			}
			nid := g.add_unary(.relu, src, OpParams{})!
			match wc {
				0 { w0 << nid }
				1 { w1 << nid }
				2 { w2 << nid }
				else { w3 << nid }
			}
		} else {
			src := match wc {
				0 { w0[w0.len - 1] }
				1 { w1[w1.len - 1] }
				2 { w2[w2.len - 1] }
				else { w3[w3.len - 1] }
			}
			nid := g.add_unary(.scale, src, OpParams{ scalar_f64: 0.5 })!
			match wc {
				0 { w0 << nid }
				1 { w1 << nid }
				2 { w2 << nid }
				else { w3 << nid }
			}
		}
	}
	// Add one dead (unconsumed non-output) node and mark both an intermediate and a terminal output.
	_ = g.add_unary(.relu, w1[w1.len - 1], OpParams{})!
	if w2.len > 1 {
		g.mark_output(w2[w2.len / 2])!
	}
	g.mark_output(w0[w0.len - 1])!
	g.mark_output(w3[w3.len - 1])!
}

fn verify_best_fit_and_first_fit_trial(mut rng SplitMix64, trial int, align u64) ! {
	n_ops := 20 + (trial % 4) * 6
	mut g := new_graph(GraphConfig{ max_nodes: n_ops + 32 })!
	defer {
		g.destroy()
	}
	populate_hetero_law_graph(mut g, mut rng, n_ops)!

	mut mp_ff := plan_memory(&g, MemoryPlannerConfig{
		alignment:       align
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_ff.destroy()
	}
	mut mp_bf := plan_memory(&g, MemoryPlannerConfig{
		alignment:       align
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_bf.destroy()
	}
	assert oracle_verify_disjoint_and_aligned(&mp_ff)
	assert oracle_verify_disjoint_and_aligned(&mp_bf)
	assert mp_bf.peak_bytes() <= mp_bf.unoptimized_bytes()

	// Build assignments completely independently from graph metadata + independent min-ID order.
	ord_ref := oracle_min_id_order(&g)!
	defer {
		unsafe { ord_ref.free() }
	}
	asg := oracle_build_assignments(&g, ord_ref, align)!
	defer {
		unsafe { asg.free() }
	}
	ff_offs, ff_peak := oracle_first_fit_n3(asg)
	defer {
		unsafe { ff_offs.free() }
	}
	bf_offs, bf_peak := oracle_coalesced_best_fit(asg, align)
	defer {
		unsafe { bf_offs.free() }
	}

	n := g.node_count()
	assert mp_ff.assignment_count() == n
	assert mp_bf.assignment_count() == n
	assert mp_ff.peak_bytes() == ff_peak
	assert mp_bf.peak_bytes() == bf_peak
	for i := 0; i < n; i++ {
		exp := asg[i]
		af := mp_ff.assignment_at(i)!
		ab := mp_bf.assignment_at(i)!
		assert af.node_id == exp.node_id && ab.node_id == exp.node_id
		assert af.size_bytes == exp.size_bytes && ab.size_bytes == exp.size_bytes
		assert af.aligned_size == exp.aligned_size && ab.aligned_size == exp.aligned_size
		assert af.first_step == exp.first_step && ab.first_step == exp.first_step
		assert af.last_step == exp.last_step && ab.last_step == exp.last_step
		assert af.is_workspace == exp.is_workspace && ab.is_workspace == exp.is_workspace
		assert af.offset == ff_offs[i]
		assert ab.offset == bf_offs[i]
	}
}

// Law 7 (AD-20): Independent liveness + coalesced-free-hole oracle for .greedy_best_fit AND
// exact zero-drift O(N^3) parity oracle for .greedy_first_fit.
fn test_law_best_fit_coalesced_hole_oracle_and_first_fit_parity() ! {
	mut rng := SplitMix64{
		state: u64(0x202612160020)
	}
	aligns := [u64(16), 64, 128]!
	for trial := 0; trial < 18; trial++ {
		verify_best_fit_and_first_fit_trial(mut rng, trial, aligns[trial % aligns.len])!
	}
}

fn verify_min_peak_schedule_trial(mut rng SplitMix64, trial int) ! {
	n_ops := 18 + (trial % 3) * 6
	mut g := new_graph(GraphConfig{ max_nodes: n_ops + 32 })!
	defer {
		g.destroy()
	}
	populate_hetero_law_graph(mut g, mut rng, n_ops)!
	ord_sut := topological_order_with_policy(&g, .min_peak_memory)!
	defer {
		unsafe { ord_sut.free() }
	}
	ord_ref := oracle_min_peak_memory_order(&g, 1)!
	defer {
		unsafe { ord_ref.free() }
	}
	assert ord_sut.len == ord_ref.len
	for i := 0; i < ord_sut.len; i++ {
		assert ord_sut[i] == ord_ref[i]
	}
	mut pos := []int{len: g.node_count(), cap: g.node_count(), init: -1}
	defer {
		unsafe { pos.free() }
	}
	for idx, nid in ord_sut {
		pos[nid] = idx
	}
	for i := 0; i < g.node_count(); i++ {
		info := g.node_info(i)!
		if info.input_count >= 1 {
			assert pos[info.in0] < pos[i]
		}
		if info.input_count >= 2 {
			assert pos[info.in1] < pos[i]
		}
		if info.input_count >= 3 {
			assert pos[info.in2] < pos[i]
		}
	}

	mut mp_mpm := plan_memory_with_schedule(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	}, .min_peak_memory)!
	defer {
		mp_mpm.destroy()
	}
	assert oracle_verify_disjoint_and_aligned(&mp_mpm)

	// Fully independent schedule(64) -> liveness(first_step, last_step) -> coalesced best-fit oracle.
	ord_ref64 := oracle_min_peak_memory_order(&g, 64)!
	defer {
		unsafe { ord_ref64.free() }
	}
	asg_ref64 := oracle_build_assignments(&g, ord_ref64, 64)!
	defer {
		unsafe { asg_ref64.free() }
	}
	bf_offs64, bf_peak64 := oracle_coalesced_best_fit(asg_ref64, 64)
	defer {
		unsafe { bf_offs64.free() }
	}
	assert mp_mpm.peak_bytes() == bf_peak64
	for i := 0; i < g.node_count(); i++ {
		exp := asg_ref64[i]
		got := mp_mpm.assignment_at(i)!
		assert got.node_id == exp.node_id
		assert got.size_bytes == exp.size_bytes
		assert got.aligned_size == exp.aligned_size
		assert got.first_step == exp.first_step
		assert got.last_step == exp.last_step
		assert got.is_workspace == exp.is_workspace
		assert got.offset == bf_offs64[i]
	}
}

fn verify_compiled_combo_parity(gexec &ComputeGraph, cpu_prof compute.DeviceCostProfile, mut cache KernelCache, ctx &bctx.Context, x_id int, w1_id int, w2_id int, b_id int, sp SchedulingPolicy, rp ReusePolicy, ins []tensor.TensorView[f64], ref_out &tensor.Tensor[f64], mut cur_out tensor.Tensor[f64], mut cur_ov []tensor.TensorMutView[f64]) ! {
	mut ep := compile_for_device(gexec, cpu_prof, CompileConfig{
		fp_mode:           .strict
		nan_policy:        .reject
		fusion_policy:     .preserve_numerics
		transfer_policy:   .forbid_implicit
		selection:         compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:     MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    rp
			workspace_limit: resources.unlimited_limit()
		}
		scheduling_policy: sp
	}, mut cache)!
	defer {
		ep.destroy()
	}
	assert ep.memory_plan_non_overlapping()
	assert ep.fused_op_count() == 3
	mut step_seen := []bool{len: gexec.node_count(), cap: gexec.node_count(), init: false}
	defer {
		unsafe { step_seen.free() }
	}
	step_seen[x_id] = true
	step_seen[w1_id] = true
	step_seen[w2_id] = true
	step_seen[b_id] = true
	for si := 0; si < ep.step_count(); si++ {
		st := ep.step_at(si)!
		if st.input_count >= 1 {
			assert step_seen[st.in0]
		}
		if st.input_count >= 2 {
			assert step_seen[st.in1]
		}
		if st.input_count >= 3 {
			assert step_seen[st.in2]
		}
		step_seen[st.node_id] = true
	}

	_ = ep.execute_f64(ctx, ins, mut cur_ov)!
	for r := i64(0); r < 4; r++ {
		for c := i64(0); c < 8; c++ {
			assert math.f64_bits(ref_out.at_2d(r, c)!) == math.f64_bits(cur_out.at_2d(r,
				c)!)
		}
	}
}

// Law 8 (AD-21): Independent .min_peak_memory topological order oracle, DAG validity,
// and bit-exact execute_f64 parity across all {SchedulingPolicy} x {ReusePolicy} combinations.
fn test_law_min_peak_memory_schedule_validity_and_execution_parity() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 128, eviction: .lru })!
	defer {
		cache.destroy()
	}
	ctx := bctx.background()
	mut rng := SplitMix64{
		state: u64(0x202612160021)
	}

	// Part A: Exact schedule agreement with independent oracle on 12 random heterogeneous DAGs.
	for trial := 0; trial < 12; trial++ {
		verify_min_peak_schedule_trial(mut rng, trial)!
	}

	// Part B: Bit-exact execute_f64 parity across all 4 {SchedulingPolicy} x {ReusePolicy}
	// combinations on a multi-branch fused U-Net/diamond graph (with scale+add & matmul+add fusion).
	dev := tensor.cpu_device()
	mut gexec := new_graph(GraphConfig{ max_nodes: 64 })!
	defer {
		gexec.destroy()
	}
	s_x := tensor.shape_2d(4, 8)!
	s_w1 := tensor.shape_2d(8, 16)!
	s_w2 := tensor.shape_2d(16, 8)!
	s_b := tensor.shape_1d(8)!
	x_id := gexec.add_input(s_x, .f64, .row_major, dev)!
	w1_id := gexec.add_input(s_w1, .f64, .row_major, dev)!
	w2_id := gexec.add_input(s_w2, .f64, .row_major, dev)!
	b_id := gexec.add_input(s_b, .f64, .row_major, dev)!

	// 3 parallel heterogeneous branches built BFS (with fusible matmul+add and scale+add).
	b0_1 := gexec.add_binary(.matmul, x_id, w1_id, OpParams{})!
	b1_1 := gexec.add_unary(.scale, x_id, OpParams{ scalar_f64: 1.75 })!
	b2_1 := gexec.add_binary(.matmul, x_id, w1_id, OpParams{})!
	b0_2 := gexec.add_unary(.relu, b0_1, OpParams{})!
	b1_2 := gexec.add_binary(.add, b1_1, x_id, OpParams{})!
	b2_2 := gexec.add_unary(.scale, b2_1, OpParams{ scalar_f64: -0.5 })!
	b0_3 := gexec.add_binary(.matmul, b0_2, w2_id, OpParams{})!
	b0_4 := gexec.add_binary(.add, b0_3, b_id, OpParams{})!
	b2_3 := gexec.add_binary(.matmul, gexec.add_unary(.relu, b2_2, OpParams{})!, w2_id,
		OpParams{})!
	b2_4 := gexec.add_binary(.add, b2_3, b_id, OpParams{})!
	j01 := gexec.add_binary(.add, b0_4, b1_2, OpParams{})!
	out_id := gexec.add_binary(.add, j01, b2_4, OpParams{})!
	gexec.mark_output(out_id)!

	mut vx := []f64{len: 32, cap: 32}
	mut vw1 := []f64{len: 128, cap: 128}
	mut vw2 := []f64{len: 128, cap: 128}
	mut vb := []f64{len: 8, cap: 8}
	defer {
		unsafe {
			vx.free()
			vw1.free()
			vw2.free()
			vb.free()
		}
	}
	for i := 0; i < 32; i++ {
		vx[i] = f64(rng.next_int(11) - 5) * 0.25
	}
	for i := 0; i < 128; i++ {
		vw1[i] = f64(rng.next_int(9) - 4) * 0.125
		vw2[i] = f64(rng.next_int(9) - 4) * 0.125
	}
	for i := 0; i < 8; i++ {
		vb[i] = f64(i - 3) * 0.5
	}
	mut tx := tensor.from_slice[f64](vx, s_x, .row_major)!
	defer {
		tx.destroy()
	}
	mut tw1 := tensor.from_slice[f64](vw1, s_w1, .row_major)!
	defer {
		tw1.destroy()
	}
	mut tw2 := tensor.from_slice[f64](vw2, s_w2, .row_major)!
	defer {
		tw2.destroy()
	}
	mut tb := tensor.from_slice[f64](vb, s_b, .row_major)!
	defer {
		tb.destroy()
	}
	mut ins := [tx.as_view()!, tw1.as_view()!, tw2.as_view()!, tb.as_view()!]
	defer {
		unsafe { ins.free() }
	}

	mut ref_out := tensor.zeros[f64](s_x, .row_major)!
	defer {
		ref_out.destroy()
	}
	mut cur_out := tensor.zeros[f64](s_x, .row_major)!
	defer {
		cur_out.destroy()
	}
	mut ref_ov := [ref_out.as_mut_view()!]
	defer {
		unsafe { ref_ov.free() }
	}
	mut cur_ov := [cur_out.as_mut_view()!]
	defer {
		unsafe { cur_ov.free() }
	}

	mut ep_ref := compile_for_device(&gexec, cpu_prof, CompileConfig{
		fp_mode:           .strict
		nan_policy:        .reject
		fusion_policy:     .none
		transfer_policy:   .forbid_implicit
		selection:         compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:     MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .no_reuse
			workspace_limit: resources.unlimited_limit()
		}
		scheduling_policy: .min_id_topological
	}, mut cache)!
	defer {
		ep_ref.destroy()
	}
	_ = ep_ref.execute_f64(&ctx, ins, mut ref_ov)!

	scheds := [SchedulingPolicy.min_id_topological, .min_peak_memory]!
	reuses := [ReusePolicy.no_reuse, .greedy_first_fit, .greedy_best_fit]!
	for sp in scheds {
		for rp in reuses {
			verify_compiled_combo_parity(&gexec, cpu_prof, mut cache, &ctx, x_id, w1_id,
				w2_id, b_id, sp, rp, ins, &ref_out, mut cur_out, mut cur_ov)!
		}
	}
}
