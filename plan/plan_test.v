module plan

import base.context as bctx
import base.errors
import base.resources
import compute
import math
import tensor

fn check_err_code(err IError, expected int) {
	code := errors.code_of(err)
	errors.destroy_error(err)
	assert code == expected, 'expected error ${expected}, got ${code}'
}

fn test_graph_config_and_uninit() ! {
	if _ := (GraphConfig{
		max_nodes: 0
	}).validate()
	{
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}
	if _ := (GraphConfig{
		max_nodes: -1
	}).validate()
	{
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}
	if _ := new_graph(GraphConfig{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	mut zg := ComputeGraph{}
	assert !zg.is_valid()
	s := tensor.shape_1d(4)!
	if _ := zg.add_input(s, .f64, .row_major, tensor.cpu_device()) {
		assert false
	} else {
		check_err_code(err, err_uninitialized)
	}
	if _ := zg.validate() {
		assert false
	} else {
		check_err_code(err, err_uninitialized)
	}
	zg.destroy()
	zg.destroy()
}

fn test_graph_ops_shape_dtype_and_rewire_atomic() ! {
	mut g := new_graph(GraphConfig{ max_nodes: 16 })!
	defer {
		g.destroy()
	}
	s23 := tensor.shape_2d(2, 3)!
	s34 := tensor.shape_2d(3, 4)!
	s13 := tensor.shape_2d(1, 3)!
	s4 := tensor.shape_1d(4)!
	s8 := tensor.shape_1d(8)!
	dev := tensor.cpu_device()

	a := g.add_input(s23, .f64, .row_major, dev)!
	b := g.add_input(s13, .f64, .row_major, dev)!
	c := g.add_input(s34, .f64, .row_major, dev)!
	v4 := g.add_input(s4, .f64, .row_major, dev)!
	v8 := g.add_input(s8, .f64, .row_major, dev)!

	add_n := g.add_binary(.add, a, b, OpParams{})!
	assert g.node_info(add_n)!.shape.equals(s23)

	mm_n := g.add_binary(.matmul, a, c, OpParams{})!
	assert g.node_info(mm_n)!.shape.equals(tensor.shape_2d(2, 4)!)

	sum_n := g.add_unary(.sum, mm_n, OpParams{})!
	assert g.node_info(sum_n)!.shape.rank() == 0
	assert g.node_info(sum_n)!.shape.numel() == 1

	dot_n := g.add_binary(.dot, v4, v4, OpParams{})!
	assert g.node_info(dot_n)!.shape.rank() == 0

	// Reject incompatible shapes, dtypes, NaN param, internal ops, bad arity
	if _ := g.add_binary(.dot, v4, v8, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_shape_mismatch)
	}
	if _ := g.add_binary(.matmul, a, a, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_shape_mismatch)
	}
	if _ := g.add_unary(.scale, a, OpParams{ scalar_f64: math.nan() }) {
		assert false
	} else {
		check_err_code(err, err_nan_or_inf)
	}
	if _ := g.add_unary(.input, a, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_invalid_node)
	}
	if _ := g.add_unary(.fused_scale_add, a, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_invalid_node)
	}
	if _ := g.add_unary(.add, a, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_invalid_node)
	}

	f32_in := g.add_input(s4, .f32, .row_major, dev)!
	if _ := g.add_binary(.add, v4, f32_in, OpParams{}) {
		assert false
	} else {
		check_err_code(err, err_dtype_mismatch)
	}

	// Rewire cycle rejection + downstream shape rollback
	sc := g.add_unary(.scale, v4, OpParams{ scalar_f64: 2.0 })!
	rel := g.add_unary(.relu, sc, OpParams{})!
	if _ := g.set_unary_input(sc, rel) {
		assert false
	} else {
		check_err_code(err, err_cycle_detected)
	}
	assert g.node_info(sc)!.in0 == v4

	// Valid rewire updates downstream
	g.set_unary_input(sc, v8)!
	assert g.node_info(sc)!.shape.equals(s8)
	assert g.node_info(rel)!.shape.equals(s8)
	assert g.node_info(rel)!.payload_size == 64

	// Downstream conflict rolls back atomically
	ax := g.add_binary(.axpy, rel, v8, OpParams{ scalar_f64: 1.0 })!
	if _ := g.set_unary_input(sc, v4) {
		assert false
	} else {
		check_err_code(err, err_shape_mismatch)
	}
	assert g.node_info(sc)!.in0 == v8
	assert g.node_info(rel)!.shape.equals(s8)
	_ = ax
}

fn test_scheduler_preserves_dst_on_late_cycle_across_workspace_boundary() ! {
	sizes := [32, 33]!
	for n in sizes {
		mut nodes := []GraphNode{len: n}
		mut dst := []int{len: n + 1, init: -1}
		defer {
			unsafe {
				nodes.free()
				dst.free()
			}
		}
		nodes[0] = GraphNode{ op: .input }
		for i := 1; i < n; i++ {
			nodes[i] = GraphNode{ op: .add, input_count: 2, in0: i - 1, in1: i - 1 }
		}
		no_elim := []bool{}
		nodes[n - 1].in1 = n - 1
		if _ := schedule_nodes_into(nodes, no_elim, .min_id_topological, 1, mut dst) {
			assert false, 'self edge after a schedulable prefix must be rejected'
		} else {
			check_err_code(err, err_cycle_detected)
		}
		for value in dst {
			assert value == -1
		}
		nodes[n - 1].in1 = n - 2
		assert schedule_nodes_into(nodes, no_elim, .min_id_topological, 1, mut dst)! == n
		for i := 0; i < n; i++ {
			assert dst[i] == i
		}
		assert dst[n] == -1
	}
}

fn test_graph_cycle_self_two_three_and_topo() ! {
	mut g := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		g.destroy()
	}
	s := tensor.shape_1d(4)!
	dev := tensor.cpu_device()
	x := g.add_input(s, .f64, .row_major, dev)!
	n1 := g.add_unary(.scale, x, OpParams{ scalar_f64: 1.0 })!
	n2 := g.add_unary(.relu, n1, OpParams{})!
	n3 := g.add_unary(.scale, n2, OpParams{ scalar_f64: 3.0 })!
	g.mark_output(n3)!
	if _ := g.mark_output(n3) {
		assert false
	} else {
		check_err_code(err, err_invalid_node)
	}

	if _ := g.set_unary_input(n1, n1) {
		assert false
	} else {
		check_err_code(err, err_cycle_detected)
	}
	if _ := g.set_unary_input(n1, n2) {
		assert false
	} else {
		check_err_code(err, err_cycle_detected)
	}
	if _ := g.set_unary_input(n1, n3) {
		assert false
	} else {
		check_err_code(err, err_cycle_detected)
	}
	assert g.node_info(n1)!.in0 == x

	order := topological_order(&g)!
	defer {
		unsafe { order.free() }
	}
	assert order.len == 4
	assert order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3
}

fn test_memory_planner_reuse_and_limits() ! {
	mut g := new_graph(GraphConfig{ max_nodes: 16 })!
	defer {
		g.destroy()
	}
	s := tensor.shape_1d(8)!
	dev := tensor.cpu_device()
	x := g.add_input(s, .f64, .row_major, dev)!
	n1 := g.add_unary(.scale, x, OpParams{ scalar_f64: 1.0 })!
	n2 := g.add_unary(.relu, n1, OpParams{})!
	n3 := g.add_unary(.scale, n2, OpParams{ scalar_f64: 2.0 })!
	n4 := g.add_unary(.relu, n3, OpParams{})!
	g.mark_output(n4)!

	mut mp_nr := plan_memory(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .no_reuse
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_nr.destroy()
	}
	assert mp_nr.peak_bytes() == 256
	assert mp_nr.verify_non_overlapping()

	mut mp_ff := plan_memory(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.finite_limit(256)
	})!
	defer {
		mp_ff.destroy()
	}
	assert mp_ff.peak_bytes() == 128
	assert mp_ff.reuse_savings_bytes() == 128
	assert mp_ff.verify_non_overlapping()

	if _ := plan_memory(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.finite_limit(64)
	})
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_kernel_cache_isolation_and_eviction() ! {
	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 2
		eviction:    .reject_full
	})!
	defer {
		cache.destroy()
	}
	sig_a := KernelSignature{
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
	sig_b := KernelSignature{
		op:            .add
		dtype:         .f64
		order:         .row_major
		fp_mode:       .strict
		nan_policy:    .reject
		fusion:        .preserve_numerics
		device_kind:   .cpu
		device_id:     0
		backend:       .sse2
		isa_mask:      0x2
		rank:          2
		is_broadcast:  false
		simd_compiled: true
	}
	sig_c := KernelSignature{
		op:            .scale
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
	ea := cache.get_or_insert(sig_a)!
	eb := cache.get_or_insert(sig_b)!
	assert ea.content_hash != eb.content_hash
	assert ea.compiled_tag != eb.compiled_tag
	if _ := cache.get_or_insert(sig_c) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert cache.len() == 2

	mut lru := new_kernel_cache(KernelCacheConfig{
		max_entries: 2
		eviction:    .lru
	})!
	defer {
		lru.destroy()
	}
	_ = lru.get_or_insert(sig_a)!
	_ = lru.get_or_insert(sig_b)!
	_ = lru.get(sig_a)
	_ = lru.get_or_insert(sig_c)!
	assert lru.get(sig_a) != none
	assert lru.get(sig_b) == none
	assert lru.get(sig_c) != none
}

fn test_fusion_fma_cross_device_and_atomicity() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 32
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}

	// FMA discriminator: alpha = 1 + 2^-27, x = 1 - 2^-27, y = -1.0
	alpha := 1.0 + math.pow(2.0, -27.0)
	vx := 1.0 - math.pow(2.0, -27.0)
	vy := -1.0
	s := tensor.shape_1d(2)!

	mut g := new_graph(GraphConfig{ max_nodes: 16 })!
	defer {
		g.destroy()
	}
	ix := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	iy := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	sc := g.add_unary(.scale, ix, OpParams{ scalar_f64: alpha })!
	ad := g.add_binary(.add, iy, sc, OpParams{})! // commuted order!
	g.mark_output(ad)!

	cfg_pn := CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(65536)
		}
	}
	cfg_fma := CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .allow_fma_contraction
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   cfg_pn.memory_config
	}

	mut ep_pn := compile_for_device(&g, cpu_prof, cfg_pn, mut cache)!
	defer {
		ep_pn.destroy()
	}
	mut ep_fma := compile_for_device(&g, cpu_prof, cfg_fma, mut cache)!
	defer {
		ep_fma.destroy()
	}
	assert ep_pn.fused_op_count() == 1
	assert ep_fma.fused_op_count() == 1

	mut tx := tensor.full[f64](s, vx, .row_major)!
	defer {
		tx.destroy()
	}
	mut ty := tensor.full[f64](s, vy, .row_major)!
	defer {
		ty.destroy()
	}
	mut tout := tensor.full[f64](s, 99.0, .row_major)!
	defer {
		tout.destroy()
	}

	ctx := bctx.background()
	mut ins := [tx.as_view()!, ty.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut outs := [tout.as_mut_view()!]
	defer {
		unsafe { outs.free() }
	}

	_ = ep_pn.execute_f64(&ctx, ins, mut outs)!
	assert tout.at_1d(0)! == 0.0

	_ = ep_fma.execute_f64(&ctx, ins, mut outs)!
	assert tout.at_1d(0)! == math.fma(alpha, vx, vy)
	assert tout.at_1d(0)! != 0.0

	// Atomicity on NaN
	mut tx_nan := tensor.full[f64](s, math.nan(), .row_major)!
	defer {
		tx_nan.destroy()
	}
	mut ins_nan := [tx_nan.as_view()!, ty.as_view()!]
	defer {
		unsafe { ins_nan.free() }
	}
	mut tout_mv := tout.as_mut_view()!
	tout_mv.fill(123.0)!
	if _ := ep_pn.execute_f64(&ctx, ins_nan, mut outs) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tout.at_1d(0)! == 123.0

	// Atomicity on canceled context
	mut root_ctx := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4)!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := ep_pn.execute_f64(&cctx, ins, mut outs) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	assert tout.at_1d(0)! == 123.0
}

struct PlanWorkerArgs {
	ep       &ExecutionPlan
	ctx      &bctx.Context
	vx       f64
	vy       f64
	expected f64
mut:
	ok bool
}

fn worker_exec(arg_ptr voidptr) {
	mut args := unsafe { &PlanWorkerArgs(arg_ptr) }
	s := tensor.shape_1d(2) or {
		errors.destroy_error(err)
		return
	}
	mut tx := tensor.full[f64](s, args.vx, .row_major) or {
		errors.destroy_error(err)
		return
	}
	defer {
		tx.destroy()
	}
	mut ty := tensor.full[f64](s, args.vy, .row_major) or {
		errors.destroy_error(err)
		return
	}
	defer {
		ty.destroy()
	}
	mut tout := tensor.zeros[f64](s, .row_major) or {
		errors.destroy_error(err)
		return
	}
	defer {
		tout.destroy()
	}
	mut ins := [
		tx.as_view() or {
			errors.destroy_error(err)
			return
		},
		ty.as_view() or {
			errors.destroy_error(err)
			return
		},
	]
	defer {
		unsafe { ins.free() }
	}
	mut outs := [
		tout.as_mut_view() or {
			errors.destroy_error(err)
			return
		},
	]
	defer {
		unsafe { outs.free() }
	}
	_ = args.ep.execute_f64(args.ctx, ins, mut outs) or {
		errors.destroy_error(err)
		return
	}
	v := tout.at_1d(0) or {
		errors.destroy_error(err)
		return
	}
	if v == args.expected {
		args.ok = true
	}
}

fn test_concurrent_reusable_execution_plan_tsan() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{
		max_entries: 8
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}
	s := tensor.shape_1d(2)!
	mut g := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		g.destroy()
	}
	a := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	b := g.add_input(s, .f64, .row_major, tensor.cpu_device())!
	c := g.add_binary(.add, a, b, OpParams{})!
	g.mark_output(c)!
	mut ep := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.unlimited_limit()
		}
	}, mut cache)!
	defer {
		ep.destroy()
	}
	ctx := bctx.background()
	mut w1 := &PlanWorkerArgs{
		ep:       &ep
		ctx:      &ctx
		vx:       2.0
		vy:       3.0
		expected: 5.0
	}
	defer {
		unsafe { free(voidptr(w1)) }
	}
	mut w2 := &PlanWorkerArgs{
		ep:       &ep
		ctx:      &ctx
		vx:       10.0
		vy:       20.0
		expected: 30.0
	}
	defer {
		unsafe { free(voidptr(w2)) }
	}
	t1 := spawn worker_exec(voidptr(w1))
	t2 := spawn worker_exec(voidptr(w2))
	t1.wait()
	t2.wait()
	assert w1.ok && w2.ok
}

fn run_non_f64_dtype_reject_case(cpu_prof compute.DeviceCostProfile, ctx &bctx.Context, dt tensor.DType) ! {
	s4 := tensor.shape_1d(4)!
	mut gdt := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		gdt.destroy()
	}
	a := gdt.add_input(s4, dt, .row_major, tensor.cpu_device())!
	r := gdt.add_unary(.relu, a, OpParams{})!
	gdt.mark_output(r)!
	mut cdt := new_kernel_cache(KernelCacheConfig{ max_entries: 8, eviction: .lru })!
	defer {
		cdt.destroy()
	}
	mut epdt := compile_for_device(&gdt, cpu_prof, CompileConfig{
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
	}, mut cdt)!
	defer {
		epdt.destroy()
	}
	mut tin := tensor.full[f64](s4, 1.0, .row_major)!
	defer {
		tin.destroy()
	}
	mut tout := tensor.full[f64](s4, 99.0, .row_major)!
	defer {
		tout.destroy()
	}
	mut ins := [tin.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut outs := [tout.as_mut_view()!]
	defer {
		unsafe { outs.free() }
	}
	if _ := epdt.execute_f64(ctx, ins, mut outs) {
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert tout.at_1d(0)! == 99.0
}

fn test_non_f64_execute_rejected_and_passthrough_zero_peak_and_compile_atomicity() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	ctx := bctx.background()
	s4 := tensor.shape_1d(4)!

	// 1. execute_f64 rejects .f32, .i8, .i32 compiled plans with err_dtype_mismatch leaving caller outputs unchanged.
	dtypes := [tensor.DType.f32, .i8, .i32]!
	for dt in dtypes {
		run_non_f64_dtype_reject_case(cpu_prof, &ctx, dt)!
	}

	// 2. Pass-through input marked directly as output (peak == 0) succeeds with zero-byte budget and rejects NaN.
	mut gp := new_graph(GraphConfig{ max_nodes: 4 })!
	defer {
		gp.destroy()
	}
	pin := gp.add_input(s4, .f64, .row_major, tensor.cpu_device())!
	gp.mark_output(pin)!
	mut c_p := new_kernel_cache(KernelCacheConfig{ max_entries: 4, eviction: .lru })!
	defer {
		c_p.destroy()
	}
	mut epp := compile_for_device(&gp, cpu_prof, CompileConfig{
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
	}, mut c_p)!
	defer {
		epp.destroy()
	}
	assert epp.peak_workspace_bytes() == 0
	mut zero_b := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(0)
			hard: resources.finite_limit(0)
		}
		max_active_leases: 1
	})!
	defer {
		zero_b.destroy()
	}
	mut tp_in := tensor.full[f64](s4, 5.5, .row_major)!
	defer {
		tp_in.destroy()
	}
	mut tp_out := tensor.zeros[f64](s4, .row_major)!
	defer {
		tp_out.destroy()
	}
	mut p_ins := [tp_in.as_view()!]
	defer {
		unsafe { p_ins.free() }
	}
	mut p_outs := [tp_out.as_mut_view()!]
	defer {
		unsafe { p_outs.free() }
	}
	rep_p := epp.execute_f64_with_budget(&ctx, p_ins, mut p_outs, mut zero_b)!
	assert rep_p.workspace_peak_bytes == 0
	assert tp_out.at_1d(3)! == 5.5

	mut tp_nan := tensor.full[f64](s4, math.nan(), .row_major)!
	defer {
		tp_nan.destroy()
	}
	mut p_nan_ins := [tp_nan.as_view()!]
	defer {
		unsafe { p_nan_ins.free() }
	}
	if _ := epp.execute_f64_with_budget(&ctx, p_nan_ins, mut p_outs, mut zero_b) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tp_out.at_1d(3)! == 5.5

	// 3. Failed compile() leaves KernelCache completely unchanged (.reject_full and .lru).
	mut gc := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		gc.destroy()
	}
	ga := gc.add_input(s4, .f64, .row_major, tensor.cpu_device())!
	gs := gc.add_unary(.scale, ga, OpParams{ scalar_f64: 2.0 })!
	gr := gc.add_unary(.relu, gs, OpParams{})!
	gc.mark_output(gr)!

	mut c_rf := new_kernel_cache(KernelCacheConfig{ max_entries: 1, eviction: .reject_full })!
	defer {
		c_rf.destroy()
	}
	if _ := compile_for_device(&gc, cpu_prof, CompileConfig{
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
	}, mut c_rf) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert c_rf.len() == 0
	st_rf := c_rf.stats()
	assert st_rf.hits == 0 && st_rf.misses == 0 && st_rf.evictions == 0

	mut c_lru := new_kernel_cache(KernelCacheConfig{ max_entries: 4, eviction: .lru })!
	defer {
		c_lru.destroy()
	}
	if _ := compile_for_device(&gc, cpu_prof, CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:   MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(8)
		}
	}, mut c_lru) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert c_lru.len() == 0
	st_lru := c_lru.stats()
	assert st_lru.hits == 0 && st_lru.misses == 0 && st_lru.evictions == 0
}

fn test_all_ops_col_major_mixed_sizes_and_multi_output_atomicity() ! {
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	ctx := bctx.background()
	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 32, eviction: .lru })!
	defer {
		cache.destroy()
	}
	ccfg := CompileConfig{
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
	}

	// 1. MemoryPlanner with mixed non-uniform sizes (e.g. [2, 3], [3, 4], [2, 4], [4]).
	s23 := tensor.shape_2d(2, 3)!
	s34 := tensor.shape_2d(3, 4)!
	s24 := tensor.shape_2d(2, 4)!
	s4 := tensor.shape_1d(4)!
	s14 := tensor.shape_2d(1, 4)!
	s1 := tensor.shape_1d(1)!

	mut gm := new_graph(GraphConfig{ max_nodes: 16 })!
	defer {
		gm.destroy()
	}
	ma := gm.add_input(s23, .f64, .col_major, tensor.cpu_device())!
	mb := gm.add_input(s34, .f64, .col_major, tensor.cpu_device())!
	mbias := gm.add_input(s4, .f64, .row_major, tensor.cpu_device())!
	mm := gm.add_binary(.matmul, ma, mb, OpParams{})!
	fma := gm.add_binary(.add, mm, mbias, OpParams{})!
	rel := gm.add_unary(.relu, fma, OpParams{})!
	sm := gm.add_unary(.sum, rel, OpParams{})!
	gm.mark_output(fma)!
	gm.mark_output(sm)!

	mut epm := compile_for_device(&gm, cpu_prof, ccfg, mut cache)!
	defer {
		epm.destroy()
	}
	assert epm.fused_op_count() == 1
	assert epm.memory_plan_non_overlapping()

	mut va := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	defer {
		unsafe { va.free() }
	}
	mut ta := tensor.from_slice[f64](va, s23, .col_major)!
	defer {
		ta.destroy()
	}
	mut vb := [
		1.0,
		0.0,
		2.0,
		-1.0,
		0.0,
		1.0,
		1.0,
		2.0,
		-1.0,
		1.0,
		0.0,
		1.0,
	]
	defer {
		unsafe { vb.free() }
	}
	mut tb := tensor.from_slice[f64](vb, s34, .col_major)!
	defer {
		tb.destroy()
	}
	mut vbias := [10.0, -20.0, 0.5, 1.0]
	defer {
		unsafe { vbias.free() }
	}
	mut tbias := tensor.from_slice[f64](vbias, s4, .row_major)!
	defer {
		tbias.destroy()
	}
	mut tout1 := tensor.zeros[f64](s24, .row_major)!
	defer {
		tout1.destroy()
	}
	mut tout2 := tensor.zeros[f64](tensor.scalar_shape(), .row_major)!
	defer {
		tout2.destroy()
	}
	mut ins := [ta.as_view()!, tb.as_view()!, tbias.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut outs := [tout1.as_mut_view()!, tout2.as_mut_view()!]
	defer {
		unsafe { outs.free() }
	}
	_ = epm.execute_f64(&ctx, ins, mut outs)!
	// Row 0 of A=[1,2,3], Col 0 of B=[1,0,-1] -> -2 + 10 = 8
	assert tout1.at_2d(0, 0)! == 8.0
	assert tout2.at([]int{})! > 0.0

	// 2. fused_matmul_add with [1, N] and [M, N] biases, plus dot, axpy, broadcast add.
	mut gm1n := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		gm1n.destroy()
	}
	ga := gm1n.add_input(s23, .f64, .row_major, tensor.cpu_device())!
	gb := gm1n.add_input(s34, .f64, .row_major, tensor.cpu_device())!
	gb1n := gm1n.add_input(s14, .f64, .row_major, tensor.cpu_device())!
	gmm := gm1n.add_binary(.matmul, ga, gb, OpParams{})!
	gout := gm1n.add_binary(.add, gmm, gb1n, OpParams{})!
	gm1n.mark_output(gout)!
	mut ep1n := compile_for_device(&gm1n, cpu_prof, ccfg, mut cache)!
	defer {
		ep1n.destroy()
	}
	assert ep1n.fused_op_count() == 1

	mut gm24 := new_graph(GraphConfig{ max_nodes: 8 })!
	defer {
		gm24.destroy()
	}
	ga2 := gm24.add_input(s23, .f64, .row_major, tensor.cpu_device())!
	gb2 := gm24.add_input(s34, .f64, .row_major, tensor.cpu_device())!
	gbmn := gm24.add_input(s24, .f64, .row_major, tensor.cpu_device())!
	gmm2 := gm24.add_binary(.matmul, ga2, gb2, OpParams{})!
	gout2 := gm24.add_binary(.add, gmm2, gbmn, OpParams{})!
	gm24.mark_output(gout2)!
	mut ep24 := compile_for_device(&gm24, cpu_prof, ccfg, mut cache)!
	defer {
		ep24.destroy()
	}
	assert ep24.fused_op_count() == 1

	// 3. dot + axpy + broadcast add + relu NaN propagate.
	mut gops := new_graph(GraphConfig{ max_nodes: 12 })!
	defer {
		gops.destroy()
	}
	vx := gops.add_input(s4, .f64, .row_major, tensor.cpu_device())!
	vy := gops.add_input(s4, .f64, .row_major, tensor.cpu_device())!
	vz := gops.add_input(s1, .f64, .row_major, tensor.cpu_device())!
	ax := gops.add_binary(.axpy, vx, vy, OpParams{ scalar_f64: 2.0 })!
	bc := gops.add_binary(.add, ax, vz, OpParams{})!
	dt := gops.add_binary(.dot, bc, vy, OpParams{})!
	gops.mark_output(bc)!
	gops.mark_output(dt)!
	mut epops := compile_for_device(&gops, cpu_prof, ccfg, mut cache)!
	defer {
		epops.destroy()
	}
	mut vx_s := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe { vx_s.free() }
	}
	mut tvx := tensor.from_slice[f64](vx_s, s4, .row_major)!
	defer {
		tvx.destroy()
	}
	mut vy_s := [10.0, 10.0, 10.0, 10.0]
	defer {
		unsafe { vy_s.free() }
	}
	mut tvy := tensor.from_slice[f64](vy_s, s4, .row_major)!
	defer {
		tvy.destroy()
	}
	mut vz_s := [1.0]
	defer {
		unsafe { vz_s.free() }
	}
	mut tvz := tensor.from_slice[f64](vz_s, s1, .row_major)!
	defer {
		tvz.destroy()
	}
	mut tob := tensor.zeros[f64](s4, .row_major)!
	defer {
		tob.destroy()
	}
	mut tod := tensor.zeros[f64](tensor.scalar_shape(), .row_major)!
	defer {
		tod.destroy()
	}
	mut oins := [tvx.as_view()!, tvy.as_view()!, tvz.as_view()!]
	defer {
		unsafe { oins.free() }
	}
	mut oouts := [tob.as_mut_view()!, tod.as_mut_view()!]
	defer {
		unsafe { oouts.free() }
	}
	_ = epops.execute_f64(&ctx, oins, mut oouts)!
	// ax = 2*[1,2,3,4] + 10 = [12, 14, 16, 18]; bc = +1 = [13, 15, 17, 19]; dot = 10*(13+15+17+19)=640
	assert tob.at_1d(0)! == 13.0 && tob.at_1d(3)! == 19.0
	assert tod.at([]int{})! == 640.0

	// 4. Multi-output late-step NaN failure leaves ALL outputs bit-for-bit unchanged.
	mut mv_b := tob.as_mut_view()!
	mv_b.fill(77.0)!
	mut mv_d := tod.as_mut_view()!
	mv_d.fill(88.0)!
	mut vz_nan_s := [math.nan()]
	defer {
		unsafe { vz_nan_s.free() }
	}
	mut tvz_nan := tensor.from_slice[f64](vz_nan_s, s1, .row_major)!
	defer {
		tvz_nan.destroy()
	}
	mut oins_nan := [tvx.as_view()!, tvy.as_view()!, tvz_nan.as_view()!]
	defer {
		unsafe { oins_nan.free() }
	}
	if _ := epops.execute_f64(&ctx, oins_nan, mut oouts) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tob.at_1d(0)! == 77.0 && tob.at_1d(3)! == 77.0
	assert tod.at([]int{})! == 88.0
}

fn test_memory_planner_best_fit_holes_ties_coalescing_and_limits() ! {
	bf_cfg := MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	}

	// 1. Two strictly separated equal 1024B holes [0, 1024) and [2048, 3072) at step [4, 4]:
	//    Placement order (size desc, life desc, first asc, id asc):
	//      n0 (1024, [0,3], life=3) -> [0, 1024)     (dead at 4 -> Hole 1 = 1024B)
	//      n1 (1024, [2,5], life=3) -> [1024, 2048)  (live at 4 -> Wall 1)
	//      n2 (1024, [1,3], life=2) -> [2048, 3072)  (dead at 4 -> Hole 2 = 1024B)
	//      n3 (1024, [2,4], life=2) -> [3072, 4096)  (live at 4 -> Wall 2)
	//      n4 (512,  [4,4]) -> tie between 1024B@0 and 1024B@2048 -> lowest-offset tie-break picks 0!
	mut ivs_strict_tie := [
		BufferAssignment{
			node_id:      0
			size_bytes:   1024
			aligned_size: 1024
			first_step:   0
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      1
			size_bytes:   1024
			aligned_size: 1024
			first_step:   2
			last_step:    5
			is_workspace: true
		},
		BufferAssignment{
			node_id:      2
			size_bytes:   1024
			aligned_size: 1024
			first_step:   1
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      3
			size_bytes:   1024
			aligned_size: 1024
			first_step:   2
			last_step:    4
			is_workspace: true
		},
		BufferAssignment{
			node_id:      4
			size_bytes:   512
			aligned_size: 512
			first_step:   4
			last_step:    4
			is_workspace: true
		},
	]
	defer {
		unsafe { ivs_strict_tie.free() }
	}
	pst, _ := assign_workspace_offsets(mut ivs_strict_tie, bf_cfg)!
	assert pst == 4096
	assert ivs_strict_tie[0].offset == 0
	assert ivs_strict_tie[1].offset == 1024
	assert ivs_strict_tie[2].offset == 2048
	assert ivs_strict_tie[3].offset == 3072
	assert ivs_strict_tie[4].offset == 0

	// 2. Two strictly separated unequal holes [0, 1024) (1024B) and [2048, 2560) (512B) at step [4, 4]:
	//    .greedy_best_fit MUST pick Hole 2 at offset 2048 (512B < 1024B), not Hole 1 at 0!
	mut ivs_strict_bf := [
		BufferAssignment{
			node_id:      0
			size_bytes:   1024
			aligned_size: 1024
			first_step:   0
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      1
			size_bytes:   1024
			aligned_size: 1024
			first_step:   2
			last_step:    5
			is_workspace: true
		},
		BufferAssignment{
			node_id:      2
			size_bytes:   512
			aligned_size: 512
			first_step:   1
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      3
			size_bytes:   512
			aligned_size: 512
			first_step:   2
			last_step:    4
			is_workspace: true
		},
		BufferAssignment{
			node_id:      4
			size_bytes:   256
			aligned_size: 256
			first_step:   4
			last_step:    4
			is_workspace: true
		},
	]
	defer {
		unsafe { ivs_strict_bf.free() }
	}
	psbf, _ := assign_workspace_offsets(mut ivs_strict_bf, bf_cfg)!
	assert psbf == 3072
	assert ivs_strict_bf[0].offset == 0
	assert ivs_strict_bf[1].offset == 1024
	assert ivs_strict_bf[2].offset == 2048
	assert ivs_strict_bf[3].offset == 2560
	assert ivs_strict_bf[4].offset == 2048

	// 3. Adjacent & nested occupied spans coalescing:
	//   n0 (512, [0,1]) -> [0,512), n1 (512, [0,1]) -> [512,1024), n2 (256, [2,3]) -> [0,256),
	//   n3 (256, [2,3]) -> [256,512), n4 (128, [1,2]) overlaps ALL FOUR:
	//   occupied spans for n4 = [0,512), [512,1024), [0,256), [256,512) -> coalesce into [0,1024)!
	//   n4 MUST land at 1024 (no false gap between 256/512/1024!).
	mut ivs_coal := [
		BufferAssignment{
			node_id:      0
			size_bytes:   512
			aligned_size: 512
			first_step:   0
			last_step:    1
			is_workspace: true
		},
		BufferAssignment{
			node_id:      1
			size_bytes:   512
			aligned_size: 512
			first_step:   0
			last_step:    1
			is_workspace: true
		},
		BufferAssignment{
			node_id:      2
			size_bytes:   256
			aligned_size: 256
			first_step:   2
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      3
			size_bytes:   256
			aligned_size: 256
			first_step:   2
			last_step:    3
			is_workspace: true
		},
		BufferAssignment{
			node_id:      4
			size_bytes:   128
			aligned_size: 128
			first_step:   1
			last_step:    2
			is_workspace: true
		},
	]
	defer {
		unsafe { ivs_coal.free() }
	}
	pcoal, _ := assign_workspace_offsets(mut ivs_coal, bf_cfg)!
	assert pcoal == 1152
	assert ivs_coal[4].offset == 1024

	// 4. Aggregate-size overflow rejection (unoptimized_total > max_u64), single-tensor align_up
	//    overflow rejection (shape_1d(2^61 - 1) f64 aligned to 64B), and unset policy rejection.
	//    Note: once unoptimized_total <= max_u64, any greedy placement has offset + aligned_size <= unoptimized_total.
	mut ivs_ov := [
		BufferAssignment{
			node_id:      0
			size_bytes:   max_u64 - 127
			aligned_size: max_u64 - 127
			first_step:   0
			last_step:    1
			is_workspace: true
		},
		BufferAssignment{
			node_id:      1
			size_bytes:   256
			aligned_size: 256
			first_step:   0
			last_step:    1
			is_workspace: true
		},
	]
	defer {
		unsafe { ivs_ov.free() }
	}
	if _, _ := assign_workspace_offsets(mut ivs_ov, bf_cfg) {
		assert false
	} else {
		check_err_code(err, err_overflow)
	}
	if _, _ := assign_workspace_offsets(mut ivs_ov, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .unset
		workspace_limit: resources.unlimited_limit()
	})
	{
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}
	// Single-tensor align_up overflow in plan_memory:
	//   (max_u64 / 8) - 1 = 2^61 - 2 elems * 8 bytes = max_u64 - 23; align_up(..., 64) overflows u64.
	{
		mut g_ov := new_graph(GraphConfig{ max_nodes: 4 })!
		defer {
			g_ov.destroy()
		}
		huge_s := tensor.shape_1d(i64((max_u64 / 8) - 1))!
		h_in := g_ov.add_input(huge_s, .f64, .row_major, tensor.cpu_device())!
		h_op := g_ov.add_unary(.relu, h_in, OpParams{})!
		g_ov.mark_output(h_op)!
		if _ := plan_memory(&g_ov, bf_cfg) {
			assert false
		} else {
			check_err_code(err, err_overflow)
		}
	}

	// 5. Real heterogeneous ComputeGraph where .greedy_best_fit strictly beats .greedy_first_fit,
	//    plus zero-byte tensor, non-64 alignment (128B), pinned multi-outputs, and finite limit rejection.
	dev := tensor.cpu_device()
	mut g := new_graph(GraphConfig{ max_nodes: 48 })!
	defer {
		g.destroy()
	}
	w_16_128 := g.add_input(tensor.shape_2d(16, 128)!, .f64, .row_major, dev)!
	w_128_16 := g.add_input(tensor.shape_2d(128, 16)!, .f64, .row_major, dev)!
	w_16_48 := g.add_input(tensor.shape_2d(16, 48)!, .f64, .row_major, dev)!
	w_48_16 := g.add_input(tensor.shape_2d(48, 16)!, .f64, .row_major, dev)!
	mut cur := g.add_input(tensor.shape_2d(4, 16)!, .f64, .row_major, dev)!
	z_in := g.add_input(tensor.shape_1d(0)!, .f64, .row_major, dev)!
	z_op := g.add_unary(.relu, z_in, OpParams{})!
	for _ in 0 .. 2 {
		h_big := g.add_binary(.matmul, cur, w_16_128, OpParams{})!
		h_med := g.add_binary(.matmul, cur, w_16_48, OpParams{})!
		b_out := g.add_binary(.matmul, g.add_unary(.relu, h_big, OpParams{})!, w_128_16,
			OpParams{})!
		m_out := g.add_binary(.matmul, g.add_unary(.relu, h_med, OpParams{})!, w_48_16,
			OpParams{})!
		cur = g.add_binary(.add, b_out, m_out, OpParams{})!
	}
	g.mark_output(cur)!
	g.mark_output(z_op)!

	mut mp_ff := plan_memory(&g, MemoryPlannerConfig{
		alignment:       128
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_ff.destroy()
	}
	mut mp_bf := plan_memory(&g, MemoryPlannerConfig{
		alignment:       128
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_bf.destroy()
	}
	assert mp_ff.verify_non_overlapping()
	assert mp_bf.verify_non_overlapping()
	assert mp_bf.peak_bytes() < mp_ff.peak_bytes()
	az := mp_bf.assignment_for(z_op) or { return error('missing z_op assignment') }
	assert !az.is_workspace && az.aligned_size == 0 && az.offset == 0
	if _ := plan_memory(&g, MemoryPlannerConfig{
		alignment:       128
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.finite_limit(mp_bf.peak_bytes() - 1)
	})
	{
		assert false
	} else {
		check_err_code(err, err_limit_exceeded)
	}
}

fn test_scheduling_policy_min_peak_memory_and_validation() ! {
	dev := tensor.cpu_device()
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	ctx := bctx.background()

	// 1. Zero-value and .unset fail-closed checks.
	empty_ep := ExecutionPlan{}
	assert empty_ep.scheduling_policy() == .unset
	bad_ccfg := CompileConfig{
		fp_mode:           .strict
		nan_policy:        .reject
		fusion_policy:     .preserve_numerics
		transfer_policy:   .forbid_implicit
		selection:         compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:     MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.unlimited_limit()
		}
		scheduling_policy: .unset
	}
	if _ := bad_ccfg.validate() {
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}

	// 2. Multi-branch BFS fork-join graph (6 branches x depth 4, 256 f64 elems = 2048B each):
	//    .min_peak_memory drastically reduces peak workspace vs .min_id_topological and preserves bit-exact results.
	mut g := new_graph(GraphConfig{ max_nodes: 64 })!
	defer {
		g.destroy()
	}
	s := tensor.shape_1d(256)!
	x := g.add_input(s, .f64, .row_major, dev)!
	mut branches := []int{len: 6, cap: 6}
	defer {
		unsafe { branches.free() }
	}
	for b := 0; b < 6; b++ {
		branches[b] = g.add_unary(.scale, x, OpParams{ scalar_f64: f64(b + 1) * 0.25 })!
	}
	for b := 0; b < 6; b++ {
		branches[b] = g.add_unary(.relu, branches[b], OpParams{})!
	}
	for b := 0; b < 6; b++ {
		branches[b] = g.add_unary(.scale, branches[b], OpParams{ scalar_f64: 0.5 })!
	}
	// Duplicate-operand node add(b, b) on branch 0 to verify rem_uses accounting for repeated inputs!
	branches[0] = g.add_binary(.add, branches[0], branches[0], OpParams{})!
	mut sums := []int{len: 6, cap: 6}
	defer {
		unsafe { sums.free() }
	}
	for b := 0; b < 6; b++ {
		sums[b] = g.add_unary(.sum, branches[b], OpParams{})!
	}
	mut acc := sums[0]
	for b := 1; b < 6; b++ {
		acc = g.add_binary(.add, acc, sums[b], OpParams{})!
	}
	g.mark_output(acc)!

	if _ := topological_order_with_policy(&g, .unset) {
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}
	mut dst_bad := []int{len: g.node_count(), cap: g.node_count()}
	defer {
		unsafe { dst_bad.free() }
	}
	if _ := g.topological_order_with_policy_into(.unset, mut dst_bad) {
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}
	if _ := plan_memory_with_schedule(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	}, .unset)
	{
		assert false
	} else {
		check_err_code(err, err_invalid_policy)
	}

	ord_mpm := topological_order_with_policy(&g, .min_peak_memory)!
	defer {
		unsafe { ord_mpm.free() }
	}
	assert ord_mpm.len == g.node_count()

	mut mp_def := plan_memory(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_first_fit
		workspace_limit: resources.unlimited_limit()
	})!
	defer {
		mp_def.destroy()
	}
	mut mp_mpm := plan_memory_with_schedule(&g, MemoryPlannerConfig{
		alignment:       64
		reuse_policy:    .greedy_best_fit
		workspace_limit: resources.unlimited_limit()
	}, .min_peak_memory)!
	defer {
		mp_mpm.destroy()
	}
	assert mp_def.verify_non_overlapping() && mp_mpm.verify_non_overlapping()
	assert mp_mpm.peak_bytes() < mp_def.peak_bytes() / 2

	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 64, eviction: .lru })!
	defer {
		cache.destroy()
	}
	mut ep_def := compile_for_device(&g, cpu_prof, CompileConfig{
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
		ep_def.destroy()
	}
	mut ep_mpm := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:           .strict
		nan_policy:        .reject
		fusion_policy:     .preserve_numerics
		transfer_policy:   .forbid_implicit
		selection:         compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:     MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.unlimited_limit()
		}
		scheduling_policy: .min_peak_memory
	}, mut cache)!
	defer {
		ep_mpm.destroy()
	}
	assert ep_def.scheduling_policy() == .min_id_topological
	assert ep_mpm.scheduling_policy() == .min_peak_memory
	assert ep_mpm.memory_plan_non_overlapping()
	assert ep_mpm.peak_workspace_bytes() < ep_def.peak_workspace_bytes() / 2

	mut vals := []f64{len: 256, cap: 256}
	defer {
		unsafe { vals.free() }
	}
	for i := 0; i < 256; i++ {
		vals[i] = f64((i % 13) - 6) * 0.5
	}
	mut tx := tensor.from_slice[f64](vals, s, .row_major)!
	defer {
		tx.destroy()
	}
	mut out_def := tensor.zeros[f64](tensor.scalar_shape(), .row_major)!
	defer {
		out_def.destroy()
	}
	mut out_mpm := tensor.zeros[f64](tensor.scalar_shape(), .row_major)!
	defer {
		out_mpm.destroy()
	}
	mut ins := [tx.as_view()!]
	defer {
		unsafe { ins.free() }
	}
	mut od := [out_def.as_mut_view()!]
	defer {
		unsafe { od.free() }
	}
	mut om := [out_mpm.as_mut_view()!]
	defer {
		unsafe { om.free() }
	}
	_ = ep_def.execute_f64(&ctx, ins, mut od)!
	_ = ep_mpm.execute_f64(&ctx, ins, mut om)!
	assert math.f64_bits(out_def.at([]int{})!) == math.f64_bits(out_mpm.at([]int{})!)

	// 3. Error atomicity under .min_peak_memory + .greedy_best_fit (cancel, budget, NaN).
	mut mv_om := out_mpm.as_mut_view()!
	mv_om.fill(99.0)!

	mut root_ctx := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4)!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := ep_mpm.execute_f64(&cctx, ins, mut om) {
		assert false
	} else {
		check_err_code(err, err_canceled)
	}
	assert out_mpm.at([]int{})! == 99.0

	mut tiny_b := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(64)
			hard: resources.finite_limit(64)
		}
		max_active_leases: 4
	})!
	defer {
		tiny_b.destroy()
	}
	if _ := ep_mpm.execute_f64_with_budget(&ctx, ins, mut om, mut tiny_b) {
		assert false
	} else {
		check_err_code(err, err_limit_exceeded)
	}
	assert out_mpm.at([]int{})! == 99.0

	vals[17] = math.nan()
	mut tx_nan := tensor.from_slice[f64](vals, s, .row_major)!
	defer {
		tx_nan.destroy()
	}
	mut ins_nan := [tx_nan.as_view()!]
	defer {
		unsafe { ins_nan.free() }
	}
	if _ := ep_mpm.execute_f64(&ctx, ins_nan, mut om) {
		assert false
	} else {
		check_err_code(err, err_nan_or_inf)
	}
	assert out_mpm.at([]int{})! == 99.0
}

struct PlanConcurrentWorkerArgs {
	graph      &ComputeGraph
	exec_plan  &ExecutionPlan
	cpu_prof   compute.DeviceCostProfile
	expected   f64
	iterations int
mut:
	ok_runs int
	errors  int
}

fn plan_concurrent_worker(arg_ptr voidptr) {
	mut w := unsafe { &PlanConcurrentWorkerArgs(arg_ptr) }
	ctx := bctx.background()
	s := tensor.shape_1d(64) or {
		errors.destroy_error(err)
		w.errors++
		return
	}
	mut tx := tensor.full[f64](s, 1.5, .row_major) or {
		errors.destroy_error(err)
		w.errors++
		return
	}
	defer {
		tx.destroy()
	}
	mut tout := tensor.zeros[f64](tensor.scalar_shape(), .row_major) or {
		errors.destroy_error(err)
		w.errors++
		return
	}
	defer {
		tout.destroy()
	}
	mut ins := [tx.as_view() or {
		errors.destroy_error(err)
		w.errors++
		return
	}]
	defer {
		unsafe { ins.free() }
	}
	mut outs := [tout.as_mut_view() or {
		errors.destroy_error(err)
		w.errors++
		return
	}]
	defer {
		unsafe { outs.free() }
	}

	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 32, eviction: .lru }) or {
		errors.destroy_error(err)
		w.errors++
		return
	}
	defer {
		cache.destroy()
	}
	for _ in 0 .. w.iterations {
		mut local_ep := compile_for_device(w.graph, w.cpu_prof, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .forbid_implicit
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
			scheduling_policy: .min_peak_memory
		}, mut cache) or {
			errors.destroy_error(err)
			w.errors++
			return
		}
		_ = local_ep.execute_f64(&ctx, ins, mut outs) or {
			errors.destroy_error(err)
			local_ep.destroy()
			w.errors++
			return
		}
		v1 := tout.at([]int{}) or {
			errors.destroy_error(err)
			local_ep.destroy()
			w.errors++
			return
		}
		local_ep.destroy()

		_ = w.exec_plan.execute_f64(&ctx, ins, mut outs) or {
			errors.destroy_error(err)
			w.errors++
			return
		}
		v2 := tout.at([]int{}) or {
			errors.destroy_error(err)
			w.errors++
			return
		}
		if math.f64_bits(v1) != math.f64_bits(w.expected)
			|| math.f64_bits(v2) != math.f64_bits(w.expected) {
			w.errors++
			return
		}
		w.ok_runs++
	}
}

fn test_concurrent_best_fit_and_min_peak_memory_tsan() ! {
	dev := tensor.cpu_device()
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut g := new_graph(GraphConfig{ max_nodes: 32 })!
	defer {
		g.destroy()
	}
	s := tensor.shape_1d(64)!
	x := g.add_input(s, .f64, .row_major, dev)!
	mut sums := []int{len: 4, cap: 4}
	defer {
		unsafe { sums.free() }
	}
	for b := 0; b < 4; b++ {
		sc := g.add_unary(.scale, x, OpParams{ scalar_f64: f64(b + 1) })!
		rl := g.add_unary(.relu, sc, OpParams{})!
		sums[b] = g.add_unary(.sum, rl, OpParams{})!
	}
	j01 := g.add_binary(.add, sums[0], sums[1], OpParams{})!
	j23 := g.add_binary(.add, sums[2], sums[3], OpParams{})!
	fin := g.add_binary(.add, j01, j23, OpParams{})!
	g.mark_output(fin)!

	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 32, eviction: .lru })!
	defer {
		cache.destroy()
	}
	mut shared_ep := compile_for_device(&g, cpu_prof, CompileConfig{
		fp_mode:           .strict
		nan_policy:        .reject
		fusion_policy:     .preserve_numerics
		transfer_policy:   .forbid_implicit
		selection:         compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:     MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.unlimited_limit()
		}
		scheduling_policy: .min_peak_memory
	}, mut cache)!
	defer {
		shared_ep.destroy()
	}
	// Expected: 64 * 1.5 * (1 + 2 + 3 + 4) = 960.0
	expected := 960.0

	p1 := unsafe { vcalloc(int(sizeof(PlanConcurrentWorkerArgs))) }
	if p1 == unsafe { nil } {
		return error('worker 1 alloc failed')
	}
	defer {
		unsafe { free(p1) }
	}
	p2 := unsafe { vcalloc(int(sizeof(PlanConcurrentWorkerArgs))) }
	if p2 == unsafe { nil } {
		return error('worker 2 alloc failed')
	}
	defer {
		unsafe { free(p2) }
	}
	p3 := unsafe { vcalloc(int(sizeof(PlanConcurrentWorkerArgs))) }
	if p3 == unsafe { nil } {
		return error('worker 3 alloc failed')
	}
	defer {
		unsafe { free(p3) }
	}
	p4 := unsafe { vcalloc(int(sizeof(PlanConcurrentWorkerArgs))) }
	if p4 == unsafe { nil } {
		return error('worker 4 alloc failed')
	}
	defer {
		unsafe { free(p4) }
	}
	mut w1 := unsafe { &PlanConcurrentWorkerArgs(p1) }
	mut w2 := unsafe { &PlanConcurrentWorkerArgs(p2) }
	mut w3 := unsafe { &PlanConcurrentWorkerArgs(p3) }
	mut w4 := unsafe { &PlanConcurrentWorkerArgs(p4) }
	unsafe {
		*w1 = PlanConcurrentWorkerArgs{
			graph:      &g
			exec_plan:  &shared_ep
			cpu_prof:   cpu_prof
			expected:   expected
			iterations: 8
		}
		*w2 = PlanConcurrentWorkerArgs{
			graph:      &g
			exec_plan:  &shared_ep
			cpu_prof:   cpu_prof
			expected:   expected
			iterations: 8
		}
		*w3 = PlanConcurrentWorkerArgs{
			graph:      &g
			exec_plan:  &shared_ep
			cpu_prof:   cpu_prof
			expected:   expected
			iterations: 8
		}
		*w4 = PlanConcurrentWorkerArgs{
			graph:      &g
			exec_plan:  &shared_ep
			cpu_prof:   cpu_prof
			expected:   expected
			iterations: 8
		}
	}
	t1 := spawn plan_concurrent_worker(voidptr(w1))
	t2 := spawn plan_concurrent_worker(voidptr(w2))
	t3 := spawn plan_concurrent_worker(voidptr(w3))
	t4 := spawn plan_concurrent_worker(voidptr(w4))
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
	assert w1.errors == 0 && w2.errors == 0 && w3.errors == 0 && w4.errors == 0
	assert w1.ok_runs == 8 && w2.ok_runs == 8 && w3.ok_runs == 8 && w4.ok_runs == 8
}

fn test_interleaved_inputs_consistency_and_scheduling_edge_cases() ! {
	dev := tensor.cpu_device()
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 64, eviction: .lru })!
	defer {
		cache.destroy()
	}

	// 1. Interleaved input nodes: plan_memory(.greedy_best_fit) and unfused compile(.greedy_best_fit)
	//    must produce identical peak, offsets, and finite workspace_limit acceptance.
	{
		s8 := tensor.shape_1d(8)!
		mut g := new_graph(GraphConfig{ max_nodes: 16 })!
		defer {
			g.destroy()
		}
		x := g.add_input(s8, .f64, .row_major, dev)!
		a := g.add_unary(.relu, x, OpParams{})!
		b := g.add_unary(.relu, a, OpParams{})!
		c := g.add_unary(.relu, b, OpParams{})!
		d := g.add_unary(.relu, c, OpParams{})!
		y := g.add_input(s8, .f64, .row_major, dev)!
		out_n := g.add_binary(.add, d, y, OpParams{})!
		g.mark_output(out_n)!

		mcfg := MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.finite_limit(128)
		}
		mut mp := plan_memory(&g, mcfg)!
		defer {
			mp.destroy()
		}
		mut ep := compile_for_device(&g, cpu_prof, CompileConfig{
			fp_mode:         .strict
			nan_policy:      .reject
			fusion_policy:   .none
			transfer_policy: .forbid_implicit
			selection:       compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:   mcfg
		}, mut cache)!
		defer {
			ep.destroy()
		}
		assert mp.peak_bytes() == 128
		assert ep.peak_workspace_bytes() == 128
		for si := 0; si < ep.step_count(); si++ {
			st := ep.step_at(si)!
			asg := mp.assignment_for(st.node_id) or { return error('missing assignment') }
			assert asg.first_step == si
			assert asg.offset == st.workspace_off
		}
	}

	// 2. topological_order_with_policy_into success path, too-small dst, and error atomicity on overflow.
	{
		s8 := tensor.shape_1d(8)!
		mut g := new_graph(GraphConfig{ max_nodes: 16 })!
		defer {
			g.destroy()
		}
		x := g.add_input(s8, .f64, .row_major, dev)!
		a := g.add_unary(.relu, x, OpParams{})!
		b := g.add_unary(.relu, x, OpParams{})!
		d := g.add_binary(.add, a, a, OpParams{})!
		out_n := g.add_binary(.add, d, b, OpParams{})!
		g.mark_output(out_n)!

		ord := topological_order_with_policy(&g, .min_peak_memory)!
		defer {
			unsafe { ord.free() }
		}
		mut dst := []int{len: g.node_count(), cap: g.node_count(), init: -99}
		defer {
			unsafe { dst.free() }
		}
		written := g.topological_order_with_policy_into(.min_peak_memory, mut dst)!
		assert written == ord.len
		for i := 0; i < written; i++ {
			assert dst[i] == ord[i]
		}
		// Duplicate-operand release discriminator: once a is scheduled, d=add(a,a) frees a (delta=0)
		// while b=relu(x) grows memory (delta=+64), so d MUST precede b!
		mut pos_a := -1
		mut pos_b := -1
		mut pos_d := -1
		for idx, nid in dst {
			if nid == a {
				pos_a = idx
			} else if nid == b {
				pos_b = idx
			} else if nid == d {
				pos_d = idx
			}
		}
		assert pos_a < pos_d && pos_d < pos_b

		mut small_dst := []int{len: 2, cap: 2, init: -77}
		defer {
			unsafe { small_dst.free() }
		}
		if _ := g.topological_order_with_policy_into(.min_peak_memory, mut small_dst) {
			assert false
		} else {
			check_err_code(err, err_invalid_input)
		}
		assert small_dst[0] == -77 && small_dst[1] == -77
	}

	// 3. Error atomicity of schedule_nodes_into when freed-byte summation overflows u64:
	//    two 2^63-byte non-output ops consumed together by add(a, b) overflow u64 in freed bytes;
	//    caller-owned dst MUST remain bit-for-bit untouched.
	{
		huge := u64(1) << 63
		s1 := tensor.shape_1d(1)!
		nodes := [
			GraphNode{
				id:           0
				op:           .input
				shape:        s1
				dtype:        .f64
				order:        .row_major
				device:       dev
				input_count:  0
				in0:          -1
				in1:          -1
				in2:          -1
				payload_size: 8
			},
			GraphNode{
				id:           1
				op:           .relu
				shape:        s1
				dtype:        .f64
				order:        .row_major
				device:       dev
				input_count:  1
				in0:          0
				in1:          -1
				in2:          -1
				payload_size: huge
			},
			GraphNode{
				id:           2
				op:           .relu
				shape:        s1
				dtype:        .f64
				order:        .row_major
				device:       dev
				input_count:  1
				in0:          0
				in1:          -1
				in2:          -1
				payload_size: huge
			},
			GraphNode{
				id:           3
				op:           .add
				shape:        s1
				dtype:        .f64
				order:        .row_major
				device:       dev
				input_count:  2
				in0:          1
				in1:          2
				in2:          -1
				is_output:    true
				payload_size: 8
			},
		]
		defer {
			unsafe { nodes.free() }
		}
		mut sentinel_dst := []int{len: 4, cap: 4, init: -42}
		defer {
			unsafe { sentinel_dst.free() }
		}
		no_elim := []bool{}
		if _ := schedule_nodes_into(nodes, no_elim, .min_peak_memory, 1, mut sentinel_dst) {
			assert false
		} else {
			check_err_code(err, err_overflow)
		}
		for v in sentinel_dst {
			assert v == -42
		}
	}

	// 4. Alignment-sensitive ordering: 16B (lower id) vs 8B (higher id) ops.
	//    Raw payload_size (topological_order_with_policy) picks 8B first; alignment=64
	//    (plan_memory_with_schedule) rounds both to 64B and breaks tie by lower node id.
	{
		mut g := new_graph(GraphConfig{ max_nodes: 16 })!
		defer {
			g.destroy()
		}
		x2 := g.add_input(tensor.shape_1d(2)!, .f64, .row_major, dev)! // 16 B
		x1 := g.add_input(tensor.shape_1d(1)!, .f64, .row_major, dev)! // 8 B
		op16 := g.add_unary(.relu, x2, OpParams{})! // id 2, 16 B
		op8 := g.add_unary(.relu, x1, OpParams{})! // id 3, 8 B
		s16 := g.add_unary(.sum, op16, OpParams{})!
		s8 := g.add_unary(.sum, op8, OpParams{})!
		fin := g.add_binary(.add, s16, s8, OpParams{})!
		g.mark_output(fin)!

		ord_raw := topological_order_with_policy(&g, .min_peak_memory)!
		defer {
			unsafe { ord_raw.free() }
		}
		mut pos16_raw := -1
		mut pos8_raw := -1
		for idx, nid in ord_raw {
			if nid == op16 {
				pos16_raw = idx
			} else if nid == op8 {
				pos8_raw = idx
			}
		}
		assert pos8_raw < pos16_raw

		mut mp64 := plan_memory_with_schedule(&g, MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.unlimited_limit()
		}, .min_peak_memory)!
		defer {
			mp64.destroy()
		}
		a16 := mp64.assignment_for(op16) or { return error('missing op16') }
		a8 := mp64.assignment_for(op8) or { return error('missing op8') }
		assert a16.first_step < a8.first_step
	}

	// 5. Fused 3-input matmul(a,a)+a and matmul(a,a)+b with duplicate workspace-backed operands,
	//    plus compile() distinguishing .greedy_best_fit < .greedy_first_fit on heterogeneous widths.
	{
		ctx := bctx.background()
		s44 := tensor.shape_2d(4, 4)!
		mut gf := new_graph(GraphConfig{ max_nodes: 24 })!
		defer {
			gf.destroy()
		}
		x := gf.add_input(s44, .f64, .row_major, dev)!
		y := gf.add_input(s44, .f64, .row_major, dev)!
		a := gf.add_unary(.relu, x, OpParams{})!
		b := gf.add_unary(.scale, y, OpParams{ scalar_f64: 0.5 })!
		mm1 := gf.add_binary(.matmul, a, a, OpParams{})!
		f1 := gf.add_binary(.add, mm1, b, OpParams{})!
		mm2 := gf.add_binary(.matmul, a, a, OpParams{})!
		f2 := gf.add_binary(.add, mm2, a, OpParams{})!
		fin := gf.add_binary(.add, f1, f2, OpParams{})!
		gf.mark_output(fin)!

		mut ep_ref := compile_for_device(&gf, cpu_prof, CompileConfig{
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
			ep_ref.destroy()
		}
		mut ep_mpm := compile_for_device(&gf, cpu_prof, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .forbid_implicit
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
			scheduling_policy: .min_peak_memory
		}, mut cache)!
		defer {
			ep_mpm.destroy()
		}
		assert ep_mpm.fused_op_count() == 2
		assert ep_mpm.memory_plan_non_overlapping()

		mut tx := tensor.full[f64](s44, 1.25, .row_major)!
		defer {
			tx.destroy()
		}
		mut ty := tensor.full[f64](s44, -2.0, .row_major)!
		defer {
			ty.destroy()
		}
		mut o_ref := tensor.zeros[f64](s44, .row_major)!
		defer {
			o_ref.destroy()
		}
		mut o_mpm := tensor.zeros[f64](s44, .row_major)!
		defer {
			o_mpm.destroy()
		}
		mut ins := [tx.as_view()!, ty.as_view()!]
		defer {
			unsafe { ins.free() }
		}
		mut orv := [o_ref.as_mut_view()!]
		defer {
			unsafe { orv.free() }
		}
		mut omv := [o_mpm.as_mut_view()!]
		defer {
			unsafe { omv.free() }
		}
		_ = ep_ref.execute_f64(&ctx, ins, mut orv)!
		_ = ep_mpm.execute_f64(&ctx, ins, mut omv)!
		for r := i64(0); r < 4; r++ {
			for c := i64(0); c < 4; c++ {
				assert math.f64_bits(o_ref.at_2d(r, c)!) == math.f64_bits(o_mpm.at_2d(r,
					c)!)
			}
		}

		// Compile-level heterogeneous-width discriminator: .greedy_best_fit < .greedy_first_fit.
		mut gh := new_graph(GraphConfig{ max_nodes: 32 })!
		defer {
			gh.destroy()
		}
		w16_128 := gh.add_input(tensor.shape_2d(16, 128)!, .f64, .row_major, dev)!
		w128_16 := gh.add_input(tensor.shape_2d(128, 16)!, .f64, .row_major, dev)!
		w16_48 := gh.add_input(tensor.shape_2d(16, 48)!, .f64, .row_major, dev)!
		w48_16 := gh.add_input(tensor.shape_2d(48, 16)!, .f64, .row_major, dev)!
		mut cur := gh.add_input(tensor.shape_2d(4, 16)!, .f64, .row_major, dev)!
		for _ in 0 .. 2 {
			hb := gh.add_binary(.matmul, cur, w16_128, OpParams{})!
			hm := gh.add_binary(.matmul, cur, w16_48, OpParams{})!
			bo := gh.add_binary(.matmul, gh.add_unary(.relu, hb, OpParams{})!, w128_16,
				OpParams{})!
			mo := gh.add_binary(.matmul, gh.add_unary(.relu, hm, OpParams{})!, w48_16,
				OpParams{})!
			cur = gh.add_binary(.add, bo, mo, OpParams{})!
		}
		gh.mark_output(cur)!
		mut ep_ff := compile_for_device(&gh, cpu_prof, CompileConfig{
			fp_mode:         .strict
			nan_policy:      .reject
			fusion_policy:   .none
			transfer_policy: .forbid_implicit
			selection:       compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:   MemoryPlannerConfig{
				alignment:       128
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			}
		}, mut cache)!
		defer {
			ep_ff.destroy()
		}
		mut ep_bf := compile_for_device(&gh, cpu_prof, CompileConfig{
			fp_mode:         .strict
			nan_policy:      .reject
			fusion_policy:   .none
			transfer_policy: .forbid_implicit
			selection:       compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:   MemoryPlannerConfig{
				alignment:       128
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
		}, mut cache)!
		defer {
			ep_bf.destroy()
		}
		assert ep_bf.peak_workspace_bytes() < ep_ff.peak_workspace_bytes()
	}

	// 6. Cross-device transfer deduplication & forbid_implicit cache atomicity under .min_peak_memory.
	{
		gpu_dev := tensor.Device{
			kind: .cuda
			id:   0
		}
		gpu_desc := compute.new_device_descriptor(gpu_dev, compute.cap_f64 | compute.cap_matmul,
			0, 1 << 30, 64)!
		gpu_prof := compute.new_cost_profile(gpu_desc, 5000.0, 900.0, 16.0, 100, 100, .estimated)!
		mut profs := [cpu_prof, gpu_prof]
		defer {
			unsafe { profs.free() }
		}
		s64 := tensor.shape_2d(64, 64)!
		mut gx := new_graph(GraphConfig{ max_nodes: 16 })!
		defer {
			gx.destroy()
		}
		a := gx.add_input(s64, .f64, .row_major, dev)!
		b := gx.add_input(s64, .f64, .row_major, dev)!
		// Two matmuls sharing input a -> transfer for a must be deduplicated (2 transfers total, not 4).
		m1 := gx.add_binary(.matmul, a, b, OpParams{})!
		m2 := gx.add_binary(.matmul, a, b, OpParams{})!
		gx.mark_output(m1)!
		gx.mark_output(m2)!

		mut clean_cache := new_kernel_cache(KernelCacheConfig{ max_entries: 16, eviction: .lru })!
		defer {
			clean_cache.destroy()
		}
		if _ := compile(&gx, profs, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .forbid_implicit
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
			scheduling_policy: .min_peak_memory
		}, mut clean_cache)
		{
			assert false
		} else {
			check_err_code(err, err_device_mismatch)
		}
		st_c := clean_cache.stats()
		assert clean_cache.len() == 0 && st_c.hits == 0 && st_c.misses == 0

		mut ep_x := compile(&gx, profs, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .insert_transfer_steps
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
			scheduling_policy: .min_peak_memory
		}, mut clean_cache)!
		defer {
			ep_x.destroy()
		}
		assert ep_x.transfer_step_count() == 2
		assert ep_x.step_count() == 4
		assert ep_x.memory_plan_non_overlapping()
		assert !ep_x.is_cpu_executable()
	}
}

fn test_hardening_graph_shape_overflow_zero_peak_closed_budget_and_empty_tensors() ! {
	dev := tensor.cpu_device()
	desc := compute.host_cpu_descriptor()
	cpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	ctx := bctx.background()
	mut cache := new_kernel_cache(KernelCacheConfig{ max_entries: 32, eviction: .lru })!
	defer {
		cache.destroy()
	}

	// 1. Broadcast add and matmul numel overflow must fail closed with err_overflow (67109), not err_shape_mismatch.
	{
		mut g := new_graph(GraphConfig{ max_nodes: 8 })!
		defer {
			g.destroy()
		}
		big_dim := i64(1) << 32
		a := g.add_input(tensor.shape_2d(big_dim, 1)!, .f64, .row_major, dev)!
		b := g.add_input(tensor.shape_2d(1, big_dim)!, .f64, .row_major, dev)!
		if _ := g.add_binary(.add, a, b, OpParams{}) {
			assert false
		} else {
			check_err_code(err, err_overflow)
		}
		if _ := g.add_binary(.matmul, a, b, OpParams{}) {
			assert false
		} else {
			check_err_code(err, err_overflow)
		}
		assert g.node_count() == 2
	}

	// 2. execute_f64_with_budget on peak==0 plan must fail closed on uninitialized and closed budgets without mutating outputs.
	{
		s4 := tensor.shape_1d(4)!
		mut gp := new_graph(GraphConfig{ max_nodes: 4 })!
		defer {
			gp.destroy()
		}
		pin := gp.add_input(s4, .f64, .row_major, dev)!
		gp.mark_output(pin)!
		mut ep := compile_for_device(&gp, cpu_prof, CompileConfig{
			fp_mode:         .strict
			nan_policy:      .reject
			fusion_policy:   .preserve_numerics
			transfer_policy: .forbid_implicit
			selection:       compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:   MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
		}, mut cache)!
		defer {
			ep.destroy()
		}
		assert ep.peak_workspace_bytes() == 0

		mut tin := tensor.full[f64](s4, 9.0, .row_major)!
		defer {
			tin.destroy()
		}
		mut tout := tensor.full[f64](s4, 42.0, .row_major)!
		defer {
			tout.destroy()
		}
		mut ins := [tin.as_view()!]
		defer {
			unsafe { ins.free() }
		}
		mut outs := [tout.as_mut_view()!]
		defer {
			unsafe { outs.free() }
		}

		mut uninit_b := resources.Budget{}
		if _ := ep.execute_f64_with_budget(&ctx, ins, mut outs, mut uninit_b) {
			assert false
		} else {
			check_err_code(err, err_execution_failed)
		}
		for i := i64(0); i < 4; i++ {
			assert tout.at_1d(i)! == 42.0
		}

		mut closed_b := resources.new_budget(resources.BudgetOptions{
			limits:            resources.Limits{
				soft: resources.finite_limit(1024)
				hard: resources.finite_limit(1024)
			}
			max_active_leases: 4
		})!
		defer {
			closed_b.destroy()
		}
		closed_b.close()
		if _ := ep.execute_f64_with_budget(&ctx, ins, mut outs, mut closed_b) {
			assert false
		} else {
			check_err_code(err, err_execution_failed)
		}
		for i := i64(0); i < 4; i++ {
			assert tout.at_1d(i)! == 42.0
		}
	}

	// 3. Zero-element tensors across relu, scale, add, sum, dot, and fused matmul+add execute cleanly with 0 leaks.
	{
		mut gz := new_graph(GraphConfig{ max_nodes: 16 })!
		defer {
			gz.destroy()
		}
		s0 := tensor.shape_1d(0)!
		s03 := tensor.shape_2d(0, 3)!
		s32 := tensor.shape_2d(3, 2)!
		s2 := tensor.shape_1d(2)!
		x := gz.add_input(s0, .f64, .row_major, dev)!
		a := gz.add_input(s03, .f64, .row_major, dev)!
		b := gz.add_input(s32, .f64, .row_major, dev)!
		bias := gz.add_input(s2, .f64, .row_major, dev)!
		r := gz.add_unary(.relu, x, OpParams{})!
		sc := gz.add_unary(.scale, r, OpParams{ scalar_f64: 2.0 })!
		ad := gz.add_binary(.add, sc, x, OpParams{})!
		sm := gz.add_unary(.sum, ad, OpParams{})!
		dt := gz.add_binary(.dot, x, ad, OpParams{})!
		mm := gz.add_binary(.matmul, a, b, OpParams{})!
		fma := gz.add_binary(.add, mm, bias, OpParams{})!
		gz.mark_output(ad)!
		gz.mark_output(sm)!
		gz.mark_output(dt)!
		gz.mark_output(fma)!

		mut epz := compile_for_device(&gz, cpu_prof, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .forbid_implicit
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
			scheduling_policy: .min_peak_memory
		}, mut cache)!
		defer {
			epz.destroy()
		}
		assert epz.memory_plan_non_overlapping()
		assert epz.fused_op_count() == 2

		mut tx := tensor.zeros[f64](s0, .row_major)!
		defer {
			tx.destroy()
		}
		mut ta := tensor.zeros[f64](s03, .row_major)!
		defer {
			ta.destroy()
		}
		mut tb := tensor.full[f64](s32, 1.0, .row_major)!
		defer {
			tb.destroy()
		}
		mut tbias := tensor.full[f64](s2, 3.0, .row_major)!
		defer {
			tbias.destroy()
		}
		mut o_ad := tensor.zeros[f64](s0, .row_major)!
		defer {
			o_ad.destroy()
		}
		mut o_sm := tensor.full[f64](tensor.scalar_shape(), 99.0, .row_major)!
		defer {
			o_sm.destroy()
		}
		mut o_dt := tensor.full[f64](tensor.scalar_shape(), 99.0, .row_major)!
		defer {
			o_dt.destroy()
		}
		mut o_fma := tensor.zeros[f64](tensor.shape_2d(0, 2)!, .row_major)!
		defer {
			o_fma.destroy()
		}
		mut ins := [tx.as_view()!, ta.as_view()!, tb.as_view()!, tbias.as_view()!]
		defer {
			unsafe { ins.free() }
		}
		mut outs := [o_ad.as_mut_view()!, o_sm.as_mut_view()!, o_dt.as_mut_view()!,
			o_fma.as_mut_view()!]
		defer {
			unsafe { outs.free() }
		}
		_ = epz.execute_f64(&ctx, ins, mut outs)!
		assert o_sm.at([]int{})! == 0.0
		assert o_dt.at([]int{})! == 0.0

		// 4. Destroyed handles fail closed with err_uninitialized.
		epz.destroy()
		assert !epz.is_valid()
		if _ := epz.execute_f64(&ctx, ins, mut outs) {
			assert false
		} else {
			check_err_code(err, err_uninitialized)
		}
		mut mp := plan_memory(&gz, MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_best_fit
			workspace_limit: resources.unlimited_limit()
		})!
		mp.destroy()
		assert !mp.is_valid() && !mp.verify_non_overlapping()
		if _ := mp.assignment_at(0) {
			assert false
		} else {
			check_err_code(err, err_uninitialized)
		}
		mut kc := new_kernel_cache(KernelCacheConfig{ max_entries: 4, eviction: .lru })!
		kc.destroy()
		assert !kc.is_valid()
		if _ := kc.get_or_insert(KernelSignature{
			op:          .relu
			dtype:       .f64
			order:       .row_major
			fp_mode:     .strict
			nan_policy:  .reject
			fusion:      .none
			device_kind: .cpu
			device_id:   0
			backend:     .scalar
			rank:        1
		}) {
			assert false
		} else {
			check_err_code(err, err_uninitialized)
		}
	}

	// 5. Fusion must NOT bypass missing cap_elementwise on a cap_f64|cap_matmul-only device.
	{
		mm_only_dev := tensor.Device{
			kind: .cuda
			id:   0
		}
		mm_only_desc := compute.new_device_descriptor(mm_only_dev, compute.cap_f64 | compute.cap_matmul,
			0, 1 << 30, 64)!
		mm_only_prof := compute.new_cost_profile(mm_only_desc, 1000.0, 500.0, 16.0, 100, 100,
			.estimated)!
		mut gm := new_graph(GraphConfig{ max_nodes: 8 })!
		defer {
			gm.destroy()
		}
		a := gm.add_input(tensor.shape_2d(2, 3)!, .f64, .row_major, mm_only_dev)!
		b := gm.add_input(tensor.shape_2d(3, 4)!, .f64, .row_major, mm_only_dev)!
		bias := gm.add_input(tensor.shape_1d(4)!, .f64, .row_major, mm_only_dev)!
		mm := gm.add_binary(.matmul, a, b, OpParams{})!
		ad := gm.add_binary(.add, mm, bias, OpParams{})!
		gm.mark_output(ad)!
		policies := [FusionPolicy.none, .preserve_numerics, .allow_fma_contraction]!
		for fp in policies {
			if _ := compile_for_device(&gm, mm_only_prof, CompileConfig{
				fp_mode:         .strict
				nan_policy:      .reject
				fusion_policy:   fp
				transfer_policy: .forbid_implicit
				selection:       compute.SelectionOptions{ policy: .min_total_cost }
				memory_config:   MemoryPlannerConfig{
					alignment:       64
					reuse_policy:    .greedy_best_fit
					workspace_limit: resources.unlimited_limit()
				}
			}, mut cache)
			{
				assert false
			} else {
				check_err_code(err, err_capability_missing)
			}
		}
	}

	// 6. KernelSignature broadcast metadata distinguishes full [M,N] vs broadcast [N] fused_matmul_add bias.
	{
		mut g_full := new_graph(GraphConfig{ max_nodes: 8 })!
		defer {
			g_full.destroy()
		}
		af := g_full.add_input(tensor.shape_2d(2, 3)!, .f64, .row_major, dev)!
		bf := g_full.add_input(tensor.shape_2d(3, 4)!, .f64, .row_major, dev)!
		cf := g_full.add_input(tensor.shape_2d(2, 4)!, .f64, .row_major, dev)!
		mmf := g_full.add_binary(.matmul, af, bf, OpParams{})!
		adf := g_full.add_binary(.add, mmf, cf, OpParams{})!
		g_full.mark_output(adf)!

		mut g_bcast := new_graph(GraphConfig{ max_nodes: 8 })!
		defer {
			g_bcast.destroy()
		}
		ab := g_bcast.add_input(tensor.shape_2d(2, 3)!, .f64, .row_major, dev)!
		bb := g_bcast.add_input(tensor.shape_2d(3, 4)!, .f64, .row_major, dev)!
		cb := g_bcast.add_input(tensor.shape_1d(4)!, .f64, .row_major, dev)!
		mmb := g_bcast.add_binary(.matmul, ab, bb, OpParams{})!
		adb := g_bcast.add_binary(.add, mmb, cb, OpParams{})!
		g_bcast.mark_output(adb)!

		mut iso_cache := new_kernel_cache(KernelCacheConfig{ max_entries: 8, eviction: .lru })!
		defer {
			iso_cache.destroy()
		}
		cfg := CompileConfig{
			fp_mode:         .strict
			nan_policy:      .reject
			fusion_policy:   .preserve_numerics
			transfer_policy: .forbid_implicit
			selection:       compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:   MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}
		}
		mut ep_f := compile_for_device(&g_full, cpu_prof, cfg, mut iso_cache)!
		defer {
			ep_f.destroy()
		}
		mut ep_b := compile_for_device(&g_bcast, cpu_prof, cfg, mut iso_cache)!
		defer {
			ep_b.destroy()
		}
		assert ep_f.step_at(0)!.kernel_hash != ep_b.step_at(0)!.kernel_hash
		assert iso_cache.len() == 2 && iso_cache.stats().hits == 0
	}

	// 7. KernelCache use_count saturates at max_u64 instead of wrapping to 0.
	{
		mut sat_cache := new_kernel_cache(KernelCacheConfig{ max_entries: 4, eviction: .lru })!
		defer {
			sat_cache.destroy()
		}
		sig := KernelSignature{
			op:          .relu
			dtype:       .f64
			order:       .row_major
			fp_mode:     .strict
			nan_policy:  .reject
			fusion:      .none
			device_kind: .cpu
			device_id:   0
			backend:     .scalar
			rank:        1
		}
		h := sig.content_hash()!
		sat_cache.put(KernelEntry{
			signature:    sig
			content_hash: h
			backend:      .scalar
			compiled_tag: 1
			use_count:    max_u64
		})!
		e1 := sat_cache.get(sig) or { return error('missing entry') }
		assert e1.use_count == max_u64
		e2 := sat_cache.get_or_insert(sig)!
		assert e2.use_count == max_u64
	}

	// 8. Zero-column fused_matmul_add ([2^50, 0] @ [0, 0] + [0]) returns in O(1) with peak_workspace_bytes() == 0.
	{
		mut g0 := new_graph(GraphConfig{ max_nodes: 8 })!
		defer {
			g0.destroy()
		}
		huge_rows := i64(1) << 50
		s_a := tensor.shape_2d(huge_rows, 0)!
		s_b := tensor.shape_2d(0, 0)!
		s_bias := tensor.shape_1d(0)!
		a0 := g0.add_input(s_a, .f64, .row_major, dev)!
		b0 := g0.add_input(s_b, .f64, .row_major, dev)!
		bias0 := g0.add_input(s_bias, .f64, .row_major, dev)!
		mm0 := g0.add_binary(.matmul, a0, b0, OpParams{})!
		ad0 := g0.add_binary(.add, mm0, bias0, OpParams{})!
		g0.mark_output(ad0)!
		mut ep0 := compile_for_device(&g0, cpu_prof, CompileConfig{
			fp_mode:           .strict
			nan_policy:        .reject
			fusion_policy:     .preserve_numerics
			transfer_policy:   .forbid_implicit
			selection:         compute.SelectionOptions{ policy: .min_total_cost }
			memory_config:     MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.finite_limit(0)
			}
			scheduling_policy: .min_peak_memory
		}, mut cache)!
		defer {
			ep0.destroy()
		}
		assert ep0.fused_op_count() == 1
		assert ep0.peak_workspace_bytes() == 0
		assert ep0.memory_plan_non_overlapping()

		mut ta0 := tensor.zeros[f64](s_a, .row_major)!
		defer {
			ta0.destroy()
		}
		mut tb0 := tensor.zeros[f64](s_b, .row_major)!
		defer {
			tb0.destroy()
		}
		mut tbias0 := tensor.zeros[f64](s_bias, .row_major)!
		defer {
			tbias0.destroy()
		}
		mut tout0 := tensor.zeros[f64](s_a, .row_major)!
		defer {
			tout0.destroy()
		}
		mut ins0 := [ta0.as_view()!, tb0.as_view()!, tbias0.as_view()!]
		defer {
			unsafe { ins0.free() }
		}
		mut outs0 := [tout0.as_mut_view()!]
		defer {
			unsafe { outs0.free() }
		}
		rep0 := ep0.execute_f64(&ctx, ins0, mut outs0)!
		assert rep0.steps_executed == 1 && rep0.workspace_peak_bytes == 0
	}
}
