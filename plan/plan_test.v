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
