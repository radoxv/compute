module main

import base.context as bctx
import base.errors
import base.resources
import compute
import compute.plan
import tensor

fn run() ! {
	desc := compute.host_cpu_descriptor()
	cpu_profile := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!

	mut g := plan.new_graph(plan.GraphConfig{
		max_nodes: 16
	})!
	defer {
		g.destroy()
	}
	shape := tensor.shape_1d(4)!
	a := g.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	b := g.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	sc := g.add_unary(.scale, a, plan.OpParams{
		scalar_f64: 2.0
	})!
	out_n := g.add_binary(.add, sc, b, plan.OpParams{})!
	g.mark_output(out_n)!

	mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
		max_entries: 16
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}
	ccfg := plan.CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   plan.MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(65536)
		}
	}
	mut ep := plan.compile_for_device(&g, cpu_profile, ccfg, mut cache)!
	defer {
		ep.destroy()
	}
	assert ep.fused_op_count() == 1
	assert ep.eliminated_intermediate_count() == 1
	assert ep.memory_plan_non_overlapping()

	// Recompile identical graph to demonstrate KernelCache hit reuse.
	hits_before := cache.stats().hits
	mut ep2 := plan.compile_for_device(&g, cpu_profile, ccfg, mut cache)!
	defer {
		ep2.destroy()
	}
	assert cache.stats().hits > hits_before

	mut ta := tensor.full[f64](shape, 3.0, .row_major)!
	defer {
		ta.destroy()
	}
	mut tb := tensor.full[f64](shape, 1.0, .row_major)!
	defer {
		tb.destroy()
	}
	mut tout := tensor.zeros[f64](shape, .row_major)!
	defer {
		tout.destroy()
	}

	ctx := bctx.background()
	inputs := [ta.as_view()!, tb.as_view()!]
	defer {
		unsafe { inputs.free() }
	}
	mut outputs := [tout.as_mut_view()!]
	defer {
		unsafe { outputs.free() }
	}
	rep1 := ep.execute_f64(&ctx, inputs, mut outputs)!
	assert rep1.steps_executed == 1 && tout.at_1d(0)! == 7.0

	// Reuse compiled plan across multiple runs with updated input data.
	mut ta_mv := ta.as_mut_view()!
	ta_mv.fill(5.0)!
	mut tb_mv := tb.as_mut_view()!
	tb_mv.fill(2.0)!
	rep2 := ep.execute_f64(&ctx, inputs, mut outputs)!
	assert rep2.steps_executed == 1 && tout.at_1d(0)! == 12.0
	msg := 'compute plan example ok (fused=${ep.fused_op_count()}, cache_hits=${cache.stats().hits})'
	println(msg)
	unsafe { msg.free() }
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('compute plan example failed')
		exit(1)
	}
}
