module main

import base.errors
import compute.plan
import drift_v
import math
import tensor
import x.json2

fn join_ints(vals []int) string {
	if vals.len == 0 {
		return ''
	}
	mut out := '${vals[0]}'
	for i := 1; i < vals.len; i++ {
		next := '${out},${vals[i]}'
		unsafe { out.free() }
		out = next
	}
	return out
}

fn run_plan_graph_case(mut ctx drift_v.DriftContext, case_id string) ! {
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

	dev := tensor.cpu_device()

	match op {
		'graph_config_zero' {
			if _ := plan.new_graph(plan.GraphConfig{}) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut zg := plan.ComputeGraph{}
			mut uninit_code := ''
			if _ := zg.validate() {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'uninit=${uninit_code}'
			unsafe { uninit_code.free() }
		}
		'graph_infer_shapes' {
			observed_writes = ['graph']
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!
			defer {
				g.destroy()
			}
			s23 := tensor.shape_2d(2, 3)!
			s13 := tensor.shape_2d(1, 3)!
			s34 := tensor.shape_2d(3, 4)!
			s4 := tensor.shape_1d(4)!
			a := g.add_input(s23, .f64, .row_major, dev)!
			b := g.add_input(s13, .f64, .row_major, dev)!
			c := g.add_input(s34, .f64, .row_major, dev)!
			v4 := g.add_input(s4, .f64, .row_major, dev)!
			add_n := g.add_binary(.add, a, b, plan.OpParams{})!
			mm_n := g.add_binary(.matmul, a, c, plan.OpParams{})!
			sum_n := g.add_unary(.sum, mm_n, plan.OpParams{})!
			dot_n := g.add_binary(.dot, v4, v4, plan.OpParams{})!

			add_info := g.node_info(add_n)!
			mm_info := g.node_info(mm_n)!
			sum_info := g.node_info(sum_n)!
			dot_info := g.node_info(dot_n)!

			b0 := add_info.shape.dim(0)!
			b1 := add_info.shape.dim(1)!
			m0 := mm_info.shape.dim(0)!
			m1 := mm_info.shape.dim(1)!
			sr := sum_info.shape.rank()
			sn := sum_info.shape.numel()
			dr := dot_info.shape.rank()
			dn := dot_info.shape.numel()
			text_out = 'bcast=${b0},${b1}|mm=${m0},${m1}|sum_rank=${sr}|sum_numel=${sn}|dot_rank=${dr}|dot_numel=${dn}'
		}
		'graph_infer_errors' {
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!
			defer {
				g.destroy()
			}
			s23 := tensor.shape_2d(2, 3)!
			s4 := tensor.shape_1d(4)!
			s8 := tensor.shape_1d(8)!
			a := g.add_input(s23, .f64, .row_major, dev)!
			v4 := g.add_input(s4, .f64, .row_major, dev)!
			v8 := g.add_input(s8, .f64, .row_major, dev)!
			f32_in := g.add_input(s4, .f32, .row_major, dev)!

			mut bcast_code := ''
			if _ := g.add_binary(.add, v4, v8, plan.OpParams{}) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				bcast_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut mm_code := ''
			if _ := g.add_binary(.matmul, a, a, plan.OpParams{}) {
			} else {
				mm_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut dt_code := ''
			if _ := g.add_binary(.add, v4, f32_in, plan.OpParams{}) {
			} else {
				dt_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nan_code := ''
			if _ := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: math.nan() }) {
			} else {
				nan_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bcast_err=${bcast_code}|mm_err=${mm_code}|dtype_err=${dt_code}|nan_param=${nan_code}'
			unsafe {
				bcast_code.free()
				mm_code.free()
				dt_code.free()
				nan_code.free()
			}
		}
		'graph_bounds_errors' {
			observed_writes = ['graph']
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: lim })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			n0 := g.add_input(s4, .f64, .row_major, dev)!
			n1 := g.add_input(s4, .f64, .row_major, dev)!
			_ = g.add_unary(.scale, n0, plan.OpParams{ scalar_f64: 2.0 })!

			mut bad_id_code := ''
			if _ := g.node_info(99) {
			} else {
				bad_id_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bad_arity_code := ''
			if _ := g.add_unary(.add, n0, plan.OpParams{}) {
			} else {
				bad_arity_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut rewire_in_code := ''
			if _ := g.set_unary_input(n0, n1) {
			} else {
				rewire_in_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			if _ := g.add_unary(.relu, n1, plan.OpParams{}) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(g.node_count())
			text_out = 'bad_id=${bad_id_code}|bad_arity=${bad_arity_code}|rewire_input=${rewire_in_code}'
			unsafe {
				bad_id_code.free()
				bad_arity_code.free()
				rewire_in_code.free()
			}
		}
		'graph_cycle_self' {
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			x := g.add_input(s4, .f64, .row_major, dev)!
			n1 := g.add_unary(.scale, x, plan.OpParams{ scalar_f64: 1.0 })!
			if _ := g.set_unary_input(n1, n1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unchanged := g.node_info(n1)!.in0 == x
			text_out = 'unchanged=${unchanged}'
		}
		'graph_cycle_two' {
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			x := g.add_input(s4, .f64, .row_major, dev)!
			n1 := g.add_unary(.scale, x, plan.OpParams{ scalar_f64: 1.0 })!
			n2 := g.add_unary(.relu, n1, plan.OpParams{})!
			if _ := g.set_unary_input(n1, n2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unchanged := g.node_info(n1)!.in0 == x
			text_out = 'unchanged=${unchanged}'
		}
		'graph_cycle_three' {
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			x := g.add_input(s4, .f64, .row_major, dev)!
			n1 := g.add_unary(.scale, x, plan.OpParams{ scalar_f64: 1.0 })!
			n2 := g.add_unary(.relu, n1, plan.OpParams{})!
			n3 := g.add_unary(.scale, n2, plan.OpParams{ scalar_f64: 3.0 })!
			if _ := g.set_unary_input(n1, n3) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			_ = n3
			unchanged := g.node_info(n1)!.in0 == x
			text_out = 'unchanged=${unchanged}'
		}
		'graph_valid_rewire' {
			observed_writes = ['graph']
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			s8 := tensor.shape_1d(8)!
			in0 := g.add_input(s4, .f64, .row_major, dev)!
			in1 := g.add_input(s8, .f64, .row_major, dev)!
			n2 := g.add_unary(.scale, in0, plan.OpParams{ scalar_f64: 2.0 })!
			n3 := g.add_unary(.relu, n2, plan.OpParams{})!
			g.set_unary_input(n2, in1)!

			in0_after := g.node_info(n2)!.in0
			desc_info := g.node_info(n3)!
			desc_numel := desc_info.shape.numel()
			desc_bytes := desc_info.payload_size

			topo := plan.topological_order(&g)!
			defer {
				unsafe { topo.free() }
			}
			topo_str := join_ints(topo)
			defer {
				unsafe { topo_str.free() }
			}

			_ = g.add_binary(.add, n3, in1, plan.OpParams{})!
			mut bad_desc_code := ''
			if _ := g.set_unary_input(n2, in0) {
			} else {
				bad_desc_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			rolled_back := g.node_info(n2)!.in0 == in1 && g.node_info(n3)!.shape.numel() == 8
			text_out = 'in0_after=${in0_after}|desc_numel=${desc_numel}|desc_bytes=${desc_bytes}|bad_desc_err=${bad_desc_code}|bad_desc_rolled_back=${rolled_back}|topo=${topo_str}'
			unsafe { bad_desc_code.free() }
		}
		'graph_kahn_diamond' {
			observed_writes = ['graph']
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			in0 := g.add_input(s4, .f64, .row_major, dev)!
			b1 := g.add_unary(.scale, in0, plan.OpParams{ scalar_f64: 2.0 })!
			b2 := g.add_unary(.relu, in0, plan.OpParams{})!
			join_n := g.add_binary(.add, b1, b2, plan.OpParams{})!
			g.mark_output(join_n)!

			order := plan.topological_order(&g)!
			defer {
				unsafe { order.free() }
			}
			mut into_buf := []int{len: g.node_count(), cap: g.node_count()}
			defer {
				unsafe { into_buf.free() }
			}
			cnt := g.topological_order_into(mut into_buf)!
			mut into_match := cnt == order.len
			if into_match {
				for i := 0; i < cnt; i++ {
					if order[i] != into_buf[i] {
						into_match = false
						break
					}
				}
			}
			ord_str := join_ints(order)
			defer {
				unsafe { ord_str.free() }
			}
			text_out = 'order=${ord_str}|into_match=${into_match}'
		}
		'graph_outputs_empty' {
			observed_writes = ['graph']
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s4 := tensor.shape_1d(4)!
			in0 := g.add_input(s4, .f64, .row_major, dev)!
			mut empty_code := ''
			if _ := g.validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				empty_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			g.mark_output(in0)!
			mut dup_code := ''
			if _ := g.mark_output(in0) {
			} else {
				dup_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut valid_after := true
			g.validate() or {
				valid_after = false
				errors.destroy_error(err)
			}
			text_out = 'empty_val=${empty_code}|dup_out=${dup_code}|valid_after_mark=${valid_after}'
			unsafe {
				empty_code.free()
				dup_code.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut graph_frame := map[string]json2.Any{}
	graph_frame['before'] = json2.Any('0')
	graph_after := if 'graph' in observed_writes { 'mutated:${int_out}' } else { '0' }
	graph_frame['after'] = json2.Any(graph_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['graph'] = json2.Any(graph_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			frame_json.free()
			graph_after.free()
			graph_frame.free()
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

fn test_compute_plan_graph_contract() ! {
	cases := [
		'graph-config-zero-and-uninitialized-rejected',
		'graph-shape-dtype-inference-broadcast-matmul-reduction',
		'graph-shape-dtype-and-nan-param-rejected',
		'graph-invalid-node-arity-and-max-nodes-rejected',
		'graph-self-loop-cycle-rejected-atomic',
		'graph-two-node-cycle-rejected-atomic',
		'graph-three-node-cycle-rejected-atomic',
		'graph-valid-rewire-preserves-dag',
		'graph-deterministic-kahn-topological-order',
		'graph-output-marking-and-empty-validation',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'compute-plan-graph'
		test:     'tools.drift.tests.compute_plan_graph_drift_test#test_compute_plan_graph_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_plan_graph_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
