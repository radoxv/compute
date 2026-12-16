module main

import base.errors
import base.resources
import compute.plan
import drift_v
import kernels
import tensor
import x.json2

fn base_sig() plan.KernelSignature {
	return plan.KernelSignature{
		op:            .add
		dtype:         .f64
		order:         .row_major
		fp_mode:       .strict
		nan_policy:    .reject
		fusion:        .none
		device_kind:   .cpu
		device_id:     0
		backend:       .scalar
		rank:          1
		isa_mask:      0
		is_broadcast:  false
		simd_compiled: false
	}
}

fn run_plan_memory_cache_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'memplan_chain_reuse' {
			chain_len := int(ctx.when_int(case_id, 'int_input')!)
			dim := int(ctx.when_int(case_id, 'int_arg')!)
			align := u64(ctx.when_int(case_id, 'int_limit')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!
			defer {
				g.destroy()
			}
			s := tensor.shape_1d(dim)!
			mut cur := g.add_input(s, .f64, .row_major, dev)!
			for _ in 0 .. chain_len {
				cur = g.add_unary(.scale, cur, plan.OpParams{ scalar_f64: 2.0 })!
			}
			g.mark_output(cur)!
			mut mp_nr := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .no_reuse
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp_nr.destroy()
			}
			mut mp := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp.destroy()
			}
			int_out = i64(mp.peak_bytes())
			int_sec = i64(mp_nr.peak_bytes())
			sav := mp_nr.peak_bytes() - mp.peak_bytes()
			non_ov := mp.verify_non_overlapping()
			text_out = 'no_reuse_peak=${int_sec}|savings=${sav}|non_overlap=${non_ov}'
		}
		'memplan_diamond_non_overlap' {
			dim := int(ctx.when_int(case_id, 'int_arg')!)
			align := u64(ctx.when_int(case_id, 'int_limit')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!
			defer {
				g.destroy()
			}
			s := tensor.shape_1d(dim)!
			in0 := g.add_input(s, .f64, .row_major, dev)!
			b1 := g.add_unary(.scale, in0, plan.OpParams{ scalar_f64: 2.0 })!
			b2 := g.add_unary(.relu, in0, plan.OpParams{})!
			join_n := g.add_binary(.add, b1, b2, plan.OpParams{})!
			final_n := g.add_unary(.scale, join_n, plan.OpParams{ scalar_f64: 3.0 })!
			g.mark_output(final_n)!
			mut mp := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp.destroy()
			}
			a_b1 := mp.assignment_for(b1) or { return error('missing b1 assignment') }
			a_b2 := mp.assignment_for(b2) or { return error('missing b2 assignment') }
			a_fin := mp.assignment_for(final_n) or { return error('missing final assignment') }
			branches_disjoint := a_b1.offset + a_b1.aligned_size <= a_b2.offset
				|| a_b2.offset + a_b2.aligned_size <= a_b1.offset
			final_reused := a_fin.offset < mp.unoptimized_bytes() - a_fin.aligned_size
			int_out = i64(mp.peak_bytes())
			int_sec = i64(mp.unoptimized_bytes())
			non_ov := mp.verify_non_overlapping()
			text_out = 'non_overlap=${non_ov}|branches_disjoint=${branches_disjoint}|final_reused=${final_reused}'
		}
		'memplan_errors' {
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s := tensor.shape_1d(8)!
			in0 := g.add_input(s, .f64, .row_major, dev)!
			b1 := g.add_unary(.scale, in0, plan.OpParams{ scalar_f64: 2.0 })!
			b2 := g.add_unary(.relu, b1, plan.OpParams{})!
			g.mark_output(b2)!

			if _ := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.finite_limit(64)
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}

			mut bad_align_code := ''
			if _ := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       48
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})
			{
			} else {
				bad_align_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut unset_reuse_code := ''
			if _ := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .unset
				workspace_limit: resources.unlimited_limit()
			})
			{
			} else {
				unset_reuse_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut unset_limit_code := ''
			if _ := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       64
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.Limit{}
			})
			{
			} else {
				unset_limit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bad_align=${bad_align_code}|unset_reuse=${unset_reuse_code}|unset_limit=${unset_limit_code}'
			unsafe {
				bad_align_code.free()
				unset_reuse_code.free()
				unset_limit_code.free()
			}
		}
		'memplan_alignment' {
			dim := int(ctx.when_int(case_id, 'int_input')!)
			align := u64(ctx.when_int(case_id, 'int_arg')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 8 })!
			defer {
				g.destroy()
			}
			s := tensor.shape_1d(dim)!
			in0 := g.add_input(s, .f64, .row_major, dev)!
			n1 := g.add_unary(.scale, in0, plan.OpParams{ scalar_f64: 2.0 })!
			g.mark_output(n1)!
			mut mp := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp.destroy()
			}
			a1 := mp.assignment_for(n1) or { return error('missing n1 assignment') }
			int_out = i64(a1.aligned_size)
			int_sec = i64(a1.size_bytes)
			bool_out = a1.offset % align == 0 && mp.verify_non_overlapping()
		}
		'kcache_validation' {
			mut bad_cfg_code := ''
			if _ := plan.new_kernel_cache(plan.KernelCacheConfig{}) {
			} else {
				bad_cfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s_op := plan.KernelSignature{
				...base_sig()
				op: .unset
			}
			mut unset_op_code := ''
			if _ := s_op.validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				unset_op_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s_fp := plan.KernelSignature{
				...base_sig()
				fp_mode: .unset
			}
			mut unset_fp_code := ''
			if _ := s_fp.validate() {
			} else {
				unset_fp_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s_ord := plan.KernelSignature{
				...base_sig()
				order: .unset
			}
			mut unset_ord_code := ''
			if _ := s_ord.validate() {
			} else {
				unset_ord_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s_dev := plan.KernelSignature{
				...base_sig()
				device_kind: .unset
			}
			mut unset_dev_code := ''
			if _ := s_dev.validate() {
			} else {
				unset_dev_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bad_cfg=${bad_cfg_code}|unset_op=${unset_op_code}|unset_fp=${unset_fp_code}|unset_order=${unset_ord_code}|unset_dev=${unset_dev_code}'
			unsafe {
				bad_cfg_code.free()
				unset_op_code.free()
				unset_fp_code.free()
				unset_ord_code.free()
				unset_dev_code.free()
			}
		}
		'kcache_hit_miss' {
			observed_writes = ['cache']
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			sig := base_sig()
			e1 := cache.get_or_insert(sig)!
			e2 := cache.get_or_insert(sig)!
			hit_eq := e1.content_hash == e2.content_hash && e1.compiled_tag == e2.compiled_tag
			st := cache.stats()
			inv_removed := cache.invalidate(sig)
			miss_none := cache.get(sig) == none
			len_after := cache.len()
			int_out = i64(st.misses)
			int_sec = i64(st.hits)
			text_out = 'miss_none=${miss_none}|hit_eq=${hit_eq}|inv_removed=${inv_removed}|len_after=${len_after}'
		}
		'kcache_isa_isolation' {
			observed_writes = ['cache']
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 8
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			s1 := plan.KernelSignature{
				...base_sig()
				isa_mask: 0
			}
			s2 := plan.KernelSignature{
				...base_sig()
				isa_mask: 1
			}
			e1 := cache.get_or_insert(s1)!
			e2 := cache.get_or_insert(s2)!
			distinct_hash := e1.content_hash != e2.content_hash
			distinct_tag := e1.compiled_tag != e2.compiled_tag
			no_cross_hit := cache.stats().hits == 0
			int_out = i64(cache.len())
			bool_out = distinct_hash && distinct_tag && no_cross_hit
			text_out = 'distinct_hash=${distinct_hash}|distinct_tag=${distinct_tag}|no_cross_hit=${no_cross_hit}'
		}
		'kcache_precision_isolation' {
			observed_writes = ['cache']
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: 16
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			s0 := base_sig()
			s1 := plan.KernelSignature{
				...base_sig()
				fp_mode: .approx
			}
			s2 := plan.KernelSignature{
				...base_sig()
				nan_policy: .propagate
			}
			s3 := plan.KernelSignature{
				...base_sig()
				dtype: .f32
			}
			s4 := plan.KernelSignature{
				...base_sig()
				fusion: .preserve_numerics
			}
			s5 := plan.KernelSignature{
				...base_sig()
				order: .col_major
			}
			s6 := plan.KernelSignature{
				...base_sig()
				backend: kernels.KernelBackend.avx2
			}
			s7 := plan.KernelSignature{
				...base_sig()
				is_broadcast: true
			}
			sigs := [s0, s1, s2, s3, s4, s5, s6, s7]!
			mut hashes := []u64{cap: 8}
			defer {
				unsafe { hashes.free() }
			}
			for sg in sigs {
				ent := cache.get_or_insert(sg)!
				hashes << ent.content_hash
			}
			mut all_distinct := true
			for i := 0; i < hashes.len; i++ {
				for j := i + 1; j < hashes.len; j++ {
					if hashes[i] == hashes[j] {
						all_distinct = false
					}
				}
			}
			no_cross_hit := cache.stats().hits == 0
			int_out = i64(cache.len())
			bool_out = all_distinct && no_cross_hit
			text_out = 'all_distinct=${all_distinct}|no_cross_hit=${no_cross_hit}'
		}
		'kcache_reject_full' {
			observed_writes = ['cache']
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: lim
				eviction:    .reject_full
			})!
			defer {
				cache.destroy()
			}
			sa := plan.KernelSignature{
				...base_sig()
				rank: 1
			}
			sb := plan.KernelSignature{
				...base_sig()
				rank: 2
			}
			sc := plan.KernelSignature{
				...base_sig()
				rank: 3
			}
			_ = cache.get_or_insert(sa)!
			_ = cache.get_or_insert(sb)!
			if _ := cache.get_or_insert(sc) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			existing_intact := cache.get(sa) != none && cache.get(sb) != none
			int_out = i64(cache.len())
			ev := cache.stats().evictions
			text_out = 'evictions=${ev}|existing_intact=${existing_intact}'
		}
		'kcache_lru_eviction' {
			observed_writes = ['cache']
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
				max_entries: lim
				eviction:    .lru
			})!
			defer {
				cache.destroy()
			}
			sa := plan.KernelSignature{
				...base_sig()
				rank: 1
			}
			sb := plan.KernelSignature{
				...base_sig()
				rank: 2
			}
			sc := plan.KernelSignature{
				...base_sig()
				rank: 3
			}
			_ = cache.get_or_insert(sa)!
			_ = cache.get_or_insert(sb)!
			_ = cache.get(sa)
			_ = cache.get_or_insert(sc)!
			a_present := cache.get(sa) != none
			b_evicted := cache.get(sb) == none
			c_present := cache.get(sc) != none
			int_out = i64(cache.len())
			int_sec = i64(cache.stats().evictions)
			text_out = 'a_present=${a_present}|b_evicted=${b_evicted}|c_present=${c_present}'
		}
		'memplan_best_fit_hetero' {
			align := u64(ctx.when_int(case_id, 'int_arg')!)
			mut g := plan.new_graph(plan.GraphConfig{ max_nodes: 32 })!
			defer {
				g.destroy()
			}
			w_16_128 := g.add_input(tensor.shape_2d(16, 128)!, .f64, .row_major, dev)!
			w_128_16 := g.add_input(tensor.shape_2d(128, 16)!, .f64, .row_major, dev)!
			w_16_48 := g.add_input(tensor.shape_2d(16, 48)!, .f64, .row_major, dev)!
			w_48_16 := g.add_input(tensor.shape_2d(48, 16)!, .f64, .row_major, dev)!
			mut cur := g.add_input(tensor.shape_2d(4, 16)!, .f64, .row_major, dev)!
			for _ in 0 .. 2 {
				h_big := g.add_binary(.matmul, cur, w_16_128, plan.OpParams{})!
				h_med := g.add_binary(.matmul, cur, w_16_48, plan.OpParams{})!
				b_out := g.add_binary(.matmul, g.add_unary(.relu, h_big, plan.OpParams{})!,
					w_128_16, plan.OpParams{})!
				m_out := g.add_binary(.matmul, g.add_unary(.relu, h_med, plan.OpParams{})!,
					w_48_16, plan.OpParams{})!
				cur = g.add_binary(.add, b_out, m_out, plan.OpParams{})!
			}
			g.mark_output(cur)!

			mut mp_ff := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp_ff.destroy()
			}
			mut mp_bf := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp_bf.destroy()
			}
			mut aligned_ok := true
			for i := 0; i < mp_bf.assignment_count(); i++ {
				asg := mp_bf.assignment_at(i)!
				if asg.is_workspace && asg.aligned_size > 0 && asg.offset % align != 0 {
					aligned_ok = false
				}
			}
			mut lim_code := ''
			if _ := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.finite_limit(mp_bf.peak_bytes() - 1)
			})
			{
			} else {
				lim_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			non_ov := mp_bf.verify_non_overlapping()
			bf_lt_ff := mp_bf.peak_bytes() < mp_ff.peak_bytes()
			int_out = i64(mp_bf.peak_bytes())
			int_sec = i64(mp_ff.peak_bytes())
			bool_out = non_ov && aligned_ok && bf_lt_ff
			text_out = 'non_overlap=${non_ov}|aligned=${aligned_ok}|bf_lt_ff=${bf_lt_ff}|limit_err=${lim_code}'
			unsafe { lim_code.free() }
		}
		'memplan_min_peak_schedule' {
			num_b := int(ctx.when_int(case_id, 'int_input')!)
			elems := int(ctx.when_int(case_id, 'int_arg')!)
			align := u64(ctx.when_int(case_id, 'int_limit')!)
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
				br[b] = g.add_unary(.scale, br[b], plan.OpParams{ scalar_f64: 0.5 })!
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

			ord := plan.topological_order_with_policy(&g, .min_peak_memory)!
			defer {
				unsafe { ord.free() }
			}
			mut pos := []int{len: g.node_count(), cap: g.node_count(), init: -1}
			defer {
				unsafe { pos.free() }
			}
			for idx, nid in ord {
				pos[nid] = idx
			}
			mut topo_valid := ord.len == g.node_count()
			for i := 0; i < g.node_count(); i++ {
				info := g.node_info(i)!
				if info.input_count >= 1 && pos[info.in0] >= pos[i] {
					topo_valid = false
				}
				if info.input_count >= 2 && pos[info.in1] >= pos[i] {
					topo_valid = false
				}
			}

			mut mp_def := plan.plan_memory(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_first_fit
				workspace_limit: resources.unlimited_limit()
			})!
			defer {
				mp_def.destroy()
			}
			mut mp_mpm := plan.plan_memory_with_schedule(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}, .min_peak_memory)!
			defer {
				mp_mpm.destroy()
			}
			mut unset_code := ''
			if _ := plan.plan_memory_with_schedule(&g, plan.MemoryPlannerConfig{
				alignment:       align
				reuse_policy:    .greedy_best_fit
				workspace_limit: resources.unlimited_limit()
			}, .unset)
			{
			} else {
				unset_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			non_ov := mp_mpm.verify_non_overlapping()
			mpm_lt_def := mp_mpm.peak_bytes() < mp_def.peak_bytes()
			int_out = i64(mp_mpm.peak_bytes())
			int_sec = i64(mp_def.peak_bytes())
			bool_out = non_ov && topo_valid && mpm_lt_def
			text_out = 'non_overlap=${non_ov}|topo_valid=${topo_valid}|mpm_lt_default=${mpm_lt_def}|unset_err=${unset_code}'
			unsafe { unset_code.free() }
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut cache_frame := map[string]json2.Any{}
	cache_before := '0'
	cache_after := if 'cache' in observed_writes { 'mutated:${int_out}' } else { '0' }
	cache_frame['before'] = json2.Any(cache_before)
	cache_frame['after'] = json2.Any(cache_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['cache'] = json2.Any(cache_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			frame_json.free()
			cache_after.free()
			cache_frame.free()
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

fn test_compute_plan_memory_cache_contract() ! {
	cases := [
		'memory-planner-sequential-chain-reuses-intervals',
		'memory-planner-diamond-dag-no-simultaneous-overlap',
		'memory-planner-invalid-config-and-limit-exceeded',
		'memory-planner-alignment-rounding',
		'kernel-cache-config-and-signature-validation',
		'kernel-cache-hit-miss-and-invalidate',
		'kernel-cache-isa-mask-isolation',
		'kernel-cache-precision-order-backend-and-fusion-isolation',
		'kernel-cache-reject-full-atomic',
		'kernel-cache-lru-eviction-order',
		'memory-planner-best-fit-reduces-heterogeneous-peak',
		'memory-planner-schedule-min-peak-memory-and-unset-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'compute-plan-memory-cache'
		test:     'tools.drift.tests.compute_plan_memory_cache_drift_test#test_compute_plan_memory_cache_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_plan_memory_cache_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
