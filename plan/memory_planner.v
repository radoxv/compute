module plan

import base.errors
import base.resources
import memory

// MemoryPlannerConfig configures alignment, interval reuse policy, and optional workspace cap.
// Zero value fails closed on validate().
pub struct MemoryPlannerConfig {
pub:
	alignment       u64
	reuse_policy    ReusePolicy
	workspace_limit resources.Limit
}

// validate verifies power-of-two alignment, set reuse policy, and set workspace_limit.
pub fn (c MemoryPlannerConfig) validate() ! {
	if !memory.is_power_of_two(c.alignment) || c.alignment < 8
		|| c.alignment > memory.max_alignment {
		return errors.new_literal(err_invalid_alignment, .invalid_input, 'invalid workspace alignment')
	}
	if c.reuse_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset workspace reuse policy')
	}
	c.workspace_limit.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid workspace_limit')
	}
}

// BufferAssignment records the planned workspace offset and liveness interval of one graph node.
pub struct BufferAssignment {
pub:
	node_id      int
	offset       u64
	size_bytes   u64
	aligned_size u64
	first_step   int
	last_step    int
	is_workspace bool
}

// MemoryPlan stores planned non-overlapping aligned workspace assignments for a ComputeGraph.
// Single owner; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct MemoryPlan {
	align_bytes       u64
	peak              u64
	unoptimized_total u64
	initialized       bool
mut:
	assignments []BufferAssignment
}

fn ws_index_less(assignments []BufferAssignment, a_idx int, b_idx int, is_best_fit bool) bool {
	a := assignments[a_idx]
	b := assignments[b_idx]
	if is_best_fit {
		a_life := if a.last_step >= a.first_step { a.last_step - a.first_step } else { 0 }
		b_life := if b.last_step >= b.first_step { b.last_step - b.first_step } else { 0 }
		if a.aligned_size != b.aligned_size {
			return a.aligned_size > b.aligned_size
		}
		if a_life != b_life {
			return a_life > b_life
		}
		if a.first_step != b.first_step {
			return a.first_step < b.first_step
		}
		return a.node_id < b.node_id
	}
	if a.first_step != b.first_step {
		return a.first_step < b.first_step
	}
	if a.aligned_size != b.aligned_size {
		return a.aligned_size > b.aligned_size
	}
	return a.node_id < b.node_id
}

// In-place O(N log N) worst-case heapsort for deterministic interval placement order.
fn sort_ws_indices(mut ws_idx []int, assignments []BufferAssignment, is_best_fit bool) {
	n := ws_idx.len
	if n <= 1 {
		return
	}
	mut start := n / 2 - 1
	for start >= 0 {
		sift_down_ws(mut ws_idx, start, n, assignments, is_best_fit)
		start--
	}
	mut end := n - 1
	for end > 0 {
		tmp := ws_idx[0]
		ws_idx[0] = ws_idx[end]
		ws_idx[end] = tmp
		sift_down_ws(mut ws_idx, 0, end, assignments, is_best_fit)
		end--
	}
}

fn sift_down_ws(mut ws_idx []int, root_in int, limit int, assignments []BufferAssignment, is_best_fit bool) {
	mut root := root_in
	for {
		left := root * 2 + 1
		if left >= limit {
			break
		}
		mut largest := root
		if ws_index_less(assignments, ws_idx[largest], ws_idx[left], is_best_fit) {
			largest = left
		}
		right := left + 1
		if right < limit && ws_index_less(assignments, ws_idx[largest], ws_idx[right], is_best_fit) {
			largest = right
		}
		if largest == root {
			break
		}
		tmp := ws_idx[root]
		ws_idx[root] = ws_idx[largest]
		ws_idx[largest] = tmp
		root = largest
	}
}

fn assign_workspace_offsets(mut assignments []BufferAssignment, cfg MemoryPlannerConfig) !(u64, u64) {
	if cfg.reuse_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset workspace reuse policy')
	}
	mut unopt := u64(0)
	for a in assignments {
		if a.is_workspace && a.aligned_size > 0 {
			unopt = checked_add_u64(unopt, a.aligned_size)!
		}
	}

	mut peak := u64(0)
	if cfg.reuse_policy == .no_reuse {
		mut cur := u64(0)
		for i := 0; i < assignments.len; i++ {
			if assignments[i].is_workspace && assignments[i].aligned_size > 0 {
				assignments[i] = BufferAssignment{
					node_id:      assignments[i].node_id
					offset:       cur
					size_bytes:   assignments[i].size_bytes
					aligned_size: assignments[i].aligned_size
					first_step:   assignments[i].first_step
					last_step:    assignments[i].last_step
					is_workspace: true
				}
				cur = checked_add_u64(cur, assignments[i].aligned_size)!
			}
		}
		peak = cur
	} else {
		is_best_fit := cfg.reuse_policy == .greedy_best_fit
		mut ws_idx := []int{cap: assignments.len}
		defer {
			unsafe { ws_idx.free() }
		}
		for i := 0; i < assignments.len; i++ {
			if assignments[i].is_workspace && assignments[i].aligned_size > 0 {
				ws_idx << i
			}
		}
		// Deterministic O(N log N) sort:
		// - .greedy_first_fit: (first_step asc, aligned_size desc, node_id asc) [exact v0.1.0 order]
		// - .greedy_best_fit:  (aligned_size desc, lifetime desc, first_step asc, node_id asc)
		sort_ws_indices(mut ws_idx, assignments, is_best_fit)

		// Maintain placed strictly sorted by (offset asc, end asc) so each placement runs a single
		// O(k) coalesced-hole sweep and O(k) insertion -> strict O(N^2) worst-case time, O(N) space.
		mut placed := []int{cap: ws_idx.len}
		defer {
			unsafe { placed.free() }
		}

		for idx in ws_idx {
			cur := assignments[idx]
			mut has_overlap := false
			mut has_hole := false
			mut best_hole_sz := u64(0)
			mut best_off := u64(0)
			mut cursor := u64(0)

			for p_idx in placed {
				p := assignments[p_idx]
				if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
					has_overlap = true
					sp_start := p.offset
					sp_end := checked_add_u64(p.offset, p.aligned_size)!
					if sp_start > cursor {
						aligned_start := memory.align_up(cursor, cfg.alignment) or {
							errors.destroy_error(err)
							return errors.new_literal(err_overflow, .invalid_input, 'aligned workspace offset overflow')
						}
						if sp_start > aligned_start {
							hole_sz := sp_start - aligned_start
							if hole_sz >= cur.aligned_size {
								if !is_best_fit {
									best_off = aligned_start
									has_hole = true
									break
								}
								if !has_hole || hole_sz < best_hole_sz
									|| (hole_sz == best_hole_sz && aligned_start < best_off) {
									has_hole = true
									best_hole_sz = hole_sz
									best_off = aligned_start
								}
							}
						}
					}
					if sp_end > cursor {
						cursor = sp_end
					}
				}
			}

			if has_overlap && !has_hole {
				best_off = memory.align_up(cursor, cfg.alignment) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'aligned workspace offset overflow')
				}
			}

			end_off := checked_add_u64(best_off, cur.aligned_size)!
			if end_off > peak {
				peak = end_off
			}
			assignments[idx] = BufferAssignment{
				node_id:      cur.node_id
				offset:       best_off
				size_bytes:   cur.size_bytes
				aligned_size: cur.aligned_size
				first_step:   cur.first_step
				last_step:    cur.last_step
				is_workspace: true
			}
			placed << idx
			mut ins := placed.len - 1
			for ins > 0 {
				prev := assignments[placed[ins - 1]]
				prev_end := prev.offset + prev.aligned_size
				if prev.offset < best_off || (prev.offset == best_off && prev_end <= end_off) {
					break
				}
				placed[ins] = placed[ins - 1]
				ins--
			}
			placed[ins] = idx
		}
	}

	if cfg.workspace_limit.kind() == .finite && peak > cfg.workspace_limit.value() {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'workspace peak exceeds workspace_limit')
	}
	return peak, unopt
}

// plan_memory computes liveness intervals and aligned non-overlapping workspace offsets for graph
// using the default .min_id_topological schedule.
pub fn plan_memory(graph &ComputeGraph, cfg MemoryPlannerConfig) !MemoryPlan {
	return plan_memory_with_schedule(graph, cfg, .min_id_topological)
}

// plan_memory_with_schedule computes liveness intervals (in executable-step coordinates matching
// ExecutionPlan steps) and aligned non-overlapping workspace offsets for graph under an explicit
// SchedulingPolicy using cfg.alignment-rounded workspace sizes. Fails closed on .unset policy.
pub fn plan_memory_with_schedule(graph &ComputeGraph, cfg MemoryPlannerConfig, policy SchedulingPolicy) !MemoryPlan {
	graph.validate()!
	cfg.validate()!
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset scheduling policy')
	}
	n := graph.nodes.len
	mut order := []int{len: n, cap: n}
	defer {
		unsafe { order.free() }
	}
	no_elim := []bool{}
	schedule_nodes_into(graph.nodes, no_elim, policy, cfg.alignment, mut order)!

	// Index non-input ops in executable-step coordinates (0..exec_steps-1) so liveness intervals
	// match ExecutionPlan steps even when input nodes are interleaved with ops.
	mut step_of := []int{len: n, cap: n, init: -1}
	defer {
		unsafe { step_of.free() }
	}
	mut exec_steps := 0
	for nid in order {
		if graph.nodes[nid].op != .input {
			step_of[nid] = exec_steps
			exec_steps++
		}
	}

	mut ok := false
	mut assignments := []BufferAssignment{len: n, cap: n}
	defer {
		if !ok {
			unsafe { assignments.free() }
		}
	}

	for u in graph.nodes {
		if u.op == .input {
			assignments[u.id] = BufferAssignment{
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
		mut aligned_sz := u64(0)
		mut is_ws := false
		if sz > 0 {
			aligned_sz = memory.align_up(sz, cfg.alignment) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'aligned size overflow')
			}
			is_ws = true
		}
		first := step_of[u.id]
		last := if u.is_output { exec_steps } else { first }
		assignments[u.id] = BufferAssignment{
			node_id:      u.id
			offset:       0
			size_bytes:   sz
			aligned_size: aligned_sz
			first_step:   first
			last_step:    last
			is_workspace: is_ws
		}
	}

	for v in graph.nodes {
		if v.op == .input {
			continue
		}
		sv := step_of[v.id]
		if v.input_count >= 1 && v.in0 >= 0 && graph.nodes[v.in0].op != .input
			&& !graph.nodes[v.in0].is_output && sv > assignments[v.in0].last_step {
			cur_a := assignments[v.in0]
			assignments[v.in0] = BufferAssignment{
				...cur_a
				last_step: sv
			}
		}
		if v.input_count >= 2 && v.in1 >= 0 && graph.nodes[v.in1].op != .input
			&& !graph.nodes[v.in1].is_output && sv > assignments[v.in1].last_step {
			cur_a := assignments[v.in1]
			assignments[v.in1] = BufferAssignment{
				...cur_a
				last_step: sv
			}
		}
		if v.input_count >= 3 && v.in2 >= 0 && graph.nodes[v.in2].op != .input
			&& !graph.nodes[v.in2].is_output && sv > assignments[v.in2].last_step {
			cur_a := assignments[v.in2]
			assignments[v.in2] = BufferAssignment{
				...cur_a
				last_step: sv
			}
		}
	}

	peak, unopt := assign_workspace_offsets(mut assignments, cfg)!
	ok = true
	return MemoryPlan{
		align_bytes:       cfg.alignment
		peak:              peak
		unoptimized_total: unopt
		initialized:       true
		assignments:       assignments
	}
}

// is_valid reports whether p is an initialized MemoryPlan.
pub fn (p &MemoryPlan) is_valid() bool {
	return p.initialized
}

// alignment returns the configured byte alignment of p.
pub fn (p &MemoryPlan) alignment() u64 {
	return p.align_bytes
}

// assignment_count returns the number of recorded node assignments.
pub fn (p &MemoryPlan) assignment_count() int {
	return p.assignments.len
}

// assignment_for returns the BufferAssignment for node_id, or none if absent.
pub fn (p &MemoryPlan) assignment_for(node_id int) ?BufferAssignment {
	if !p.initialized {
		return none
	}
	for a in p.assignments {
		if a.node_id == node_id {
			return a
		}
	}
	return none
}

// assignment_at returns the BufferAssignment at index.
pub fn (p &MemoryPlan) assignment_at(index int) !BufferAssignment {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized memory plan')
	}
	if index < 0 || index >= p.assignments.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'assignment index out of range')
	}
	return p.assignments[index]
}

// peak_bytes returns the total aligned scratch workspace size required simultaneously.
pub fn (p &MemoryPlan) peak_bytes() u64 {
	return p.peak
}

// unoptimized_bytes returns the sum of aligned buffer sizes without interval reuse.
pub fn (p &MemoryPlan) unoptimized_bytes() u64 {
	return p.unoptimized_total
}

// reuse_savings_bytes returns unoptimized_bytes() - peak_bytes().
pub fn (p &MemoryPlan) reuse_savings_bytes() u64 {
	if p.unoptimized_total >= p.peak {
		return p.unoptimized_total - p.peak
	}
	return 0
}

// verify_non_overlapping checks all pairs of simultaneously live workspace slots for strict byte disjointness.
pub fn (p &MemoryPlan) verify_non_overlapping() bool {
	if !p.initialized || !memory.is_power_of_two(p.align_bytes) || p.align_bytes < 8 {
		return false
	}
	for a in p.assignments {
		if a.is_workspace && a.aligned_size > 0 {
			if (a.offset % p.align_bytes) != 0 {
				return false
			}
			if a.offset > max_u64 - a.aligned_size {
				return false
			}
			if a.aligned_size > p.peak || a.offset > p.peak - a.aligned_size {
				return false
			}
		}
	}
	for i := 0; i < p.assignments.len; i++ {
		a := p.assignments[i]
		if !a.is_workspace || a.aligned_size == 0 {
			continue
		}
		for j := i + 1; j < p.assignments.len; j++ {
			b := p.assignments[j]
			if !b.is_workspace || b.aligned_size == 0 {
				continue
			}
			if a.first_step <= b.last_step && b.first_step <= a.last_step {
				a_end := a.offset + a.aligned_size
				b_end := b.offset + b.aligned_size
				if !(a_end <= b.offset || b_end <= a.offset) {
					return false
				}
			}
		}
	}
	return true
}

// destroy releases owned assignment storage idempotently under -gc none.
pub fn (mut p MemoryPlan) destroy() {
	if p.assignments.cap > 0 {
		unsafe { p.assignments.free() }
	}
	p = MemoryPlan{}
}
