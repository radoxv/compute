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

fn assign_workspace_offsets(mut assignments []BufferAssignment, cfg MemoryPlannerConfig) !(u64, u64) {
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
		mut ws_idx := []int{cap: assignments.len}
		defer {
			unsafe { ws_idx.free() }
		}
		for i := 0; i < assignments.len; i++ {
			if assignments[i].is_workspace && assignments[i].aligned_size > 0 {
				ws_idx << i
			}
		}
		// Deterministic sort: (first_step asc, aligned_size desc, node_id asc).
		for i := 1; i < ws_idx.len; i++ {
			key := ws_idx[i]
			ka := assignments[key]
			mut j := i - 1
			for j >= 0 {
				jb := assignments[ws_idx[j]]
				swap := jb.first_step > ka.first_step
					|| (jb.first_step == ka.first_step && jb.aligned_size < ka.aligned_size)
					|| (jb.first_step == ka.first_step && jb.aligned_size == ka.aligned_size
						&& jb.node_id > ka.node_id)
				if !swap {
					break
				}
				ws_idx[j + 1] = ws_idx[j]
				j--
			}
			ws_idx[j + 1] = key
		}

		mut placed := []int{cap: ws_idx.len}
		defer {
			unsafe { placed.free() }
		}
		mut cands := []u64{cap: ws_idx.len + 1}
		defer {
			unsafe { cands.free() }
		}

		for idx in ws_idx {
			cur := assignments[idx]
			cands.clear()
			cands << 0
			for p_idx in placed {
				p := assignments[p_idx]
				if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
					end_p := checked_add_u64(p.offset, p.aligned_size)!
					cands << end_p
				}
			}

			mut has_best := false
			mut best_off := u64(0)
			for cand in cands {
				cand_end := checked_add_u64(cand, cur.aligned_size)!
				mut ok_cand := true
				for p_idx in placed {
					p := assignments[p_idx]
					if p.first_step <= cur.last_step && cur.first_step <= p.last_step {
						p_end := p.offset + p.aligned_size
						if !(cand_end <= p.offset || p_end <= cand) {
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
			if !has_best {
				return errors.new_literal(err_overflow, .invalid_input, 'failed to find non-overlapping workspace offset')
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
		}
	}

	if cfg.workspace_limit.kind() == .finite && peak > cfg.workspace_limit.value() {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'workspace peak exceeds workspace_limit')
	}
	return peak, unopt
}

// plan_memory computes liveness intervals and aligned non-overlapping workspace offsets for graph.
pub fn plan_memory(graph &ComputeGraph, cfg MemoryPlannerConfig) !MemoryPlan {
	graph.validate()!
	cfg.validate()!
	order := topological_order(graph)!
	defer {
		unsafe { order.free() }
	}
	n := graph.nodes.len
	mut step_of := []int{len: n, cap: n, init: -1}
	defer {
		unsafe { step_of.free() }
	}
	for idx, nid in order {
		step_of[nid] = idx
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
		mut last := first
		if u.is_output {
			last = order.len
		} else {
			for v in graph.nodes {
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
