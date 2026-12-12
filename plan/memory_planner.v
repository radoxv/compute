module plan

import base.resources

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
	return plan_unimplemented_err()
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

// plan_memory computes liveness intervals and aligned non-overlapping workspace offsets for graph.
pub fn plan_memory(graph &ComputeGraph, cfg MemoryPlannerConfig) !MemoryPlan {
	return plan_unimplemented_err()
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
	return none
}

// assignment_at returns the BufferAssignment at index.
pub fn (p &MemoryPlan) assignment_at(index int) !BufferAssignment {
	return plan_unimplemented_err()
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
	return false
}

// destroy releases owned assignment storage idempotently under -gc none.
pub fn (mut p MemoryPlan) destroy() {
	if p.assignments.cap > 0 {
		unsafe { p.assignments.free() }
	}
	p = MemoryPlan{}
}
