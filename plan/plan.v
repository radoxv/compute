// Module plan is the compute.plan Phase-06 submodule of radoxv/compute.
// Owns acyclic ComputeGraph with checked shape/dtype inference and error-atomic
// cycle rejection, liveness interval-reusing MemoryPlanner, ISA+precision
// content-addressed KernelCache, and operator-fusing reusable ExecutionPlan.
module plan

import base.errors
import tensor

// Local stable error codes for module compute.plan (67100..67199).
pub const err_invalid_policy = 67101
pub const err_uninitialized = 67102
pub const err_cycle_detected = 67103
pub const err_invalid_node = 67104
pub const err_shape_mismatch = 67105
pub const err_dtype_mismatch = 67106
pub const err_device_mismatch = 67107
pub const err_limit_exceeded = 67108
pub const err_overflow = 67109
pub const err_empty_graph = 67110
pub const err_invalid_alignment = 67111
pub const err_capability_missing = 67112
pub const err_invalid_key = 67113
pub const err_execution_failed = 67114
pub const err_nan_or_inf = 67115
pub const err_invalid_input = 67116
pub const err_overlap_denied = 67117
pub const err_canceled = 67118
pub const err_timeout = 67119
pub const err_unsupported_device = 67120

// OpKind identifies graph and compiled execution-plan operators. Zero value .unset fails closed.
// User-callable ops for add_op/add_unary/add_binary are: .add, .scale, .axpy, .matmul, .relu, .sum, .dot.
// .input is created via add_input(), .transfer via add_transfer(), and .fused_* exclusively by compile().
pub enum OpKind {
	unset
	input
	add
	scale
	axpy
	matmul
	relu
	sum
	dot
	transfer
	fused_scale_add
	fused_matmul_add
}

// FusionPolicy controls operator fusion during compilation. Zero value .unset fails closed.
pub enum FusionPolicy {
	unset
	none
	preserve_numerics
	allow_fma_contraction
}

// ReusePolicy controls workspace interval reuse in MemoryPlanner. Zero value .unset fails closed.
pub enum ReusePolicy {
	unset
	no_reuse
	greedy_first_fit
}

// CacheEvictionPolicy controls KernelCache behavior when full. Zero value .unset fails closed.
pub enum CacheEvictionPolicy {
	unset
	reject_full
	lru
}

// OpParams carries explicit per-node parameters (scalar for scale/axpy, target for transfer).
pub struct OpParams {
pub:
	scalar_f64    f64
	target_device tensor.Device
}

// GraphConfig explicitly configures ComputeGraph capacity. Zero value fails closed.
pub struct GraphConfig {
pub:
	max_nodes int
}

// validate verifies that GraphConfig.max_nodes is strictly positive.
pub fn (c GraphConfig) validate() ! {
	return plan_unimplemented_err()
}

// GraphNodeInfo is a stack-allocated read-only snapshot of one ComputeGraph node.
pub struct GraphNodeInfo {
pub:
	id           int
	op           OpKind
	shape        tensor.Shape
	dtype        tensor.DType
	order        tensor.MemoryOrder
	device       tensor.Device
	input_count  int
	in0          int
	in1          int
	in2          int
	scalar_f64   f64
	is_output    bool
	payload_size u64
}

struct GraphNode {
mut:
	id           int
	op           OpKind
	shape        tensor.Shape
	dtype        tensor.DType
	order        tensor.MemoryOrder
	device       tensor.Device
	input_count  int
	in0          int
	in1          int
	in2          int
	scalar_f64   f64
	is_output    bool
	payload_size u64
}

// ComputeGraph is an acyclic compute DAG with checked shape/dtype inference.
// Single owner; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct ComputeGraph {
	max_nodes   int
	initialized bool
mut:
	nodes      []GraphNode
	input_ids  []int
	output_ids []int
}

// new_graph constructs an empty bounded ComputeGraph.
pub fn new_graph(cfg GraphConfig) !ComputeGraph {
	return plan_unimplemented_err()
}

// is_valid reports whether g is an initialized ComputeGraph.
pub fn (g &ComputeGraph) is_valid() bool {
	return g.initialized
}

// node_count returns total nodes (inputs + ops) in g.
pub fn (g &ComputeGraph) node_count() int {
	return g.nodes.len
}

// input_count returns the number of graph input nodes.
pub fn (g &ComputeGraph) input_count() int {
	return g.input_ids.len
}

// output_count returns the number of marked graph outputs.
pub fn (g &ComputeGraph) output_count() int {
	return g.output_ids.len
}

// add_input appends an explicit input tensor descriptor node to g and returns its node ID.
pub fn (mut g ComputeGraph) add_input(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder, dev tensor.Device) !int {
	return plan_unimplemented_err()
}

// add_op appends an operator node taking inputs and returns its node ID.
pub fn (mut g ComputeGraph) add_op(op OpKind, inputs []int, params OpParams) !int {
	return plan_unimplemented_err()
}

// add_unary appends a 1-input operator node without allocating a temporary slice.
pub fn (mut g ComputeGraph) add_unary(op OpKind, input int, params OpParams) !int {
	return plan_unimplemented_err()
}

// add_binary appends a 2-input operator node without allocating a temporary slice.
pub fn (mut g ComputeGraph) add_binary(op OpKind, lhs int, rhs int, params OpParams) !int {
	return plan_unimplemented_err()
}

// add_transfer appends an explicit device-transfer node targeting target.
pub fn (mut g ComputeGraph) add_transfer(input int, target tensor.Device) !int {
	return plan_unimplemented_err()
}

// set_node_inputs rewires an existing op node's inputs atomically: verifies arity, node IDs,
// absence of cycles (err_cycle_detected), and re-infers all affected downstream shapes/dtypes/sizes
// in tentative topological order before committing. On any error, g remains bit-for-bit unchanged.
pub fn (mut g ComputeGraph) set_node_inputs(node_id int, inputs []int) ! {
	return plan_unimplemented_err()
}

// set_unary_input rewires a 1-input op node atomically without temporary slice allocation.
pub fn (mut g ComputeGraph) set_unary_input(node_id int, input int) ! {
	return plan_unimplemented_err()
}

// set_binary_inputs rewires a 2-input op node atomically without temporary slice allocation.
pub fn (mut g ComputeGraph) set_binary_inputs(node_id int, lhs int, rhs int) ! {
	return plan_unimplemented_err()
}

// mark_output marks node_id as an explicit graph output; rejects invalid or duplicate IDs.
pub fn (mut g ComputeGraph) mark_output(node_id int) ! {
	return plan_unimplemented_err()
}

// node_info returns a stack snapshot of node_id, failing with err_invalid_node when out of range.
pub fn (g &ComputeGraph) node_info(node_id int) !GraphNodeInfo {
	return plan_unimplemented_err()
}

// validate verifies acyclicity, shape/dtype consistency, and at least one marked output.
pub fn (g &ComputeGraph) validate() ! {
	return plan_unimplemented_err()
}

// topological_order computes deterministic min-ID Kahn topological order (caller frees under -gc none).
// Free function avoids V 0.5.3 &T receiver escape-analysis promotion for pointer-bearing Result returns.
pub fn topological_order(g &ComputeGraph) ![]int {
	return plan_unimplemented_err()
}

// topological_order_into writes deterministic Kahn topological order into dst without allocating.
pub fn (g &ComputeGraph) topological_order_into(mut dst []int) !int {
	return plan_unimplemented_err()
}

// destroy releases graph backing arrays idempotently under -gc none.
pub fn (mut g ComputeGraph) destroy() {
	if g.nodes.cap > 0 {
		unsafe { g.nodes.free() }
	}
	if g.input_ids.cap > 0 {
		unsafe { g.input_ids.free() }
	}
	if g.output_ids.cap > 0 {
		unsafe { g.output_ids.free() }
	}
	g = ComputeGraph{}
}

fn plan_unimplemented_err() IError {
	return errors.new_literal(err_execution_failed, .internal, 'not implemented')
}
