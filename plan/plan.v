// Module plan is the compute.plan Phase-06 submodule of radoxv/compute.
// Owns acyclic ComputeGraph with checked shape/dtype inference and error-atomic
// cycle rejection, liveness interval-reusing MemoryPlanner, ISA+precision
// content-addressed KernelCache, and operator-fusing reusable ExecutionPlan.
module plan

import base.errors
import math
import memory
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
	greedy_best_fit
}

// SchedulingPolicy controls topological execution ordering in MemoryPlanner and ExecutionPlan.
// Zero value .unset fails closed on validate().
pub enum SchedulingPolicy {
	unset
	min_id_topological
	min_peak_memory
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
	if c.max_nodes <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_nodes must be positive')
	}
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
	cfg.validate()!
	init_cap := if cfg.max_nodes <= 256 { cfg.max_nodes } else { 256 }
	return ComputeGraph{
		max_nodes:   cfg.max_nodes
		initialized: true
		nodes:       []GraphNode{cap: init_cap}
		input_ids:   []int{cap: init_cap}
		output_ids:  []int{cap: init_cap}
	}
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

fn checked_mul_u64(a u64, b u64) !u64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a > max_u64 / b {
		return errors.new_literal(err_overflow, .invalid_input, 'u64 multiplication overflow')
	}
	return a * b
}

fn checked_add_u64(a u64, b u64) !u64 {
	if a > max_u64 - b {
		return errors.new_literal(err_overflow, .invalid_input, 'u64 addition overflow')
	}
	return a + b
}

fn checked_payload_size(shape tensor.Shape, dtype tensor.DType) !u64 {
	bs := dtype.byte_size() or {
		errors.destroy_error(err)
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'invalid dtype byte_size')
	}
	return checked_mul_u64(shape.numel(), bs)
}

fn append_node_safe(mut arr []GraphNode, item GraphNode) {
	if arr.len >= arr.cap {
		new_cap := if arr.cap == 0 { 16 } else { arr.cap * 2 }
		mut next := []GraphNode{cap: new_cap}
		for i := 0; i < arr.len; i++ {
			next << arr[i]
		}
		unsafe {
			arr.free()
			arr = next
		}
	}
	arr << item
}

fn append_int_safe(mut arr []int, item int) {
	if arr.len >= arr.cap {
		new_cap := if arr.cap == 0 { 16 } else { arr.cap * 2 }
		mut next := []int{cap: new_cap}
		for i := 0; i < arr.len; i++ {
			next << arr[i]
		}
		unsafe {
			arr.free()
			arr = next
		}
	}
	arr << item
}

fn expected_user_arity(op OpKind) !int {
	return match op {
		.unset {
			errors.new_literal(err_invalid_policy, .invalid_input, 'unset op kind')
		}
		.input, .transfer, .fused_scale_add, .fused_matmul_add {
			errors.new_literal(err_invalid_node, .invalid_input, 'op kind not valid for add_op')
		}
		.scale, .relu, .sum {
			1
		}
		.add, .axpy, .matmul, .dot {
			2
		}
	}
}

fn infer_node_from_slices(nodes []GraphNode, id int, op OpKind, in0 int, in1 int, scalar_f64 f64, target_dev tensor.Device, is_out bool) !GraphNode {
	if op == .scale || op == .axpy {
		if !math.is_finite(scalar_f64) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scalar parameter')
		}
	}
	a := nodes[in0]
	mut out_shape := a.shape
	mut out_dtype := a.dtype
	mut out_order := a.order
	mut out_dev := a.device
	mut in_count := 1

	match op {
		.scale, .relu {
			out_shape = a.shape
		}
		.sum {
			out_shape = tensor.scalar_shape()
		}
		.transfer {
			if !target_dev.is_valid() {
				return errors.new_literal(err_device_mismatch, .invalid_input, 'invalid target device for transfer')
			}
			out_dev = target_dev
		}
		.add {
			in_count = 2
			b := nodes[in1]
			if a.dtype != b.dtype {
				return errors.new_literal(err_dtype_mismatch, .invalid_input, 'add requires matching input dtypes')
			}
			out_shape = a.shape.broadcast(b.shape) or {
				code := errors.code_of(err)
				errors.destroy_error(err)
				if code == tensor.err_overflow {
					return errors.new_literal(err_overflow, .invalid_input, 'add broadcast shape numel overflow')
				}
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes for add broadcast')
			}
		}
		.axpy {
			in_count = 2
			b := nodes[in1]
			if a.dtype != b.dtype {
				return errors.new_literal(err_dtype_mismatch, .invalid_input, 'axpy requires matching input dtypes')
			}
			if !a.shape.equals(b.shape) {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'axpy requires identical input shapes')
			}
		}
		.matmul {
			in_count = 2
			b := nodes[in1]
			if a.dtype != b.dtype {
				return errors.new_literal(err_dtype_mismatch, .invalid_input, 'matmul requires matching input dtypes')
			}
			if a.shape.rank() != 2 || b.shape.rank() != 2 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul requires rank-2 inputs')
			}
			m := a.shape.dim(0) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid matmul lhs rows')
			}
			k0 := a.shape.dim(1) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid matmul lhs cols')
			}
			k1 := b.shape.dim(0) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid matmul rhs rows')
			}
			n := b.shape.dim(1) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid matmul rhs cols')
			}
			if k0 != k1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul inner dimension mismatch')
			}
			out_shape = tensor.shape_2d(m, n) or {
				code := errors.code_of(err)
				errors.destroy_error(err)
				if code == tensor.err_overflow {
					return errors.new_literal(err_overflow, .invalid_input, 'matmul output shape numel overflow')
				}
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid matmul output shape')
			}
		}
		.dot {
			in_count = 2
			b := nodes[in1]
			if a.dtype != b.dtype {
				return errors.new_literal(err_dtype_mismatch, .invalid_input, 'dot requires matching input dtypes')
			}
			if a.shape.rank() != 1 || b.shape.rank() != 1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot requires rank-1 inputs')
			}
			d0 := a.shape.dim(0) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid dot lhs dim')
			}
			d1 := b.shape.dim(0) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid dot rhs dim')
			}
			if d0 != d1 {
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot length mismatch')
			}
			out_shape = tensor.scalar_shape()
		}
		else {
			return errors.new_literal(err_invalid_node, .invalid_input, 'unsupported op kind')
		}
	}

	psize := checked_payload_size(out_shape, out_dtype)!
	return GraphNode{
		id:           id
		op:           op
		shape:        out_shape
		dtype:        out_dtype
		order:        out_order
		device:       out_dev
		input_count:  in_count
		in0:          in0
		in1:          if in_count >= 2 { in1 } else { -1 }
		in2:          -1
		scalar_f64:   scalar_f64
		is_output:    is_out
		payload_size: psize
	}
}

fn mem_delta_better(freed u64, alloc u64, id int, best_freed u64, best_alloc u64, best_id int) bool {
	cur_nonneg := freed >= alloc
	best_nonneg := best_freed >= best_alloc
	if cur_nonneg != best_nonneg {
		return cur_nonneg
	}
	if cur_nonneg {
		cur_net := freed - alloc
		best_net := best_freed - best_alloc
		if cur_net != best_net {
			return cur_net > best_net
		}
	} else {
		cur_grow := alloc - freed
		best_grow := best_alloc - best_freed
		if cur_grow != best_grow {
			return cur_grow < best_grow
		}
	}
	return id < best_id
}

fn schedule_nodes_into(nodes []GraphNode, eliminated []bool, policy SchedulingPolicy, align u64, mut dst []int) !int {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset scheduling policy')
	}
	n := nodes.len
	if n == 0 {
		return errors.new_literal(err_empty_graph, .invalid_input, 'graph has no nodes')
	}
	has_elim := eliminated.len > 0
	if has_elim && eliminated.len != n {
		return errors.new_literal(err_invalid_input, .invalid_input, 'eliminated mask length mismatch')
	}

	mut surviving := 0
	mut total_edges := 0
	mut out_deg := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { out_deg.free() }
	}
	mut indeg := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { indeg.free() }
	}
	mut rem_uses := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { rem_uses.free() }
	}
	mut alloc_sz := []u64{len: n, cap: n, init: 0}
	defer {
		unsafe { alloc_sz.free() }
	}

	for i := 0; i < n; i++ {
		if has_elim && eliminated[i] {
			continue
		}
		surviving++
		nd := nodes[i]
		indeg[i] = nd.input_count
		if policy == .min_peak_memory && nd.op != .input && nd.payload_size > 0 {
			if align <= 1 {
				alloc_sz[i] = nd.payload_size
			} else {
				alloc_sz[i] = memory.align_up(nd.payload_size, align) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'aligned size overflow')
				}
			}
		}
		if nd.input_count >= 1 {
			if nd.in0 < 0 || nd.in0 >= n || (has_elim && eliminated[nd.in0]) {
				return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
			}
			out_deg[nd.in0]++
			rem_uses[nd.in0]++
			total_edges++
		}
		if nd.input_count >= 2 {
			if nd.in1 < 0 || nd.in1 >= n || (has_elim && eliminated[nd.in1]) {
				return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
			}
			out_deg[nd.in1]++
			rem_uses[nd.in1]++
			total_edges++
		}
		if nd.input_count >= 3 {
			if nd.in2 < 0 || nd.in2 >= n || (has_elim && eliminated[nd.in2]) {
				return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
			}
			out_deg[nd.in2]++
			rem_uses[nd.in2]++
			total_edges++
		}
	}

	if surviving == 0 {
		return errors.new_literal(err_empty_graph, .invalid_input, 'graph has no surviving nodes')
	}
	if dst.len < surviving {
		return errors.new_literal(err_invalid_input, .invalid_input, 'destination slice too small for topological order')
	}

	mut head := []int{len: n + 1, cap: n + 1, init: 0}
	defer {
		unsafe { head.free() }
	}
	for i := 0; i < n; i++ {
		head[i + 1] = head[i] + out_deg[i]
	}
	edge_cap := if total_edges > 0 { total_edges } else { 1 }
	mut edges := []int{len: total_edges, cap: edge_cap, init: 0}
	defer {
		unsafe { edges.free() }
	}
	mut cur_pos := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { cur_pos.free() }
	}
	for i := 0; i < n; i++ {
		cur_pos[i] = head[i]
	}
	for i := 0; i < n; i++ {
		if has_elim && eliminated[i] {
			continue
		}
		nd := nodes[i]
		if nd.input_count >= 1 {
			edges[cur_pos[nd.in0]] = i
			cur_pos[nd.in0]++
		}
		if nd.input_count >= 2 {
			edges[cur_pos[nd.in1]] = i
			cur_pos[nd.in1]++
		}
		if nd.input_count >= 3 {
			edges[cur_pos[nd.in2]] = i
			cur_pos[nd.in2]++
		}
	}

	mut ready := []int{cap: surviving}
	defer {
		unsafe { ready.free() }
	}
	for i := 0; i < n; i++ {
		if (!has_elim || !eliminated[i]) && indeg[i] == 0 {
			ready << i
		}
	}

	mut staged := []int{len: surviving, cap: surviving}
	defer {
		unsafe { staged.free() }
	}

	mut count := 0
	for count < surviving {
		if ready.len == 0 {
			return errors.new_literal(err_cycle_detected, .conflict, 'cycle detected in compute graph')
		}
		mut best_pos := 0
		mut best_id := -1
		if policy == .min_id_topological {
			for rpos := 0; rpos < ready.len; rpos++ {
				id := ready[rpos]
				if best_id < 0 || id < best_id {
					best_id = id
					best_pos = rpos
				}
			}
		} else {
			mut best_alloc := u64(0)
			mut best_freed := u64(0)
			mut best_is_input := false
			for rpos := 0; rpos < ready.len; rpos++ {
				id := ready[rpos]
				nd := nodes[id]
				is_inp := nd.op == .input
				al := alloc_sz[id]
				mut fr := u64(0)
				if !is_inp {
					i0 := if nd.input_count >= 1 { nd.in0 } else { -1 }
					i1 := if nd.input_count >= 2 { nd.in1 } else { -1 }
					i2 := if nd.input_count >= 3 { nd.in2 } else { -1 }
					if i0 >= 0 && nodes[i0].op != .input && !nodes[i0].is_output {
						mut c0 := 1
						if i1 == i0 {
							c0++
						}
						if i2 == i0 {
							c0++
						}
						if rem_uses[i0] == c0 {
							fr = checked_add_u64(fr, alloc_sz[i0])!
						}
					}
					if i1 >= 0 && i1 != i0 && nodes[i1].op != .input && !nodes[i1].is_output {
						mut c1 := 1
						if i2 == i1 {
							c1++
						}
						if rem_uses[i1] == c1 {
							fr = checked_add_u64(fr, alloc_sz[i1])!
						}
					}
					if i2 >= 0 && i2 != i0 && i2 != i1 && nodes[i2].op != .input
						&& !nodes[i2].is_output {
						if rem_uses[i2] == 1 {
							fr = checked_add_u64(fr, alloc_sz[i2])!
						}
					}
				}
				mut better := false
				if best_id < 0 {
					better = true
				} else if is_inp != best_is_input {
					better = is_inp
				} else if is_inp && best_is_input {
					better = id < best_id
				} else {
					better = mem_delta_better(fr, al, id, best_freed, best_alloc, best_id)
				}
				if better {
					best_pos = rpos
					best_id = id
					best_alloc = al
					best_freed = fr
					best_is_input = is_inp
				}
			}
		}

		ready[best_pos] = ready[ready.len - 1]
		ready.trim(ready.len - 1)
		staged[count] = best_id
		count++

		picked := nodes[best_id]
		if picked.input_count >= 1 {
			rem_uses[picked.in0]--
		}
		if picked.input_count >= 2 {
			rem_uses[picked.in1]--
		}
		if picked.input_count >= 3 {
			rem_uses[picked.in2]--
		}
		for ei := head[best_id]; ei < head[best_id + 1]; ei++ {
			ch := edges[ei]
			indeg[ch]--
			if indeg[ch] == 0 {
				ready << ch
			}
		}
	}
	for i := 0; i < surviving; i++ {
		dst[i] = staged[i]
	}
	return count
}

fn kahn_topo_into(nodes []GraphNode, mut dst []int) !int {
	no_elim := []bool{}
	return schedule_nodes_into(nodes, no_elim, .min_id_topological, 1, mut dst)
}

// add_input appends an explicit input tensor descriptor node to g and returns its node ID.
pub fn (mut g ComputeGraph) add_input(shape tensor.Shape, dtype tensor.DType, order tensor.MemoryOrder, dev tensor.Device) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if g.nodes.len >= g.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph max_nodes exceeded')
	}
	if !shape.is_valid() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid input shape')
	}
	if !dtype.is_valid() {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'invalid input dtype')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset input memory order')
	}
	if !dev.is_valid() {
		return errors.new_literal(err_device_mismatch, .invalid_input, 'invalid input device')
	}
	psize := checked_payload_size(shape, dtype)!
	id := g.nodes.len
	append_node_safe(mut g.nodes, GraphNode{
		id:           id
		op:           .input
		shape:        shape
		dtype:        dtype
		order:        order
		device:       dev
		input_count:  0
		in0:          -1
		in1:          -1
		in2:          -1
		scalar_f64:   0.0
		is_output:    false
		payload_size: psize
	})
	append_int_safe(mut g.input_ids, id)
	return id
}

// add_op appends an operator node taking inputs and returns its node ID.
pub fn (mut g ComputeGraph) add_op(op OpKind, inputs []int, params OpParams) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	arity := expected_user_arity(op)!
	if g.nodes.len >= g.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph max_nodes exceeded')
	}
	if inputs.len != arity {
		return errors.new_literal(err_invalid_node, .invalid_input, 'op input arity mismatch')
	}
	for id in inputs {
		if id < 0 || id >= g.nodes.len {
			return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
		}
	}
	in0 := inputs[0]
	in1 := if arity >= 2 { inputs[1] } else { -1 }
	id := g.nodes.len
	node := infer_node_from_slices(g.nodes, id, op, in0, in1, params.scalar_f64, params.target_device,
		false)!
	append_node_safe(mut g.nodes, node)
	return id
}

// add_unary appends a 1-input operator node without allocating a temporary slice.
pub fn (mut g ComputeGraph) add_unary(op OpKind, input int, params OpParams) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	arity := expected_user_arity(op)!
	if arity != 1 {
		return errors.new_literal(err_invalid_node, .invalid_input, 'add_unary requires unary op')
	}
	if g.nodes.len >= g.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph max_nodes exceeded')
	}
	if input < 0 || input >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
	}
	id := g.nodes.len
	node := infer_node_from_slices(g.nodes, id, op, input, -1, params.scalar_f64, params.target_device,
		false)!
	append_node_safe(mut g.nodes, node)
	return id
}

// add_binary appends a 2-input operator node without allocating a temporary slice.
pub fn (mut g ComputeGraph) add_binary(op OpKind, lhs int, rhs int, params OpParams) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	arity := expected_user_arity(op)!
	if arity != 2 {
		return errors.new_literal(err_invalid_node, .invalid_input, 'add_binary requires binary op')
	}
	if g.nodes.len >= g.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph max_nodes exceeded')
	}
	if lhs < 0 || lhs >= g.nodes.len || rhs < 0 || rhs >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'input node ID out of range')
	}
	id := g.nodes.len
	node := infer_node_from_slices(g.nodes, id, op, lhs, rhs, params.scalar_f64, params.target_device,
		false)!
	append_node_safe(mut g.nodes, node)
	return id
}

// add_transfer appends an explicit device-transfer node targeting target.
pub fn (mut g ComputeGraph) add_transfer(input int, target tensor.Device) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if g.nodes.len >= g.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph max_nodes exceeded')
	}
	if input < 0 || input >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'transfer input node ID out of range')
	}
	if !target.is_valid() {
		return errors.new_literal(err_device_mismatch, .invalid_input, 'invalid transfer target device')
	}
	id := g.nodes.len
	node := infer_node_from_slices(g.nodes, id, .transfer, input, -1, 0.0, target, false)!
	append_node_safe(mut g.nodes, node)
	return id
}

fn (mut g ComputeGraph) rewire_internal(node_id int, in0 int, in1 int, arity int) ! {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if node_id < 0 || node_id >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node_id out of range')
	}
	target := g.nodes[node_id]
	if target.op == .input {
		return errors.new_literal(err_invalid_node, .invalid_input, 'cannot rewire input node')
	}
	if target.input_count != arity {
		return errors.new_literal(err_invalid_node, .invalid_input, 'rewire input arity mismatch')
	}
	if in0 < 0 || in0 >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'rewire input ID out of range')
	}
	if arity >= 2 && (in1 < 0 || in1 >= g.nodes.len) {
		return errors.new_literal(err_invalid_node, .invalid_input, 'rewire input ID out of range')
	}

	n := g.nodes.len
	mut tent := []GraphNode{len: n, cap: n}
	defer {
		unsafe { tent.free() }
	}
	for i := 0; i < n; i++ {
		tent[i] = g.nodes[i]
	}
	tent[node_id].in0 = in0
	if arity >= 2 {
		tent[node_id].in1 = in1
	}

	mut order := []int{len: n, cap: n}
	defer {
		unsafe { order.free() }
	}
	kahn_topo_into(tent, mut order)!

	for idx in order {
		cur := tent[idx]
		if cur.op == .input {
			continue
		}
		updated := infer_node_from_slices(tent, cur.id, cur.op, cur.in0, cur.in1, cur.scalar_f64,
			cur.device, cur.is_output)!
		tent[idx] = updated
	}

	for i := 0; i < n; i++ {
		g.nodes[i] = tent[i]
	}
}

// set_node_inputs rewires an existing op node's inputs atomically: verifies arity, node IDs,
// absence of cycles (err_cycle_detected), and re-infers all affected downstream shapes/dtypes/sizes
// in tentative topological order before committing. On any error, g remains bit-for-bit unchanged.
pub fn (mut g ComputeGraph) set_node_inputs(node_id int, inputs []int) ! {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if node_id < 0 || node_id >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node_id out of range')
	}
	if inputs.len != g.nodes[node_id].input_count || inputs.len == 0 {
		return errors.new_literal(err_invalid_node, .invalid_input, 'rewire input arity mismatch')
	}
	in0 := inputs[0]
	in1 := if inputs.len >= 2 { inputs[1] } else { -1 }
	g.rewire_internal(node_id, in0, in1, inputs.len)!
}

// set_unary_input rewires a 1-input op node atomically without temporary slice allocation.
pub fn (mut g ComputeGraph) set_unary_input(node_id int, input int) ! {
	g.rewire_internal(node_id, input, -1, 1)!
}

// set_binary_inputs rewires a 2-input op node atomically without temporary slice allocation.
pub fn (mut g ComputeGraph) set_binary_inputs(node_id int, lhs int, rhs int) ! {
	g.rewire_internal(node_id, lhs, rhs, 2)!
}

// mark_output marks node_id as an explicit graph output; rejects invalid or duplicate IDs.
pub fn (mut g ComputeGraph) mark_output(node_id int) ! {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if node_id < 0 || node_id >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'output node_id out of range')
	}
	if g.nodes[node_id].is_output {
		return errors.new_literal(err_invalid_node, .invalid_input, 'duplicate output node_id')
	}
	g.nodes[node_id].is_output = true
	append_int_safe(mut g.output_ids, node_id)
}

// node_info returns a stack snapshot of node_id, failing with err_invalid_node when out of range.
pub fn (g &ComputeGraph) node_info(node_id int) !GraphNodeInfo {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if node_id < 0 || node_id >= g.nodes.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node_id out of range')
	}
	n := g.nodes[node_id]
	return GraphNodeInfo{
		id:           n.id
		op:           n.op
		shape:        n.shape
		dtype:        n.dtype
		order:        n.order
		device:       n.device
		input_count:  n.input_count
		in0:          n.in0
		in1:          n.in1
		in2:          n.in2
		scalar_f64:   n.scalar_f64
		is_output:    n.is_output
		payload_size: n.payload_size
	}
}

// validate verifies acyclicity, shape/dtype consistency, and at least one marked output.
pub fn (g &ComputeGraph) validate() ! {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if g.nodes.len == 0 || g.output_ids.len == 0 {
		return errors.new_literal(err_empty_graph, .invalid_input, 'graph is empty or has no marked outputs')
	}
	mut order := []int{len: g.nodes.len, cap: g.nodes.len}
	defer {
		unsafe { order.free() }
	}
	kahn_topo_into(g.nodes, mut order)!
}

// topological_order computes deterministic min-ID Kahn topological order (caller frees under -gc none).
// Free function avoids V 0.5.3 &T receiver escape-analysis promotion for pointer-bearing Result returns.
pub fn topological_order(g &ComputeGraph) ![]int {
	return topological_order_with_policy(g, .min_id_topological)
}

// topological_order_with_policy computes a deterministic topological order on the pre-fusion graph
// according to policy (caller frees under -gc none). Under .min_peak_memory, inputs are scheduled
// before ops and ops are ranked by unaligned payload_size; plan_memory_with_schedule and compile
// rank by configured alignment-rounded workspace sizes. Fails closed on .unset policy.
pub fn topological_order_with_policy(g &ComputeGraph, policy SchedulingPolicy) ![]int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset scheduling policy')
	}
	if g.nodes.len == 0 {
		return errors.new_literal(err_empty_graph, .invalid_input, 'graph has no nodes')
	}
	mut ok := false
	mut out := []int{len: g.nodes.len, cap: g.nodes.len}
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	no_elim := []bool{}
	schedule_nodes_into(g.nodes, no_elim, policy, 1, mut out)!
	ok = true
	return out
}

// topological_order_into writes deterministic Kahn topological order into dst without allocating.
pub fn (g &ComputeGraph) topological_order_into(mut dst []int) !int {
	return g.topological_order_with_policy_into(.min_id_topological, mut dst)
}

// topological_order_with_policy_into writes a deterministic pre-fusion topological order into dst
// according to policy (unaligned payload_size under .min_peak_memory). Error-atomic on dst.
pub fn (g &ComputeGraph) topological_order_with_policy_into(policy SchedulingPolicy, mut dst []int) !int {
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized compute graph')
	}
	no_elim := []bool{}
	return schedule_nodes_into(g.nodes, no_elim, policy, 1, mut dst)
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
