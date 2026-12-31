module plan

import base.context as bctx
import base.errors
import base.resources
import compute
import kernels
import kernels.cpu
import math
import memory
import tensor

// CompileConfig configures numeric, fusion, transfer, device-selection, memory-planning, and
// scheduling policies. Zero value fails closed on validate(); scheduling_policy defaults to
// .min_id_topological for backward compatibility and fails closed when explicitly set to .unset.
pub struct CompileConfig {
pub:
	fp_mode           kernels.FpMode
	nan_policy        kernels.NanPolicy
	fusion_policy     FusionPolicy
	transfer_policy   compute.TransferPolicy
	selection         compute.SelectionOptions
	memory_config     MemoryPlannerConfig
	scheduling_policy SchedulingPolicy = .min_id_topological
}

// validate verifies that all policies and MemoryPlannerConfig in c are explicitly set and valid.
pub fn (c CompileConfig) validate() ! {
	if c.fp_mode == .unset || c.nan_policy == .unset || c.fusion_policy == .unset
		|| c.transfer_policy == .unset || c.scheduling_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in CompileConfig')
	}
	c.selection.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid selection options in CompileConfig')
	}
	c.memory_config.validate()!
}

// PlanStep describes one scheduled, device-placed, memory-assigned operation in an ExecutionPlan.
pub struct PlanStep {
pub:
	step_index      int
	node_id         int
	op              OpKind
	device          tensor.Device
	shape           tensor.Shape
	dtype           tensor.DType
	order           tensor.MemoryOrder
	input_count     int
	in0             int
	in1             int
	in2             int
	scalar_f64      f64
	workspace_off   u64
	workspace_bytes u64
	estimated_ns    u64
	kernel_hash     u64
	is_fused        bool
}

// ExecutionReport summarizes one completed ExecutionPlan.execute_f64 run.
pub struct ExecutionReport {
pub:
	steps_executed       int
	fused_steps_executed int
	transfer_steps       int
	workspace_peak_bytes u64
	estimated_total_ns   u64
}

struct BindingSpec {
	node_id int
	shape   tensor.Shape
	dtype   tensor.DType
	order   tensor.MemoryOrder
	device  tensor.Device
}

// ExecutionPlan is an immutable reusable compiled schedule with fused ops, device placement,
// aligned non-overlapping workspace layout, and kernel-cache bindings.
// Single owner; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct ExecutionPlan {
	fp_mode              kernels.FpMode
	nan_policy           kernels.NanPolicy
	fusion_policy        FusionPolicy
	sched_policy         SchedulingPolicy
	fused_count          int
	eliminated_count     int
	transfer_count       int
	est_total_ns         u64
	cpu_executable       bool
	compile_cache_hits   u64
	compile_cache_misses u64
	initialized          bool
mut:
	steps      []PlanStep
	mem_plan   MemoryPlan
	inputs     []BindingSpec
	outputs    []BindingSpec
	node_steps []int
}

struct TransferEntry {
	src_id  int
	dev     tensor.Device
	xfer_id int
}

fn translate_compute_err(err IError) IError {
	code := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	if code == compute.err_capability_missing || code == compute.err_not_found
		|| code == compute.err_unsupported_device || cat == .unsupported || cat == .not_found {
		return errors.new_literal(err_capability_missing, .unsupported, 'no capable device for workload')
	}
	if code == compute.err_overflow {
		return errors.new_literal(err_overflow, .invalid_input, 'cost calculation overflow')
	}
	if code == compute.err_nan_or_inf {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in cost profile')
	}
	if code == compute.err_limit_exceeded || cat == .limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
	}
	return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid device selection or profile')
}

fn translate_ctx_err(err IError) IError {
	cat := errors.category_of(err)
	errors.destroy_error(err)
	if cat == .canceled {
		return errors.new_literal(err_canceled, .canceled, 'execution canceled by context')
	}
	if cat == .timeout {
		return errors.new_literal(err_timeout, .timeout, 'execution timed out by context')
	}
	return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized execution context')
}

fn translate_budget_err(err IError) IError {
	cat := errors.category_of(err)
	errors.destroy_error(err)
	if cat == .limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'workspace allocation exceeds budget')
	}
	return errors.new_literal(err_execution_failed, .unavailable, 'workspace allocation failed')
}

fn translate_exec_err(err IError) IError {
	cat := errors.category_of(err)
	code := errors.code_of(err)
	errors.destroy_error(err)
	if cat == .canceled {
		return errors.new_literal(err_canceled, .canceled, 'execution canceled')
	}
	if cat == .timeout {
		return errors.new_literal(err_timeout, .timeout, 'execution timed out')
	}
	if code == tensor.err_limit_exceeded || cat == .limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'execution budget exceeded')
	}
	if code == tensor.err_nan_or_inf || code == kernels.err_nan_or_inf {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value during execution')
	}
	if code == tensor.err_shape_mismatch {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'tensor shape mismatch during execution')
	}
	if code == tensor.err_dtype_mismatch {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'tensor dtype mismatch during execution')
	}
	if code == tensor.err_overlap_denied || cat == .conflict {
		return errors.new_literal(err_overlap_denied, .conflict, 'tensor view overlap denied')
	}
	if code == tensor.err_overflow || code == kernels.err_overflow {
		return errors.new_literal(err_overflow, .invalid_input, 'numeric overflow during execution')
	}
	return errors.new_literal(err_execution_failed, .unavailable, 'tensor execution failed')
}

fn is_valid_matmul_bias(mm_shape tensor.Shape, bias_shape tensor.Shape) bool {
	if mm_shape.rank() != 2 {
		return false
	}
	if bias_shape.equals(mm_shape) {
		return true
	}
	m := mm_shape.dim(0) or {
		errors.destroy_error(err)
		return false
	}
	n := mm_shape.dim(1) or {
		errors.destroy_error(err)
		return false
	}
	_ = m
	if bias_shape.rank() == 1 {
		b0 := bias_shape.dim(0) or {
			errors.destroy_error(err)
			return false
		}
		return b0 == n
	}
	if bias_shape.rank() == 2 {
		b0 := bias_shape.dim(0) or {
			errors.destroy_error(err)
			return false
		}
		b1 := bias_shape.dim(1) or {
			errors.destroy_error(err)
			return false
		}
		return b0 == 1 && b1 == n
	}
	return false
}

fn dtype_cap(dt tensor.DType) u64 {
	return match dt {
		.f64 { compute.cap_f64 }
		.f32 { compute.cap_f32 }
		.i64 { compute.cap_i64 }
		.i32 { compute.cap_i32 }
		.i8 { compute.cap_i8 }
		else { u64(0) }
	}
}

fn build_workload_for_node(wnodes []GraphNode, placed_dev []tensor.Device, u GraphNode) !compute.WorkloadSpec {
	mut flops := u64(0)
	mut mem_bytes := u.payload_size
	mut xfer_in := u64(0)
	mut req_caps := dtype_cap(u.dtype)

	in0_n := wnodes[u.in0]
	mem_bytes = checked_add_u64(mem_bytes, in0_n.payload_size)!
	xfer_in = checked_add_u64(xfer_in, in0_n.payload_size)!
	if u.input_count >= 2 && u.in1 >= 0 {
		in1_n := wnodes[u.in1]
		mem_bytes = checked_add_u64(mem_bytes, in1_n.payload_size)!
		xfer_in = checked_add_u64(xfer_in, in1_n.payload_size)!
	}
	if u.input_count >= 3 && u.in2 >= 0 {
		in2_n := wnodes[u.in2]
		mem_bytes = checked_add_u64(mem_bytes, in2_n.payload_size)!
		xfer_in = checked_add_u64(xfer_in, in2_n.payload_size)!
	}

	match u.op {
		.matmul, .fused_matmul_add {
			req_caps |= compute.cap_matmul
			m := u64(in0_n.shape.dim(0) or {
				errors.destroy_error(err)
				0
			})
			k := u64(in0_n.shape.dim(1) or {
				errors.destroy_error(err)
				0
			})
			n := u64(u.shape.dim(1) or {
				errors.destroy_error(err)
				0
			})
			mn := checked_mul_u64(m, n)!
			mnk := checked_mul_u64(mn, k)!
			flops = checked_mul_u64(2, mnk)!
			if u.op == .fused_matmul_add {
				req_caps |= compute.cap_elementwise
				flops = checked_add_u64(flops, mn)!
			}
		}
		.sum, .dot {
			req_caps |= compute.cap_reduction
			if u.op == .dot {
				flops = checked_mul_u64(2, in0_n.shape.numel())!
			} else {
				flops = in0_n.shape.numel()
			}
		}
		.axpy, .fused_scale_add {
			req_caps |= compute.cap_elementwise
			flops = checked_mul_u64(2, u.shape.numel())!
		}
		else {
			req_caps |= compute.cap_elementwise
			flops = u.shape.numel()
		}
	}

	in_dev := placed_dev[u.in0]
	out_dev := if u.is_output { tensor.cpu_device() } else { in_dev }
	return compute.WorkloadSpec{
		flops:                 flops
		memory_bytes:          mem_bytes
		transfer_in_bytes:     xfer_in
		transfer_out_bytes:    u.payload_size
		required_capabilities: req_caps
		input_device:          in_dev
		output_device:         out_dev
		working_set_bytes:     mem_bytes
	}
}

fn is_step_broadcast(wnodes []GraphNode, u GraphNode) bool {
	return match u.op {
		.add {
			u.input_count >= 2 && u.in0 >= 0 && u.in1 >= 0
				&& (!wnodes[u.in0].shape.equals(u.shape) || !wnodes[u.in1].shape.equals(u.shape))
		}
		.fused_matmul_add {
			u.input_count >= 3 && u.in2 >= 0 && !wnodes[u.in2].shape.equals(u.shape)
		}
		else {
			false
		}
	}
}

fn validate_candidate_profiles(profiles []compute.DeviceCostProfile) ! {
	if profiles.len == 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'empty candidate profile list')
	}
	for i := 0; i < profiles.len; i++ {
		profiles[i].validate() or { return translate_compute_err(err) }
		di := profiles[i].device()
		for j := i + 1; j < profiles.len; j++ {
			if di.equals(profiles[j].device()) {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'duplicate device in candidate profiles')
			}
		}
	}
}

fn count_graph_uses(nodes []GraphNode, mut use_count []int) {
	for u in nodes {
		if u.op == .input {
			continue
		}
		if u.input_count >= 1 && u.in0 >= 0 {
			use_count[u.in0]++
		}
		if u.input_count >= 2 && u.in1 >= 0 {
			use_count[u.in1]++
		}
		if u.input_count >= 3 && u.in2 >= 0 {
			use_count[u.in2]++
		}
	}
}

fn fuse_scale_add(u GraphNode, producer GraphNode, other GraphNode, use_count []int, mut wnodes []GraphNode, mut eliminated []bool) bool {
	if eliminated[producer.id] || producer.op != .scale || producer.is_output
		|| use_count[producer.id] != 1 || !producer.shape.equals(other.shape)
		|| !producer.shape.equals(u.shape) {
		return false
	}
	wnodes[u.id] = GraphNode{
		id:           u.id
		op:           .fused_scale_add
		shape:        u.shape
		dtype:        u.dtype
		order:        u.order
		device:       u.device
		input_count:  2
		in0:          producer.in0
		in1:          other.id
		in2:          -1
		scalar_f64:   producer.scalar_f64
		is_output:    u.is_output
		payload_size: u.payload_size
	}
	eliminated[producer.id] = true
	return true
}

fn fuse_matmul_add(u GraphNode, producer GraphNode, other GraphNode, use_count []int, mut wnodes []GraphNode, mut eliminated []bool) bool {
	if eliminated[producer.id] || producer.op != .matmul || producer.is_output
		|| use_count[producer.id] != 1 || !producer.shape.equals(u.shape)
		|| !is_valid_matmul_bias(producer.shape, other.shape) {
		return false
	}
	wnodes[u.id] = GraphNode{
		id:           u.id
		op:           .fused_matmul_add
		shape:        u.shape
		dtype:        u.dtype
		order:        u.order
		device:       u.device
		input_count:  3
		in0:          producer.in0
		in1:          producer.in1
		in2:          other.id
		scalar_f64:   0.0
		is_output:    u.is_output
		payload_size: u.payload_size
	}
	eliminated[producer.id] = true
	return true
}

fn fuse_plan_nodes(order []int, use_count []int, policy FusionPolicy, mut wnodes []GraphNode, mut eliminated []bool) int {
	if policy == .none {
		return 0
	}
	mut fused_count := 0
	for nid in order {
		u := wnodes[nid]
		if u.op != .add || u.dtype != .f64 {
			continue
		}
		lhs := wnodes[u.in0]
		rhs := wnodes[u.in1]
		if fuse_scale_add(u, lhs, rhs, use_count, mut wnodes, mut eliminated)
			|| fuse_scale_add(u, rhs, lhs, use_count, mut wnodes, mut eliminated)
			|| fuse_matmul_add(u, lhs, rhs, use_count, mut wnodes, mut eliminated)
			|| fuse_matmul_add(u, rhs, lhs, use_count, mut wnodes, mut eliminated) {
			fused_count++
		}
	}
	return fused_count
}

struct CompileSteps {
mut:
	placed_dev     []tensor.Device
	xfer_cache     []TransferEntry
	steps          []PlanStep
	step_sigs      []KernelSignature
	step_has_sig   []bool
	next_node_id   int
	transfer_count int
	est_total_ns   u64
}

fn new_compile_steps(n int) CompileSteps {
	placed_dev := []tensor.Device{len: n, cap: n}
	xfer_cap := if n > 0 { n * 3 } else { 1 }
	xfer_cache := []TransferEntry{cap: xfer_cap}
	steps_cap := if n > 0 { n * 4 } else { 1 }
	steps := []PlanStep{cap: steps_cap}
	step_sigs := []KernelSignature{cap: steps_cap}
	step_has_sig := []bool{cap: steps_cap}
	return CompileSteps{
		placed_dev:   placed_dev
		xfer_cache:   xfer_cache
		steps:        steps
		step_sigs:    step_sigs
		step_has_sig: step_has_sig
		next_node_id: n
	}
}

fn (mut build CompileSteps) release_scratch(keep_steps bool) {
	unsafe {
		build.step_has_sig.free()
		build.step_sigs.free()
		if !keep_steps {
			build.steps.free()
		}
		build.xfer_cache.free()
		build.placed_dev.free()
	}
}

fn schedule_compile_nodes(wnodes []GraphNode, eliminated []bool, order []int, cfg CompileConfig, mut exec_order []int) !int {
	mut exec_count := 0
	if cfg.scheduling_policy == .min_peak_memory {
		exec_count = schedule_nodes_into(wnodes, eliminated, .min_peak_memory, cfg.memory_config.alignment, mut
			exec_order)!
	} else {
		for nid in order {
			if !eliminated[nid] {
				exec_order[exec_count] = nid
				exec_count++
			}
		}
	}
	return exec_count
}

fn resolve_compile_inputs(wnodes []GraphNode, u GraphNode, chosen_dev tensor.Device, policy compute.TransferPolicy, mut build CompileSteps) !(int, int, int) {
	mut final_in0 := u.in0
	mut final_in1 := u.in1
	mut final_in2 := u.in2
	op_ids := [u.in0, u.in1, u.in2]!
	for oi := 0; oi < u.input_count; oi++ {
		src_id := op_ids[oi]
		if !build.placed_dev[src_id].equals(chosen_dev) {
			if policy == .forbid_implicit {
				return errors.new_literal(err_device_mismatch, .invalid_input, 'cross-device edge forbidden under TransferPolicy.forbid_implicit')
			}
			mut found_xid := -1
			for xe in build.xfer_cache {
				if xe.src_id == src_id && xe.dev.equals(chosen_dev) {
					found_xid = xe.xfer_id
					break
				}
			}
			if found_xid < 0 {
				found_xid = build.next_node_id
				build.next_node_id++
				src_node := wnodes[src_id]
				build.steps << PlanStep{
					step_index:  build.steps.len
					node_id:     found_xid
					op:          .transfer
					device:      chosen_dev
					shape:       src_node.shape
					dtype:       src_node.dtype
					order:       src_node.order
					input_count: 1
					in0:         src_id
					in1:         -1
					in2:         -1
					scalar_f64:  0.0
					is_fused:    false
				}
				build.step_sigs << KernelSignature{}
				build.step_has_sig << false
				build.transfer_count++
				build.xfer_cache << TransferEntry{
					src_id:  src_id
					dev:     chosen_dev
					xfer_id: found_xid
				}
			}
			if oi == 0 {
				final_in0 = found_xid
			} else if oi == 1 {
				final_in1 = found_xid
			} else {
				final_in2 = found_xid
			}
		}
	}

	return final_in0, final_in1, final_in2
}

fn place_compile_steps(wnodes []GraphNode, exec_order []int, exec_count int, profiles []compute.DeviceCostProfile, cfg CompileConfig, mut build CompileSteps, mut node_steps []int) ! {
	for ei := 0; ei < exec_count; ei++ {
		nid := exec_order[ei]
		u := wnodes[nid]
		if u.op == .input {
			build.placed_dev[nid] = u.device
			continue
		}
		if u.op == .transfer {
			build.placed_dev[nid] = u.device
			node_steps[nid] = build.steps.len
			build.steps << PlanStep{
				step_index:  build.steps.len
				node_id:     nid
				op:          .transfer
				device:      u.device
				shape:       u.shape
				dtype:       u.dtype
				order:       u.order
				input_count: 1
				in0:         u.in0
				in1:         -1
				in2:         -1
				scalar_f64:  0.0
				is_fused:    false
			}
			build.step_sigs << KernelSignature{}
			build.step_has_sig << false
			build.transfer_count++
			continue
		}

		workload := build_workload_for_node(wnodes, build.placed_dev, u)!
		dec := compute.select_device(profiles, workload, cfg.selection) or {
			return translate_compute_err(err)
		}
		chosen_dev := dec.chosen_device
		chosen_prof := profiles[dec.chosen_index]
		build.placed_dev[nid] = chosen_dev

		final_in0, final_in1, final_in2 := resolve_compile_inputs(wnodes, u, chosen_dev, cfg.transfer_policy, mut build)!

		desc := chosen_prof.descriptor()
		backend := if chosen_dev.is_cpu() {
			kernels.backend_for(cpu.features(), desc.simd_compiled())
		} else {
			kernels.KernelBackend.scalar
		}
		sig := KernelSignature{
			op:            u.op
			dtype:         u.dtype
			order:         u.order
			fp_mode:       cfg.fp_mode
			nan_policy:    cfg.nan_policy
			fusion:        cfg.fusion_policy
			device_kind:   chosen_dev.kind
			device_id:     chosen_dev.id
			backend:       backend
			isa_mask:      desc.isa_mask()
			rank:          u.shape.rank()
			is_broadcast:  is_step_broadcast(wnodes, u)
			simd_compiled: desc.simd_compiled()
		}
		sig.validate()!
		build.est_total_ns = checked_add_u64(build.est_total_ns, dec.estimate.total_time_ns)!
		is_fused := (u.op == .fused_scale_add || u.op == .fused_matmul_add)
		node_steps[nid] = build.steps.len
		build.steps << PlanStep{
			step_index:   build.steps.len
			node_id:      nid
			op:           u.op
			device:       chosen_dev
			shape:        u.shape
			dtype:        u.dtype
			order:        u.order
			input_count:  u.input_count
			in0:          final_in0
			in1:          final_in1
			in2:          final_in2
			scalar_f64:   u.scalar_f64
			estimated_ns: dec.estimate.total_time_ns
			kernel_hash:  0
			is_fused:     is_fused
		}
		build.step_sigs << sig
		build.step_has_sig << true
	}
}

fn assign_compile_workspace(wnodes []GraphNode, steps []PlanStep, cfg MemoryPlannerConfig, mut assignments []BufferAssignment) !(u64, u64) {
	for si := 0; si < steps.len; si++ {
		st := steps[si]
		psize := checked_payload_size(st.shape, st.dtype)!
		mut aligned_sz := u64(0)
		mut is_ws := false
		if psize > 0 {
			aligned_sz = memory.align_up(psize, cfg.alignment) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'aligned step size overflow')
			}
			is_ws = true
		}
		mut last := si
		is_out := st.node_id < wnodes.len && wnodes[st.node_id].is_output
		if is_out {
			last = steps.len
		} else {
			for sj := si + 1; sj < steps.len; sj++ {
				cand := steps[sj]
				used := (cand.input_count >= 1 && cand.in0 == st.node_id)
					|| (cand.input_count >= 2 && cand.in1 == st.node_id)
					|| (cand.input_count >= 3 && cand.in2 == st.node_id)
				if used && sj > last {
					last = sj
				}
			}
		}
		assignments[si] = BufferAssignment{
			node_id:      st.node_id
			offset:       0
			size_bytes:   psize
			aligned_size: aligned_sz
			first_step:   si
			last_step:    last
			is_workspace: is_ws
		}
	}
	return assign_workspace_offsets(mut assignments, cfg)
}

fn preflight_compile_cache(step_sigs []KernelSignature, step_has_sig []bool, cache &KernelCache) ! {
	if cache.eviction == .reject_full {
		mut distinct_missing := 0
		for si := 0; si < step_sigs.len; si++ {
			if !step_has_sig[si] {
				continue
			}
			sig := step_sigs[si]
			mut seen := false
			for pj := 0; pj < si; pj++ {
				if step_has_sig[pj] && step_sigs[pj].equals(sig) {
					seen = true
					break
				}
			}
			if !seen && !cache.contains(sig) {
				distinct_missing++
			}
		}
		if distinct_missing > cache.cap() - cache.len() {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'kernel cache capacity exceeded under reject_full policy')
		}
	}
}

fn finalize_compile_steps(step_sigs []KernelSignature, step_has_sig []bool, assignments []BufferAssignment, mut steps []PlanStep, mut cache KernelCache) ! {
	for si := 0; si < steps.len; si++ {
		st := steps[si]
		mut khash := u64(0)
		if step_has_sig[si] {
			kentry := cache.get_or_insert(step_sigs[si])!
			khash = kentry.content_hash
		}
		steps[si] = PlanStep{
			step_index:      st.step_index
			node_id:         st.node_id
			op:              st.op
			device:          st.device
			shape:           st.shape
			dtype:           st.dtype
			order:           st.order
			input_count:     st.input_count
			in0:             st.in0
			in1:             st.in1
			in2:             st.in2
			scalar_f64:      st.scalar_f64
			workspace_off:   assignments[si].offset
			workspace_bytes: assignments[si].aligned_size
			estimated_ns:    st.estimated_ns
			kernel_hash:     khash
			is_fused:        st.is_fused
		}
	}
}

fn build_compile_bindings(graph &ComputeGraph, wnodes []GraphNode, placed_dev []tensor.Device, steps []PlanStep, mut inputs_b []BindingSpec, mut outputs_b []BindingSpec) bool {
	mut cpu_exec := true
	for iid in graph.input_ids {
		nd := wnodes[iid]
		if !nd.device.is_cpu() {
			cpu_exec = false
		}
		inputs_b << BindingSpec{
			node_id: iid
			shape:   nd.shape
			dtype:   nd.dtype
			order:   nd.order
			device:  nd.device
		}
	}
	for oid in graph.output_ids {
		nd := wnodes[oid]
		odev := placed_dev[oid]
		if !odev.is_cpu() {
			cpu_exec = false
		}
		outputs_b << BindingSpec{
			node_id: oid
			shape:   nd.shape
			dtype:   nd.dtype
			order:   nd.order
			device:  odev
		}
	}
	for st in steps {
		if !st.device.is_cpu() {
			cpu_exec = false
			break
		}
	}
	return cpu_exec
}

// compile compiles graph against candidate profiles, populating cache and returning a reusable ExecutionPlan.
pub fn compile(graph &ComputeGraph, profiles []compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan {
	graph.validate()!
	cfg.validate()!
	if !cache.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized kernel cache')
	}
	validate_candidate_profiles(profiles)!

	order := topological_order(graph)!
	defer {
		unsafe { order.free() }
	}
	n := graph.nodes.len
	mut use_count := []int{len: n, cap: n, init: 0}
	defer {
		unsafe { use_count.free() }
	}
	count_graph_uses(graph.nodes, mut use_count)

	mut wnodes := []GraphNode{len: n, cap: n}
	defer {
		unsafe { wnodes.free() }
	}
	for i := 0; i < n; i++ {
		wnodes[i] = graph.nodes[i]
	}
	mut eliminated := []bool{len: n, cap: n, init: false}
	defer {
		unsafe { eliminated.free() }
	}

	fused_count := fuse_plan_nodes(order, use_count, cfg.fusion_policy, mut wnodes, mut eliminated)

	mut build := new_compile_steps(n)
	mut ok := false
	defer {
		build.release_scratch(ok)
	}
	mut inputs_b := []BindingSpec{cap: graph.input_ids.len}
	defer {
		if !ok {
			unsafe { inputs_b.free() }
		}
	}
	mut outputs_b := []BindingSpec{cap: graph.output_ids.len}
	defer {
		if !ok {
			unsafe { outputs_b.free() }
		}
	}
	mut node_steps := []int{len: n, cap: n, init: -1}
	defer {
		if !ok {
			unsafe { node_steps.free() }
		}
	}

	mut exec_order := []int{len: n, cap: n}
	defer {
		unsafe { exec_order.free() }
	}
	exec_count := schedule_compile_nodes(wnodes, eliminated, order, cfg, mut exec_order)!
	place_compile_steps(wnodes, exec_order, exec_count, profiles, cfg, mut build, mut node_steps)!

	// Build MemoryPlan over final post-fusion, post-transfer steps before touching cache.
	mut assignments := []BufferAssignment{len: build.steps.len, cap: build.steps.len}
	defer {
		if !ok {
			unsafe { assignments.free() }
		}
	}
	peak, unopt := assign_compile_workspace(wnodes, build.steps, cfg.memory_config, mut assignments)!

	preflight_compile_cache(build.step_sigs, build.step_has_sig, &cache)!
	start_stats := cache.stats()
	finalize_compile_steps(build.step_sigs, build.step_has_sig, assignments, mut build.steps, mut cache)!
	cpu_exec := build_compile_bindings(graph, wnodes, build.placed_dev, build.steps, mut inputs_b, mut outputs_b)

	end_stats := cache.stats()
	mem_plan := MemoryPlan{
		align_bytes:       cfg.memory_config.alignment
		peak:              peak
		unoptimized_total: unopt
		initialized:       true
		assignments:       assignments
	}
	ok = true
	return ExecutionPlan{
		fp_mode:              cfg.fp_mode
		nan_policy:           cfg.nan_policy
		fusion_policy:        cfg.fusion_policy
		sched_policy:         cfg.scheduling_policy
		fused_count:          fused_count
		eliminated_count:     fused_count
		transfer_count:       build.transfer_count
		est_total_ns:         build.est_total_ns
		cpu_executable:       cpu_exec
		compile_cache_hits:   end_stats.hits - start_stats.hits
		compile_cache_misses: end_stats.misses - start_stats.misses
		initialized:          true
		steps:                build.steps
		mem_plan:             mem_plan
		inputs:               inputs_b
		outputs:              outputs_b
		node_steps:           node_steps
	}
}

// compile_for_device compiles graph targeting a single DeviceCostProfile.
pub fn compile_for_device(graph &ComputeGraph, profile compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan {
	mut profs := []compute.DeviceCostProfile{cap: 1}
	defer {
		unsafe { profs.free() }
	}
	profs << profile
	return compile(graph, profs, cfg, mut cache)
}

// is_valid reports whether p is an initialized ExecutionPlan.
pub fn (p &ExecutionPlan) is_valid() bool {
	return p.initialized
}

// step_count returns the number of scheduled execution steps.
pub fn (p &ExecutionPlan) step_count() int {
	return p.steps.len
}

// step_at returns PlanStep at index, failing with err_invalid_node when out of range.
pub fn (p &ExecutionPlan) step_at(index int) !PlanStep {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized execution plan')
	}
	if index < 0 || index >= p.steps.len {
		return errors.new_literal(err_invalid_node, .invalid_input, 'step index out of range')
	}
	return p.steps[index]
}

// fused_op_count returns the number of fused operators emitted during compilation.
pub fn (p &ExecutionPlan) fused_op_count() int {
	return p.fused_count
}

// eliminated_intermediate_count returns the number of intermediate buffers eliminated by fusion.
pub fn (p &ExecutionPlan) eliminated_intermediate_count() int {
	return p.eliminated_count
}

// transfer_step_count returns the number of explicit transfer steps in the compiled plan.
pub fn (p &ExecutionPlan) transfer_step_count() int {
	return p.transfer_count
}

// peak_workspace_bytes returns the aligned peak scratch workspace size in bytes.
pub fn (p &ExecutionPlan) peak_workspace_bytes() u64 {
	return p.mem_plan.peak_bytes()
}

// unoptimized_workspace_bytes returns the unoptimized sum of aligned buffer sizes in bytes.
pub fn (p &ExecutionPlan) unoptimized_workspace_bytes() u64 {
	return p.mem_plan.unoptimized_bytes()
}

// estimated_total_ns returns the cumulative Roofline estimated time in nanoseconds across steps.
pub fn (p &ExecutionPlan) estimated_total_ns() u64 {
	return p.est_total_ns
}

// input_count returns the number of graph inputs expected by execute_f64.
pub fn (p &ExecutionPlan) input_count() int {
	return p.inputs.len
}

// output_count returns the number of graph outputs written by execute_f64.
pub fn (p &ExecutionPlan) output_count() int {
	return p.outputs.len
}

// memory_plan_non_overlapping verifies that all simultaneously live scratch slots are byte-disjoint.
pub fn (p &ExecutionPlan) memory_plan_non_overlapping() bool {
	return p.mem_plan.verify_non_overlapping()
}

// is_cpu_executable reports whether every step in p targets host CPU and can run via execute_f64.
pub fn (p &ExecutionPlan) is_cpu_executable() bool {
	return p.initialized && p.cpu_executable
}

// scheduling_policy returns the SchedulingPolicy used when compiling p (.unset if uninitialized).
pub fn (p &ExecutionPlan) scheduling_policy() SchedulingPolicy {
	if !p.initialized {
		return .unset
	}
	return p.sched_policy
}

@[noinline]
fn mul_f64_unfused(a f64, b f64) f64 {
	return a * b
}

fn check_f64_nan_policy(val f64, nan_policy kernels.NanPolicy) ! {
	if nan_policy == .reject && !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite f64 value rejected')
	}
}

fn check_view_finite_f64(v tensor.TensorView[f64]) ! {
	n := v.numel()
	rk := v.rank()
	mut coords := []int{len: rk, cap: if rk > 0 { rk } else { 1 }, init: 0}
	defer {
		unsafe { coords.free() }
	}
	for idx := u64(0); idx < n; idx++ {
		linear_to_coords(idx, v.shape(), mut coords)
		val := v.at(coords) or { return translate_exec_err(err) }
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite f64 value rejected')
		}
	}
}

fn check_step_workspace_bounds(ws_base voidptr, ws_size_bytes u64, st PlanStep) !int {
	elem_count := st.shape.numel()
	if elem_count > u64(max_int) {
		return errors.new_literal(err_execution_failed, .unavailable, 'step element count exceeds max_int')
	}
	byte_span := memory.checked_mul_u64(elem_count, u64(sizeof(f64))) or {
		errors.destroy_error(err)
		return errors.new_literal(err_execution_failed, .unavailable, 'step byte span overflow')
	}
	end_off := memory.checked_add_u64(st.workspace_off, byte_span) or {
		errors.destroy_error(err)
		return errors.new_literal(err_execution_failed, .unavailable, 'step workspace offset overflow')
	}
	if byte_span > 0 && (ws_base == unsafe { nil } || end_off > ws_size_bytes) {
		return errors.new_literal(err_execution_failed, .unavailable, 'step workspace bounds exceeded')
	}
	return int(elem_count)
}

fn step_view_f64(ws_base voidptr, ws_size_bytes u64, st PlanStep) !tensor.TensorView[f64] {
	n := check_step_workspace_bounds(ws_base, ws_size_bytes, st)!
	ptr := if n > 0 { unsafe { voidptr(&u8(ws_base) + st.workspace_off) } } else { unsafe { nil } }
	mv := unsafe {
		memory.unsafe_view_from_ptr[f64](ptr, n, u64(sizeof(f64)))
	} or { return translate_exec_err(err) }
	return tensor.reshape_view_memory[f64](mv, st.shape, st.order) or {
		return translate_exec_err(err)
	}
}

fn resolve_step_view_f64(p &ExecutionPlan, inputs []tensor.TensorView[f64], ws_base voidptr, ws_size_bytes u64, nid int) !tensor.TensorView[f64] {
	if nid >= 0 && nid < p.node_steps.len {
		si := p.node_steps[nid]
		if si >= 0 && si < p.steps.len {
			return step_view_f64(ws_base, ws_size_bytes, p.steps[si])
		}
	}
	for i, inp in p.inputs {
		if inp.node_id == nid {
			return inputs[i]
		}
	}
	for st in p.steps {
		if st.node_id == nid {
			return step_view_f64(ws_base, ws_size_bytes, st)
		}
	}
	return errors.new_literal(err_invalid_node, .invalid_input, 'unresolved operand node id')
}

fn step_mut_view_f64(ws_base voidptr, ws_size_bytes u64, st PlanStep) !tensor.TensorMutView[f64] {
	n := check_step_workspace_bounds(ws_base, ws_size_bytes, st)!
	ptr := if n > 0 { unsafe { voidptr(&u8(ws_base) + st.workspace_off) } } else { unsafe { nil } }
	mv := unsafe {
		memory.unsafe_mut_view_from_ptr[f64](ptr, n, u64(sizeof(f64)))
	} or { return translate_exec_err(err) }
	layout := tensor.contiguous_layout(st.shape, st.order) or {
		return translate_exec_err(err)
	}
	return tensor.mut_view_from_memory[f64](mv, layout) or { return translate_exec_err(err) }
}

fn linear_to_coords(idx u64, shape tensor.Shape, mut coords []int) {
	rk := shape.rank()
	mut rem := idx
	for d := rk - 1; d >= 0; d-- {
		dim_len := u64(shape.dim(d) or {
			errors.destroy_error(err)
			1
		})
		if dim_len > 0 {
			coords[d] = int(rem % dim_len)
			rem /= dim_len
		} else {
			coords[d] = 0
		}
	}
}

fn exec_relu_f64(mut dst tensor.TensorMutView[f64], src tensor.TensorView[f64], nan_policy kernels.NanPolicy) ! {
	n := src.numel()
	rk := src.rank()
	mut coords := []int{len: rk, cap: if rk > 0 { rk } else { 1 }, init: 0}
	defer {
		unsafe { coords.free() }
	}
	for idx := u64(0); idx < n; idx++ {
		linear_to_coords(idx, src.shape(), mut coords)
		v := src.at(coords) or { return translate_exec_err(err) }
		check_f64_nan_policy(v, nan_policy)!
		out_v := if math.is_nan(v) {
			v
		} else if v > 0.0 {
			v
		} else {
			0.0
		}
		dst.set(coords, out_v) or { return translate_exec_err(err) }
	}
}

fn exec_fused_scale_add_f64(mut dst tensor.TensorMutView[f64], x tensor.TensorView[f64], y tensor.TensorView[f64], alpha f64, fusion_policy FusionPolicy, nan_policy kernels.NanPolicy) ! {
	check_f64_nan_policy(alpha, nan_policy)!
	n := dst.numel()
	rk := dst.rank()
	mut coords := []int{len: rk, cap: if rk > 0 { rk } else { 1 }, init: 0}
	defer {
		unsafe { coords.free() }
	}
	for idx := u64(0); idx < n; idx++ {
		linear_to_coords(idx, dst.shape(), mut coords)
		vx := x.at(coords) or { return translate_exec_err(err) }
		vy := y.at(coords) or { return translate_exec_err(err) }
		check_f64_nan_policy(vx, nan_policy)!
		check_f64_nan_policy(vy, nan_policy)!
		res := if fusion_policy == .allow_fma_contraction {
			math.fma(alpha, vx, vy)
		} else {
			mul_f64_unfused(alpha, vx) + vy
		}
		check_f64_nan_policy(res, nan_policy)!
		dst.set(coords, res) or { return translate_exec_err(err) }
	}
}

fn exec_fused_matmul_add_f64(mut dst tensor.TensorMutView[f64], a tensor.TensorView[f64], b tensor.TensorView[f64], bias tensor.TensorView[f64], fp_mode kernels.FpMode, nan_policy kernels.NanPolicy) ! {
	tensor.matmul_into_f64(mut dst, a, b, fp_mode, nan_policy) or {
		return translate_exec_err(err)
	}
	m := dst.shape().dim(0) or { return translate_exec_err(err) }
	n := dst.shape().dim(1) or { return translate_exec_err(err) }
	if m == 0 || n == 0 {
		return
	}
	b_rk := bias.rank()
	b_rows := if b_rk == 2 {
		bias.shape().dim(0) or { return translate_exec_err(err) }
	} else {
		i64(1)
	}
	for i := i64(0); i < m; i++ {
		for j := i64(0); j < n; j++ {
			cur := dst.at_2d(i, j) or { return translate_exec_err(err) }
			bv := if b_rk == 1 {
				bias.at_1d(j) or { return translate_exec_err(err) }
			} else if b_rows == 1 {
				bias.at_2d(0, j) or { return translate_exec_err(err) }
			} else {
				bias.at_2d(i, j) or { return translate_exec_err(err) }
			}
			check_f64_nan_policy(bv, nan_policy)!
			sum := cur + bv
			check_f64_nan_policy(sum, nan_policy)!
			dst.set_2d(i, j, sum) or { return translate_exec_err(err) }
		}
	}
}

fn execute_f64_core(p &ExecutionPlan, ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64], use_budget bool, mut budget resources.Budget) !ExecutionReport {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized execution plan')
	}
	ctx.check() or { return translate_ctx_err(err) }
	if !p.cpu_executable {
		return errors.new_literal(err_unsupported_device, .unsupported, 'execution plan targets non-CPU device')
	}
	if inputs.len != p.inputs.len || outputs.len != p.outputs.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'input or output slice count mismatch')
	}
	for spec in p.inputs {
		if spec.dtype != .f64 {
			return errors.new_literal(err_dtype_mismatch, .invalid_input, 'execute_f64 requires f64 bindings and steps')
		}
	}
	for spec in p.outputs {
		if spec.dtype != .f64 {
			return errors.new_literal(err_dtype_mismatch, .invalid_input, 'execute_f64 requires f64 bindings and steps')
		}
	}
	for st in p.steps {
		if st.dtype != .f64 {
			return errors.new_literal(err_dtype_mismatch, .invalid_input, 'execute_f64 requires f64 bindings and steps')
		}
	}
	for i, spec in p.inputs {
		if !inputs[i].is_valid() {
			return errors.new_literal(err_invalid_input, .invalid_input, 'invalid input tensor view')
		}
		if !inputs[i].device().is_cpu() {
			return errors.new_literal(err_device_mismatch, .invalid_input, 'input tensor view is not on CPU')
		}
		if !inputs[i].shape().equals(spec.shape) {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'input tensor shape mismatch')
		}
	}
	for i, spec in p.outputs {
		if !outputs[i].is_valid() {
			return errors.new_literal(err_invalid_input, .invalid_input, 'invalid output tensor view')
		}
		if !outputs[i].device().is_cpu() {
			return errors.new_literal(err_device_mismatch, .invalid_input, 'output tensor view is not on CPU')
		}
		if !outputs[i].shape().equals(spec.shape) {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'output tensor shape mismatch')
		}
	}

	// Preflight overlap checks before allocating or mutating anything.
	for i := 0; i < outputs.len; i++ {
		ov_i := outputs[i].as_view() or { return translate_exec_err(err) }
		for j := i + 1; j < outputs.len; j++ {
			ov_j := outputs[j].as_view() or { return translate_exec_err(err) }
			if tensor.views_overlap[f64](ov_i, ov_j) {
				return errors.new_literal(err_overlap_denied, .conflict, 'overlapping output views denied')
			}
		}
		for j := 0; j < inputs.len; j++ {
			if tensor.views_overlap[f64](ov_i, inputs[j]) {
				return errors.new_literal(err_overlap_denied, .conflict, 'output view overlaps input view')
			}
		}
	}

	if use_budget && budget.is_closed() {
		return errors.new_literal(err_execution_failed, .unavailable, 'workspace budget is uninitialized or closed')
	}

	peak := p.peak_workspace_bytes()
	align := p.mem_plan.alignment()
	has_ws := peak > 0
	mut ws := memory.AlignedBuffer[u8]{}
	if has_ws {
		need := memory.checked_add_u64(peak, align - 1) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'workspace allocation size overflow')
		}
		if need > u64(max_int) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'workspace allocation exceeds max_int')
		}
		ws = if use_budget {
			memory.aligned_with_budget[u8](int(peak), align, mut budget) or {
				return translate_budget_err(err)
			}
		} else {
			memory.aligned[u8](int(peak), align) or { return translate_budget_err(err) }
		}
	}
	defer {
		if has_ws {
			ws.destroy()
		}
	}
	mut ws_base := voidptr(unsafe { nil })
	if has_ws {
		mut ws_mv := ws.as_mut_view() or { return translate_exec_err(err) }
		ws_base = unsafe { ws_mv.raw_mut_ptr() }
	}

	for st in p.steps {
		ctx.check() or { return translate_ctx_err(err) }
		mut dst := step_mut_view_f64(ws_base, peak, st)!
		v0 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in0)!
		match st.op {
			.add {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				tensor.add_into_f64(mut dst, v0, v1, .forbid_overlap, p.nan_policy) or {
					return translate_exec_err(err)
				}
			}
			.scale {
				tensor.scale_into_f64(mut dst, v0, st.scalar_f64, .forbid_overlap, p.nan_policy) or {
					return translate_exec_err(err)
				}
			}
			.axpy {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				v1.copy_into(mut dst, .forbid_overlap) or { return translate_exec_err(err) }
				tensor.axpy_into_f64(mut dst, st.scalar_f64, v0, p.fp_mode, .forbid_overlap,
					p.nan_policy) or { return translate_exec_err(err) }
			}
			.matmul {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				tensor.matmul_into_f64(mut dst, v0, v1, p.fp_mode, p.nan_policy) or {
					return translate_exec_err(err)
				}
			}
			.relu {
				exec_relu_f64(mut dst, v0, p.nan_policy)!
			}
			.sum {
				sval := tensor.sum_f64(v0, p.fp_mode, p.nan_policy) or {
					return translate_exec_err(err)
				}
				dst.fill(sval) or { return translate_exec_err(err) }
			}
			.dot {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				dval := tensor.dot_f64(v0, v1, p.fp_mode, p.nan_policy) or {
					return translate_exec_err(err)
				}
				dst.fill(dval) or { return translate_exec_err(err) }
			}
			.transfer {
				if p.nan_policy == .reject {
					check_view_finite_f64(v0)!
				}
				v0.copy_into(mut dst, .forbid_overlap) or { return translate_exec_err(err) }
			}
			.fused_scale_add {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				exec_fused_scale_add_f64(mut dst, v0, v1, st.scalar_f64, p.fusion_policy,
					p.nan_policy)!
			}
			.fused_matmul_add {
				v1 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in1)!
				v2 := resolve_step_view_f64(p, inputs, ws_base, peak, st.in2)!
				exec_fused_matmul_add_f64(mut dst, v0, v1, v2, p.fp_mode, p.nan_policy)!
			}
			else {
				return errors.new_literal(err_invalid_node, .invalid_input, 'unsupported execution step op')
			}
		}
	}

	ctx.check() or { return translate_ctx_err(err) }
	if p.nan_policy == .reject {
		for ob in p.outputs {
			if ob.node_id >= 0 && ob.node_id < p.node_steps.len && p.node_steps[ob.node_id] < 0 {
				src_v := resolve_step_view_f64(p, inputs, ws_base, peak, ob.node_id)!
				check_view_finite_f64(src_v)!
			}
		}
	}
	for i, ob in p.outputs {
		src_v := resolve_step_view_f64(p, inputs, ws_base, peak, ob.node_id)!
		src_v.copy_into(mut outputs[i], .forbid_overlap) or { return translate_exec_err(err) }
	}
	return ExecutionReport{
		steps_executed:       p.steps.len
		fused_steps_executed: p.fused_count
		transfer_steps:       p.transfer_count
		workspace_peak_bytes: peak
		estimated_total_ns:   p.est_total_ns
	}
}

// execute_f64 runs p on CPU with whole-graph error atomicity on outputs and cooperative ctx cancellation.
pub fn (p &ExecutionPlan) execute_f64(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64]) !ExecutionReport {
	mut dummy := resources.Budget{}
	return execute_f64_core(p, ctx, inputs, mut outputs, false, mut dummy)
}

// execute_f64_with_budget runs p charging scratch workspace allocation against budget with whole-graph error atomicity.
pub fn (p &ExecutionPlan) execute_f64_with_budget(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64], mut budget resources.Budget) !ExecutionReport {
	return execute_f64_core(p, ctx, inputs, mut outputs, true, mut budget)
}

// destroy releases compiled steps, bindings, and MemoryPlan idempotently under -gc none.
pub fn (mut p ExecutionPlan) destroy() {
	if p.steps.cap > 0 {
		unsafe { p.steps.free() }
	}
	if p.inputs.cap > 0 {
		unsafe { p.inputs.free() }
	}
	if p.outputs.cap > 0 {
		unsafe { p.outputs.free() }
	}
	if p.node_steps.cap > 0 {
		unsafe { p.node_steps.free() }
	}
	p.mem_plan.destroy()
	p = ExecutionPlan{}
}
