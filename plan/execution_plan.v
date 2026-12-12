module plan

import base.context as bctx
import base.resources
import compute
import kernels
import tensor

// CompileConfig configures numeric, fusion, transfer, device-selection, and memory-planning policies.
// Zero value fails closed on validate().
pub struct CompileConfig {
pub:
	fp_mode         kernels.FpMode
	nan_policy      kernels.NanPolicy
	fusion_policy   FusionPolicy
	transfer_policy compute.TransferPolicy
	selection       compute.SelectionOptions
	memory_config   MemoryPlannerConfig
}

// validate verifies that all policies and MemoryPlannerConfig in c are explicitly set and valid.
pub fn (c CompileConfig) validate() ! {
	return plan_unimplemented_err()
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

// compile compiles graph against candidate profiles, populating cache and returning a reusable ExecutionPlan.
pub fn compile(graph &ComputeGraph, profiles []compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan {
	return plan_unimplemented_err()
}

// compile_for_device compiles graph targeting a single DeviceCostProfile.
pub fn compile_for_device(graph &ComputeGraph, profile compute.DeviceCostProfile, cfg CompileConfig, mut cache KernelCache) !ExecutionPlan {
	return plan_unimplemented_err()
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
	return plan_unimplemented_err()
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

// execute_f64 runs p on CPU with whole-graph error atomicity on outputs and cooperative ctx cancellation.
pub fn (p &ExecutionPlan) execute_f64(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64]) !ExecutionReport {
	return plan_unimplemented_err()
}

// execute_f64_with_budget runs p charging scratch workspace allocation against budget with whole-graph error atomicity.
pub fn (p &ExecutionPlan) execute_f64_with_budget(ctx &bctx.Context, inputs []tensor.TensorView[f64], mut outputs []tensor.TensorMutView[f64], mut budget resources.Budget) !ExecutionReport {
	return plan_unimplemented_err()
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
