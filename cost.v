module compute

import base.resources
import tensor

// DeviceCostProfile supplies explicit Roofline performance parameters for one compute device.
// Private fields enforce constructor validation: callers cannot forge invalid rates or provenance.
// Unified memory is derived solely from descriptor().is_unified_memory() (cap_unified_memory bit).
// Zero value DeviceCostProfile{} is invalid (is_valid() == false). Pure stack value.
pub struct DeviceCostProfile {
	desc            DeviceDescriptor
	peak_gflops_val f64
	mem_bw_gbps     f64
	xfer_bw_gbps    f64
	launch_oh_ns    u64
	xfer_oh_ns      u64
	provenance_val  resources.CostKind
	valid           bool
}

// new_cost_profile constructs a validated Roofline DeviceCostProfile with explicit provenance.
// Unified memory is read exclusively from desc.is_unified_memory() (cap_unified_memory).
// Rejects invalid desc, non-finite or non-positive rates, and CostKind.unavailable.
pub fn new_cost_profile(desc DeviceDescriptor, peak_gflops f64, memory_bandwidth_gbps f64, transfer_bandwidth_gbps f64, launch_overhead_ns u64, transfer_overhead_ns u64, provenance resources.CostKind) !DeviceCostProfile {
	return unimplemented_err()
}

// is_valid reports whether p is a validated DeviceCostProfile.
pub fn (p DeviceCostProfile) is_valid() bool {
	return p.valid && p.desc.is_valid()
}

// descriptor returns the underlying DeviceDescriptor of p.
pub fn (p DeviceCostProfile) descriptor() DeviceDescriptor {
	return p.desc
}

// device returns the tensor.Device identity of p.
pub fn (p DeviceCostProfile) device() tensor.Device {
	return p.desc.device()
}

// peak_gflops returns the peak compute throughput in GFLOP/s (1 GFLOP/s = 1 FLOP/ns).
pub fn (p DeviceCostProfile) peak_gflops() f64 {
	return p.peak_gflops_val
}

// memory_bandwidth_gbps returns the device memory bandwidth in SI GB/s (1 GB/s = 1 B/ns).
pub fn (p DeviceCostProfile) memory_bandwidth_gbps() f64 {
	return p.mem_bw_gbps
}

// transfer_bandwidth_gbps returns the host/device interconnect bandwidth in SI GB/s.
pub fn (p DeviceCostProfile) transfer_bandwidth_gbps() f64 {
	return p.xfer_bw_gbps
}

// launch_overhead_ns returns the explicit launch latency in nanoseconds.
pub fn (p DeviceCostProfile) launch_overhead_ns() u64 {
	return p.launch_oh_ns
}

// transfer_overhead_ns returns the explicit per-transfer setup latency in nanoseconds.
pub fn (p DeviceCostProfile) transfer_overhead_ns() u64 {
	return p.xfer_oh_ns
}

// is_unified_memory reports whether the underlying descriptor advertises cap_unified_memory.
pub fn (p DeviceCostProfile) is_unified_memory() bool {
	return p.desc.is_unified_memory()
}

// provenance returns the resources.CostKind (.estimated or .measured) of p.
pub fn (p DeviceCostProfile) provenance() resources.CostKind {
	return p.provenance_val
}

// validate re-verifies all Roofline profile invariants.
pub fn (p DeviceCostProfile) validate() ! {
	return unimplemented_err()
}

// WorkloadSpec describes compute FLOPs, memory traffic, transfer bytes, capability requirements,
// and data locality for Roofline cost estimation and device selection.
pub struct WorkloadSpec {
pub:
	flops                 u64
	memory_bytes          u64
	transfer_in_bytes     u64
	transfer_out_bytes    u64
	required_capabilities u64
	input_device          tensor.Device
	output_device         tensor.Device
	working_set_bytes     u64
}

// validate verifies that devices and capability bits in w are valid.
pub fn (w WorkloadSpec) validate() ! {
	return unimplemented_err()
}

// SelectionOptions explicitly parameterizes select_device.
// target_device is mandatory when policy == .strict_device and must be invalid (Device{}) otherwise.
pub struct SelectionOptions {
pub:
	policy        SelectionPolicy
	target_device tensor.Device
}

// validate checks that policy is set and target_device matches policy requirements.
pub fn (o SelectionOptions) validate() ! {
	return unimplemented_err()
}

// CostEstimate records the deterministic Roofline cost breakdown for one (profile, workload) pair.
// Units: 1 GFLOP/s = 1 FLOP/ns, SI 1 GB/s = 1 B/ns. total_cost carries profile provenance.
pub struct CostEstimate {
pub:
	device                tensor.Device
	compute_time_ns       u64
	memory_time_ns        u64
	roofline_exec_ns      u64
	transfer_in_ns        u64
	transfer_out_ns       u64
	launch_overhead_ns    u64
	total_time_ns         u64
	operational_intensity f64
	ridge_point           f64
	is_memory_bound       bool
	total_cost            resources.Cost
}

// SelectionDecision records the deterministically chosen candidate and its CostEstimate.
pub struct SelectionDecision {
pub:
	chosen_index       int
	chosen_device      tensor.Device
	estimate           CostEstimate
	evaluated_count    int
	eligible_count     int
	excluded_cap_count int
	excluded_mem_count int
}

// estimate_cost computes the checked Roofline CostEstimate for workload on profile.
pub fn estimate_cost(profile DeviceCostProfile, workload WorkloadSpec) !CostEstimate {
	return unimplemented_err()
}

// select_device chooses the best eligible device from profiles according to opts and workload.
// Policy semantics:
//   - .min_total_cost: minimizes total_time_ns (ties: CPU first, then DeviceType, then device.id)
//   - .min_compute_cost: minimizes launch_overhead_ns + roofline_exec_ns
//   - .prefer_host: selects eligible host CPU; fails closed with err_capability_missing if CPU ineligible
//   - .strict_device: selects opts.target_device if present and eligible (err_not_found / err_capability_missing)
pub fn select_device(profiles []DeviceCostProfile, workload WorkloadSpec, opts SelectionOptions) !SelectionDecision {
	return unimplemented_err()
}
