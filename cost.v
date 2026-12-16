module compute

import base.errors
import base.resources
import math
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

fn validate_positive_finite(val f64) ! {
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rate in cost profile')
	}
	if val <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'non-positive rate in cost profile')
	}
}

fn ceil_div_u64_f64(n u64, rate f64) !u64 {
	if n == 0 {
		return 0
	}
	if rate == 1.0 {
		return n
	}
	q := math.ceil(f64(n) / rate)
	if !math.is_finite(q) || q < 0.0 || q >= 18446744073709551616.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'roofline cost calculation u64 overflow')
	}
	return u64(q)
}

fn checked_add_cost_u64(a u64, b u64) !u64 {
	if a > max_u64 - b {
		return errors.new_literal(err_overflow, .invalid_input, 'roofline cost sum u64 overflow')
	}
	return a + b
}

// new_cost_profile constructs a validated Roofline DeviceCostProfile with explicit provenance.
// Unified memory is read exclusively from desc.is_unified_memory() (cap_unified_memory).
// Rejects invalid desc, non-finite or non-positive rates, and CostKind.unavailable.
pub fn new_cost_profile(desc DeviceDescriptor, peak_gflops f64, memory_bandwidth_gbps f64, transfer_bandwidth_gbps f64, launch_overhead_ns u64, transfer_overhead_ns u64, provenance resources.CostKind) !DeviceCostProfile {
	desc.validate()!
	if provenance == .unavailable {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unavailable cost provenance rejected')
	}
	validate_positive_finite(peak_gflops)!
	validate_positive_finite(memory_bandwidth_gbps)!
	validate_positive_finite(transfer_bandwidth_gbps)!
	return DeviceCostProfile{
		desc:            desc
		peak_gflops_val: peak_gflops
		mem_bw_gbps:     memory_bandwidth_gbps
		xfer_bw_gbps:    transfer_bandwidth_gbps
		launch_oh_ns:    launch_overhead_ns
		xfer_oh_ns:      transfer_overhead_ns
		provenance_val:  provenance
		valid:           true
	}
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
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized cost profile')
	}
	p.desc.validate()!
	if p.provenance_val == .unavailable {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unavailable cost provenance rejected')
	}
	validate_positive_finite(p.peak_gflops_val)!
	validate_positive_finite(p.mem_bw_gbps)!
	validate_positive_finite(p.xfer_bw_gbps)!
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
	if (w.required_capabilities & ~known_capability_mask) != 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unknown capability bits in workload')
	}
	if !w.input_device.is_valid() || !w.output_device.is_valid() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'invalid input or output device in workload')
	}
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
	match o.policy {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset selection policy')
		}
		.strict_device {
			if !o.target_device.is_valid() {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'strict_device requires valid target_device')
			}
		}
		else {
			if o.target_device.is_valid() {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'target_device only permitted with strict_device')
			}
		}
	}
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
	profile.validate()!
	workload.validate()!
	compute_ns := ceil_div_u64_f64(workload.flops, profile.peak_gflops_val)!
	mem_ns := ceil_div_u64_f64(workload.memory_bytes, profile.mem_bw_gbps)!
	exec_ns := if compute_ns >= mem_ns { compute_ns } else { mem_ns }

	dev := profile.device()
	in_local := workload.transfer_in_bytes == 0 || dev.equals(workload.input_device)
		|| (profile.is_unified_memory() && workload.input_device.is_cpu())
	xfer_in_ns := if in_local {
		u64(0)
	} else {
		xfer_in_data := ceil_div_u64_f64(workload.transfer_in_bytes, profile.xfer_bw_gbps)!
		checked_add_cost_u64(profile.xfer_oh_ns, xfer_in_data)!
	}

	out_local := workload.transfer_out_bytes == 0 || dev.equals(workload.output_device)
		|| (profile.is_unified_memory() && workload.output_device.is_cpu())
	xfer_out_ns := if out_local {
		u64(0)
	} else {
		xfer_out_data := ceil_div_u64_f64(workload.transfer_out_bytes, profile.xfer_bw_gbps)!
		checked_add_cost_u64(profile.xfer_oh_ns, xfer_out_data)!
	}

	launch_plus_exec := checked_add_cost_u64(profile.launch_oh_ns, exec_ns)!
	total_xfer := checked_add_cost_u64(xfer_in_ns, xfer_out_ns)!
	total_ns := checked_add_cost_u64(launch_plus_exec, total_xfer)!

	oi := if workload.memory_bytes == 0 {
		0.0
	} else {
		f64(workload.flops) / f64(workload.memory_bytes)
	}
	ridge := profile.peak_gflops_val / profile.mem_bw_gbps
	if !math.is_finite(ridge) {
		return errors.new_literal(err_overflow, .invalid_input, 'roofline ridge_point f64 overflow')
	}
	is_mem := mem_ns >= compute_ns
	cost := if profile.provenance_val == .measured {
		resources.measured_cost(total_ns)
	} else {
		resources.estimated_cost(total_ns)
	}
	return CostEstimate{
		device:                dev
		compute_time_ns:       compute_ns
		memory_time_ns:        mem_ns
		roofline_exec_ns:      exec_ns
		transfer_in_ns:        xfer_in_ns
		transfer_out_ns:       xfer_out_ns
		launch_overhead_ns:    profile.launch_oh_ns
		total_time_ns:         total_ns
		operational_intensity: oi
		ridge_point:           ridge
		is_memory_bound:       is_mem
		total_cost:            cost
	}
}

fn candidate_better(cand_metric u64, cand_dev tensor.Device, best_metric u64, best_dev tensor.Device) bool {
	if cand_metric != best_metric {
		return cand_metric < best_metric
	}
	cand_cpu := cand_dev.is_cpu()
	best_cpu := best_dev.is_cpu()
	if cand_cpu != best_cpu {
		return cand_cpu
	}
	if int(cand_dev.kind) != int(best_dev.kind) {
		return int(cand_dev.kind) < int(best_dev.kind)
	}
	return cand_dev.id < best_dev.id
}

// select_device chooses the best eligible device from profiles according to opts and workload.
// Policy semantics:
//   - .min_total_cost: minimizes total_time_ns (ties: CPU first, then DeviceType, then device.id)
//   - .min_compute_cost: minimizes launch_overhead_ns + roofline_exec_ns
//   - .prefer_host: selects eligible host CPU; fails closed with err_capability_missing if CPU ineligible
//   - .strict_device: selects opts.target_device if present and eligible (err_not_found / err_capability_missing)
pub fn select_device(profiles []DeviceCostProfile, workload WorkloadSpec, opts SelectionOptions) !SelectionDecision {
	opts.validate()!
	workload.validate()!
	if profiles.len == 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'empty device profile list')
	}
	for i := 0; i < profiles.len; i++ {
		profiles[i].validate()!
		di := profiles[i].device()
		for j := i + 1; j < profiles.len; j++ {
			if di.equals(profiles[j].device()) {
				return errors.new_literal(err_conflict, .conflict, 'duplicate device in candidate profiles')
			}
		}
	}
	mut strict_found := false
	if opts.policy == .strict_device {
		for p in profiles {
			if p.device().equals(opts.target_device) {
				strict_found = true
				break
			}
		}
		if !strict_found {
			return errors.new_literal(err_not_found, .not_found, 'target_device not present in candidate profiles')
		}
	}

	mut eligible := 0
	mut excl_cap := 0
	mut excl_mem := 0
	mut has_best := false
	mut best_idx := 0
	mut best_metric := u64(0)
	mut best_est := CostEstimate{}

	for i, p in profiles {
		desc := p.descriptor()
		if !desc.supports(workload.required_capabilities) {
			excl_cap++
			continue
		}
		if desc.max_buffer_bytes() < workload.working_set_bytes {
			excl_mem++
			continue
		}
		eligible++
		dev := p.device()
		if opts.policy == .strict_device && !dev.equals(opts.target_device) {
			continue
		}
		if opts.policy == .prefer_host && !dev.is_cpu() {
			continue
		}
		est := estimate_cost(p, workload)!
		metric := match opts.policy {
			.min_compute_cost { est.launch_overhead_ns + est.roofline_exec_ns }
			else { est.total_time_ns }
		}
		if !has_best || candidate_better(metric, dev, best_metric, best_est.device) {
			has_best = true
			best_idx = i
			best_metric = metric
			best_est = est
		}
	}
	if !has_best {
		return errors.new_literal(err_capability_missing, .unsupported, 'no eligible device satisfies workload requirements')
	}
	return SelectionDecision{
		chosen_index:       best_idx
		chosen_device:      best_est.device
		estimate:           best_est
		evaluated_count:    profiles.len
		eligible_count:     eligible
		excluded_cap_count: excl_cap
		excluded_mem_count: excl_mem
	}
}
