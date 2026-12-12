// Module compute is the root Phase-06 heterogeneous compute module of the radoxv V6 ecosystem.
// Owns real host capability discovery (via kernels.cpu), bounded DeviceRegistry,
// fixed-width C-ABI BackendVTable (compute_backend_abi.h), budgeted DeviceBuffer with
// explicit host/device transfers and DLPack borrow export, lifetime-pinning Fence with
// cooperative base.context.Context waits, direct single-op device execution, and Roofline
// cost estimation / select_device. Pure tensor/kernels calls never require a scheduler.
module compute

import base.errors
import memory

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// max_devices is the maximum capacity permitted for a DeviceRegistry.
pub const max_devices = 64

// max_transfer_alignment mirrors memory.max_alignment (1 MiB).
pub const max_transfer_alignment = memory.max_alignment

// Local stable error codes for root module compute (67000..67099).
pub const err_invalid_policy = 67001
pub const err_uninitialized = 67002
pub const err_unsupported_device = 67003
pub const err_device_mismatch = 67004
pub const err_capability_missing = 67005
pub const err_invalid_size = 67006
pub const err_overflow = 67007
pub const err_limit_exceeded = 67008
pub const err_out_of_bounds = 67009
pub const err_buffer_in_use = 67010
pub const err_fence_closed = 67011
pub const err_fence_failed = 67012
pub const err_canceled = 67013
pub const err_timeout = 67014
pub const err_overlap_denied = 67015
pub const err_shape_mismatch = 67016
pub const err_dtype_mismatch = 67017
pub const err_nan_or_inf = 67018
pub const err_allocation_failed = 67019
pub const err_conflict = 67020
pub const err_not_found = 67021
pub const err_provider_failed = 67022

// Capability bitmasks advertised by DeviceDescriptor and required by WorkloadSpec.
// cap_unified_memory is the single authoritative unified-memory indicator across compute.
pub const cap_f64 = u64(1) << 0
pub const cap_f32 = u64(1) << 1
pub const cap_i64 = u64(1) << 2
pub const cap_i32 = u64(1) << 3
pub const cap_i8 = u64(1) << 4
pub const cap_fma = u64(1) << 5
pub const cap_matmul = u64(1) << 6
pub const cap_elementwise = u64(1) << 7
pub const cap_reduction = u64(1) << 8
pub const cap_dlpack_interop = u64(1) << 9
pub const cap_async_fence = u64(1) << 10
pub const cap_unified_memory = u64(1) << 11

// known_capability_mask is the bitmask OR of all valid compute capability bits.
pub const known_capability_mask = u64((u64(1) << 12) - 1)

// SelectionPolicy controls Roofline device selection. Zero value .unset fails closed.
pub enum SelectionPolicy {
	unset
	min_total_cost
	min_compute_cost
	prefer_host
	strict_device
}

// TransferDirection tags explicit host/device byte movement. Zero value .unset fails closed.
pub enum TransferDirection {
	unset
	host_to_device
	device_to_host
	device_to_device
}

// TransferPolicy controls cross-device edge handling during planning/execution.
// Zero value .unset fails closed.
pub enum TransferPolicy {
	unset
	forbid_implicit
	insert_transfer_steps
}

// WaitPolicy controls how Fence.wait polls pending asynchronous fences.
// Zero value .unset fails closed.
pub enum WaitPolicy {
	unset
	yield_only
	sleep_ns
}

// DirectOp selects a single compute operation submitted directly to a DeviceContext.
// Zero value .unset fails closed.
pub enum DirectOp {
	unset
	add
	scale
	axpy
	matmul
	relu
	sum
	dot
}

// FenceState represents the lifecycle state of a Fence. Zero value .unset indicates uninitialized.
pub enum FenceState {
	unset
	pending
	signaled
	failed
}

fn unimplemented_err() IError {
	return errors.new_literal(err_provider_failed, .internal, 'not implemented')
}
