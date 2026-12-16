// Module compute is the root Phase-06 heterogeneous compute module of the radoxv V6 ecosystem.
// Owns real host capability discovery (via kernels.cpu), bounded DeviceRegistry,
// fixed-width C-ABI BackendVTable (compute_backend_abi.h), budgeted DeviceBuffer with
// explicit host/device transfers and DLPack borrow export, lifetime-pinning Fence with
// cooperative base.context.Context waits, direct single-op device execution, and Roofline
// cost estimation / select_device. Pure tensor/kernels calls never require a scheduler.
module compute

import base.context as bctx
import base.errors
import base.resources
import memory
import tensor

// version is the current library release version matching v.mod.
pub const version = '0.2.0'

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

fn translate_bctx_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		bctx.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
		}
		bctx.err_canceled {
			errors.new_literal(err_canceled, .canceled, 'context canceled')
		}
		bctx.err_deadline_exceeded {
			errors.new_literal(err_timeout, .timeout, 'context deadline exceeded')
		}
		bctx.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'context limit exceeded')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'context error')
		}
	}
}

fn translate_resources_error(err IError, map_closed_to_limit bool) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		resources.err_invalid_limit, resources.err_invalid_amount {
			errors.new_literal(err_invalid_size, .invalid_input, 'invalid resource limit or amount')
		}
		resources.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource budget limit exceeded')
		}
		resources.err_closed {
			if map_closed_to_limit {
				errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource budget closed')
			} else {
				errors.new_literal(err_uninitialized, .invalid_input, 'resource budget closed')
			}
		}
		resources.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'resource arithmetic overflow')
		}
		resources.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized resource budget')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'resource error')
		}
	}
}

fn translate_memory_error(err IError, map_closed_to_limit bool) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_invalid_size, memory.err_invalid_alignment, memory.err_length_mismatch {
			errors.new_literal(err_invalid_size, .invalid_input, 'invalid buffer size or alignment')
		}
		memory.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'buffer offset out of bounds')
		}
		memory.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'buffer overlap denied')
		}
		memory.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'buffer size overflow')
		}
		memory.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized memory buffer')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'memory allocation failed')
		}
		memory.err_limit_exceeded, resources.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'memory budget limit exceeded')
		}
		memory.err_closed, resources.err_closed {
			if map_closed_to_limit {
				errors.new_literal(err_limit_exceeded, .limit_exceeded, 'memory budget closed')
			} else {
				errors.new_literal(err_uninitialized, .invalid_input, 'memory budget closed')
			}
		}
		memory.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid memory policy')
		}
		else {
			errors.new_literal(err_allocation_failed, .unavailable, 'memory error')
		}
	}
}

fn translate_tensor_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		tensor.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid tensor policy')
		}
		tensor.err_invalid_shape, tensor.err_shape_mismatch, tensor.err_incompatible_broadcast,
		tensor.err_invalid_axis, tensor.err_non_contiguous {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'tensor shape mismatch')
		}
		tensor.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'tensor size overflow')
		}
		tensor.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'tensor index out of bounds')
		}
		tensor.err_uninitialized, tensor.err_already_consumed {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor')
		}
		tensor.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'tensor overlap denied')
		}
		tensor.err_dtype_mismatch {
			errors.new_literal(err_dtype_mismatch, .invalid_input, 'tensor dtype mismatch')
		}
		tensor.err_unsupported_device {
			errors.new_literal(err_unsupported_device, .unsupported, 'unsupported tensor device')
		}
		tensor.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor value')
		}
		tensor.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'tensor allocation failed')
		}
		tensor.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor budget limit exceeded')
		}
		tensor.err_invalid_alignment {
			errors.new_literal(err_invalid_size, .invalid_input, 'invalid tensor alignment')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'tensor error')
		}
	}
}
