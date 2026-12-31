module compute

import base.errors
import kernels
import tensor

// Fixed-width C-ABI version constants matching compute_backend_abi.h (64-bit little-endian verified).
pub const backend_abi_major = u32(1)
pub const backend_abi_minor = u32(0)

// C-ABI fence poll state codes returned by BackendFencePollFn.
pub const backend_fence_pending = u32(1)
pub const backend_fence_signaled = u32(2)
pub const backend_fence_failed = u32(3)

// C-ABI transfer direction codes passed in BackendTransferReq.direction.
// Pointer semantics per direction:
//   - backend_transfer_h2d: src = host memory pointer, dst = BackendBufferHandle.raw
//   - backend_transfer_d2h: src = BackendBufferHandle.raw, dst = host memory pointer
//   - backend_transfer_d2d: src = BackendBufferHandle.raw, dst = BackendBufferHandle.raw (same provider)
pub const backend_transfer_h2d = u32(1)
pub const backend_transfer_d2h = u32(2)
pub const backend_transfer_d2d = u32(3)

// Stable C-ABI DirectOp wire codes matching COMPUTE_OP_* in compute_backend_abi.h.
pub const backend_op_add = u32(1)
pub const backend_op_scale = u32(2)
pub const backend_op_axpy = u32(3)
pub const backend_op_matmul = u32(4)
pub const backend_op_relu = u32(5)
pub const backend_op_sum = u32(6)
pub const backend_op_dot = u32(7)

// Stable C-ABI DType wire codes matching COMPUTE_DTYPE_* in compute_backend_abi.h.
pub const backend_dtype_f64 = u32(1)
pub const backend_dtype_f32 = u32(2)
pub const backend_dtype_i64 = u32(3)
pub const backend_dtype_i32 = u32(4)
pub const backend_dtype_i16 = u32(5)
pub const backend_dtype_i8 = u32(6)
pub const backend_dtype_u64 = u32(7)
pub const backend_dtype_u32 = u32(8)
pub const backend_dtype_u16 = u32(9)
pub const backend_dtype_u8 = u32(10)
pub const backend_dtype_bool = u32(11)

// Stable C-ABI FpMode and NanPolicy wire codes matching compute_backend_abi.h.
pub const backend_fp_mode_strict = u32(1)
pub const backend_fp_mode_approx = u32(2)
pub const backend_nan_policy_propagate = u32(1)
pub const backend_nan_policy_reject = u32(2)

// BackendAbiVersion mirrors compute_abi_version_t (8 bytes, align 4).
pub struct BackendAbiVersion {
pub:
	major u32
	minor u32
}

// BackendBufferHandle mirrors compute_buffer_handle_t (32 bytes, align 8).
// device_type uses DLPack v1.0 DLDeviceType codes (via tensor.Device.to_dlpack()), never V enum ordinals.
pub struct BackendBufferHandle {
pub:
	raw         voidptr
	size_bytes  u64
	align_bytes u64
	device_type i32
	device_id   i32
}

// BackendTransferReq mirrors compute_transfer_req_t (32 bytes, align 8). flags must be 0 in ABI 1.0.
pub struct BackendTransferReq {
pub:
	src        voidptr
	dst        voidptr
	size_bytes u64
	direction  u32
	flags      u32
}

// BackendLaunchReq mirrors compute_launch_req_t (56 bytes, align 8; inputs=24, outputs=32, scalar_f64=40, flags=48).
// Lifetime: inputs, outputs, and each DLTensor.shape/strides are borrowed ONLY for the launch_fn call.
pub struct BackendLaunchReq {
pub:
	op_code     u32
	dtype_code  u32
	fp_mode     u32
	nan_policy  u32
	num_inputs  u32
	num_outputs u32
	inputs      &tensor.DLTensor = unsafe { nil }
	outputs     &tensor.DLTensor = unsafe { nil }
	scalar_f64  f64
	flags       u64
}

// Plain C-compatible callback signatures (zero V interface boxing under -gc none).
// Fallible callbacks return 0 on success or a non-zero provider status code.
// Teardown callbacks (BackendFreeFn, BackendFenceDestroyFn) are infallible consumers invoked at most once;
// BackendFenceDestroyFn MUST synchronously quiesce pending async work before returning.
pub type BackendAllocFn = fn (voidptr, u64, u64, &BackendBufferHandle) i32
pub type BackendFreeFn = fn (voidptr, BackendBufferHandle)
pub type BackendTransferFn = fn (voidptr, &BackendTransferReq) i32
pub type BackendLaunchFn = fn (voidptr, &BackendLaunchReq, &voidptr) i32
pub type BackendFencePollFn = fn (voidptr, voidptr, &u32, &i32) i32
pub type BackendFenceDestroyFn = fn (voidptr, voidptr)

// BackendVTable binds an external/FFI compute backend via explicit C-ABI function pointers.
// Lifetime contract: user_data MUST outlive every DeviceContext, DeviceBuffer, and Fence created with it.
pub struct BackendVTable {
pub:
	abi_version      BackendAbiVersion
	user_data        voidptr
	alloc_fn         BackendAllocFn        = unsafe { nil }
	free_fn          BackendFreeFn         = unsafe { nil }
	transfer_fn      BackendTransferFn     = unsafe { nil }
	launch_fn        BackendLaunchFn       = unsafe { nil }
	fence_poll_fn    BackendFencePollFn    = unsafe { nil }
	fence_destroy_fn BackendFenceDestroyFn = unsafe { nil }
}

// validate verifies ABI major compatibility and required non-nil callbacks for desc's capabilities.
pub fn (v BackendVTable) validate(desc DeviceDescriptor) ! {
	desc.validate()!
	if v.abi_version.major != backend_abi_major {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported backend ABI major version')
	}
	if v.alloc_fn == unsafe { nil } || v.free_fn == unsafe { nil }
		|| v.transfer_fn == unsafe { nil } {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'missing required backend alloc/free/transfer callback')
	}
	caps := desc.capabilities()
	if (caps & (cap_matmul | cap_elementwise | cap_reduction)) != 0 && v.launch_fn == unsafe { nil } {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'missing backend launch_fn for compute capabilities')
	}
	if (caps & cap_async_fence) != 0
		&& (v.fence_poll_fn == unsafe { nil } || v.fence_destroy_fn == unsafe { nil }) {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'missing backend fence callbacks for cap_async_fence')
	}
	if v.fence_poll_fn != unsafe { nil } && v.fence_destroy_fn == unsafe { nil } {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'backend fence_poll_fn requires fence_destroy_fn')
	}
}

// direct_op_to_abi maps a validated DirectOp to its stable COMPUTE_OP_* wire code.
pub fn direct_op_to_abi(op DirectOp) !u32 {
	code := match op {
		.add { backend_op_add }
		.scale { backend_op_scale }
		.axpy { backend_op_axpy }
		.matmul { backend_op_matmul }
		.relu { backend_op_relu }
		.sum { backend_op_sum }
		.dot { backend_op_dot }
		.unset { return errors.new_literal(err_invalid_policy, .invalid_input, 'unset direct op') }
	}
	return code
}

// dtype_to_abi maps a validated tensor.DType to its stable COMPUTE_DTYPE_* wire code.
pub fn dtype_to_abi(dt tensor.DType) !u32 {
	code := match dt {
		.f64 { backend_dtype_f64 }
		.f32 { backend_dtype_f32 }
		.i64 { backend_dtype_i64 }
		.i32 { backend_dtype_i32 }
		.i16 { backend_dtype_i16 }
		.i8 { backend_dtype_i8 }
		.u64 { backend_dtype_u64 }
		.u32 { backend_dtype_u32 }
		.u16 { backend_dtype_u16 }
		.u8 { backend_dtype_u8 }
		.boolean { backend_dtype_bool }
		.unset { return errors.new_literal(err_invalid_policy, .invalid_input, 'unset dtype') }
	}
	return code
}

// fp_mode_to_abi maps a validated kernels.FpMode to its stable COMPUTE_FP_MODE_* wire code.
pub fn fp_mode_to_abi(mode kernels.FpMode) !u32 {
	code := match mode {
		.strict { backend_fp_mode_strict }
		.approx { backend_fp_mode_approx }
		.unset { return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode') }
	}
	return code
}

// nan_policy_to_abi maps a validated kernels.NanPolicy to its stable COMPUTE_NAN_POLICY_* wire code.
pub fn nan_policy_to_abi(policy kernels.NanPolicy) !u32 {
	code := match policy {
		.propagate { backend_nan_policy_propagate }
		.reject { backend_nan_policy_reject }
		.unset { return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy') }
	}
	return code
}
