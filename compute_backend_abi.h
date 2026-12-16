/*
 * compute_backend_abi.h — Versioned C99 ABI contract for radoxv/compute external providers.
 *
 * Verified on 64-bit little-endian targets (Linux x86-64, Windows x64).
 * 32-bit C-ABI targets are unsupported in v0.1.0.
 *
 * Lifetime rules:
 *   - BackendLaunchReq.inputs, .outputs, and each DLTensor.shape / .strides are valid
 *     ONLY during the launch_fn invocation. Asynchronous backends MUST copy needed
 *     shape/stride metadata before returning from launch_fn.
 *   - Returning 0 with *out_fence == NULL from launch_fn signals synchronous completion.
 *   - Returning 0 with *out_fence != NULL keeps all input/output buffers pinned until
 *     fence_poll_fn reports COMPUTE_FENCE_SIGNALED/FAILED or fence_destroy_fn quiesces.
 *   - Backends without cap_async_fence (or with fence_destroy_fn == NULL) MUST set
 *     *out_fence = NULL on every launch_fn return.
 *   - fence_destroy_fn MUST synchronously quiesce any pending work before returning,
 *     guaranteeing the backend no longer accesses any pinned buffer memory.
 *   - free_fn and fence_destroy_fn are infallible teardown consumers invoked at most once;
 *     free_fn is never invoked for a handle with raw == NULL.
 *   - H2D and D2D transfer_fn implementations (and launch_fn on non-zero return) MUST leave
 *     destination buffers unmodified on error to preserve error atomicity.
 */
#ifndef RADOXV_COMPUTE_BACKEND_ABI_H
#define RADOXV_COMPUTE_BACKEND_ABI_H

#include <stdint.h>
#include <stddef.h>

#define COMPUTE_BACKEND_ABI_MAJOR 1u
#define COMPUTE_BACKEND_ABI_MINOR 0u

/* Fence poll states */
#define COMPUTE_FENCE_PENDING  1u
#define COMPUTE_FENCE_SIGNALED 2u
#define COMPUTE_FENCE_FAILED   3u

/* Transfer directions */
#define COMPUTE_TRANSFER_H2D 1u
#define COMPUTE_TRANSFER_D2H 2u
#define COMPUTE_TRANSFER_D2D 3u

/* Stable DirectOp wire codes */
#define COMPUTE_OP_ADD    1u
#define COMPUTE_OP_SCALE  2u
#define COMPUTE_OP_AXPY   3u
#define COMPUTE_OP_MATMUL 4u
#define COMPUTE_OP_RELU   5u
#define COMPUTE_OP_SUM    6u
#define COMPUTE_OP_DOT    7u

/* Stable DType wire codes */
#define COMPUTE_DTYPE_F64  1u
#define COMPUTE_DTYPE_F32  2u
#define COMPUTE_DTYPE_I64  3u
#define COMPUTE_DTYPE_I32  4u
#define COMPUTE_DTYPE_I16  5u
#define COMPUTE_DTYPE_I8   6u
#define COMPUTE_DTYPE_U64  7u
#define COMPUTE_DTYPE_U32  8u
#define COMPUTE_DTYPE_U16  9u
#define COMPUTE_DTYPE_U8   10u
#define COMPUTE_DTYPE_BOOL 11u

/* Stable FpMode wire codes */
#define COMPUTE_FP_MODE_STRICT 1u
#define COMPUTE_FP_MODE_APPROX 2u

/* Stable NanPolicy wire codes */
#define COMPUTE_NAN_POLICY_PROPAGATE 1u
#define COMPUTE_NAN_POLICY_REJECT    2u

typedef struct compute_abi_version_t {
	uint32_t major;
	uint32_t minor;
} compute_abi_version_t;

typedef struct compute_buffer_handle_t {
	void*    raw;
	uint64_t size_bytes;
	uint64_t align_bytes;
	int32_t  device_type; /* DLPack DLDeviceType code */
	int32_t  device_id;
} compute_buffer_handle_t;

typedef struct compute_transfer_req_t {
	void*    src;
	void*    dst;
	uint64_t size_bytes;
	uint32_t direction; /* COMPUTE_TRANSFER_* */
	uint32_t flags;     /* reserved: must be 0 in ABI 1.0 */
} compute_transfer_req_t;

/* DLPack v1.0 DLTensor (48 bytes on 64-bit). Guarded by DLPACK_DLPACK_H_ for drop-in compatibility. */
#ifndef DLPACK_DLPACK_H_
typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
typedef struct {
	void*      data;
	DLDevice   device;
	int32_t    ndim;
	DLDataType dtype;
	int64_t*   shape;
	int64_t*   strides;
	uint64_t   byte_offset;
} DLTensor;
#endif

typedef struct compute_launch_req_t {
	uint32_t  op_code;     /* COMPUTE_OP_* */
	uint32_t  dtype_code;  /* COMPUTE_DTYPE_* */
	uint32_t  fp_mode;     /* COMPUTE_FP_MODE_* */
	uint32_t  nan_policy;  /* COMPUTE_NAN_POLICY_* */
	uint32_t  num_inputs;
	uint32_t  num_outputs;
	DLTensor* inputs;      /* borrowed for duration of launch_fn */
	DLTensor* outputs;     /* borrowed for duration of launch_fn */
	double    scalar_f64;
	uint64_t  flags;       /* reserved: must be 0 in ABI 1.0 */
} compute_launch_req_t;

typedef int32_t (*compute_alloc_fn)(void* user_data, uint64_t size_bytes, uint64_t align_bytes, compute_buffer_handle_t* out_handle);
typedef void    (*compute_free_fn)(void* user_data, compute_buffer_handle_t handle);
typedef int32_t (*compute_transfer_fn)(void* user_data, const compute_transfer_req_t* req);
typedef int32_t (*compute_launch_fn)(void* user_data, const compute_launch_req_t* req, void** out_fence);
typedef int32_t (*compute_fence_poll_fn)(void* user_data, void* fence_handle, uint32_t* out_state, int32_t* out_err_code);
typedef void    (*compute_fence_destroy_fn)(void* user_data, void* fence_handle);

#endif /* RADOXV_COMPUTE_BACKEND_ABI_H */
