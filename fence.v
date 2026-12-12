module compute

import base.context as bctx
import sync

struct FenceCore {
mut:
	mtx              &sync.Mutex = unsafe { nil }
	dev_core         &DeviceCore = unsafe { nil }
	state            FenceState
	err_code         i32
	ref_count        u64
	max_pins         int
	pinned           []&BufferCore
	wait_policy      WaitPolicy
	poll_interval_ns u64
	has_ffi_fence    bool
	ffi_fence        voidptr
	ffi_poll_fn      BackendFencePollFn    = unsafe { nil }
	ffi_destroy_fn   BackendFenceDestroyFn = unsafe { nil }
	ffi_user_data    voidptr
}

// Fence tracks completion synchronization and pins DeviceBuffers until completion.
// Zero value Fence{} is invalid (is_valid() == false) and fails closed.
// Single owner per handle; call destroy() idempotently under -gc none.
pub struct Fence {
mut:
	core &FenceCore = unsafe { nil }
}

// is_valid reports whether f references a live Fence handle.
pub fn (f &Fence) is_valid() bool {
	return f.core != unsafe { nil }
}

// state returns the current FenceState (.unset when uninitialized/destroyed).
pub fn (f &Fence) state() FenceState {
	return .unset
}

// is_signaled reports whether f has completed successfully.
pub fn (f &Fence) is_signaled() bool {
	return false
}

// is_failed reports whether f completed in the .failed state.
pub fn (f &Fence) is_failed() bool {
	return false
}

// error_code returns the backend failure status code (0 when not failed).
pub fn (f &Fence) error_code() i32 {
	return 0
}

// pinned_count returns the number of DeviceBuffers currently pinned by f.
pub fn (f &Fence) pinned_count() int {
	return 0
}

// pin_buffer pins buf until f completes; fails closed on invalid, non-pending, duplicate, or full fence.
pub fn (mut f Fence) pin_buffer(mut buf DeviceBuffer) ! {
	return unimplemented_err()
}

// poll checks external backend fence completion without blocking and unpins buffers on completion.
pub fn (mut f Fence) poll() ! {
	return unimplemented_err()
}

// wait blocks cooperatively until f completes or ctx is canceled / deadline expires.
// Pins remain active if wait fails with err_canceled (67013) or err_timeout (67014).
// Rejects uninitialized ctx (err_uninitialized), canceled ctx (err_canceled), expired deadline
// (err_timeout), and failed fence (err_fence_failed).
pub fn (mut f Fence) wait(ctx &bctx.Context) ! {
	return unimplemented_err()
}

// signal transitions a pending host-managed fence to .signaled and atomically unpins all pinned buffers.
// Fails closed with err_invalid_policy on FFI backend-owned fences and err_fence_closed if already complete.
pub fn (mut f Fence) signal() ! {
	return unimplemented_err()
}

// fail transitions a pending host-managed fence to .failed with non-zero code and atomically unpins buffers.
// Fails closed with err_invalid_policy on FFI backend-owned fences or code == 0, and err_fence_closed if complete.
pub fn (mut f Fence) fail(code i32) ! {
	return unimplemented_err()
}

// destroy releases this Fence handle idempotently under -gc none.
// For FFI-owned pending fences, calls fence_destroy_fn to synchronously quiesce backend work FIRST,
// and ONLY AFTER quiescence unpins pinned buffers and drops their references (preventing UAF).
pub fn (mut f Fence) destroy() {
	f = Fence{}
}
