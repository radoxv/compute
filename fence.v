module compute

import base.context as bctx
import base.errors
import sync
import time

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
	polling          bool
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

fn drop_buffer_core_refs(mut cores []&BufferCore) {
	for i := 0; i < cores.len; i++ {
		mut bc := cores[i]
		release_buffer_core(mut bc)
	}
}

fn unpin_buffer_cores_under_fence_lock(mut pinned []&BufferCore) []&BufferCore {
	if pinned.len == 0 {
		return []&BufferCore{}
	}
	mut to_drop := []&BufferCore{cap: pinned.len}
	for i := 0; i < pinned.len; i++ {
		mut bc := pinned[i]
		bc.mtx.lock()
		if bc.active_pins > 0 {
			bc.active_pins--
		}
		bc.mtx.unlock()
		to_drop << bc
	}
	pinned.clear()
	return to_drop
}

fn unpin_buffer_cores(mut cores []&BufferCore) {
	for i := 0; i < cores.len; i++ {
		mut bc := cores[i]
		bc.mtx.lock()
		if bc.active_pins > 0 {
			bc.active_pins--
		}
		bc.mtx.unlock()
		release_buffer_core(mut bc)
	}
}

fn release_fence_core_ptr(fc_ptr voidptr) {
	mut fc := unsafe { &FenceCore(fc_ptr) }
	release_fence_core(mut fc)
}

fn release_fence_core(mut fc &FenceCore) {
	if fc == unsafe { nil } {
		return
	}
	fc.mtx.lock()
	if fc.ref_count > 0 {
		fc.ref_count--
	}
	zero := fc.ref_count == 0
	fc.mtx.unlock()
	if !zero {
		return
	}
	if fc.has_ffi_fence && fc.ffi_fence != unsafe { nil } && fc.ffi_destroy_fn != unsafe { nil } {
		fc.ffi_destroy_fn(fc.ffi_user_data, fc.ffi_fence)
		fc.ffi_fence = unsafe { nil }
	}
	unpin_buffer_cores(mut fc.pinned)
	unsafe { fc.pinned.free() }
	if fc.dev_core != unsafe { nil } {
		release_device_core(mut fc.dev_core)
	}
	unsafe {
		free(voidptr(fc.mtx))
		free(voidptr(fc))
	}
}

// is_valid reports whether f references a live Fence handle.
pub fn (f &Fence) is_valid() bool {
	return f.core != unsafe { nil }
}

// state returns the current FenceState (.unset when uninitialized/destroyed).
pub fn (f &Fence) state() FenceState {
	if f.core == unsafe { nil } {
		return .unset
	}
	f.core.mtx.lock()
	st := f.core.state
	f.core.mtx.unlock()
	return st
}

// is_signaled reports whether f has completed successfully.
pub fn (f &Fence) is_signaled() bool {
	return f.state() == .signaled
}

// is_failed reports whether f completed in the .failed state.
pub fn (f &Fence) is_failed() bool {
	return f.state() == .failed
}

// error_code returns the backend failure status code (0 when not failed).
pub fn (f &Fence) error_code() i32 {
	if f.core == unsafe { nil } {
		return 0
	}
	f.core.mtx.lock()
	code := f.core.err_code
	f.core.mtx.unlock()
	return code
}

// pinned_count returns the number of DeviceBuffers currently pinned by f.
pub fn (f &Fence) pinned_count() int {
	if f.core == unsafe { nil } {
		return 0
	}
	f.core.mtx.lock()
	cnt := f.core.pinned.len
	f.core.mtx.unlock()
	return cnt
}

fn pin_buffer_core(fc_ptr &FenceCore, bc_ptr &BufferCore) ! {
	mut fc := unsafe { fc_ptr }
	mut bc := unsafe { bc_ptr }
	fc.mtx.lock()
	if fc.state != .pending {
		fc.mtx.unlock()
		return errors.new_literal(err_fence_closed, .closed, 'cannot pin buffer to non-pending fence')
	}
	for p in fc.pinned {
		if voidptr(p) == voidptr(bc) {
			fc.mtx.unlock()
			return errors.new_literal(err_conflict, .conflict, 'buffer already pinned to fence')
		}
	}
	if fc.pinned.len >= fc.max_pins {
		fc.mtx.unlock()
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fence pin capacity exceeded')
	}
	bc.mtx.lock()
	bc.active_pins++
	bc.ref_count++
	bc.mtx.unlock()
	fc.pinned << bc
	fc.mtx.unlock()
}

// pin_buffer pins buf until f completes; fails closed on invalid, non-pending, duplicate, or full fence.
pub fn (mut f Fence) pin_buffer(mut buf DeviceBuffer) ! {
	if f.core == unsafe { nil } || buf.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized fence or buffer')
	}
	pin_buffer_core(f.core, buf.core)!
}

// poll checks external backend fence completion without blocking and unpins buffers on completion.
pub fn (mut f Fence) poll() ! {
	if f.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized fence')
	}
	mut poll_fn := BackendFencePollFn(unsafe { nil })
	mut ud := voidptr(unsafe { nil })
	mut fh := voidptr(unsafe { nil })
	for {
		f.core.mtx.lock()
		if f.core.state != .pending || !f.core.has_ffi_fence {
			f.core.mtx.unlock()
			return
		}
		if f.core.polling {
			f.core.mtx.unlock()
			time.sleep(time.Duration(1000))
			continue
		}
		f.core.polling = true
		poll_fn = f.core.ffi_poll_fn
		ud = f.core.ffi_user_data
		fh = f.core.ffi_fence
		f.core.mtx.unlock()
		break
	}

	if poll_fn == unsafe { nil } || fh == unsafe { nil } {
		f.core.mtx.lock()
		f.core.polling = false
		f.core.mtx.unlock()
		return errors.new_literal(err_provider_failed, .unavailable, 'missing backend fence_poll_fn')
	}
	mut raw_state := u32(0)
	mut raw_err := i32(0)
	rc := poll_fn(ud, fh, &raw_state, &raw_err)
	if rc != 0 {
		f.core.mtx.lock()
		f.core.polling = false
		f.core.mtx.unlock()
		return errors.new_literal(err_provider_failed, .unavailable, 'backend fence_poll_fn failed')
	}
	if raw_state == backend_fence_pending {
		f.core.mtx.lock()
		f.core.polling = false
		f.core.mtx.unlock()
		return
	}
	if raw_state != backend_fence_signaled && raw_state != backend_fence_failed {
		f.core.mtx.lock()
		f.core.polling = false
		f.core.mtx.unlock()
		return errors.new_literal(err_provider_failed, .unavailable, 'invalid backend fence state')
	}
	f.core.mtx.lock()
	f.core.polling = false
	mut to_drop := []&BufferCore{}
	if f.core.state == .pending {
		to_drop = unpin_buffer_cores_under_fence_lock(mut f.core.pinned)
		if raw_state == backend_fence_signaled {
			f.core.state = .signaled
			f.core.err_code = 0
		} else {
			f.core.state = .failed
			f.core.err_code = if raw_err != 0 { raw_err } else { i32(-1) }
		}
	}
	f.core.mtx.unlock()
	drop_buffer_core_refs(mut to_drop)
	unsafe { to_drop.free() }
}

// wait blocks cooperatively until f completes or ctx is canceled / deadline expires.
// Pins remain active if wait fails with err_canceled (67013) or err_timeout (67014).
// Rejects uninitialized ctx (err_uninitialized), canceled ctx (err_canceled), expired deadline
// (err_timeout), and failed fence (err_fence_failed).
pub fn (mut f Fence) wait(ctx &bctx.Context) ! {
	if f.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized fence')
	}
	ctx.check() or { return translate_bctx_error(err) }
	for {
		f.poll()!
		f.core.mtx.lock()
		st := f.core.state
		wp := f.core.wait_policy
		iv := f.core.poll_interval_ns
		f.core.mtx.unlock()
		if st == .signaled {
			return
		}
		if st == .failed {
			return errors.new_literal(err_fence_failed, .unavailable, 'fence completed in failed state')
		}
		ctx.check() or { return translate_bctx_error(err) }
		if wp == .yield_only {
			time.sleep(time.Duration(1000))
		} else {
			mut sleep_d := i64(iv)
			if rem := ctx.remaining() {
				if i64(rem) < sleep_d {
					sleep_d = i64(rem)
				}
			}
			if sleep_d > 0 {
				time.sleep(time.Duration(sleep_d))
			}
		}
	}
}

// signal transitions a pending host-managed fence to .signaled and atomically unpins all pinned buffers.
// Fails closed with err_invalid_policy on FFI backend-owned fences and err_fence_closed if already complete.
pub fn (mut f Fence) signal() ! {
	if f.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized fence')
	}
	f.core.mtx.lock()
	if f.core.has_ffi_fence {
		f.core.mtx.unlock()
		return errors.new_literal(err_invalid_policy, .invalid_input, 'cannot manually signal FFI backend-owned fence')
	}
	if f.core.state != .pending {
		f.core.mtx.unlock()
		return errors.new_literal(err_fence_closed, .closed, 'fence is already terminal')
	}
	mut to_drop := unpin_buffer_cores_under_fence_lock(mut f.core.pinned)
	f.core.state = .signaled
	f.core.err_code = 0
	f.core.mtx.unlock()
	drop_buffer_core_refs(mut to_drop)
	unsafe { to_drop.free() }
}

// fail transitions a pending host-managed fence to .failed with non-zero code and atomically unpins buffers.
// Fails closed with err_invalid_policy on FFI backend-owned fences or code == 0, and err_fence_closed if complete.
pub fn (mut f Fence) fail(code i32) ! {
	if f.core == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized fence')
	}
	if code == 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'fence fail code must be non-zero')
	}
	f.core.mtx.lock()
	if f.core.has_ffi_fence {
		f.core.mtx.unlock()
		return errors.new_literal(err_invalid_policy, .invalid_input, 'cannot manually fail FFI backend-owned fence')
	}
	if f.core.state != .pending {
		f.core.mtx.unlock()
		return errors.new_literal(err_fence_closed, .closed, 'fence is already terminal')
	}
	mut to_drop := unpin_buffer_cores_under_fence_lock(mut f.core.pinned)
	f.core.state = .failed
	f.core.err_code = code
	f.core.mtx.unlock()
	drop_buffer_core_refs(mut to_drop)
	unsafe { to_drop.free() }
}

// destroy releases this Fence handle idempotently under -gc none.
// For FFI-owned pending fences, calls fence_destroy_fn to synchronously quiesce backend work FIRST,
// and ONLY AFTER quiescence unpins pinned buffers and drops their references (preventing UAF).
pub fn (mut f Fence) destroy() {
	if f.core == unsafe { nil } {
		return
	}
	mut fc := f.core
	f.core = unsafe { nil }
	release_fence_core(mut fc)
}
