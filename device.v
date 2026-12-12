module compute

import base.errors
import kernels.cpu
import memory
import tensor

// DeviceDescriptor describes verified or explicitly registered capabilities of one compute device.
// Private fields enforce constructor invariants: external callers cannot forge valid or host_verified
// descriptors via struct literals. Zero value DeviceDescriptor{} is invalid (is_valid() == false).
// Unified memory is represented solely by cap_unified_memory in capabilities(). Pure stack value.
pub struct DeviceDescriptor {
	dev           tensor.Device
	caps          u64
	isa           u64
	arch_val      cpu.Arch
	simd          bool
	topo          cpu.Topology
	cache_val     cpu.CacheInfo
	max_buf_bytes u64
	min_align     u64
	host_ver      bool
	valid         bool
}

// is_valid reports whether d holds a validated descriptor.
pub fn (d DeviceDescriptor) is_valid() bool {
	return d.valid && d.dev.is_valid()
}

// device returns the tensor.Device identity of d (invalid Device{} if uninitialized).
pub fn (d DeviceDescriptor) device() tensor.Device {
	return d.dev
}

// capabilities returns the validated capability bitmask of d.
pub fn (d DeviceDescriptor) capabilities() u64 {
	return d.caps
}

// isa_mask returns the verified or declared ISA feature bitmask of d.
pub fn (d DeviceDescriptor) isa_mask() u64 {
	return d.isa
}

// arch returns the CPU architecture family (cpu.Arch.unknown for non-CPU descriptors).
pub fn (d DeviceDescriptor) arch() cpu.Arch {
	return d.arch_val
}

// simd_compiled reports whether native SIMD kernels are compiled in for this descriptor.
pub fn (d DeviceDescriptor) simd_compiled() bool {
	return d.simd
}

// topology returns the probed host CPU topology (zeroed for non-CPU descriptors).
pub fn (d DeviceDescriptor) topology() cpu.Topology {
	return d.topo
}

// cache_info returns the probed host CPU cache geometry (zeroed for non-CPU descriptors).
pub fn (d DeviceDescriptor) cache_info() cpu.CacheInfo {
	return d.cache_val
}

// max_buffer_bytes returns the maximum single-buffer byte ceiling advertised by d.
pub fn (d DeviceDescriptor) max_buffer_bytes() u64 {
	return d.max_buf_bytes
}

// min_alignment returns the minimum power-of-two buffer alignment advertised by d.
pub fn (d DeviceDescriptor) min_alignment() u64 {
	return d.min_align
}

// is_unified_memory reports whether d advertises cap_unified_memory (single source of truth).
pub fn (d DeviceDescriptor) is_unified_memory() bool {
	return d.is_valid() && (d.caps & cap_unified_memory) != 0
}

// is_host_verified reports whether d came from live host probing (true) vs explicit registration (false).
pub fn (d DeviceDescriptor) is_host_verified() bool {
	return d.valid && d.host_ver
}

// supports reports whether d advertises every known capability bit in mask.
pub fn (d DeviceDescriptor) supports(mask u64) bool {
	return d.is_valid() && (mask & ~known_capability_mask) == 0 && (d.caps & mask) == mask
}

// validate verifies that d is initialized, uses only known capability bits, and has valid bounds.
pub fn (d DeviceDescriptor) validate() ! {
	if !d.valid || !d.dev.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device descriptor')
	}
	if (d.caps & ~known_capability_mask) != 0 || d.caps == 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid capability mask')
	}
	if d.max_buf_bytes == 0 {
		return errors.new_literal(err_invalid_size, .invalid_input, 'max_buffer_bytes must be positive')
	}
	if !memory.is_power_of_two(d.min_align) || d.min_align < 8
		|| d.min_align > max_transfer_alignment {
		return errors.new_literal(err_invalid_size, .invalid_input, 'invalid min_alignment')
	}
}

// host_cpu_descriptor probes real host CPU ISA, topology, and cache geometry via kernels.cpu.
// Zero heap allocations; never fabricates non-CPU devices or throughput measurements.
pub fn host_cpu_descriptor() DeviceDescriptor {
	feats := cpu.features()
	topo := cpu.topology()
	cache := cpu.cache_info()
	simd := cpu.simd_compiled()
	mut caps := cap_f64 | cap_f32 | cap_i64 | cap_i32 | cap_i8 | cap_matmul | cap_elementwise | cap_reduction | cap_dlpack_interop | cap_unified_memory
	if feats.has(.fma) {
		caps |= cap_fma
	}
	mut align := u64(64)
	if cache.line_size_probed && cache.line_size_bytes >= 8 {
		ls := u64(cache.line_size_bytes)
		if memory.is_power_of_two(ls) && ls <= max_transfer_alignment {
			align = ls
		}
	}
	return DeviceDescriptor{
		dev:           tensor.cpu_device()
		caps:          caps
		isa:           feats.bits()
		arch_val:      feats.arch()
		simd:          simd
		topo:          topo
		cache_val:     cache
		max_buf_bytes: u64(max_int)
		min_align:     align
		host_ver:      true
		valid:         true
	}
}

// devices discovers real compute devices currently accessible on this host (host CPU only in v0.1.0).
// Caller owns the returned slice and must free it under -gc none.
pub fn devices() []DeviceDescriptor {
	mut out := []DeviceDescriptor{cap: 1}
	out << host_cpu_descriptor()
	return out
}

// devices_into writes discovered host devices into dst without allocating and returns the count written.
pub fn devices_into(mut dst []DeviceDescriptor) !int {
	if dst.len < 1 {
		return errors.new_literal(err_invalid_size, .invalid_input, 'destination slice too small for host device')
	}
	dst[0] = host_cpu_descriptor()
	return 1
}

// new_device_descriptor constructs a validated descriptor for an external/FFI or synthetic device.
// Always marks is_host_verified() == false; unified memory is controlled solely via cap_unified_memory
// in capabilities. Fails closed on invalid device, unknown capabilities, zero max_buffer_bytes, or bad alignment.
pub fn new_device_descriptor(dev tensor.Device, capabilities u64, isa_mask u64, max_buffer_bytes u64, min_alignment u64) !DeviceDescriptor {
	if !dev.is_valid() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'invalid device')
	}
	if (capabilities & ~known_capability_mask) != 0 || capabilities == 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid capability mask')
	}
	if max_buffer_bytes == 0 {
		return errors.new_literal(err_invalid_size, .invalid_input, 'max_buffer_bytes must be positive')
	}
	if !memory.is_power_of_two(min_alignment) || min_alignment < 8
		|| min_alignment > max_transfer_alignment {
		return errors.new_literal(err_invalid_size, .invalid_input, 'invalid min_alignment')
	}
	return DeviceDescriptor{
		dev:           dev
		caps:          capabilities
		isa:           isa_mask
		arch_val:      .unknown
		simd:          false
		topo:          cpu.Topology{}
		cache_val:     cpu.CacheInfo{}
		max_buf_bytes: max_buffer_bytes
		min_align:     min_alignment
		host_ver:      false
		valid:         true
	}
}

// DeviceRegistry stores up to max_entries validated unique DeviceDescriptors.
// Single owner; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct DeviceRegistry {
	max_entries int
	initialized bool
mut:
	entries []DeviceDescriptor
}

// new_device_registry constructs a bounded DeviceRegistry (1 <= max_entries <= max_devices).
pub fn new_device_registry(max_entries int) !DeviceRegistry {
	if max_entries < 1 || max_entries > max_devices {
		return errors.new_literal(err_invalid_size, .invalid_input, 'max_entries out of range')
	}
	return DeviceRegistry{
		max_entries: max_entries
		initialized: true
		entries:     []DeviceDescriptor{cap: max_entries}
	}
}

// is_valid reports whether r is initialized.
pub fn (r &DeviceRegistry) is_valid() bool {
	return r.initialized
}

// len returns the number of registered devices.
pub fn (r &DeviceRegistry) len() int {
	return r.entries.len
}

// cap returns the maximum capacity of r.
pub fn (r &DeviceRegistry) cap() int {
	return r.max_entries
}

// register inserts desc if valid, non-duplicate, and capacity permits; state unchanged on error.
pub fn (mut r DeviceRegistry) register(desc DeviceDescriptor) ! {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device registry')
	}
	desc.validate()!
	for e in r.entries {
		if e.dev.equals(desc.dev) {
			return errors.new_literal(err_conflict, .conflict, 'duplicate device registration')
		}
	}
	if r.entries.len >= r.max_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'device registry capacity exceeded')
	}
	r.entries << desc
}

// find looks up a registered descriptor by tensor.Device, returning none when absent.
pub fn (r &DeviceRegistry) find(dev tensor.Device) ?DeviceDescriptor {
	if !r.initialized || !dev.is_valid() {
		return none
	}
	for e in r.entries {
		if e.dev.equals(dev) {
			return e
		}
	}
	return none
}

// at returns the registered descriptor at index, failing with err_out_of_bounds when invalid.
pub fn (r &DeviceRegistry) at(index int) !DeviceDescriptor {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized device registry')
	}
	if index < 0 || index >= r.entries.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'device index out of bounds')
	}
	return r.entries[index]
}

// destroy releases owned registry storage idempotently under -gc none.
pub fn (mut r DeviceRegistry) destroy() {
	if r.entries.cap > 0 {
		unsafe { r.entries.free() }
	}
	r = DeviceRegistry{}
}
