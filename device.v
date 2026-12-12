module compute

import kernels.cpu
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
	return unimplemented_err()
}

// host_cpu_descriptor probes real host CPU ISA, topology, and cache geometry via kernels.cpu.
// Zero heap allocations; never fabricates non-CPU devices or throughput measurements.
pub fn host_cpu_descriptor() DeviceDescriptor {
	return DeviceDescriptor{}
}

// devices discovers real compute devices currently accessible on this host (host CPU only in v0.1.0).
// Caller owns the returned slice and must free it under -gc none.
pub fn devices() []DeviceDescriptor {
	return []DeviceDescriptor{}
}

// devices_into writes discovered host devices into dst without allocating and returns the count written.
pub fn devices_into(mut dst []DeviceDescriptor) !int {
	return unimplemented_err()
}

// new_device_descriptor constructs a validated descriptor for an external/FFI or synthetic device.
// Always marks is_host_verified() == false; unified memory is controlled solely via cap_unified_memory
// in capabilities. Fails closed on invalid device, unknown capabilities, zero max_buffer_bytes, or bad alignment.
pub fn new_device_descriptor(dev tensor.Device, capabilities u64, isa_mask u64, max_buffer_bytes u64, min_alignment u64) !DeviceDescriptor {
	return unimplemented_err()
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
	return unimplemented_err()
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
	return unimplemented_err()
}

// find looks up a registered descriptor by tensor.Device, returning none when absent.
pub fn (r &DeviceRegistry) find(dev tensor.Device) ?DeviceDescriptor {
	return none
}

// at returns the registered descriptor at index, failing with err_out_of_bounds when invalid.
pub fn (r &DeviceRegistry) at(index int) !DeviceDescriptor {
	return unimplemented_err()
}

// destroy releases owned registry storage idempotently under -gc none.
pub fn (mut r DeviceRegistry) destroy() {
	if r.entries.cap > 0 {
		unsafe { r.entries.free() }
	}
	r = DeviceRegistry{}
}
