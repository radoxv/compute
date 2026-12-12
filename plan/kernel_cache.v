module plan

import kernels
import tensor

// KernelSignature is the canonical content-addressed key for KernelCache.
// Explicitly includes every specialization input: op, dtype, order, fp_mode, nan_policy, fusion,
// device_kind, device_id, backend, isa_mask, rank, is_broadcast, and simd_compiled.
// Zero value fails closed on validate(). Pure stack value.
pub struct KernelSignature {
pub:
	op            OpKind
	dtype         tensor.DType
	order         tensor.MemoryOrder
	fp_mode       kernels.FpMode
	nan_policy    kernels.NanPolicy
	fusion        FusionPolicy
	device_kind   tensor.DeviceType
	device_id     i32
	backend       kernels.KernelBackend
	isa_mask      u64
	rank          int
	is_broadcast  bool
	simd_compiled bool
}

// validate checks that all fields of s are explicitly set and within valid domain bounds.
pub fn (s KernelSignature) validate() ! {
	return plan_unimplemented_err()
}

// equals reports exact structural equality across every field of s and other.
pub fn (s KernelSignature) equals(other KernelSignature) bool {
	return s.op == other.op && s.dtype == other.dtype && s.order == other.order
		&& s.fp_mode == other.fp_mode && s.nan_policy == other.nan_policy
		&& s.fusion == other.fusion && s.device_kind == other.device_kind
		&& s.device_id == other.device_id && s.backend == other.backend
		&& s.isa_mask == other.isa_mask && s.rank == other.rank
		&& s.is_broadcast == other.is_broadcast && s.simd_compiled == other.simd_compiled
}

// content_hash computes a deterministic canonical 64-bit digest over all fields of s
// combining 64-bit FNV-1a mixing and kernels.bits.crc32c.
pub fn (s KernelSignature) content_hash() !u64 {
	return plan_unimplemented_err()
}

// KernelEntry holds cached kernel metadata bound to one KernelSignature (no JIT code generation in v0.1.0).
pub struct KernelEntry {
pub:
	signature    KernelSignature
	content_hash u64
	backend      kernels.KernelBackend
	compiled_tag u64
	use_count    u64
}

// CacheStats reports descriptive hit/miss/eviction counters for a KernelCache.
pub struct CacheStats {
pub:
	entries   int
	capacity  int
	hits      u64
	misses    u64
	evictions u64
}

// KernelCacheConfig configures bounded KernelCache capacity and eviction policy.
// Zero value fails closed on validate().
pub struct KernelCacheConfig {
pub:
	max_entries int
	eviction    CacheEvictionPolicy
}

// validate checks max_entries > 0 and eviction != .unset.
pub fn (c KernelCacheConfig) validate() ! {
	return plan_unimplemented_err()
}

struct CacheSlot {
mut:
	occupied bool
	entry    KernelEntry
	last_use u64
}

// KernelCache is a bounded content-addressed kernel cache keyed by full KernelSignature.
// Single owner; call destroy() idempotently under -gc none. Zero value fails closed.
pub struct KernelCache {
	max_entries int
	eviction    CacheEvictionPolicy
	initialized bool
mut:
	slots     []CacheSlot
	count     int
	tick      u64
	hits      u64
	misses    u64
	evictions u64
	next_tag  u64
}

// new_kernel_cache creates a bounded KernelCache with explicit eviction policy.
pub fn new_kernel_cache(cfg KernelCacheConfig) !KernelCache {
	return plan_unimplemented_err()
}

// is_valid reports whether c is initialized.
pub fn (c &KernelCache) is_valid() bool {
	return c.initialized
}

// len returns the current number of cached entries.
pub fn (c &KernelCache) len() int {
	return c.count
}

// cap returns the maximum capacity of c.
pub fn (c &KernelCache) cap() int {
	return c.max_entries
}

// stats returns descriptive hit/miss/eviction counters.
pub fn (c &KernelCache) stats() CacheStats {
	return CacheStats{
		entries:   c.count
		capacity:  c.max_entries
		hits:      c.hits
		misses:    c.misses
		evictions: c.evictions
	}
}

// get looks up sig by exact structural signature match, returning none on miss (updating stats/LRU on hit).
pub fn (mut c KernelCache) get(sig KernelSignature) ?KernelEntry {
	return none
}

// put inserts or updates a validated KernelSignature metadata entry in c.
// Rejects invalid signature or mismatched entry.content_hash/entry.backend with err_invalid_key.
// Under .reject_full fails closed with err_limit_exceeded without mutating c.
pub fn (mut c KernelCache) put(entry KernelEntry) ! {
	return plan_unimplemented_err()
}

// get_or_insert returns the cached metadata entry for sig or inserts a new deterministic metadata entry.
// Note: caches kernel metadata descriptors only (no JIT machine-code compilation in v0.1.0).
pub fn (mut c KernelCache) get_or_insert(sig KernelSignature) !KernelEntry {
	return plan_unimplemented_err()
}

// invalidate removes sig from c if present and reports whether an entry was removed.
pub fn (mut c KernelCache) invalidate(sig KernelSignature) bool {
	return false
}

// clear removes all cached entries while keeping capacity intact.
pub fn (mut c KernelCache) clear() {
	for i := 0; i < c.slots.len; i++ {
		c.slots[i] = CacheSlot{}
	}
	c.count = 0
}

// destroy releases cache slot storage idempotently under -gc none.
pub fn (mut c KernelCache) destroy() {
	if c.slots.cap > 0 {
		unsafe { c.slots.free() }
	}
	c = KernelCache{}
}
