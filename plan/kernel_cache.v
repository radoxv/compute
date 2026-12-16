module plan

import base.errors
import kernels
import kernels.bits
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
	if s.op == .unset || s.dtype == .unset || s.order == .unset || s.fp_mode == .unset
		|| s.nan_policy == .unset || s.fusion == .unset {
		return errors.new_literal(err_invalid_key, .invalid_input, 'unset policy or op in kernel signature')
	}
	dev := tensor.Device{
		kind: s.device_kind
		id:   s.device_id
	}
	if !dev.is_valid() {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid device in kernel signature')
	}
	if s.rank < 0 || s.rank > tensor.max_rank {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid rank in kernel signature')
	}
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

fn pack_u32_le(mut buf []u8, off int, v u32) {
	buf[off] = u8(v)
	buf[off + 1] = u8(v >> 8)
	buf[off + 2] = u8(v >> 16)
	buf[off + 3] = u8(v >> 24)
}

fn pack_u64_le(mut buf []u8, off int, v u64) {
	buf[off] = u8(v)
	buf[off + 1] = u8(v >> 8)
	buf[off + 2] = u8(v >> 16)
	buf[off + 3] = u8(v >> 24)
	buf[off + 4] = u8(v >> 32)
	buf[off + 5] = u8(v >> 40)
	buf[off + 6] = u8(v >> 48)
	buf[off + 7] = u8(v >> 56)
}

// content_hash computes a deterministic canonical 64-bit digest over all fields of s
// combining 64-bit FNV-1a mixing and kernels.bits.crc32c.
pub fn (s KernelSignature) content_hash() !u64 {
	s.validate()!
	mut buf := []u8{len: 50, cap: 50}
	defer {
		unsafe { buf.free() }
	}
	pack_u32_le(mut buf, 0, u32(s.op))
	pack_u32_le(mut buf, 4, u32(s.dtype))
	pack_u32_le(mut buf, 8, u32(s.order))
	pack_u32_le(mut buf, 12, u32(s.fp_mode))
	pack_u32_le(mut buf, 16, u32(s.nan_policy))
	pack_u32_le(mut buf, 20, u32(s.fusion))
	pack_u32_le(mut buf, 24, u32(s.device_kind))
	pack_u32_le(mut buf, 28, u32(s.device_id))
	pack_u32_le(mut buf, 32, u32(s.backend))
	pack_u32_le(mut buf, 36, u32(s.rank))
	pack_u64_le(mut buf, 40, s.isa_mask)
	buf[48] = if s.is_broadcast { u8(1) } else { u8(0) }
	buf[49] = if s.simd_compiled { u8(1) } else { u8(0) }
	mut fnv := u64(0xcbf29ce484222325)
	prime := u64(0x100000001b3)
	for i := 0; i < 50; i++ {
		fnv ^= u64(buf[i])
		fnv *= prime
	}
	crc := bits.crc32c(buf)
	return fnv ^ (u64(crc) << 32) ^ u64(crc)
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
	if c.max_entries <= 0 || c.eviction == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid kernel cache config')
	}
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
	cfg.validate()!
	return KernelCache{
		max_entries: cfg.max_entries
		eviction:    cfg.eviction
		initialized: true
		slots:       []CacheSlot{len: cfg.max_entries, cap: cfg.max_entries}
		count:       0
		tick:        0
		hits:        0
		misses:      0
		evictions:   0
		next_tag:    1
	}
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
	if !c.initialized {
		return none
	}
	sig.validate() or {
		errors.destroy_error(err)
		return none
	}
	for i := 0; i < c.slots.len; i++ {
		if c.slots[i].occupied && c.slots[i].entry.signature.equals(sig) {
			c.hits++
			c.tick++
			c.slots[i].last_use = c.tick
			cur_use := c.slots[i].entry.use_count
			next_use := if cur_use == max_u64 { max_u64 } else { cur_use + 1 }
			c.slots[i].entry = KernelEntry{
				signature:    c.slots[i].entry.signature
				content_hash: c.slots[i].entry.content_hash
				backend:      c.slots[i].entry.backend
				compiled_tag: c.slots[i].entry.compiled_tag
				use_count:    next_use
			}
			return c.slots[i].entry
		}
	}
	c.misses++
	return none
}

// put inserts or updates a validated KernelSignature metadata entry in c.
// Rejects invalid signature or mismatched entry.content_hash/entry.backend with err_invalid_key.
// Under .reject_full fails closed with err_limit_exceeded without mutating c.
pub fn (mut c KernelCache) put(entry KernelEntry) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized kernel cache')
	}
	h := entry.signature.content_hash()!
	if entry.content_hash != h || entry.backend != entry.signature.backend {
		return errors.new_literal(err_invalid_key, .invalid_input, 'kernel entry hash or backend mismatch')
	}
	for i := 0; i < c.slots.len; i++ {
		if c.slots[i].occupied && c.slots[i].entry.signature.equals(entry.signature) {
			c.tick++
			c.slots[i].entry = entry
			c.slots[i].last_use = c.tick
			return
		}
	}
	if c.count >= c.max_entries {
		if c.eviction == .reject_full {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'kernel cache full under reject_full policy')
		}
		mut victim := -1
		mut min_use := max_u64
		for i := 0; i < c.slots.len; i++ {
			if c.slots[i].occupied && (victim < 0 || c.slots[i].last_use < min_use) {
				victim = i
				min_use = c.slots[i].last_use
			}
		}
		if victim < 0 {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'kernel cache full')
		}
		c.tick++
		c.slots[victim] = CacheSlot{
			occupied: true
			entry:    entry
			last_use: c.tick
		}
		c.evictions++
		return
	}
	for i := 0; i < c.slots.len; i++ {
		if !c.slots[i].occupied {
			c.tick++
			c.slots[i] = CacheSlot{
				occupied: true
				entry:    entry
				last_use: c.tick
			}
			c.count++
			return
		}
	}
}

// contains reports whether sig is currently present in c without mutating stats or LRU state.
fn (c &KernelCache) contains(sig KernelSignature) bool {
	if !c.initialized {
		return false
	}
	for i := 0; i < c.slots.len; i++ {
		if c.slots[i].occupied && c.slots[i].entry.signature.equals(sig) {
			return true
		}
	}
	return false
}

// get_or_insert returns the cached metadata entry for sig or inserts a new deterministic metadata entry.
// Note: caches kernel metadata descriptors only (no JIT machine-code compilation in v0.1.0).
pub fn (mut c KernelCache) get_or_insert(sig KernelSignature) !KernelEntry {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized kernel cache')
	}
	h := sig.content_hash()!
	for i := 0; i < c.slots.len; i++ {
		if c.slots[i].occupied && c.slots[i].entry.signature.equals(sig) {
			c.hits++
			c.tick++
			c.slots[i].last_use = c.tick
			cur_use := c.slots[i].entry.use_count
			next_use := if cur_use == max_u64 { max_u64 } else { cur_use + 1 }
			c.slots[i].entry = KernelEntry{
				signature:    c.slots[i].entry.signature
				content_hash: c.slots[i].entry.content_hash
				backend:      c.slots[i].entry.backend
				compiled_tag: c.slots[i].entry.compiled_tag
				use_count:    next_use
			}
			return c.slots[i].entry
		}
	}
	if c.count >= c.max_entries && c.eviction == .reject_full {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'kernel cache full under reject_full policy')
	}
	c.misses++
	tag := c.next_tag
	entry := KernelEntry{
		signature:    sig
		content_hash: h
		backend:      sig.backend
		compiled_tag: tag
		use_count:    1
	}
	c.put(entry)!
	c.next_tag++
	return entry
}

// invalidate removes sig from c if present and reports whether an entry was removed.
pub fn (mut c KernelCache) invalidate(sig KernelSignature) bool {
	if !c.initialized {
		return false
	}
	for i := 0; i < c.slots.len; i++ {
		if c.slots[i].occupied && c.slots[i].entry.signature.equals(sig) {
			c.slots[i] = CacheSlot{}
			c.count--
			return true
		}
	}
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
