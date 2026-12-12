# compute

[![CI](https://github.com/radoxv/compute/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/compute/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Capability-based compute devices, explicit transfers, fence-pinned buffer
lifetimes, Roofline cost-model selection, and DAG execution planning for **V**.

- Separate mechanism from policy: device selection (`SelectionPolicy`),
  transfer discipline (`TransferPolicy`), fence waiting (`WaitPolicy`),
  operator fusion (`FusionPolicy`), workspace interval reuse (`ReusePolicy`),
  cache eviction (`CacheEvictionPolicy`), floating-point evaluation
  (`kernels.FpMode`), NaN handling (`kernels.NanPolicy`), and view aliasing
  (`memory.AliasPolicy`) are always explicit. Unset enums and zero-value
  structs fail closed.
- Honest capability discovery and Roofline selection: `compute.devices()`
  reports only genuinely probed host capabilities (never fabricated GPUs).
  `select_device` chooses between eligible candidates using explicit Roofline
  compute, memory, launch, and transfer cost profiles — never "GPU always".
  Pure `tensor` and `kernels` functions remain scheduler-free.
- Built directly on lower ecosystem layers without duplicating buffers,
  tensors, CPU probes, budgets, or contexts:
  [`radoxv/base`](https://github.com/radoxv/base),
  [`radoxv/memory`](https://github.com/radoxv/memory),
  [`radoxv/kernels`](https://github.com/radoxv/kernels), and
  [`radoxv/tensor`](https://github.com/radoxv/tensor) are the sole direct
  runtime dependencies (Phase 06 acyclic DAG).
- Supports default GC and `-gc none` (with ASan/LSan/UBSan 0-leak verification
  via `make lsan`). Owning handles expose idempotent `destroy()`; C-ABI
  provider vtables use fixed-width structs and plain function pointers with
  zero interface-boxing allocations.

## Installation

Add `compute` and its runtime dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/compute',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Discover real host CPU capabilities, build a small compute DAG, compile a
fused reusable execution plan with interval-reusing scratch memory and a
content-addressed kernel cache, and execute it on `tensor` views.

```v
module main

import base.context as bctx
import base.errors
import base.resources
import compute
import compute.plan
import tensor

fn run() ! {
	desc := compute.host_cpu_descriptor()
	assert desc.is_valid() && desc.device().is_cpu()

	cpu_profile := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!
	mut graph := plan.new_graph(plan.GraphConfig{
		max_nodes: 16
	})!
	defer {
		graph.destroy()
	}

	shape := tensor.shape_1d(4)!
	a := graph.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	b := graph.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	scaled := graph.add_unary(.scale, a, plan.OpParams{
		scalar_f64: 2.0
	})!
	sum := graph.add_binary(.add, scaled, b, plan.OpParams{})!
	graph.mark_output(sum)!

	mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{
		max_entries: 16
		eviction:    .lru
	})!
	defer {
		cache.destroy()
	}

	ccfg := plan.CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{
			policy: .min_total_cost
		}
		memory_config:   plan.MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(65536)
		}
	}
	mut exec_plan := plan.compile_for_device(&graph, cpu_profile, ccfg, mut cache)!
	defer {
		exec_plan.destroy()
	}
	assert exec_plan.fused_op_count() == 1

	mut ta := tensor.full[f64](shape, 3.0, .row_major)!
	defer {
		ta.destroy()
	}
	mut tb := tensor.full[f64](shape, 1.0, .row_major)!
	defer {
		tb.destroy()
	}
	mut tout := tensor.zeros[f64](shape, .row_major)!
	defer {
		tout.destroy()
	}

	ctx := bctx.background()
	inputs := [ta.as_view()!, tb.as_view()!]
	defer {
		unsafe { inputs.free() }
	}
	mut outputs := [tout.as_mut_view()!]
	defer {
		unsafe { outputs.free() }
	}
	report := exec_plan.execute_f64(&ctx, inputs, mut outputs)!
	assert report.steps_executed == 1
	assert tout.at_1d(0)! == 7.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('compute quick start failed')
		exit(1)
	}
}
```

See the runnable examples in [`examples/basic/`](examples/basic/) (host
discovery, Roofline CPU-vs-GPU cost selection, budgeted `DeviceBuffer`,
explicit transfers, DLPack interop, and fence pinning) and
[`examples/plan/`](examples/plan/) (DAG construction, operator fusion,
liveness interval memory reuse, content-addressed `KernelCache`, and repeated
execution).

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Compute](docs/modules/compute.md) | `import compute` | Real host capability discovery (`host_cpu_descriptor`, `devices`), `DeviceRegistry`, FFI-clean C-ABI `BackendVTable` (`compute_backend_abi.h`), budgeted `DeviceBuffer` with explicit transfers and DLPack borrow export, lifetime-pinning `Fence` with cooperative `base.context.Context` waits, single-op device execution, and Roofline cost estimation / `select_device` |
| [Compute Plan](docs/modules/plan.md) | `import compute.plan` | Acyclic `ComputeGraph` with shape/dtype inference and atomic cycle rejection, liveness-based interval-reusing memory planner (`plan_memory` / `MemoryPlan`), ISA+precision content-addressed `KernelCache` metadata store, and operator-fusing reusable `ExecutionPlan` |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Scope and Non-Guarantees

- Built-in execution in `v0.1.0` targets the host CPU via `radoxv/tensor` and
  `radoxv/kernels`. No GPU/NPU driver (CUDA, Vulkan, Metal, ROCm, OpenCL,
  WebGPU) is bundled; external accelerators integrate explicitly through the
  verified C-ABI `BackendVTable` (`compute_backend_abi.h`) and
  `tensor.DLTensor` / DLPack handoff.
- `ExecutionPlan.execute_f64` runs on host `tensor.TensorView[f64]` /
  `tensor.TensorMutView[f64]` using a single aligned CPU scratch workspace; it
  does not dispatch compiled DAG steps to `DeviceContext`, `DeviceBuffer`,
  `Fence`, or custom FFI `BackendVTable` providers in `v0.1.0`. Plans targeting
  non-CPU devices (including inserted cross-device `.transfer` steps) fail
  closed in `execute_f64` with `plan.err_unsupported_device`.
- `KernelCache` stores content-addressed kernel metadata descriptors and tags
  keyed by full `KernelSignature`; it performs no JIT compilation or native
  code generation in `v0.1.0`.
- `DeviceRegistry` is a standalone bounded discovery/registration container
  for application-level device inventories; it is not coupled to a global
  singleton or implicitly consulted by `select_device` or `plan.compile`.
- Pure `tensor` and `kernels` operations never require creating a
  `DeviceContext`, `ComputeGraph`, or `ExecutionPlan`.
- Roofline cost estimates depend entirely on caller-supplied
  `DeviceCostProfile` parameters tagged with `base.resources.CostKind`
  provenance (`.estimated` or `.measured`); the library never fabricates
  hardware throughput or bandwidth measurements.
- C-ABI `BackendVTable` structs are verified on 64-bit little-endian targets
  (Linux x86-64 / Windows x64); 32-bit C-ABI targets are unsupported in
  `v0.1.0`.
- V does not provide compile-time borrow checking. Buffer pin lifetimes,
  DLPack borrow duration (until the foreign deleter runs), single-owner
  `destroy()` under `-gc none`, and non-aliasing of externally borrowed views
  are documented runtime contracts verified by ASan/LSan/UBSan and tests, not
  static compiler proofs.

## Verification & Development

Pinned toolchain, lint policy, dependency versions, and DRIFT metadata live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 54 cases). Install the lower ecosystem layers in `~/.vmodules`
or check them out as siblings under the same parent directory.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, lint, DRIFT with mutants, bridge provenance
make package # reproducible source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, external consumer probes, and Linux sanitizer
and lint checks. `make lsan` compiles and runs every native test file and
example under `-gc none` with ASan/LSan/UBSan. The local DRIFT gate is
separate from ordinary CI; see [governance](docs/governance.md) and
[evidence](docs/evidence.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

Released under the [MIT License](LICENSE).
