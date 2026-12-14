# compute

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/compute/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/compute/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Compute device discovery, Roofline cost selection, fence-pinned buffers, and
fused DAG execution plans over `radoxv/tensor`.

- **Real host probing & Roofline selection:** `compute.devices()` reports only probed host capabilities; `select_device` weighs compute, memory, launch, and transfer costs rather than defaulting to accelerators.
- **No boxing in FFI vtables:** external backends plug in through a fixed-width C-ABI `BackendVTable` (`compute_backend_abi.h`) and DLPack handoff.
- **GC and `-gc none`:** depends only on `base`, `memory`, `kernels`, and `tensor`; Linux CI checks 0 leaks under ASan/LSan/UBSan.

## Installation

Add `compute` and its direct dependencies to your `v.mod` (exact tested refs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Build a two-op compute graph (`2 * a + b`), compile a fused CPU execution plan
with scratch-interval reuse, and run it on `tensor` views:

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
	profile := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!

	mut graph := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!
	defer {
		graph.destroy()
	}
	shape := tensor.shape_1d(4)!
	a := graph.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	b := graph.add_input(shape, .f64, .row_major, tensor.cpu_device())!
	scaled := graph.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!
	graph.mark_output(graph.add_binary(.add, scaled, b, plan.OpParams{})!)!

	mut cache := plan.new_kernel_cache(plan.KernelCacheConfig{ max_entries: 16, eviction: .lru })!
	defer {
		cache.destroy()
	}
	mut exec_plan := plan.compile_for_device(&graph, profile, plan.CompileConfig{
		fp_mode:         .strict
		nan_policy:      .reject
		fusion_policy:   .preserve_numerics
		transfer_policy: .forbid_implicit
		selection:       compute.SelectionOptions{ policy: .min_total_cost }
		memory_config:   plan.MemoryPlannerConfig{
			alignment:       64
			reuse_policy:    .greedy_first_fit
			workspace_limit: resources.finite_limit(65536)
		}
	}, mut cache)!
	defer {
		exec_plan.destroy()
	}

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
	mut outs := [tout.as_mut_view()!]
	report := exec_plan.execute_f64(&ctx, [ta.as_view()!, tb.as_view()!], mut outs)!
	assert report.steps_executed == 1 && tout.at_1d(0)! == 7.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('compute quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/`](examples/basic/) (Roofline selection, `DeviceBuffer`,
transfers, DLPack, fences) and [`examples/plan/`](examples/plan/) (fusion,
memory reuse, `KernelCache`), both verified leak-free with `make lsan`.

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Compute](docs/modules/compute.md) | `import compute` | `host_cpu_descriptor`, `DeviceRegistry`, C-ABI `BackendVTable`, budgeted `DeviceBuffer`, `Fence` waits, Roofline `select_device` |
| [Compute Plan](docs/modules/plan.md) | `import compute.plan` | Acyclic `ComputeGraph`, liveness-reusing `MemoryPlan`, `KernelCache` metadata store, fused `ExecutionPlan` |

## Scope & Limits

- **Host CPU execution only in `v0.1.0`:** no GPU/NPU driver is bundled; external accelerators plug in through `BackendVTable` and DLPack. `ExecutionPlan.execute_f64` targets host `tensor` views and rejects non-CPU plans with `plan.err_unsupported_device`.
- **Metadata cache only:** `KernelCache` indexes content-addressed kernel descriptors without JIT compilation or native codegen.
- **Caller-supplied cost profiles:** Roofline estimates use caller-provided `DeviceCostProfile` numbers tagged `.estimated` or `.measured`; the library never invents hardware throughput figures.
- **64-bit little-endian C-ABI:** `BackendVTable` is verified on Linux x86-64 and Windows x64; 32-bit C-ABI targets are unsupported in `v0.1.0`.

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (5 contracts / 54
cases, all owner-approved). Install dependencies in `~/.vmodules` or as sibling
checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check     # local verification gate (excludes TSan)
V_C_ERROR_BUG_REPORT_DISABLED=1 make check-ci  # Linux CI parity (runs make check && make tsan)
make package                                   # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make tsan`, `make check-ci`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan and TSan checks,
`vlint`, and DRIFT schema validation. The mutation-backed DRIFT gate runs
locally and on protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
