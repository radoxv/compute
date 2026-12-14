# Verification and Testing Strategy

`radoxv/compute` validates correctness, memory safety, provider conformance,
and contract compliance through layered, non-overlapping gates.

## Verification Layers

| Layer | Command | What it proves and its limits |
| --- | --- | --- |
| Import DAG | `make check-imports` | Enforces strictly acyclic imports (`compute.plan -> compute -> {tensor, kernels, memory, base}`), allowed `v.mod` dependencies, and zero production `drift_v`/`log`/`os` imports |
| Docs & Quick Start | `make check-docs` | Enforces `v.mod`/`compute.version` parity, `.v-version`/`vlint.toml` parity, DRIFT contract/case counts, module docs coverage, internal link integrity, and compiles README Quick Start under `-W -gc none -check` |
| External Consumer | `make ext-probe` | Compiles and runs an external consumer outside the repo importing `compute` and `compute.plan` under both default GC and `-gc none` |
| Formatting & Vet | `make fmt`, `make vet` | Enforces canonical `v fmt` and zero `v vet` diagnostics across **all** `.v` files including `*_test.v` and `examples/` |
| Native Unit, Conformance & Law Suites | `make test` | Runs all `*_test.v` suites and public examples: capability discovery, Roofline cost selection, explicit transfers, fence pinning & cancellation/timeout, C-ABI provider conformance (host CPU vs fake FFI backend), DAG cycle rejection, liveness interval coloring, ISA/precision kernel cache isolation, operator fusion refinement, whole-graph error atomicity, and fixed-seed law suites |
| Manual Memory & Race Sanitizers | `make lsan`, `make tsan` | `make lsan` compiles and executes every `*_test.v` binary and every `examples/*/main.v` directly under `-gc none` + GCC ASan/LSan/UBSan (`detect_leaks=1`, `exitcode=23`) verifying 0 leaks and 0 UB; `make tsan` executes concurrency tests (opposing transfers, pin/poll/signal/destroy races) under GCC TSan (`setarch -R`) |
| Semantic Lint | `make lint` | Runs `vlint check-config` and full-tree `vlint --config vlint.toml .` with 0 diagnostics |
| DRIFT Contracts & Mutants | `make drift-check`, `make drift-gate`, `make bridge-provenance` | Validates `.drift/` schema/bindings, executes `tools/drift/tests/` under `-W -gc none` against the SHA-256-verified `drift_v` bridge, and runs `drift gate` with contract-mutant discrimination |

## Local vs Linux CI Parity (`make check` vs `make check-ci`)

`make check` intentionally omits `tsan` so contributors without Linux GCC TSan
experience zero drift, while shared CI runs `make tsan` (`run_tsan: true` in
`.github/workflows/ci.yml`). For full Linux CI parity locally, run:

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check-ci
```

`make check-ci` is equivalent to `make check && make tsan`.

## Oracle & Seed Discipline

- **Independent oracles:** law and differential tests compute Roofline bounds
  directly from widened arithmetic, check memory interval overlap via an
  independent brute-force byte-bitmap/pair oracle, check DAG topological order
  via direct edge verification, and compare fused execution against unfused
  reference `tensor` execution — never reusing SUT planner internals.
- **Provider conformance:** the same conformance test matrix runs against both
  the live host CPU `DeviceContext` and an explicit C-ABI fake `BackendVTable`
  (including simulated asynchronous pending fences and fault injection).
- **Pinned seeds:** randomized DAG, interval-reuse, and cost-model property
  tests use deterministic seeded generators with fixed seeds recorded in code.
- **No false greens:** negative tests assert exact stable `errors.code_of(err)`
  and `errors.category_of(err)` values and verify live state and output buffers
  remain bit-for-bit unchanged on every error-atomic failure.
- **Countergreen review:** before pushing or tagging a release, run a
  Countergreen test-adequacy pass over changed lines to catch surviving
  plausible wrong implementations or missing boundary assertions.
