# Behaviour Contracts and DRIFT Assurance

DRIFT schema `0.3` is the sole authoritative source for approved behavioural
contracts (pinned CLI version in `tools/drift/cli-version` and upstream
revision in `tools/drift/revision`). `README.md` and `docs/modules/*.md`
explain the API; they never override approved contracts.

## Contract Plan (5 Contracts / 58 Cases)

All 5 contracts use the typed `compute-api@1` profile
(`.drift/profiles/compute-api@1.toml`), where:
- `when.*` specifies deterministic scenarios and inputs;
- `then.ok`, `then.int_output`, `then.int_secondary`, `then.int_tertiary`,
  `then.float_output`, `then.float_secondary`, `then.bool_output`,
  `then.bool_secondary`, `then.text_output`, and `then.items` capture expected
  observations;
- `then.error_code` records the stable decimal error code as text (`""` on
  success) and `then.category` records the canonical `base.errors.Code` name —
  never fragile diagnostic prose.

| Contract file | Surface | Code binding | Core verified properties |
| --- | --- | --- | --- |
| `.drift/contracts/compute-device-cost.toml` | `compute.device` | `compute.v`, `device.v`, `cost.v`, `compute_test.v`, `compute_laws_test.v` | Honest host CPU discovery (`host_verified == true`), bounded `DeviceRegistry` registration/duplicate/limit/zero-value checks, Roofline `estimate_cost` exact compute/memory/transfer math & unified-memory zero transfer, `select_device` proving small host workloads pick CPU over discrete GPU while heavy compute picks GPU, capability/memory filtering, `.unset`/`.unavailable` rejection |
| `.drift/contracts/compute-buffer-fence.toml` | `compute.buffer` | `buffer.v`, `fence.v`, `backend.v`, `compute_backend_abi.h`, `compute_test.v`, `compute_laws_test.v` | `DeviceConfig` fail-closed zero values, host CPU allocation & hierarchical `base.resources.Budget` exhaustion (accounting for aligned over-allocation), explicit Host<->Device & Device<->Device transfers with error atomicity, cross-device rejection (`err_device_mismatch`), `Fence` pinning invariant (`err_buffer_in_use`, `err_fence_closed`, pin survival across `err_timeout`/`err_canceled`, rejecting manual `signal()` on FFI fences, `fence_destroy_fn` quiesce strictly before `free_fn`), direct CPU op execution & DLPack borrow export, C-ABI `BackendVTable` conformance & ABI layout/offsets |
| `.drift/contracts/compute-plan-graph.toml` | `compute.plan.graph` | `plan/plan.v`, `plan/plan_test.v`, `plan/plan_laws_test.v` | `GraphConfig` fail-closed zero value, `ComputeGraph` input/op/broadcast/matmul/reduction shape & dtype inference, shape/dtype/arity/limit rejection, direct/2-node/3-node cycle rejection via `set_node_inputs` (`err_cycle_detected`) and downstream re-inference rollback with error atomicity, deterministic Kahn topological order, output marking & empty-graph rejection |
| `.drift/contracts/compute-plan-memory-cache.toml` | `compute.plan.resources` | `plan/memory_planner.v`, `plan/kernel_cache.v`, `plan/plan_test.v`, `plan/plan_laws_test.v` | Memory planner liveness interval reuse (`.greedy_first_fit`, opt-in `.greedy_best_fit` aligned hole selection, `.no_reuse`), opt-in `plan_memory_with_schedule` (`.min_peak_memory` & `.unset` rejection), strict non-overlap on chains & diamond/branching DAGs, `40->64` alignment rounding via `memory.align_up`, `base.resources.Limit` enforcement, `KernelCache` content-addressed keying with strict ISA (`isa_mask`), precision (`fp_mode`, `nan_policy`, `dtype`, `fusion`), `order`, `backend`, and `is_broadcast` isolation, `.reject_full` and `.lru` eviction |
| `.drift/contracts/compute-plan-exec.toml` | `compute.plan.exec` | `plan/execution_plan.v`, `plan/plan_test.v`, `plan/plan_laws_test.v` | Operator fusion (`.none`, `.preserve_numerics` vs `.allow_fma_contraction` discriminated on `a=1+2^-27, x=1-2^-27, y=-1.0`) for `scale+add` and `matmul+add` (with explicit bias), opt-in `CompileConfig.scheduling_policy` (`.min_peak_memory` + `.greedy_best_fit` peak reduction with bit-exact parity and `.unset` fail-closed rejection), non-fusion when `use_count > 1` or output, cross-device `.forbid_implicit` vs `.insert_transfer_steps`, repeated `execute_f64` & `KernelCache` hit reuse, `execute_f64_with_budget` exhaustion, whole-graph error atomicity under NaN/cancel/output-overlap, non-CPU execution fail-closed (`err_unsupported_device`) |

## Governance Rules

- `.drift/config.toml` and all 5 contracts in `.drift/contracts/compute-*.toml`
  require explicit owner approval before release qualification.
- **Owner-only approval:** agents never execute `drift approve` on behalf of
  the owner, never fabricate `tools/drift/cli.sha256`, and never synthesize
  event shards or receipts.
- **No production dependency on DRIFT:** `tools/check_imports.py` fails if any
  production source imports `drift_v`.
- `verified` covers only declared predicates under the pinned bridge protocol;
  `killed` measures contract-mutant sensitivity, not implementation mutation
  score. See `docs/governance.md` and `docs/evidence.md`.
