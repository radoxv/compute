# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| Latest release (`0.1.x`) | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use [GitHub Private Vulnerability Reporting](https://github.com/radoxv/compute/security/advisories/new).

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.

## Security Model and Verification

- **Minimal acyclic dependencies.** `compute` and `compute.plan` depend
  exclusively on `radoxv/base`, `radoxv/memory`, `radoxv/kernels`,
  `radoxv/tensor`, pinned V `vlib` (`.v-version`), and platform C ABI, enforced
  by `python3 tools/check_imports.py`.
- **Fail-closed defaults and bounds verification.** Zero-value structs, `.unset`
  policy enums, unknown capability masks, non-finite/non-positive Roofline
  rates, cycles in `ComputeGraph`, overlapping workspace intervals, pinned
  `DeviceBuffer` mutation/release, non-CPU execution on the built-in CPU
  runner, and invalid `KernelSignature` keys fail closed.
- **Untrusted C-ABI provider boundary.** `BackendVTable` validates
  `abi_version.major == 1` and required non-nil callbacks before constructing a
  custom `DeviceContext`. Never load untrusted native plugins in-process.
- **Manual-memory safety.** `make lsan` verifies 0 leaks/ASan/UBSan findings
  under `-gc none`, and `make lint` runs the `vlint.toml` policy with 0
  diagnostics.
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` so V compiler checks do not send compile
  snippets externally. `make bridge-provenance` checks the vendored MIT DRIFT V
  bridge against `tools/drift/bridges/drift_v/PROVENANCE.sha256`.

See [`docs/release.md`](../docs/release.md) and [`docs/governance.md`](../docs/governance.md)
for release and repository controls.
