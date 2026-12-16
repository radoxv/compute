# Evidence and Reproducibility

`tools/drift/run-drift.sh` allocates a fresh `.drift-work/run.*` directory per
invocation after verifying the CLI digest and vendored bridge checksums.
Resolved views, the mutant plan, proof shards, native output, toolchain/commit
metadata, and exit code remain retained on success or failure. Never mix shards
across invocations or reuse stale evidence from earlier commits.

For authenticated DRIFT CLI installation, verify the upstream release signature
and trust root, then write the verified **executable** SHA-256 as one hex digest
in `tools/drift/cli.sha256`. This digest is platform-specific; never derive it
from an unverified download.

`bash tools/drift/run-drift.sh pilot` runs the local gate;
`bash tools/drift/run-drift.sh release` requests the explicit upstream release
phase. Neither establishes trusted workflow provenance or independently
observed acceptance by itself. Missing required evidence is a blocker, never a
waiver.

## Current Contract Status

`.drift/config.toml` and all 5 contracts in `.drift/contracts/compute-*.toml`
(58 cases total) are schema `0.3`, run against the vendored MIT V bridge in
`tools/drift/bridges/drift_v/` (`make bridge-provenance`):
- 3 unchanged contracts (`compute-device-cost`, `compute-buffer-fence`,
  `compute-plan-graph`) remain owner-approved and green.
- 2 updated contracts (`compute-plan-memory-cache`, `compute-plan-exec`) have
  all 25 cases verified locally with 0 survived contract mutants, and fail
  `make drift-check` / `make drift-gate` solely on `DR-E601 APPROVAL_STALE`
  pending explicit owner re-approval for `v0.2.0` (gate is not green until
  re-approved). Protected upstream CI workflows and owner-authenticated CLI
  digests (`tools/drift/cli.sha256`) remain governed by `docs/governance.md`.
