# Release Checklist

1. Verify the pinned V version (`.v-version`, `tools/v-commit`), runtime
   dependency tags in `.github/workflows/ci.yml` (`v_deps`), and DRIFT revision
   (`tools/drift/revision`). Run `V_C_ERROR_BUG_REPORT_DISABLED=1 make check`
   and confirm native CI passes on both Linux and Windows.
2. Confirm owner approval of `.drift/config.toml` and all 5 contracts in
   `.drift/contracts/compute-*.toml` (`make drift-check`, `make drift-gate`,
   `drift sweep .drift/contracts --root . --json`) and verify
   `make bridge-provenance`.
3. Run a pre-push [Countergreen](https://github.com/rad-ox/countergreen)
   test-adequacy review and an [Assertide](https://github.com/rad-ox/assertide)
   evidence-bound completion check over current HEAD SHA, CI runs, DRIFT
   receipts, and package manifests. Never claim bundled GPU drivers,
   compile-time borrow checking, or fabricated throughput measurements.
4. Review `v.mod` / `compute.version` parity, `vlint.toml` policy, and
   `CHANGELOG.md`.
5. Run `tools/harden-github-repo.sh` against `radoxv/compute` with the live CI
   gate check name, run `make package`, verify both inner and outer
   `SHA256SUMS` manifests from `.build/dist`, and verify an isolated unpacked
   tarball consumer build before tagging a release and confirming the automatic
   GitHub Release and SLSA provenance attestation.
