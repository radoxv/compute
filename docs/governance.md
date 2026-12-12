# DRIFT Governance — Owner Activation

Pinned upstream: https://github.com/rad-ox/drift/tree/2d527eae15e500cf60a4269af2bfd74d0adc1a34.
Schema `0.3`; verify CLI release compatibility. Bridge and verifier are MIT;
CLI binary license is distinct. The mutation gate requires the `mutation_attest`
capability. The local gate uses the vendored bridge under
`tools/drift/bridges/drift_v/` (`make bridge-provenance`), not an upstream
source checkout.

1. Start with `make drift-check` and `make drift-gate`; check `verified`, not
   merely `bound`. For protected activation, run negative and missing-evidence
   checks against isolated copies on the actual toolchain.
2. Read upstream `docs/ci-governance.md`. Use
   `python3 tools/drift_setup.py governance` to copy upstream MIT templates into
   `governance/` (inactive). Adapt test/build hooks and commit a pinned verifier
   directory and license to the trusted base. Keep acceptance evidence outside
   the PR write perimeter.
3. Configure `core@1` and `require_signed_approval = true`, create
   `tools/drift/allowed_signers` from owner public keys outside `.drift/`,
   owner-seal `.drift/config.toml`, and owner-sign contracts (`drift approve`).
   Never store private keys in the repository.
4. Install `.github/CODEOWNERS` and protected workflows only in the trusted
   base. `tools/drift/run-pr-tests.sh` is a candidate hook; validate environment
   and artifact paths first. Never execute PR code under `pull_request_target`
   with secrets.
5. Run adversarial regressions: deleted test, weakened assertion, unapproved
   contract modification, missing/forged evidence, attempted policy downgrade.
   Release only after independently reviewed checks.

Protect `tools/drift/cli.sha256`, `tools/drift/cli-version`,
`tools/drift/revision`, `tools/v-commit`, `tools/verify_drift.py`,
`tools/test.py`, and all evidence generators in the owner-controlled workflow.
