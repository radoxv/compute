# Changelog

All notable changes to `radoxv/compute` are documented in this file.

## [Unreleased]

- Establish Phase 06 repository structure, strict acyclic import audit
  (`radoxv/base`, `radoxv/memory`, `radoxv/kernels`, `radoxv/tensor`),
  `vlint.toml` v2 policy, and shared CI/release workflows.
- Define public interfaces, C-ABI header (`compute_backend_abi.h`),
  documentation, and 5 draft DRIFT contracts (54 cases) for root module
  `compute` and submodule `compute.plan` (implementation and test suites
  pending owner approval of the DRIFT contracts).
