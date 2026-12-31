SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := plan
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := backend.v buffer.v compute.v cost.v device.v fence.v \
	plan/execution_plan.v plan/kernel_cache.v plan/memory_planner.v plan/plan.v

.PHONY: vmod-shim test coverage fmt vet lsan tsan lint check-imports check-docs ext-probe drift-check drift-gate bridge-provenance check check-ci package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/compute'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test ./*_test.v $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@expected=(); for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file"); expected+=(--expect "$$path"); \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 60 "$${expected[@]}"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet-only

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . -maxdepth 2 \( -name '*_test.v' \) ! -path './tools/*' ! -path './.build/*' ! -path './.vendor/*' | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Compile and run concurrency-exercising test binaries under GCC TSan (-gc none).
tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in compute_test.v plan/plan_test.v; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/tsan/$$slug"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O1 -g -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify an external VMODULES consumer can import, compile, and run compute + compute.plan
# alongside lower layers under both default GC and -gc none.
ext-probe: vmod-shim
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport base.context as bctx\nimport base.errors\nimport base.resources\nimport compute\nimport compute.plan\nimport kernels\nimport memory\nimport tensor\nfn probe() ! {\n\tassert compute.version == \x27$(VERSION)\x27\n\tdesc := compute.host_cpu_descriptor()\n\tassert desc.is_valid() && desc.device().is_cpu()\n\tcfg := compute.DeviceConfig{\n\t\tmax_buffer_bytes:   1024 * 1024\n\t\tdefault_alignment:  64\n\t\tmax_live_buffers:   16\n\t\tmax_pins_per_fence: 8\n\t\twait_policy:        .yield_only\n\t}\n\tmut dev := compute.new_host_cpu_device(cfg)!\n\tdefer { dev.destroy() }\n\tmut buf := dev.allocate(64)!\n\tdefer { buf.destroy() }\n\tassert buf.size_bytes() == 64\n\tcpu_prof := compute.new_cost_profile(desc, 20.0, 40.0, 40.0, 200, 0, .estimated)!\n\tmut g := plan.new_graph(plan.GraphConfig{ max_nodes: 16 })!\n\tdefer { g.destroy() }\n\ts := tensor.shape_1d(4)!\n\ta := g.add_input(s, .f64, .row_major, tensor.cpu_device())!\n\tb := g.add_input(s, .f64, .row_major, tensor.cpu_device())!\n\tsc := g.add_unary(.scale, a, plan.OpParams{ scalar_f64: 2.0 })!\n\tout_n := g.add_binary(.add, sc, b, plan.OpParams{})!\n\tg.mark_output(out_n)!\n\tmut cache := plan.new_kernel_cache(plan.KernelCacheConfig{ max_entries: 16, eviction: .lru })!\n\tdefer { cache.destroy() }\n\tccfg := plan.CompileConfig{\n\t\tfp_mode:         .strict\n\t\tnan_policy:      .reject\n\t\tfusion_policy:   .preserve_numerics\n\t\ttransfer_policy: .forbid_implicit\n\t\tselection:       compute.SelectionOptions{ policy: .min_total_cost }\n\t\tmemory_config:   plan.MemoryPlannerConfig{\n\t\t\talignment:       64\n\t\t\treuse_policy:    .greedy_first_fit\n\t\t\tworkspace_limit: resources.finite_limit(65536)\n\t\t}\n\t}\n\tmut ep := plan.compile_for_device(&g, cpu_prof, ccfg, mut cache)!\n\tdefer { ep.destroy() }\n\tassert ep.fused_op_count() == 1\n\tctx := bctx.background()\n\tmut ta := tensor.full[f64](s, 3.0, .row_major)!\n\tdefer { ta.destroy() }\n\tmut tb := tensor.full[f64](s, 1.0, .row_major)!\n\tdefer { tb.destroy() }\n\tmut tout := tensor.zeros[f64](s, .row_major)!\n\tdefer { tout.destroy() }\n\tin_views := [ta.as_view()!, tb.as_view()!]\n\tdefer { unsafe { in_views.free() } }\n\tmut out_views := [tout.as_mut_view()!]\n\tdefer { unsafe { out_views.free() } }\n\trep := ep.execute_f64(&ctx, in_views, mut out_views)!\n\tassert rep.steps_executed == 1 && tout.at_1d(0)! == 7.0\n\tmut ep_bf := plan.compile_for_device(&g, cpu_prof, plan.CompileConfig{\n\t\tfp_mode:           .strict\n\t\tnan_policy:        .reject\n\t\tfusion_policy:     .preserve_numerics\n\t\ttransfer_policy:   .forbid_implicit\n\t\tselection:         compute.SelectionOptions{ policy: .min_total_cost }\n\t\tmemory_config:     plan.MemoryPlannerConfig{\n\t\t\talignment:       64\n\t\t\treuse_policy:    .greedy_best_fit\n\t\t\tworkspace_limit: resources.finite_limit(65536)\n\t\t}\n\t\tscheduling_policy: .min_peak_memory\n\t}, mut cache)!\n\tdefer { ep_bf.destroy() }\n\tassert ep_bf.scheduling_policy() == .min_peak_memory\n\trep_bf := ep_bf.execute_f64(&ctx, in_views, mut out_views)!\n\tassert rep_bf.steps_executed == 1 && tout.at_1d(0)! == 7.0\n\t_ = kernels.version\n\t_ = memory.version\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none run ext_probe.v)

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance

check-ci: check tsan

package:
	tools/package.sh compute '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
