# Top-level Makefile for the tinyML accelerator project.
# Run `make help` for the target list.
#
# Layered targets:
#   - `ci`            — fast, simulator-free; runs on every push (GitHub Actions)
#   - `heavy-test`    — full RTL bit-exactness through Verilator + cocotb (local)
#   - `clean`         — remove generated artifacts and Python/Verilator caches
#
# The `ci` target is the lock-in for the P1/P2/P3 structural fixes:
# it runs the cross-consistency tests for the ISA spec, the AcceleratorConfig
# profiles, the unified ONNX walker, and the CNN end-to-end golden, plus a
# `--check` of the on-disk RTL decoder against the spec. Any drift breaks CI.

PYTHON ?= python3

.PHONY: help ci test-compiler check-isa config heavy-test clean

help:
	@echo "Targets:"
	@echo "  ci             Fast tier (no simulator). Runs all compiler-side"
	@echo "                 pytest plus tools/generate_i_decoder.py --check."
	@echo "                 This is what GitHub Actions runs."
	@echo "  test-compiler  Historical compiler and static INT8 v2 regressions"
	@echo "  check-isa      Verify rtl/i_decoder.sv matches compiler/isa_spec.py"
	@echo "  config         Regenerate historical v1 simulation package"
	@echo "  v2-config      Regenerate active Tang Nano target package"
	@echo "  v2-lint        Strict Verilator lint of active board hierarchy"
	@echo "  v2-fixture     Build trained MLP image and 1,000 exact oracle cases"
	@echo "  v2-test        Full phase-2 RTL simulation suites (includes 1,000 jobs)"
	@echo "  p3-fixture     Build trained SmallCNN and 1,000 independent cases"
	@echo "  p3-native      Run 1,000 SmallCNN jobs through board-system RTL"
	@echo "  p3-quality     Evaluate all 10,000 MNIST images in float and INT8"
	@echo "  p3-switch      Test MLP↔SmallCNN model switching in one RTL system"
	@echo "  p4-kernels     Exact KWS/VWW-shaped kernel RTL tests"
	@echo "  p4-dma         Standalone abstract-port tile-transfer RTL tests"
	@echo "  p4-core        Concurrent engine/DMA shared-SRAM RTL test"
	@echo "  p4-tiled-program  Packed multi-layer and multi-tile RTL/oracle test"
	@echo "  p4-tiled-host  UART-framed SDRAM upload/DMA/engine RTL test"
	@echo "  p4-refresh     Standalone SDRAM refresh scheduler RTL test"
	@echo "  p4-audit       Audit frozen KWS/VWW operator and storage inventories"
	@echo "  p4-test        Run the reproducible Phase 4 simulation tier"
	@echo "  p5-plan        Pin the balanced 10,000-job audio/vision switch plan"
	@echo "  p5-audit       Inventory Phase 5 evidence and run its regressions"
	@echo "  p6-check       Boardless scheduler, semantics and command checks"
	@echo "  p6-boardless   Pinned KWS/VWW candidate and spatial experiments"
	@echo "  p6-rtl         Isolated candidate sequencer/engine/DMA simulation"
	@echo "  p6-selected-check   Verify selected 27 MHz sources, fixtures and image"
	@echo "  p6-selected-native  Eight exact selected-release RTL runs (no board)"
	@echo "  p6-selected-extract Extract the pinned image and local SDRAM IP"
	@echo "  p7-check       Verify the Phase 7 image, inputs, timing and simulated targets"
	@echo "  p7-extract     Extract the Phase 7 FPGA image and four loadable programs"
	@echo "  p7-replay      Replay all 14 inputs in three simulated memory settings"
	@echo "  p8-check       Verify Phase 8 timing, outputs and both 30% latency targets"
	@echo "  p8-extract     Prepare the 54 MHz image and broadcast-pooling programs"
	@echo "  p8-replay      Replay Phase 8 RTL, memory controls and fault recovery"
	@echo "  p9-check       Verify Phase 9 timing, both latency goals and the 30% reductions"
	@echo "  p9-extract     Prepare the 67.5 MHz image and check the Phase 9 programs"
	@echo "  p9-replay      Replay Phase 9 with burst memory, stalls and prefetch aborts"
	@echo "  p10-check      Verify Phase 10 timing, 64 multipliers and latency targets"
	@echo "  p10-extract    Prepare the Phase 10 image and verify the programs offline"
	@echo "  p10-replay     Replay Phase 10 RTL, memory checks and board client loopback"
	@echo "  p11-check      Verify Phase 11 timing, 64 multipliers and latency targets"
	@echo "  p11-extract    Prepare the Phase 11 image and verify the programs offline"
	@echo "  p11-replay     Replay Phase 11 RTL, memory checks and board client loopback"
	@echo "  p14-check      Verify Phase 14 timing, exact outputs and latency reductions"
	@echo "  p14-extract    Prepare the Phase 14 image and programs for the board"
	@echo "  p14-replay     Repeat the seven simulations and compare their results"
	@echo "  p14-simulate   Compile and run Phase 14 without a routed image"
	@echo "  p14-goals      Require KWS <= 0.38 ms and VWW <= 0.82 ms"
	@echo "  p14-stretch    Require both latencies to fall by 30% from Phase 13"
	@echo "  p15-check      Verify the compiler release on the unchanged Phase 14 image"
	@echo "  p15-extract    Prepare cold, priming and repeated programs for board tests"
	@echo "  p15-replay     Replay the memory and intermediate output comparisons"
	@echo "  p15-simulate   Build and simulate new Phase 15 compiler output"
	@echo "  p15-goals      Require repeated KWS <= 0.400 ms and VWW <= 0.920 ms"
	@echo "  p15-stretch    Require repeated KWS <= 0.395 ms and VWW <= 0.900 ms"
	@echo "  p16-prepare    Fetch the two pinned INT8 checkpoints if missing"
	@echo "  p16-check      Recompile and check all six models and the saved evidence"
	@echo "  p16-extract    Prepare cold, prime and warm programs for the 72 MHz board"
	@echo "  p16-replay     Replay the original Phase 15 comparison through final write"
	@echo "  p16-simulate   Simulate all six studies with cached calibration and test data"
	@echo "  heavy-test     Full MLP MNIST cocotb test (requires Verilator)"
	@echo "                 Pass NUM_IMAGES=N to test N images (default: 2 here)."
	@echo "  clean          Remove generated artifacts and caches"

# ── CI tier (no simulator) ───────────────────────────────────────────────────

ci: test-compiler check-isa check-v2-target p6-selected-check
	@echo ""
	@echo "✓ CI tier passed (compiler pytest + ISA/target + selected-release checks)"

test-compiler:
	cd compiler && $(PYTHON) -m pytest \
	    test_isa_spec.py \
	    test_cnn_golden.py \
	    test_accelerator_config.py \
	    test_unified_walker.py \
	    test_buffer_allocator.py \
	    test_static_pipeline.py \
	    test_static_cli.py \
	    test_hardware_v2.py \
	    test_phase4_kernels.py \
	    test_phase4_tiling.py \
	    test_phase4_sequence.py \
	    test_phase4_compile.py \
	    test_phase4_rebase.py \
	    test_phase4_sdram_geometry.py \
	    test_memory_planner.py \
	    -q --tb=short

check-isa:
	$(PYTHON) tools/generate_i_decoder.py --check

# Isolated research preparation; no board access or Phase 5 payload mutation.
.PHONY: p6-check p6-boardless p6-rtl
p6-check:
	$(PYTHON) -m pytest compiler/test_scheduler_*.py -q
	$(PYTHON) tools/phase6/check_contract.py

p6-boardless:
	$(PYTHON) tools/phase6/run_boardless.py

p6-rtl:
	$(PYTHON) tools/phase6/run_rtl.py

# Current board-tested KWS/VWW release. These targets never access the board.
.PHONY: p6-selected-check p6-selected-native p6-selected-extract
p6-selected-extract:
	$(PYTHON) tools/phase6/selected_release.py materialize

p6-selected-check: p6-selected-extract
	$(PYTHON) tools/phase6/selected_release.py verify

p6-selected-native: p6-selected-extract
	$(PYTHON) tools/phase6/selected_release.py native

.PHONY: p7-check p7-extract p7-replay
p7-check:
	$(PYTHON) tools/phase7/release.py verify

p7-extract:
	$(PYTHON) tools/phase7/release.py materialize

p7-replay:
	$(PYTHON) tools/phase7/release.py replay

.PHONY: p8-check p8-extract p8-replay
p8-check:
	$(PYTHON) tools/phase8/release.py check
	$(PYTHON) -m unittest discover -s test/phase8

p8-extract:
	$(PYTHON) tools/phase8/release.py extract

p8-replay:
	$(PYTHON) tools/phase8/release.py replay

.PHONY: p9-check p9-extract p9-replay
p9-check:
	$(PYTHON) tools/phase9/release.py check
	$(PYTHON) -m unittest discover -s test/phase9

p9-extract:
	$(PYTHON) tools/phase9/release.py extract
	$(PYTHON) tools/phase9/board.py

p9-replay:
	$(PYTHON) tools/phase9/release.py replay

.PHONY: p10-check p10-extract p10-replay
p10-check:
	$(PYTHON) tools/phase10/release.py check
	$(PYTHON) -m unittest discover -s test/phase10

p10-extract:
	$(PYTHON) tools/phase10/release.py extract
	$(PYTHON) tools/phase10/board.py

p10-replay:
	$(PYTHON) tools/phase10/release.py replay

.PHONY: p11-check p11-extract p11-replay
p11-check:
	$(PYTHON) tools/phase11/release.py check
	$(PYTHON) -m unittest discover -s test/phase11

p11-extract:
	$(PYTHON) tools/phase11/release.py extract
	$(PYTHON) tools/phase11/board.py

p11-replay:
	$(PYTHON) tools/phase11/release.py replay

.PHONY: p12-check p12-extract p12-replay
p12-check:
	$(PYTHON) tools/phase12/release.py check
	$(PYTHON) tools/phase12/release.py check --fallback
	$(PYTHON) -m unittest discover -s test/phase12

p12-extract:
	$(PYTHON) tools/phase12/release.py extract
	$(PYTHON) tools/phase12/board.py
	$(PYTHON) tools/phase12/release.py extract --fallback
	$(PYTHON) tools/phase12/board.py --fallback

p12-replay:
	$(PYTHON) tools/phase12/release.py replay

.PHONY: p13-check p13-extract p13-replay p13-goals p13-stretch
p13-check:
	$(PYTHON) tools/phase13/release.py check
	$(PYTHON) -m unittest discover -s test/phase13

p13-extract:
	$(PYTHON) tools/phase13/release.py extract
	$(PYTHON) tools/phase13/board.py

p13-replay:
	$(PYTHON) tools/phase13/release.py replay

p13-goals:
	$(PYTHON) tools/phase13/release.py check --require-goals

p13-stretch:
	$(PYTHON) tools/phase13/release.py check --require-stretch

.PHONY: p14-check p14-extract p14-replay p14-simulate p14-goals p14-stretch
p14-simulate:
	$(PYTHON) tools/phase14/release.py simulate

p14-check:
	$(PYTHON) tools/phase14/release.py check
	$(PYTHON) -m unittest discover -s test/phase14

p14-extract:
	$(PYTHON) tools/phase14/release.py extract
	$(PYTHON) tools/phase14/board.py

p14-replay:
	$(PYTHON) tools/phase14/release.py replay

p14-goals:
	$(PYTHON) tools/phase14/release.py check --require-goals

p14-stretch:
	$(PYTHON) tools/phase14/release.py check --require-stretch

.PHONY: p16-prepare p16-check p16-extract p16-replay p16-simulate
p16-prepare:
	$(PYTHON) -m tools.phase16.regression --prepare

p16-check:
	$(PYTHON) -m tools.phase16.release check
	$(PYTHON) -m unittest discover -s test/phase16

p16-extract:
	$(PYTHON) -m tools.phase16.release extract

p16-replay: p15-extract
	$(PYTHON) -m tools.phase16.release replay

p16-simulate: p15-extract
	$(PYTHON) -m tools.phase16.original_examples --offline
	$(PYTHON) -m tools.phase16.release simulate

.PHONY: p15-check p15-extract p15-replay p15-simulate p15-goals p15-stretch
p15-check:
	$(PYTHON) tools/phase15/release.py check
	$(PYTHON) -m unittest discover -s test/phase15

p15-extract:
	$(PYTHON) tools/phase15/release.py extract
	$(PYTHON) tools/phase15/board.py

p15-replay:
	$(PYTHON) tools/phase15/release.py replay

p15-simulate:
	$(PYTHON) tools/phase15/release.py simulate

p15-goals:
	$(PYTHON) tools/phase15/release.py check --require-goals

p15-stretch:
	$(PYTHON) tools/phase15/release.py check --require-stretch

.PHONY: p6-opt-fixtures p6-opt-native p6-opt-search p6-opt-audit
p6-opt-fixtures:
	$(PYTHON) tools/phase6/prepare_native.py
	$(PYTHON) tools/phase6/prepare_resident.py
	$(PYTHON) tools/phase6/run_search.py
	$(PYTHON) tools/phase6/run_search.py --spatial

p6-opt-native:
	$(PYTHON) tools/phase6/run_native.py --select timed --exclude resident --exclude searched
	$(PYTHON) tools/phase6/run_native.py --variants baseline c256p1 --select half-overlap --exclude resident --exclude searched
	$(PYTHON) tools/phase6/run_native.py --variants baseline c256p1 --select resident
	$(PYTHON) tools/phase6/run_native.py --variants baseline c256p1 --select searched
	$(PYTHON) tools/phase6/run_native.py --variants spatial

p6-opt-search:
	$(PYTHON) tools/phase6/run_search.py
	$(PYTHON) tools/phase6/run_search.py --spatial

p6-opt-audit:
	$(PYTHON) tools/phase6/audit_optimization.py --archive
	$(PYTHON) tools/phase6/prepare_campaign.py --archive

config:
	$(PYTHON) generate_config.py

# ── Heavy tier (Verilator required) ──────────────────────────────────────────

# Override NUM_IMAGES on the command line: `make heavy-test NUM_IMAGES=20`
NUM_IMAGES ?= 2

heavy-test:
	$(MAKE) -C test/heavy_test run_test NUM_IMAGES=$(NUM_IMAGES)

# ── Cleanup ──────────────────────────────────────────────────────────────────

clean:
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name sim_build -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name obj_dir -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.vcd" -not -path "./.git/*" -delete 2>/dev/null || true
	@find . -type f -name "results.xml" -not -path "./.git/*" -delete 2>/dev/null || true
	@find . -type f -name "test_output.log" -not -path "./.git/*" -delete 2>/dev/null || true
	@rm -f compiler/dram.hex compiler/disassembled.asm
	@echo "✓ Cleaned"

# Active phase-2 target. Legacy targets above preserve historical regression paths.
.PHONY: check-v2-target v2-config v2-lint v2-fixture v2-test
check-v2-target:
	$(PYTHON) tools/phase2/generate_target.py --check

v2-config:
	$(PYTHON) generate_config.py --target v2

v2-lint:
	$(PYTHON) tools/phase2/lint.py

v2-fixture:
	$(PYTHON) tools/phase2/prepare_mlp.py

v2-test: check-v2-target v2-lint v2-fixture
	$(PYTHON) test/phase2/run.py requantizer
	$(PYTHON) test/phase2/run.py engine
	$(PYTHON) test/phase2/run.py board
	$(PYTHON) test/phase2/run.py system

.PHONY: p3-fixture p3-native p3-quality p3-switch
p3-fixture:
	$(PYTHON) tools/phase3/prepare_smallcnn.py --jobs 1000

p3-native: check-v2-target v2-lint p3-fixture
	$(PYTHON) tools/phase3/run_native.py

p3-quality:
	$(PYTHON) tools/phase3/prepare_smallcnn.py --jobs 10000 --quality-only --output work/phase3/full-quality

p3-switch: check-v2-target v2-lint p3-fixture v2-fixture
	$(PYTHON) test/phase3/run.py

.PHONY: p4-kernels p4-dma p4-core p4-tiled-program p4-tiled-host p4-real-host p4-refresh p4-audit p4-plan p4-pingpong-audit p4-test
p4-kernels: check-v2-target v2-lint
	$(PYTHON) test/phase4/run.py

p4-dma:
	$(PYTHON) test/phase4/run_dma.py

p4-core:
	$(PYTHON) test/phase4/run_tiled_core.py

p4-tiled-program:
	$(PYTHON) test/phase4/run_tiled_program.py

p4-tiled-host:
	$(PYTHON) -m pytest tools/phase4/test_tiled_host.py -q --tb=short
	$(PYTHON) test/phase4/run_tiled_host.py

p4-real-host:
	$(PYTHON) test/phase4/run_tiled_host.py --fixture work/phase4/rtl-kws
	$(PYTHON) test/phase4/run_tiled_host.py --fixture work/phase4/rtl-vww

p4-refresh:
	$(PYTHON) test/phase4/run_sdram_refresh.py

p4-burst-port:
	$(PYTHON) test/phase4/run_burst_port.py

p4-audit:
	$(PYTHON) tools/phase4/audit_inventories.py

p4-plan:
	$(PYTHON) tools/phase4/plan_tiling.py --check

p4-pingpong-audit:
	$(PYTHON) tools/phase4/audit_pingpong_feasibility.py

p4-test: ci p4-kernels p4-dma p4-core p4-tiled-program p4-tiled-host p4-refresh p4-burst-port p4-audit p4-plan p4-pingpong-audit

.PHONY: p5-plan p5-audit
p5-plan:
	$(PYTHON) tools/phase5/schedule.py --summary docs/research/evidence/phase5/switch-plan.json

p5-audit: p5-plan
	$(PYTHON) -m unittest discover -s tools/phase5 -p 'test_*.py' -v
	$(PYTHON) tools/phase5/audit.py --summary docs/research/evidence/phase5/readiness.json
