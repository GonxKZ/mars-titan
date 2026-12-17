# Órdenes habituales de MARS-TITAN (V15 canónico). Cada objetivo documenta qué ejecuta y qué necesita.
# GNU Make viene con las herramientas de compilación de Linux, así que no añade dependencias.
# CONTRIBUTING.md explica cuándo usar cada uno.

UV ?= uv
RUN ?= $(UV) run --locked
THREADS ?= 1
# Trabajadores de pytest-xdist en test-fast. Con 0 corre en un solo proceso (#491).
TEST_WORKERS ?= 2
NATIVE_JOBS ?= 2
BUILD := $(CURDIR)/build/native
DOCS_OUT ?= $(CURDIR)/build/docs
MONITOR_ARGS ?= --watch $(CURDIR)/reports --once

# Artefactos nativos que leen las pruebas, con las rutas que deja `make native-build`. Solo
# se declaran los que existen: una ruta declarada que no existe hace fallar la prueba.
native_var = $(shell for artifact in "$(BUILD)"/$(2); do \
	if test -f "$$artifact"; then printf '$(1)="%s"' "$$artifact"; break; fi; done)
NATIVE_ENV := $(call native_var,MARS_TITAN_NATIVE_LIBRARY,v15-release/libmars_titan_simulation.so) $(call native_var,MARS_TITAN_WAVE4_NATIVE_LIBRARY,v15-release/libv15_wave4_sim_upgrade.so)
CPU_ENV := OMP_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
CUDA_ENV := OMP_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) CUDA_VISIBLE_DEVICES=0 \
	CUBLAS_WORKSPACE_CONFIG=:4096:8 MARS_TITAN_REQUIRE_CUDA=1 PYTHONDONTWRITEBYTECODE=1 $(NATIVE_ENV)
SUITE_PARTS := v15 models data simulation ops calibration training evaluation

.DEFAULT_GOAL := help
.PHONY: help setup check lint test-v15 test-fast test test-native test-cuda native-build docs monitor audit-z3 audit-oracles audit-deps

help: ## Lista los objetivos
	@awk -F':.*## ' '/^[a-z0-9-]+:.*## / {printf "  %-13s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Crea el entorno bloqueado con todos los extras (uv sync --locked --all-extras)
	$(UV) sync --locked --all-extras

lint: ## Ruff (reglas canónicas V15 y formato en ficheros .py modificados)
	$(RUN) ruff check src/mars_titan/v15 src/mars_titan/ops tests/v15 tests/ops scripts/v15_live_tui_monitor.py scripts/run_wave3c_5family_mastery_campaign.py scripts/run_wave3d_5family_mastery_campaign.py scripts/run_wave3e_wave4_wave4b_real_oos_eval.py scripts/run_wave3f_5family_predictive_breakthrough_campaign.py
	@changed=$$(git diff --name-only --diff-filter=ACMR HEAD -- '*.py'); \
	if test -n "$$changed"; then \
		$(RUN) ruff format --check $$changed; \
	fi

check: lint test-fast ## Comprobaciones obligatorias antes de abrir una PR

test-v15: ## Suite canónica V15 y perfiles Blackwell FP32 en CPU con -W error
	$(CPU_ENV) $(RUN) pytest -q -p no:cacheprovider -n $(TEST_WORKERS) -W error tests/v15 tests/ops

test-fast: ## Pruebas rápidas en CPU con pytest-xdist, sin las lentas, las nativas ni las de CUDA
	$(CPU_ENV) $(RUN) pytest -q -p no:cacheprovider -n $(TEST_WORKERS) --dist loadfile \
		-m "not slow and not native and not cuda" $(addprefix tests/,$(SUITE_PARTS))

test: ## Suite CPU completa por carpetas canónicas, con los binarios de native-build si existen
	@set -e; for part in $(SUITE_PARTS); do \
		echo "== tests/$$part"; \
		$(CPU_ENV) $(NATIVE_ENV) $(RUN) pytest -q -rs tests/$$part; \
	done; \
	root_tests="$(wildcard tests/test_*.py tests/*_test.py)"; \
	if test -n "$$root_tests"; then \
		$(CPU_ENV) $(NATIVE_ENV) $(RUN) pytest -q -rs $$root_tests; \
	fi

native-build: ## Compila los motores C++20 canónicos V15 y libmars_titan_simulation
	cmake -S native -B $(BUILD)/v15-release -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMARS_TITAN_NATIVE_ARCH=ON
	cmake --build $(BUILD)/v15-release -j $(NATIVE_JOBS)
	@if [ ! -d "$(BUILD)/native-release" ] || [ -L "$(BUILD)/native-release" ]; then \
		ln -sfn v15-release "$(BUILD)/native-release"; \
	fi

test-native: native-build ## Ejecuta las pruebas CTest de los motores C++20 canónicos V15 en CPU
	$(CPU_ENV) ctest --test-dir $(BUILD)/v15-release --output-on-failure -j 1

test-cuda: ## Ejecuta las pruebas marcadas con cuda sobre cuda:0
	$(CUDA_ENV) $(RUN) pytest -q -rs -m cuda $(addprefix tests/,$(SUITE_PARTS))

docs: ## Pruebas de la web del observatorio (bibliografía legacy en Wave 1 archivada en 2b5633a7)
	node --test site/tests/*.test.mjs

monitor: ## Lanza el monitor TUI local fuera de proceso (0.0% carga GPU; usa MONITOR_ARGS=--once)
	$(CPU_ENV) $(UV) run --locked --all-extras --group dev-monitor \
		python scripts/v15_live_tui_monitor.py $(MONITOR_ARGS)

audit-z3: ## Ejecuta pruebas formales SMT Z3 y máquinas de estados Hypothesis en CPU
	$(CPU_ENV) $(UV) run --locked --all-extras --group dev-verify \
		pytest -q -p no:cacheprovider -W error \
		tests/v15/test_v15_tooling_and_oracles.py tests/ops/test_wave3i_autosize_v15_5.py -k "z3 or smt or stateful"

audit-oracles: ## Verifica paridad frente a referencias matemáticas externas (scoringrules, arch, clarabel)
	$(CPU_ENV) MARS_TITAN_REQUIRE_REFERENCE=1 $(UV) run --locked --all-extras \
		--group dev-verify --group reference \
		pytest -q -p no:cacheprovider -W error \
		tests/v15/test_v15_tooling_and_oracles.py -k "oracle or scoringrules or arch or clarabel"

audit-deps: ## Audita integridad del lockfile, vulnerabilidades CVE (pip-audit) y políticas del repositorio
	$(CPU_ENV) $(UV) lock --check
	$(CPU_ENV) $(UV) export --frozen --no-emit-project --no-hashes --no-annotate --all-extras \
		--group dev --group dev-prof --group dev-monitor --group dev-verify --group reference \
		| grep -v '^--' | sed 's/+cu[0-9]*//g' | $(UV) run --locked --group dev-verify pip-audit --strict --no-deps --disable-pip -r /dev/stdin \
		--ignore-vuln PYSEC-2026-4403 --ignore-vuln PYSEC-2026-4404 \
		--ignore-vuln PYSEC-2026-4405 --ignore-vuln PYSEC-2026-4406
	$(CPU_ENV) $(RUN) python scripts/check_repository.py
