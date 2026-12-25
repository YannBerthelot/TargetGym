SHELL=/bin/bash
LINT_PATHS=src/ tests/

# Strict CPU isolation -- prevents tests from touching GPU when a live
# experiment is running on this machine. CUDA_VISIBLE_DEVICES="" hides the
# GPU from the CUDA driver entirely so CUDA init can't probe it.
CPU_ENV := CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu

.PHONY: ci ci-lint ci-format-check ci-test help install \
        all all-% figures figures-% videos videos-% tuning tuning-% \
        short-gifs baselines baselines-% \
        time-constants \
        test test-all mypy coverage \
        missing-annotations type lint format check-codestyle commit-checks \
        mypy-all

help:  ## Show this help message
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

install:  ## Create/refresh the dev environment (.venv) with uv
	uv sync --group dev

# ---------------------------------------------------------------------------
# Canonical local-CI -- mirrors .github/workflows/python-app.yml exactly.
# ---------------------------------------------------------------------------

ci: ci-lint ci-format-check ci-docs ci-test  ## Full local CI (matches .github/workflows/python-app.yml)

ci-lint:  ## Ruff over the tree, the same set CI enforces
	uv run --frozen --only-group lint ruff check src/ tests/ scripts/

ci-format-check:  ## ruff format --check on the whole tree
	# --only-group lint installs the linters alone: formatting needs no runtime deps.
	uv run --frozen --only-group lint ruff format --check .

ci-docs:  ## Generated pages are current and the site builds with no dangling links
	uv run python scripts/generate_env_reference.py --check
	uv run python scripts/generate_env_pages.py --check
	uv run python scripts/stamp_env_versions.py --check
	uv run python scripts/generate_physics_facts.py --check
	uv run python scripts/check_doc_drift.py --check
	uv run mkdocs build --strict

# A plain pytest is the small tier in one process (pyproject.toml's addopts).
# Each worker is a JAX process of several GB, so the targets here ask for
# WORKERS of them, 2 unless told otherwise: `make test WORKERS=8` on a machine
# with the memory. tests/conftest.py holds each worker to one compute thread.
WORKERS ?= 2

ci-test:  ## Small then medium tests, as the CI test job runs them
	$(CPU_ENV) uv run pytest -q -n $(WORKERS)
	$(CPU_ENV) uv run pytest -q -m medium -n 2

all:
	uv run python -m target_gym.runners.runners

all-%:
	uv run python -m target_gym.runners.runners --env $*

figures:
	uv run python -m target_gym.runners.runners --only figures

figures-%:
	uv run python -m target_gym.runners.runners --only figures --env $*

videos:
	uv run python -m target_gym.runners.runners --only videos

videos-%:
	uv run python -m target_gym.runners.runners --only videos --env $*

tuning:
	uv run python scripts/tune_pid.py

tuning-%:
	uv run python scripts/tune_pid.py --envs $*

short-gifs:
	uv run python scripts/shorten_gifs.py

baselines:  ## Re-measure the recorded MPC-vs-PID baselines (slow, by hand)
	uv run python scripts/record_baselines.py

baselines-%:  ## Re-measure one environment's recorded baseline
	uv run python scripts/record_baselines.py --envs $*

time-constants:  ## Measure each plant's actuator-to-output time constant
	uv run python scripts/measure_time_constants.py

test:  ## Small tests only, on WORKERS processes
	$(CPU_ENV) uv run pytest --tb=short --disable-warnings -n $(WORKERS)

test-all:  ## Every tier, including the large closed-loop controller checks
	$(CPU_ENV) uv run pytest --tb=short --disable-warnings -m "" -n $(WORKERS)

# Modules that type-check cleanly today and are enforced in CI. Grow this
# list by making a module pass and then adding it; pyproject.toml's [tool.mypy]
# explains why it is not simply the whole tree.
MYPY_PATHS=src/target_gym/registry.py src/target_gym/runners/runners.py

mypy:  ## Type-check the enforced modules (what CI runs)
	uv run mypy $(MYPY_PATHS)

mypy-all:  ## Type-check everything -- exploratory, currently reports ~324
	uv run mypy src/

# pytest-cov supplies the xdist plumbing coverage.py lacks on its own, so this
# runs in parallel and still reports exactly the same total as a serial run --
# 86s rather than 278s, measured. The threshold in pyproject.toml is over the
# small and medium tiers together, which CI enforces.
coverage:  ## Coverage of the small tests alone; CI adds the medium tier and enforces the threshold
	$(CPU_ENV) uv run pytest -q --cov=target_gym --cov-fail-under=0 -n $(WORKERS)

missing-annotations:
	uv run mypy --disallow-untyped-calls --disallow-untyped-defs --ignore-missing-imports src

type: mypy

lint:  ## Ruff over src/ and tests/ (rule set lives in pyproject.toml)
	uv run ruff check ${LINT_PATHS}

format:
	# Sort imports
	uv run ruff check --select I $(LINT_PATHS) --fix
	uv run ruff format $(LINT_PATHS)

check-codestyle:
	# Sort imports
	uv run ruff check --select I ${LINT_PATHS}
	uv run ruff format --check ${LINT_PATHS}

commit-checks: format type lint
