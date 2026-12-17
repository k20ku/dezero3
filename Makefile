 .DEFAULT_GOAL := help

.PHONY: kernel
kernel: ## install ipython kernel
	uv add --dev ipykernel
	uv run --dev ipython kernel install --user --env VIRTUAL_ENV $(CURDIR)/.venv --name=dezero

.PHONY: lab
lab: ## jupyter lab
	uv run --dev jupyter lab

.PHONY: tests
tests: ## test all
	uv run --dev pytest

.PHONY: fmt
fmt: ## format codes
	uv run --dev ruff format

.PHONY: lint
lint: ## lint
	uv run --dev ruff check .

.PNONY: sync
sync: ## sync .venv
	uv sync --extra cuda13

.PHONY: help 
help: ## Show options
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

