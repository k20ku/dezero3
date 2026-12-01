.PHONY: kernel lab test lint
.DEFAULT_GOAL := help

kernel: ## install ipython kernel
	uv add --dev ipykernel
	uv run ipython kernel install --user --env VIRTUAL_ENV $(CURDIR)/.venv --name=dezero

lab: ## jupyter lab
	uv run --with jupyter jupyter lab

test: ## test all
	uv run pytest

lint: ## lint
	uv run ruff check .

.PHONY: help 
help: ## Show options
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

