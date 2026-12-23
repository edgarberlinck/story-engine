# Story Engine: local media generation for agents (HTTP API + MCP).
PYTHON ?= .venv/bin/python

.PHONY: help
help:
	@echo "make install               - Create .venv, install dependencies, download models"
	@echo "make models [MODELS=...]   - Download all (or the listed) models"
	@echo "make models-ui             - Interactive TUI to manage model downloads"
	@echo "make setup-cosmos-mlx-env  - Isolated Cosmos 3 MLX runtime (video)"
	@echo "make setup-drama-env       - Isolated Drama 3 MLX runtime (speech)"
	@echo "make setup-latentsync-env  - Isolated LatentSync runtime (lip sync)"
	@echo "make serve                 - Run the HTTP API on 127.0.0.1:8000"
	@echo "make mcp                   - Run the MCP server on stdio"
	@echo "make integrate             - Install skills + register MCP in local agents"
	@echo "make package               - Source tarball of HEAD in dist/ (test install.sh)"
	@echo "make test                  - Run the tests"
	@echo "make lint                  - Lint with Flake8"
	@echo "make check                 - Lint and test"
	@echo "make format                - Format with Black"

.PHONY: install
install:
	test -x $(PYTHON) || python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) scripts/install.py
	$(MAKE) setup-cosmos-mlx-env setup-drama-env setup-latentsync-env

.PHONY: models
models:
	$(PYTHON) scripts/install.py $(MODELS)

.PHONY: models-ui
models-ui:
	@cargo build --release --manifest-path dev/models-ui/Cargo.toml
	@./dev/models-ui/target/release/models-ui .

# Cosmos 3 (MLX), Drama 3 (MLX) and LatentSync pin dependencies that conflict
# with the main environment, so each runs as a subprocess from its own virtualenv.
.PHONY: setup-cosmos-mlx-env setup-drama-env setup-latentsync-env
setup-cosmos-mlx-env:
	@python3.12 scripts/setup_cosmos_mlx_env.py

setup-drama-env:
	@python3.12 scripts/setup_drama_env.py

setup-latentsync-env:
	@python3 scripts/setup_latentsync_env.py

.PHONY: serve mcp
serve:
	$(PYTHON) -m api.server

mcp:
	$(PYTHON) scripts/run_agent_mcp.py

.PHONY: integrate
integrate:
	$(PYTHON) scripts/integrate.py

.PHONY: package
package:
	@mkdir -p dist
	git archive --format=tar.gz --prefix=story-engine/ -o dist/story-engine-src.tar.gz HEAD
	@echo "STORY_ENGINE_TARBALL=$$PWD/dist/story-engine-src.tar.gz STORY_ENGINE_VERSION=0.0.0-local ./install.sh"

.PHONY: test
test:
	$(PYTHON) -m unittest discover -s tests -t . -v

.PHONY: lint check
lint:
	$(PYTHON) -m flake8 --max-line-length 120 api generators scripts service tests models.py

check: lint test

.PHONY: format
format:
	black api generators scripts tests models.py

.PHONY: clean
clean:
	find . -type d -name "__pycache__" -not -path "./.venv*" -prune -exec rm -rf {} +
