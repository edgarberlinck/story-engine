# Makefile for Story Engine Project

# Default target
.PHONY: help
help:
	@echo "Available commands:"
	@echo "  make test     - Run all tests"
	@echo "  make write    - Launch the app for writing (Writing tab is the default)"
	@echo "  make watch    - Watch for test changes"
	@echo "  make install  - Install dependencies and download models"
	@echo "  make models   - Download models only"
	@echo "  make models-ui - Interactive TUI to manage model downloads"
	@echo "  make benchmark-image - Run image generation benchmark suite"
	@echo "  make benchmark-video - Run image-to-video generation benchmark suite"
	@echo "  make benchmark-video-cosmos IMAGE=<path> - Run Cosmos benchmark on an image"
	@echo "  make benchmark-video-cosmos-mlx IMAGE=<path> - Run Cosmos MLX/Metal benchmark on an image"
	@echo "  make benchmark-face  - Run face recognition benchmark (writes report)"
	@echo "  make benchmark-face-sdxl - Run face recognition benchmark with SDXL"
	@echo "  make benchmark_fullbody_recognition - Run full body face recognition benchmark"

# UI targets
.PHONY: ui cli write
ui:
	@echo "Launching Story Engine UI..."
	.venv/bin/python ui/main.py

write:
	@echo "Launching Story Engine — happy writing! (open a project; the Writing tab is first)"
	.venv/bin/python ui/main.py

cli:
	@echo "Story Engine CLI"
	.venv/bin/python cli/main.py --help

# Test target
.PHONY: test
test:
	@echo "Running tests..."
	python -m unittest discover -s . -p "test_*.py" -v

# Watch test target
.PHONY: watch
watch:
	@echo "Watching for test changes..."
	watchmedo shell-command --recursive --command='python -m unittest discover -s . -p "test_*.py" -v' .

# Install dependencies and download models
.PHONY: install
install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt
	@echo "Downloading models..."
	python scripts/install.py

# Download models only
.PHONY: models
models:
	@echo "Downloading models..."
	python scripts/install.py

# Interactive model download manager (Rust TUI)
.PHONY: models-ui
models-ui:
	@cargo build --release --manifest-path dev/models-ui/Cargo.toml
	@./dev/models-ui/target/release/models-ui .

# Run the image generation benchmark suite
.PHONY: benchmark-image
benchmark-image:
	@echo "Running image generation benchmark..."
	python generators/benchmark_image_generator.py

# Run the image-to-video generation benchmark suite
.PHONY: benchmark-video
benchmark-video:
	@echo "Running image-to-video generation benchmark..."
	python generators/benchmark_video_generator.py

	@echo "=== Benchmark Complete ==="

# Cosmos requires a separate dependency profile because its safety checker
# needs Transformers 5, while qwen-tts in requirements.txt pins Transformers 4.
.PHONY: setup-cosmos-env benchmark-video-cosmos setup-cosmos-mlx-env benchmark-video-cosmos-mlx
VIDEO_BENCHMARK_PROMPT ?= Both people walk straight toward the camera for the entire clip, taking several clearly visible forward steps. Their torsos move closer and grow slightly larger in frame, with a gentle walking bob and alternating natural arm swings. Keep both faces, clothes, and hallway unchanged; camera stays fixed. No pointing, talking, waving, or other gestures.
setup-cosmos-env:
	@.venv/bin/python scripts/setup_cosmos_env.py

setup-cosmos-mlx-env:
	@python3.12 scripts/setup_cosmos_mlx_env.py

benchmark-video-cosmos:
	@test -n "$(VIDEO_BENCHMARK_IMAGE)" || (echo "Set VIDEO_BENCHMARK_IMAGE=/path/to/image" >&2; exit 2)
	@$(MAKE) setup-cosmos-env
	.venv-cosmos/bin/python generators/benchmark_video_generator.py \
		--image "$(VIDEO_BENCHMARK_IMAGE)" \
		--prompt "$(VIDEO_BENCHMARK_PROMPT)" \
		$(or $(VIDEO_BENCHMARK_MODELS),cosmos3_nano_i2v)

benchmark-video-cosmos-mlx:
	@test -n "$(VIDEO_BENCHMARK_IMAGE)" || (echo "Set VIDEO_BENCHMARK_IMAGE=/path/to/image" >&2; exit 2)
	@$(MAKE) setup-cosmos-env
	@$(MAKE) setup-cosmos-mlx-env
	.venv-cosmos/bin/python generators/benchmark_video_generator.py \
		--image "$(VIDEO_BENCHMARK_IMAGE)" \
		--prompt "$(VIDEO_BENCHMARK_PROMPT)" \
		cosmos3_nano_mlx_i2v

# Run the face recognition benchmark suite
.PHONY: benchmark-face
benchmark-face:
	@echo "Running face recognition benchmark..."
	python generators/benchmark_face_recognition.py

# Run the face recognition benchmark suite with SDXL
.PHONY: benchmark-face-sdxl
benchmark-face-sdxl:
	@echo "Running face recognition benchmark (SDXL)..."
	python generators/benchmark_face_recognition_sdxl.py

# Run the full body face recognition benchmark suite
.PHONY: benchmark_fullbody_recognition
benchmark_fullbody_recognition:
	@echo "Running full body face recognition benchmark..."
	python generators/benchmark_fullbody_recognition.py

# Clean build artifacts
.PHONY: clean
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -f story_engine.db

# Format code
.PHONY: format
format:
	black .

# All checks
.PHONY: check
check: test
