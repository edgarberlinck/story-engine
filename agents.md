# Story Engine - Agent Documentation

Story Engine is a stateless, local media-generation service for other models
and agents. Every request carries a prompt plus optional reference images and
returns the generated file. There are no projects, database or saved state.

## Structure

- `api/media.py`: the contract. Validates payloads and orchestrates
  `generate_character`, `generate_scene`, `generate_video` and `generate_voice`.
- `api/server.py`: HTTP API (`POST /character|/scene|/video|/voice`, base64 images only).
- `api/mcp_server.py`: MCP tools with the same contract (also accepts absolute
  file paths and `output_path`). Launched by `scripts/run_agent_mcp.py`.
- `generators/`: model backends. `image.py` (FLUX.1-dev, FLUX.2 Klein),
  `video.py` (Cosmos 3 Nano via `.venv-cosmos-mlx`), `audio.py` (Qwen3-TTS
  VoiceDesign, Stable Audio Open), `lipsync.py` (LatentSync 1.6 via
  `.venv-latentsync`), `av.py` (ffmpeg muxing/mixing).
- `models.py`: registry of the models in use. Its layout is parsed by the Rust
  TUI in `dev/models-ui` and by `scripts/install.py`; keep the format.
- `docs/agent-api.md`: contract, examples and limitations.

## Rules

- Models load per request and are released afterwards; never keep global pipelines.
- Generators import heavy libraries lazily so the API and tests start fast.
- Only models actually used by an operation belong in `models.py`.

## Commands

- `make test`: unit tests (generators are mocked; ffmpeg muxing runs for real)
- `make serve` / `make mcp`: run the HTTP API / MCP server
- `make models`, `make models-ui`: download or manage weights
- `make setup-cosmos-mlx-env`, `make setup-latentsync-env`: isolated runtimes
