# Story Engine - Agent Documentation

Story Engine is a stateless, local media-generation service for other models
and agents. Every request carries a prompt plus optional reference images and
returns the generated file. There are no projects, database or saved state.

## Structure

- `api/media.py`: the contract. Validates payloads and orchestrates
  `generate_character`, `generate_scene`, `generate_video` and `generate_voice`.
- `api/jobs.py`: single-worker job queue shared by both surfaces (status, stage, result).
- `api/server.py`: HTTP API (`POST /<op>` sync, `POST /jobs/<op>` + `GET /jobs/<id>[/result]`, `GET /health`; base64 images only).
- `api/mcp_server.py`: MCP tools with the same contract (also accepts absolute
  file paths and `output_path`; long calls return a job id polled with the `job` tool).
  Launched by `scripts/run_agent_mcp.py`, which keeps stdout clean for the protocol.
- `.agents/skills/`: skills for agents (character, scene, video, voice);
  `scripts/integrate.py` (`make integrate`) installs them and registers the MCP server.
- `generators/`: model backends. `image.py` (FLUX.1-dev, FLUX.2 Klein),
  `video.py` (Cosmos 3 Nano via `.venv-cosmos-mlx`), `audio.py` (Qwen3-TTS
  VoiceDesign designs voices, Fish Audio Drama 3 via `.venv-drama` performs them;
  Stable Audio Open), `lipsync.py` (LatentSync 1.6 via
  `.venv-latentsync`), `av.py` (ffmpeg muxing/mixing).
- `models.py`: registry of the models in use. Its layout is parsed by the Rust
  TUI in `dev/models-ui` and by `scripts/install.py`; keep the format.
- `docs/agent-api.md`: contract, examples and limitations.

## Rules

- Models load per request and are released afterwards; never keep global pipelines.
- Generators import heavy libraries lazily so the API and tests start fast.
- Only models actually used by an operation belong in `models.py`.
- Report progress inside operations with `media._stage(...)`; keep skills in sync with the contract.

## Commands

- `make test`: unit tests (generators are mocked; ffmpeg muxing runs for real)
- `make serve` / `make mcp`: run the HTTP API / MCP server
- `make integrate`: install skills and register the MCP server in local agents
- `make package`: source tarball of HEAD for testing `install.sh` (CI tags a release on every push to main)
- `make check`: lint and tests
- `make models`, `make models-ui`: download or manage weights
- `make setup-cosmos-mlx-env`, `make setup-drama-env`, `make setup-latentsync-env`: isolated runtimes
