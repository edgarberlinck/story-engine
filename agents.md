# Story Engine - Agent Documentation

Story Engine is a stateless, local media-generation service for other models
and agents. Every request carries a prompt plus optional reference images and
returns the generated file. There are no projects, database or saved state.

## Structure

- `api/media.py`: the contract. Validates payloads and orchestrates
  `generate_character`, `generate_scene`, `generate_video`, `generate_voice` and `generate_sound`.
- `api/jobs.py`: single-worker job queue shared by both surfaces (status, stage, result).
- `api/server.py`: HTTP API (`POST /<op>` sync, `POST /jobs/<op>` + `GET /jobs/<id>[/result]`, `GET /health`; base64 images only).
- `api/mcp_server.py`: MCP tools with the same contract (also accepts absolute
  file paths and `output_path`; long calls return a job id polled with the `job` tool).
  Launched by `scripts/run_agent_mcp.py`, which keeps stdout clean for the protocol.
- `.agents/skills/`: skills for agents (character, scene, video, upscale, voice, sound);
  `scripts/integrate.py` (`make integrate`) installs them and registers the MCP server.
- `generators/`: model backends. `image.py` (FLUX.2 Klein), `video.py`
  (MiniMax-H3 via `.venv-minimax` and `vendor/minimax-h3-mac`; `upscale()` runs
  `scripts/upscale_minimax.py`, an MLX port of the SOLRICKS upscaler, for the `upscale` operation), `audio.py`
  (Qwen3-TTS VoiceDesign designs voices, Fish Audio Drama 3 via `.venv-drama`
  performs them), `sound.py` (Suno Bark music/effects, demucs separation),
  `dub.py` (replaces H3 speech with designed lines, aligned with Whisper small), `av.py` (ffmpeg).
- Official models: MiniMax-H3 (video), Drama 3 (voice), Bark (music/effects).
  FLUX.2 Klein (images/keyframes), Qwen3-TTS VoiceDesign (designs the voice
  Drama 3 clones) and Whisper small (optional, aligns dubbed lines) are auxiliaries, plus the
  optional MiniMax-H3 Upscaler (1312x768).
- `models.py`: registry of the models in use. Its layout is parsed by the Rust
  TUI in `dev/models-ui` and by `scripts/install.py`; keep the format.
- `docs/agent-api.md`: contract, examples and limitations.

## Rules

- Models load per request and are released afterwards; never keep global pipelines.
- Generators import heavy libraries lazily so the API and tests start fast.
- Only models actually used by an operation belong in `models.py`.
- Never run H3 and Drama 3 at the same time (memory); the job queue runs one request at a time.
- Report progress inside operations with `media._stage(...)`; keep skills in sync with the contract.

## Commands

- `make test`: unit tests (generators are mocked; ffmpeg muxing runs for real)
- `make serve` / `make mcp`: run the HTTP API / MCP server
- `make integrate`: install skills and register the MCP server in local agents
- `make package`: source tarball of HEAD for testing `install.sh` (CI tags a release on every push to main)
- `make check`: lint and tests
- `make models`, `make models-ui`: download or manage weights
- `make setup-drama-env`, `make setup-minimax-env`: isolated runtimes
