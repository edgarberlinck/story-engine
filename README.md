# Story Engine

![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

Local media generation for other models and agents. Ask for a character sheet,
a scene, a video or a voice, pass a prompt plus reference images, and get the
file back. There are no projects or stored state: **generate it, hand it to
whoever asked**.

| Operation   | Output | Models |
|-------------|--------|--------|
| `character` | PNG    | FLUX.1-dev (text only) or FLUX.2 Klein (with a reference image) |
| `scene`     | PNG    | FLUX.2 Klein, conditioned on a scene reference and/or named character sheets |
| `video`     | MP4    | Cosmos 3 Nano (MLX), plus optional speech (Qwen3-TTS VoiceDesign) with lip sync (LatentSync 1.6) and ambient sound (Stable Audio Open) |
| `voice`     | WAV    | Qwen3-TTS VoiceDesign |

Exposed as an HTTP API (`make serve`, with a jobs API for long videos) and an
MCP server (`make mcp`, also wired in `.github/mcp.json`). `make integrate`
installs the agent skills from `.agents/skills/` (`story-engine-character`,
`-scene`, `-video`, `-voice`) and registers the MCP server in Copilot CLI,
Codex and Claude Code. See [docs/agent-api.md](docs/agent-api.md) for the
contract, examples, client setup and limitations.

## Setup (Apple Silicon)

Requires Python 3.12+ for the main env, `python3.12` and `python3.10` for the
isolated runtimes, `ffmpeg` on `PATH`, and a Hugging Face login for gated
models (FLUX.1-dev, Stable Audio Open).

```bash
make install        # .venv + requirements + model weights + isolated envs
make models-ui      # optional: TUI to inspect/download/delete model weights
make test
```

Cosmos 3 (`.venv-cosmos-mlx`) and LatentSync (`.venv-latentsync`, source in
`vendor/LatentSync`) pin dependencies that conflict with the main env, so they
run as subprocesses from their own virtualenvs.

## Layout

- `api/media.py`: request validation and orchestration for the four operations
- `api/server.py`, `api/mcp_server.py`, `api/jobs.py`: HTTP and MCP surfaces over a shared job queue
- `.agents/skills/`: skills for Copilot, Codex, Claude Code, opencode
- `generators/`: model backends (`image`, `video`, `audio`, `lipsync`, `av`)
- `models.py`: registry of the models in use (also read by `scripts/install.py` and `dev/models-ui`)
- `scripts/`: installers, isolated-env setup and the Cosmos/LatentSync runners

## License

[CC BY-NC 4.0](LICENSE.md). Model weights keep their own licenses.
