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

Runs as a background service with an HTTP API (`http://127.0.0.1:8000`, with
a jobs API for long videos) and an MCP server (`story-engine mcp`). The
installer also adds the agent skills from `.agents/skills/`
(`story-engine-character`, `-scene`, `-video`, `-voice`) and registers the MCP
server in Copilot CLI and Codex. See [docs/agent-api.md](docs/agent-api.md) for
the contract, examples, client setup and limitations.

## Install (macOS, Apple Silicon)

```bash
curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
story-engine models          # download the model weights
story-engine status          # status | start | stop | restart | log [--watch] | update
```

The service starts at login. Everything lives in `~/.story-engine`; the
operations log is `~/.story-engine/logs/story-engine.log`. Each push to `main`
publishes a new release (semver, starting at 1.0.0) that `story-engine update`
installs.

## Development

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
- `service/`: the `story-engine` CLI, launchd agent, environment setup, updates and agent integration
- `scripts/`: model downloads, isolated-env wrappers, release packaging and the Cosmos/LatentSync runners
- `install.sh`, `.github/workflows/release.yml`: installer and release pipeline

## License

[CC BY-NC 4.0](LICENSE.md). Model weights keep their own licenses.
