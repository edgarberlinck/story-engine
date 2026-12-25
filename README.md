# Story Engine

![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

Local media generation for other models and agents. Ask for a character sheet,
a scene, a video, a voice or a sound, pass a prompt plus reference images, and get the
file back. There are no projects or stored state: **generate it, hand it to
whoever asked**.

| Operation   | Output | Models |
|-------------|--------|--------|
| `character` | PNG    | FLUX.2 Klein, from text and optionally a reference image |
| `scene`     | PNG    | FLUX.2 Klein, conditioned on a scene reference and/or named character sheets |
| `video`     | MP4    | MiniMax-H3 (MLX): picture and native sound (effects, ambience, dialogue), up to 60 s in shots; optional dubbed dialogue (Drama 3, aligned with Whisper small), and music (Bark) |
| `upscale`   | MP4    | SOLRICKS MiniMax-H3 upscaler (ported to MLX): re-draws an approved video at 1312x768, keeping its audio |
| `voice`     | WAV    | Qwen3-TTS VoiceDesign designs the voice, Fish Audio Drama 3 performs it (inline cues like `[sighs]`) |
| `sound`     | WAV    | Suno Bark: music beds (vocals removed with demucs) and sound effects |

Runs as a background service with an HTTP API (`http://127.0.0.1:8000`, with
a jobs API for long videos) and an MCP server (`story-engine mcp`). The
installer also adds the agent skills from `.agents/skills/`
(`story-engine-character`, `-scene`, `-video`, `-voice`, `-sound`) and registers the MCP
server in Copilot CLI and Codex. See [docs/agent-api.md](docs/agent-api.md) for
the contract, examples, client setup and limitations.

## Install (macOS, Apple Silicon)

Video runs on MLX and the other models on MPS, so Story Engine needs an Apple Silicon
Mac. You also need [Homebrew](https://brew.sh); the installer adds `ffmpeg`,
`python@3.12` and `rust` if they are missing.

```bash
curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
story-engine models          # download the model weights (~150 GB for all)
```

The installer downloads the source of the latest release, creates the Python
environments and compiles the model manager on your machine. Then it starts
the service and registers it to start at every login. It also installs the
agent skills and registers the MCP server in Copilot CLI and Codex.
Everything lives in `~/.story-engine`, the CLI is linked as
`~/.local/bin/story-engine` and its manual as `~/.local/share/man/man1/story-engine.1`.

| Command | Does |
|---------|------|
| `story-engine` | List the commands; `man story-engine` has the full manual (commands, operations, API) |
| `story-engine status` | Service state, API health, running job and its stage, queue |
| `story-engine start` / `stop` / `restart` | Control the service; `stop`/`restart` refuse while a job runs unless `--force` |
| `story-engine log [-n N] [--watch]` | Operations log: requests, job stages and timings, model output |
| `story-engine models [--list]` | Manage and download model weights (TUI) |
| `story-engine update [--check]` | Install the newest release from GitHub |
| `story-engine mcp` | MCP server on stdio (what agents run) |
| `story-engine uninstall` | Remove the service and agent integration; keeps `~/.story-engine` |

### Releases

Every push to `main` that passes lint, tests and the Rust build becomes a
release tagged `v<version>` (semver). `VERSION` holds the base: the first
release is `1.0.0`, later pushes bump the patch (`1.0.1`, `1.0.2`, ...), and
raising `VERSION` (e.g. to `1.1.0`) starts a new line. Releases carry no
binaries; `install.sh` and `story-engine update` build from the tagged source.

## Development

Requires Python 3.12+ for the main env, `python3.12` for the isolated
runtimes and `ffmpeg` on `PATH`.

```bash
make install        # .venv + requirements + model weights + isolated envs
make models-ui      # optional: TUI to inspect/download/delete model weights
make serve          # or: make mcp (models run in-process)
make check          # lint + tests
make package        # source tarball of HEAD to test install.sh locally
```

MiniMax-H3 (`.venv-minimax`, runtime source pinned and patched in `vendor/minimax-h3-mac`) and Drama 3
(`.venv-drama`) pin dependencies that conflict with the main env, so they run as subprocesses from their
own virtualenvs.

## Layout

- `api/media.py`: request validation and orchestration for the five operations
- `api/server.py`, `api/mcp_server.py`, `api/jobs.py`: HTTP and MCP surfaces over a shared job queue
- `.agents/skills/`: skills for Copilot, Codex, Claude Code, opencode
- `generators/`: model backends (`image`, `video`, `audio`, `sound`, `dub`, `av`)
- `models.py`: registry of the models in use (also read by `scripts/install.py` and `dev/models-ui`)
- `service/`: the `story-engine` CLI, launchd agent, environment setup, updates and agent integration
- `scripts/`: model downloads, isolated-env wrappers, release versioning, the Drama 3 runner, the H3 encoder preparation and the H3 upscaler
- `install.sh`, `.github/workflows/release.yml`: installer and release pipeline

## License

[CC BY-NC 4.0](LICENSE.md). Model weights keep their own licenses.
