# Agent API and MCP

Stateless generation for other models: send a prompt plus references, get the
file back. Nothing is stored; temporary files are deleted after each request.

## Images in requests

Every image (`reference`, `characters[].image`) is base64 or a data URL
(`data:image/png;base64,...`). The MCP server also accepts absolute file paths.

`characters` is a list of up to 6 named character sheets:

```json
[{"name": "Joana", "image": "<base64>"}, {"name": "Marcão Babuino", "image": "<base64>"}]
```

Refer to characters by name in the prompt. The model is told which image is
which ("Image 1 is the scene reference. Image 2 is the character sheet of
Joana. ...").

## Operations

| Operation | Fields | Returns |
|-----------|--------|---------|
| `character` | `prompt`, `name?`, `reference?`, `model?` (`flux_dev` \| `flux_klein`) | PNG multi-view character sheet. Without a reference, FLUX.1-dev (default). With one, FLUX.2 Klein keeps the identity of the referenced character. |
| `scene` | `prompt`, `reference?`, `characters?`, `width?`, `height?` (256–2048, multiples of 16, default 1024), `seed?` | PNG composed by FLUX.2 Klein. Needs at least one image. |
| `video` | `prompt`, `reference?`, `characters?`, `speech?`, `sound?`, `seed?` | MP4, 832x480. See below. |
| `voice` | `text` (inline cues like `[sighs]` allowed), `prompt` (voice description), `language?` (default English), `seed?` | WAV: Qwen3-TTS VoiceDesign designs the voice, Fish Audio Drama 3 performs it (Qwen3-TTS alone if Drama 3 is not installed) |

### Video

1. **Start frame:** `reference` is used as the first frame (letterboxed to 832x480,
   never distorted). Without it, a frame is composed from `characters` with
   FLUX.2 Klein. When `reference` is given, `characters` are ignored: Cosmos
   conditions on a single image.
2. **Motion:** Cosmos 3 Nano (MLX) animates the frame following `prompt`:
   48 frames at 24 fps (2 s), 30 steps.
3. **Speech** (optional), `{"text", "voice", "language?", "lip_sync?": true}`:
   the line is spoken in a voice designed from `voice`.
   - `lip_sync: true` (default): LatentSync 1.6 re-renders the mouth of the
     most prominent face. The clip is looped back and forth to the speech
     length (25 fps output). Every frame needs a detectable face of at least
     about 50x80 px; otherwise the request fails, so use `lip_sync: false` for
     wide shots or off-screen narration.
   - `lip_sync: false`: the speech is muxed over the clip, looped to the speech length.
4. **Sound** (optional), a text description of ambient sound or effects
   (Stable Audio Open), generated for the final clip length and mixed under any speech.

## Jobs

Generation runs one request at a time on a single worker (the models share
the GPU); other requests queue. A video takes 10-35 minutes, longer than most
client timeouts, so both surfaces expose jobs. A job reports `job_id`,
`operation`, `status` (`queued`, `running`, `done` or `failed`), `stage` (for
example `animating (Cosmos 3, about 7 min)`), `elapsed_seconds` and, when
finished, `content_type` and `error`. The last 32 finished jobs are kept in
memory until the service restarts.

## HTTP

The installed service listens on `http://127.0.0.1:8000` (host and port can be
changed in `~/.story-engine/config.json`). From a checkout: `make serve`.

| Request | Response |
|---------|----------|
| `GET /health` | `{"status": "ok", "version", "operations": [...], "jobs": {"running": job or null, "queued": n}}` |
| `POST /<operation>` | Waits and returns the file with its `Content-Type` (fine for `voice`, `scene`, `character`) |
| `POST /jobs/<operation>` | `202` with the job and a `Location: /jobs/<id>` header |
| `GET /jobs/<id>` | Job status |
| `GET /jobs/<id>/result` | The file; `409` while running; `400`/`500` with the error if it failed |

Bodies are JSON (≤ 64 MiB) with base64 or data-URL images; file paths are
rejected. Errors are `{"error": "..."}` with 400 (invalid request), 404, 415 or 500.

```bash
IMG=$(base64 -i joana.png)
JOB=$(curl -s localhost:8000/jobs/video -H 'Content-Type: application/json' -d @- <<JSON | jq -r .job_id
{
  "prompt": "Joana waves at the camera and smiles",
  "characters": [{"name": "Joana", "image": "$IMG"}],
  "speech": {"text": "Oi, Marcão!", "voice": "Young Brazilian woman, bright voice", "language": "Portuguese"},
  "sound": "busy street market ambience"
}
JSON
)
until curl -s localhost:8000/jobs/$JOB | grep -q '"done"\|"failed"'; do sleep 15; done
curl -sf localhost:8000/jobs/$JOB/result -o out.mp4
```

## MCP

Stdio server: `story-engine mcp`. It is a thin client of the installed service
(`STORY_ENGINE_URL`, from `config.json`): it reads input files, submits jobs to
the service and writes results to `output_path`, so every agent shares the one
GPU queue and the service log. If the service is down, tools fail with
"run `story-engine start`". From a checkout, `make mcp` runs the models in-process instead.

Tools `character`, `scene`, `video` and `voice` take the same fields plus:

- `output_path`: an absolute file or directory. The result is saved there
  (in a directory, as `<operation>-<job_id>.<ext>`) and its `path` is
  returned. Without it the result comes back as `data_base64`; always set it for video.
- `wait_seconds` (default 45, max 50): how long the tool waits. If the job is
  not done by then, it returns the job (`status` `queued`/`running`) with a
  `next` hint. Call `job(job_id, wait_seconds?)` until `status` is `done`.
  This keeps every call under common client tool timeouts (60 s in Codex).

Failures (invalid input, relative `output_path`, generation errors) are MCP tool errors.

## Client setup

The installer (`story-engine setup --activate`, run on install and update) does this for the
installed service; `make integrate` does the same for a checkout (`--dry-run` to preview):

- symlinks the skills in `.agents/skills/` into `~/.agents/skills` (GitHub
  Copilot CLI, Codex, opencode) and `~/.claude/skills` (Claude Code);
- registers the MCP server (`~/.story-engine/bin/story-engine mcp`) in `~/.copilot/mcp-config.json`
  and `~/.codex/config.toml` (keeps other servers);
- removes the old `story-engine-media` skill.

`story-engine uninstall` removes the skills, MCP entries and the service.

Inside this repository, Copilot also picks up `.github/mcp.json` and `.agents/skills`.

Skills:

| Skill | Use |
|-------|-----|
| `story-engine-character` | Character sheets from text or a reference image |
| `story-engine-scene` | Stills composed from a scene reference and/or named character sheets |
| `story-engine-video` | Animated clips with speech, lip sync and ambient sound |
| `story-engine-voice` | Designed voices / narration (WAV) |

Other clients, with `SE=~/.story-engine/bin/story-engine` (use the expanded absolute path):

- Claude Code: `claude mcp add --scope user story-engine -- $SE mcp`
- VS Code (`.vscode/mcp.json`): `{"servers": {"story-engine": {"type": "stdio", "command": "$SE", "args": ["mcp"]}}}`
- opencode (`opencode.json`): `{"mcp": {"story-engine": {"type": "local", "command": ["$SE", "mcp"]}}}`
- Claude Desktop (`claude_desktop_config.json`): `{"mcpServers": {"story-engine": {"command": "$SE", "args": ["mcp"]}}}`
- Anything else: copy a `SKILL.md` into the agent's instructions and use the HTTP API.

## Cost (M5 Pro, 64 GB)

| Step | Time | Peak memory |
|------|------|-------------|
| Voice (Qwen3-TTS design + Drama 3 4-bit) | ~30 s | ~26 GB |
| Ambient sound, 4 s (Stable Audio Open, 100 steps) | ~1.5 min | moderate |
| Scene / character with references (Klein, 4 steps) | ~10 s | moderate |
| Character without reference (FLUX.1-dev, 30 steps) | minutes | large |
| Video (Cosmos 3 Nano MLX, 2 s) | ~7 min | ~29 GB |
| Lip sync (LatentSync 1.6, MPS FP32) | ~5 min per second of speech | ~11 GB RAM + MPS |

Models load per request and are released afterwards.

## Install and operate

```bash
curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
story-engine models    # download the weights (TUI; `hf auth login` first for gated models)
```

The installer needs macOS on Apple Silicon and Homebrew (it installs `ffmpeg`,
`python@3.12`, `python@3.10` and `rust` if missing). It installs the tagged
source, builds the environments and the model manager locally, into
`~/.story-engine` (`STORY_ENGINE_HOME`):

| Path | Content |
|------|---------|
| `app/<version>/`, `app/current` | Released source (with the compiled `bin/models-ui`); the last 2 versions are kept |
| `.venv`, `.venv-cosmos-mlx`, `.venv-drama`, `.venv-latentsync`, `vendor/` | Python runtimes and LatentSync sources, shared by versions |
| `models/` | Model weights |
| `logs/story-engine.log` | Operations log (requests, job stages, timings, model output), rotated at 20 MB |
| `bin/story-engine` | The CLI, linked from `~/.local/bin/story-engine` |

The service is a launchd agent (`~/Library/LaunchAgents/io.github.edgarberlinck.story-engine.plist`)
that starts at login and restarts if it crashes.

| Command | Effect |
|---------|--------|
| `story-engine status` | Service state, API health, running job and stage, queue |
| `story-engine start` / `stop` / `restart` | Control the service (`stop`/`restart` refuse while a job runs unless `--force`; a stopped service starts again at the next login) |
| `story-engine log [-n N] [--watch]` | Show or follow the operations log |
| `story-engine models [--list]` | Manage and download model weights |
| `story-engine update [--check] [--version X]` | Install the latest (or a given) GitHub release |
| `story-engine mcp` | MCP server on stdio |
| `story-engine uninstall` | Remove the service and agent integration; keeps `~/.story-engine` |

### Releases

Every push to `main` runs `.github/workflows/release.yml`: lint, tests and a
`models-ui` build check, then a GitHub release `v<version>` of that commit with
`install.sh` attached. There are no binaries: installs and updates download the
tag's source archive and build locally.
`VERSION` holds the base version: the first release is `1.0.0`, and each later
push bumps the patch (`1.0.1`, `1.0.2`, ...). Raise `VERSION` (e.g. to `1.1.0`)
to start a new line. To test the installer locally: `make package`, then
`STORY_ENGINE_TARBALL=$PWD/dist/story-engine-src.tar.gz STORY_ENGINE_VERSION=0.0.0-local ./install.sh`.

### From a checkout

```bash
make install                 # main env, weights, and both isolated runtimes
make setup-cosmos-mlx-env    # .venv-cosmos-mlx (python3.12)
make setup-drama-env         # .venv-drama (python3.12)
make setup-latentsync-env    # .venv-latentsync (python3.10) + vendor/LatentSync
```

`ffmpeg` must be on `PATH`. LatentSync downloads its face detector and
`stabilityai/sd-vae-ft-mse` on first run.
