# Agent API and MCP

Stateless generation for other models: send a prompt plus references, get the
file back. Nothing is stored; temporary files are deleted after each request.

## Images and videos in requests

Every image (`reference`, `characters[].image`) is base64 or a data URL
(`data:image/png;base64,...`). The MCP server also accepts absolute file paths.
The same applies to the `video` of `upscale`.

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
| `character` | `prompt`, `name?`, `reference?`, `seed?` | PNG multi-view character sheet (FLUX.2 Klein). With a reference, the identity of the referenced character is kept. |
| `scene` | `prompt`, `reference?`, `characters?`, `width?`, `height?` (256–2048, multiples of 16, default 1024), `seed?` | PNG composed by FLUX.2 Klein. Needs at least one image. |
| `video` | `prompt` + `duration?` or `shots`, `reference?`, `end_reference?`, `characters?`, `speech?`, `music?`, `seed?` | MP4, 768x448, 24 fps, with sound. See below. |
| `upscale` | `video` (MP4, base64; the MCP server also accepts an absolute path), `seed?` | The same video re-drawn at 1312x768, audio kept. See below. |
| `voice` | `text` (inline cues like `[sighs]` allowed), `prompt` (voice description), `language?` (default English), `seed?` | WAV: Qwen3-TTS VoiceDesign designs the voice, Fish Audio Drama 3 performs it (Qwen3-TTS alone if Drama 3 is not installed) |
| `sound` | `prompt`, `music?` (default false), `duration?` (music only, 1–120 s), `preset?` (effects only, e.g. `v2/en_speaker_6`), `seed?` | WAV from Suno Bark. With `music`, instrumental music (vocals removed with demucs), looped to `duration`. Otherwise a short sound or non-verbal effect (`[laughs]`, `[sighs]`, `[gasps]`, short exclamations), up to ~13 s. |

### Video

MiniMax-H3 (MLX) generates the picture **and** its sound together (effects,
ambience, and speech for dialogue written in quotes in the prompt, in any language).

1. **Shots:** a single `prompt` with `duration` (5–60 s, default 10) is split
   into equal shots of at most 15 s. Or pass `shots`: up to 4
   `{"prompt", "duration"}` (5–15 s each), one prompt per shot. Each shot
   starts from the last frame of the previous one; shots are joined into one MP4.
2. **First frame:** `reference` is the first frame (scaled and center-cropped
   to 768x448). With `characters`, FLUX.2 Klein first composes a frame from
   the reference (if any) and the named sheets. Without images, H3 starts from text.
   `end_reference` is the last frame of the last shot.
3. **Speech** (optional): a list of up to 8 `{"text", "voice", "language?"}`
   lines, in the order they are spoken (a single object is accepted). Each line
   is spoken in a voice designed from `voice` (Qwen3-TTS + Drama 3; the same
   `voice` description reuses the same voice) and dubbed over H3's own speech:
   demucs separates H3's voices from its effects, and each line is placed where
   H3 says it (found by Whisper small; without it, at the start of a burst of
   speech), sped up to 1.25x if needed to fit. With a
   single shot, lines missing from the prompt are appended as quoted dialogue so
   the mouths move. For several shots, quote each shot's lines in its prompt.
4. **Music** (optional): a description of a music bed ("playful jazzy office
   comedy music"). Bark composes it, demucs removes its vocals, it is looped to
   the video length and ducked under the dialogue.

Length and quality: one H3 shot lasts at most 15 s; a request at most 60 s. Longer
videos are made by chaining requests (pass the last frame of one as the
`reference` of the next) and joining them. Consistency drifts with every shot
continued from a last frame, so for long pieces compose a fresh first frame per
shot with `characters`.

### Upscale

A separate step for a video that is already approved (no point upscaling a
take that will be regenerated). `upscale` re-draws the video at 1312x768 with
the SOLRICKS MiniMax-H3 upscaler, ported to MLX: the H3 VAE encodes the video,
a 3D latent upscaler enlarges it, and H3 re-draws it in 3 steps with the
upscaler's refiner LoRA, keeping the video's audio. Lines and details come out
sharper than a plain resize. Input: an MP4 of at most 60 s, meant for a
768x448, 24 fps `video` result; other videos are scaled, center-cropped and
resampled to 768x448 (448x768 if portrait) at 24 fps first. Stretches longer
than 10 s are re-drawn in 10 s chunks with a 1 s cross-fade. About 4 minutes
per second of video (a 10 s clip takes about 40 min); always use the jobs API.

## Jobs

Generation runs one request at a time on a single worker (the models share
the GPU); other requests queue. A video takes about 2 minutes per second of output (20 min for 10 s), longer than most
client timeouts, so both surfaces expose jobs. A job reports `job_id`,
`operation`, `status` (`queued`, `running`, `done` or `failed`), `stage` (for
example `animating shot 1/2, 10 s (MiniMax-H3, about 20 min)`), `elapsed_seconds` and, when
finished, `content_type` and `error`. The last 32 finished jobs are kept in
memory until the service restarts.

## HTTP

The installed service listens on `http://127.0.0.1:8000` (host and port can be
changed in `~/.story-engine/config.json`). From a checkout: `make serve`.

| Request | Response |
|---------|----------|
| `GET /health` | `{"status": "ok", "version", "operations": [...], "jobs": {"running": job or null, "queued": n}}` |
| `POST /<operation>` | Waits and returns the file with its `Content-Type` (fine for `voice`, `scene`, `character`; use jobs for `video` and `upscale`) |
| `POST /jobs/<operation>` | `202` with the job and a `Location: /jobs/<id>` header |
| `GET /jobs/<id>` | Job status |
| `GET /jobs/<id>/result` | The file; `409` while running; `400`/`500` with the error if it failed |

Bodies are JSON (≤ 64 MiB) with base64 or data-URL images; file paths are
rejected. Errors are `{"error": "..."}` with 400 (invalid request), 404, 415 or 500.

```bash
IMG=$(base64 -i joana.png)
JOB=$(curl -s localhost:8000/jobs/video -H 'Content-Type: application/json' -d @- <<JSON | jq -r .job_id
{
  "prompt": "Joana waves at the camera and smiles, busy street market ambience",
  "characters": [{"name": "Joana", "image": "$IMG"}],
  "duration": 10,
  "speech": [{"text": "Oi, Marcão!", "voice": "Young Brazilian woman, bright voice", "language": "Portuguese"}],
  "music": "light acoustic guitar, cheerful"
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

Tools `character`, `scene`, `video`, `voice` and `sound` take the same fields plus:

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
| `story-engine-video` | Videos with native sound, dubbed dialogue and music |
| `story-engine-sound` | Music beds and sound effects (WAV) |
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
| Scene / character (Klein, 4 steps) | ~10-15 s | moderate |
| Video (MiniMax-H3 int8 + turbo LoRA, 9 steps, 768x448) | ~2 min per second of video | ~45 GB |
| Upscale to 1312x768 (latent upscaler + H3 refiner LoRA, 3 steps) | ~4 min per second of video | ~52 GB |
| Text encoder preparation (first video only) | a few minutes | ~30 GB disk |
| Sound / music (Bark + demucs) | ~1-3 min | moderate |
| Dub alignment (demucs + Whisper small, CPU) | ~15 s per shot | small |

Models load per request and are released afterwards.

## Install and operate

```bash
curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
story-engine models    # download the weights (TUI; `hf auth login` first for gated models)
```

The installer needs macOS on Apple Silicon and Homebrew (it installs `ffmpeg`,
`python@3.12` and `rust` if missing). It installs the tagged
source, builds the environments and the model manager locally, into
`~/.story-engine` (`STORY_ENGINE_HOME`):

| Path | Content |
|------|---------|
| `app/<version>/`, `app/current` | Released source (with the compiled `bin/models-ui`); the last 2 versions are kept |
| `.venv`, `.venv-drama`, `.venv-minimax`, `vendor/` | Python runtimes and the MiniMax-H3 MLX runtime sources, shared by versions |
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
make install                 # main env, weights, and the isolated runtimes
make setup-drama-env         # .venv-drama (python3.12)
make setup-minimax-env       # .venv-minimax (python3.12) + vendor/minimax-h3-mac (pinned, patched)
```

`ffmpeg` must be on `PATH`. The first video builds the 8-bit H3 text encoder
(`models/text_to_video/minimax_h3_text_encoder`), and demucs downloads its
weights (~80 MB) on first use.
