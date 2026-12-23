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
| `voice` | `text`, `prompt` (voice description), `language?` (default English) | WAV, Qwen3-TTS VoiceDesign |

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

## HTTP

```bash
make serve   # http://127.0.0.1:8000 (python -m api.server --host/--port)
```

`POST /character | /scene | /video | /voice` with a JSON body (≤ 64 MiB).
Success returns the raw file with its `Content-Type`; errors return
`{"error": "..."}` with 400 (invalid request) or 500.

```bash
IMG=$(base64 -i joana.png)
curl -s localhost:8000/video -H 'Content-Type: application/json' -o out.mp4 -d @- <<JSON
{
  "prompt": "Joana waves at the camera and smiles",
  "characters": [{"name": "Joana", "image": "$IMG"}],
  "speech": {"text": "Oi, Marcão!", "voice": "Young Brazilian woman, bright voice", "language": "Portuguese"},
  "sound": "busy street market ambience"
}
JSON
```

## MCP

`.github/mcp.json` launches `.venv/bin/python scripts/run_agent_mcp.py` (stdio).
Tools: `character`, `scene`, `video`, `voice`, with the same fields. Each tool
also takes `output_path` (file or directory): the result is saved there and
the tool returns `{"content_type", "path"}` instead of `{"content_type",
"data_base64"}`. Prefer `output_path` for video. Requests run one at a time.

## Cost (M5 Pro, 64 GB)

| Step | Time | Peak memory |
|------|------|-------------|
| Voice (Qwen3-TTS) | ~10 s | small |
| Ambient sound, 4 s (Stable Audio Open, 100 steps) | ~1.5 min | moderate |
| Scene / character with references (Klein, 4 steps) | ~10 s | moderate |
| Character without reference (FLUX.1-dev, 30 steps) | minutes | large |
| Video (Cosmos 3 Nano MLX, 2 s) | ~7 min | ~29 GB |
| Lip sync (LatentSync 1.6, MPS FP32) | ~5 min per second of speech | ~11 GB RAM + MPS |

Models load per request and are released afterwards.

## Setup

```bash
make install                 # main env, weights, and both isolated runtimes
make setup-cosmos-mlx-env    # .venv-cosmos-mlx (python3.12)
make setup-latentsync-env    # .venv-latentsync (python3.10) + vendor/LatentSync
```

`ffmpeg` must be on `PATH`. LatentSync downloads its face detector and
`stabilityai/sd-vae-ft-mse` on first run.
