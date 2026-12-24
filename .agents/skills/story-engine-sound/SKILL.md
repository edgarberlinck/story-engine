---
name: story-engine-sound
description: Generate background music or a sound effect (WAV) with the local Story Engine (Suno Bark). Use when asked for a soundtrack, music bed, jingle, laugh, sigh or other short non-verbal sound.
---

# Story Engine: sound

Operation `sound` returns a WAV made by Suno Bark.

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | Music: a description ("playful jazzy office comedy music, pizzicato strings"). Effect: Bark text with cues such as `[laughs]`, `[sighs]`, `[gasps]`, `[clears throat]` or a short exclamation |
| `music` | no | `true` for instrumental music: vocals are removed (demucs) and the clip is looped |
| `duration` | no | Music only: seconds, 1-120 (looped with a crossfade). Default: one Bark clip (~13 s) |
| `preset` | no | Effects only: Bark speaker, e.g. `v2/en_speaker_6`, `v2/pt_speaker_1` |
| `seed` | no | Reproducibility |

Bark is not a full music model: expect short, simple, sometimes lo-fi loops, and effects that are mostly voiced (laughs, sighs, gasps). Ambience and foley inside a scene are better described in the `video` prompt, where MiniMax-H3 generates them in sync. To score a video, use the `music` field of `video` instead.

Timing: about 1-3 minutes. Use `POST /jobs/sound` with REST, or poll `job(job_id)` with MCP.

MCP: `sound(prompt="upbeat retro synthwave", music=true, duration=30, output_path="/abs/out/")`

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
