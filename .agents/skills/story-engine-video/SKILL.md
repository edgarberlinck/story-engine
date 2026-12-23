---
name: story-engine-video
description: Animate a scene into a short MP4 with the local Story Engine (Cosmos 3), optionally with a designed voice that is lip-synced and with ambient sound. Use when asked to animate an image or characters, or to make a talking or sound clip.
---

# Story Engine: video

Operation `video` returns an 832x480 MP4 with 2 s of motion animated by Cosmos 3, optionally with sound.

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | Motion and action: "Joana waves and smiles, slow camera push-in" |
| `reference` | one of these | Start frame. When given, `characters` is ignored |
| `characters` | one of these | `{name, image}` sheets. A start frame is composed from them first |
| `speech` | no | `{text, voice, language?="English", lip_sync?=true}`. `voice` describes the voice ("warm Brazilian woman in her 30s"); `text` may carry inline cues such as `[sighs]` |
| `sound` | no | Ambient sound or effects mixed underneath ("busy cafe, cups clinking") |
| `seed` | no | Reproducibility |

Lip sync re-renders the largest face. It needs a clearly visible face of at least about 50x80 px in every frame. Use `lip_sync: false` for wide shots, narration or off-screen speakers. With speech, the clip loops or trims to the speech length.

Timing (Apple M-series): the start frame takes about 15 s, Cosmos about 7 min, lip sync about 4-5 min per second of speech, and sound about 1.5 min. A clip with "Olá, tudo bom?" took about 16 min. Tell the user before starting. With MCP, expect a `job_id` and keep polling `job(job_id)`. With REST, always use `POST /jobs/video`.

MCP: `video(prompt="Joana waves at the camera", reference="/abs/frame.png", speech={"text": "Olá, tudo bom?", "voice": "warm Brazilian woman", "language": "Portuguese"}, sound="quiet cafe ambience", output_path="/abs/out/")`

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
