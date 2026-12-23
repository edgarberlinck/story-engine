---
name: story-engine-scene
description: Compose a still scene (PNG) with the local Story Engine from a prompt plus a scene reference image and/or named character sheets. Use when asked to draw characters together in a setting or to restyle or extend a reference image.
---

# Story Engine: scene

Operation `scene` returns a PNG composed by FLUX.2 Klein (about 15 s) from at least one image.

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | Refer to characters by name: "Joana hands Marcão Babuino a map" |
| `reference` | one of these | Scene, layout or style reference |
| `characters` | one of these | Up to 6 `{name, image}` character sheets |
| `width`, `height` | no | Multiples of 16, default 1024. Use 832x480 for a future video start frame |
| `seed` | no | Reproducibility |

Images are absolute paths in MCP and base64/data URLs in REST.

MCP: `scene(prompt="Joana and Marcão laughing at a cafe table", characters=[{"name": "Joana", "image": "/abs/joana.png"}, {"name": "Marcão", "image": "/abs/marcao.png"}], width=832, height=480, output_path="/abs/out/")`

REST: `POST /scene` returns `image/png`.

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
