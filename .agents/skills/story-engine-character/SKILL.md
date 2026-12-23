---
name: story-engine-character
description: Generate a multi-view character design sheet (PNG) with the local Story Engine, from a text description and optionally a reference image of the character. Use when asked for a character sheet, character design or turnaround.
---

# Story Engine: character sheet

Operation `character` returns a PNG: a multi-view character design sheet (full-body front, side and back views plus a detailed face view) on a plain background.

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | Appearance, outfit, style |
| `name` | no | Shown on the sheet. Do not invent a canonical name |
| `reference` | no | Image of the character (absolute path in MCP, base64/data URL in REST). Keeps the identity using FLUX.2 Klein (about 15 s) |
| `model` | no | `flux_dev` (default without a reference; about 1-3 min) or `flux_klein`. A reference requires `flux_klein` |

MCP: `character(prompt="red-haired pilot in a leather jacket, comic style", name="Joana", reference="/abs/joana.jpg", output_path="/abs/out/")`

REST: `POST /character` with `{"prompt": "...", "name": "Joana", "reference": "<base64>"}` returns `image/png`.

Sheets made here are the inputs for the `scene` and `video` operations (`characters: [{name, image}]`). Identity and style can drift; report it honestly.

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
