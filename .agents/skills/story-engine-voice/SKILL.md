---
name: story-engine-voice
description: Speak a text in a new voice designed from a natural-language description, producing a WAV with the local Story Engine (Qwen3-TTS VoiceDesign + Fish Audio Drama 3). Use when asked for narration, dialogue lines or a character voice.
---

# Story Engine: voice

Operation `voice` returns a mono WAV (44.1 kHz with Drama 3) in under a minute.

| Field | Required | Notes |
|---|---|---|
| `text` | yes | Words to speak, with optional inline delivery cues such as `[sighs]`, `[laughs]`, `[whispers]` where they should happen |
| `prompt` | yes | Voice description: gender, age, accent, tone, pace |
| `language` | no | Default "English". For example Portuguese, Spanish, Chinese, Japanese |
| `seed` | no | Default 42. Change it for another take |

Qwen3-TTS designs the voice from `prompt`; Fish Audio Drama 3 clones it and performs `text`. Without Drama 3 installed, Qwen3-TTS speaks the text and cues are dropped. The voice is designed anew on every call, so the same prompt can sound slightly different. To give a character spoken lines in a clip, use the `speech` field of the `video` operation instead.

MCP: `voice(text="Olá, tudo bom?", prompt="calm Brazilian man, deep voice", language="Portuguese", output_path="/abs/out/")`

REST: `POST /voice` with `{"text": "...", "prompt": "...", "language": "Portuguese"}` returns `audio/wav`.

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
