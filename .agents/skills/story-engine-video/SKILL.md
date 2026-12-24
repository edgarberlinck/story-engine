---
name: story-engine-video
description: Generate a video with sound (MiniMax-H3) with the local Story Engine, from a prompt and optionally a first-frame image, character sheets, dubbed dialogue and background music. Use when asked to animate an image or characters, or to make a clip with dialogue, sound effects or music.
---

# Story Engine: video

Operation `video` returns a 768x448 (or 1312x768 with `upscale`), 24 fps MP4. MiniMax-H3 generates the picture and its sound together: sound effects and ambience described in the prompt, and dialogue written in quotes is spoken (any language).

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes, unless `shots` | Action, camera, sounds and quoted dialogue: `Joana waves at the camera, street market noise. Joana says: "Oi, Marcão!"` |
| `duration` | no | Seconds, 5-60 (default 10). Over 15 s, split into equal shots that continue from each other |
| `shots` | instead of `prompt` | Up to 4 `{prompt, duration}` (5-15 s each), one prompt per shot, each continuing from the previous last frame |
| `reference` | no | First frame (scaled and center-cropped to 768x448) |
| `end_reference` | no | Last frame of the video |
| `characters` | no | `{name, image}` sheets. With them, a first frame is composed from the sheets (and `reference`, if given). Name the characters in the prompt |
| `speech` | no | Up to 8 lines `[{text, voice, language?="English"}]` in speaking order. Each is spoken in a voice designed from `voice` ("warm Brazilian woman in her 30s"; the same description gives the same voice) and dubbed where the characters talk. `text` may carry cues such as `[laughs]` |
| `music` | no | Background music description ("playful jazzy office comedy music"), ducked under the dialogue |
| `upscale` | no | `true` re-draws the video at 1312x768 (sharper; about 4 more minutes per second of video) |
| `seed` | no | Reproducibility |

Without `speech`, the voices are H3's own. With `speech` on a single shot, lines that are not quoted in the prompt are appended so mouths move. With `shots`, quote each shot's lines in its prompt.

Limits: one request is at most 60 s. For longer videos, make several requests (use a frame from the previous result, or `characters`, as the next `reference`) and join them; drift grows with each continued shot, so re-anchor with character sheets.

Timing (Apple M5 Pro): about 2 minutes of generation per second of video (a 10 s clip takes about 20 min; the first video also prepares the text encoder). Dubbing adds about 1 min per line, music 2-3 min, `upscale` about 4 min per second of video. Tell the user before starting. With MCP, expect a `job_id` and keep polling `job(job_id)`. With REST, always use `POST /jobs/video`.

MCP: `video(prompt="Joana waves at the camera in a busy market. Joana says: \"Oi, Marcão!\"", duration=10, reference="/abs/frame.png", speech=[{"text": "Oi, Marcão!", "voice": "warm Brazilian woman", "language": "Portuguese"}], music="light acoustic guitar", output_path="/abs/out/")`

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL images, never file paths. Encode files with `base64 -i file.png`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
