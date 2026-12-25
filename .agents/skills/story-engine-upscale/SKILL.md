---
name: story-engine-upscale
description: Upscale a finished video to 1312x768 with the local Story Engine (SOLRICKS MiniMax-H3 upscaler), keeping its audio. Use when asked to upscale, sharpen or deliver in higher resolution a video that is already approved, typically one made with story-engine-video.
---

# Story Engine: upscale

Operation `upscale` re-draws a video at 1312x768, 24 fps, with sharper lines and details, and keeps its audio. Only upscale a video the user has approved: if the take still needs changes, regenerate it with `video` first, since upscaling is slow.

| Field | Required | Notes |
|---|---|---|
| `video` | yes | The MP4 to upscale, at most 60 s. Meant for a 768x448 `video` result; other videos are scaled, center-cropped and resampled to 768x448 (448x768 if portrait) at 24 fps first |
| `seed` | no | Reproducibility |

Timing (Apple M5 Pro): about 4 minutes per second of video (a 10 s clip takes about 40 min, a 60 s video about 4 h). Tell the user before starting. With MCP, expect a `job_id` and keep polling `job(job_id)`. With REST, always use `POST /jobs/upscale`.

MCP: `upscale(video="/abs/out/video-1234.mp4", output_path="/abs/out/")`

## How to call it

Prefer the `story-engine` MCP server. Always pass an absolute `output_path` (a file or an existing directory, e.g. the session files directory) so the result is saved to disk and its `path` is returned instead of base64. Never paste base64 into the chat.

Each tool waits up to `wait_seconds` (default 45). If the result returns `status: "queued"` or `"running"` with a `job_id`, call `job(job_id)` repeatedly until `status` is `"done"`. The `stage` field says what is running. A failed job is a tool error whose message explains why. Jobs run one at a time, and finished jobs are kept only while the service runs. `story-engine log` shows what the service is doing.

If MCP is not available, use the REST API at `http://127.0.0.1:8000` (check with `story-engine status`, start with `story-engine start`). REST accepts only base64 or data-URL files, never file paths. Encode the video with `base64 -i video.mp4`.

- Quick operations: `curl -sf -H "Content-Type: application/json" -d @request.json http://127.0.0.1:8000/<operation> -o <output-file>`
- Long operations: `POST /jobs/<operation>` returns 202 with `{job_id}`. Poll `GET /jobs/<job_id>` until `status` is `done` or `failed`, then download `GET /jobs/<job_id>/result`.
- Errors are JSON `{"error": ...}`: 400 for an invalid request, 500 for a generation failure.

If neither the MCP server nor the API responds, or a model is not installed (the user installs models with `story-engine models`), say so; never claim the generation succeeded. Never download model weights without explicit approval. Verify the output file exists, then show it or give its path. Use only story details the user provided or verified, and ask for essential missing inputs.
