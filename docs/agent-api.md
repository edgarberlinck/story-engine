# Agent API and MCP

The HTTP and MCP interfaces use local models; they do not call a hosted provider
or save generated characters or scenes to the database. Requests use temporary
files that are removed after the response. Model downloads and caches are
managed separately. Generation is expensive and can require substantial RAM,
GPU memory, model licenses and Hugging Face authentication; Flux Dev is gated.

Install the project's dependencies and selected models (`make install` or
`make models`). VoiceDesign requires the local `qwen3_tts_voicedesign`
checkpoint and the existing voice engine currently uses Apple MPS. Start from
the repository root:

```sh
python -m api.server
```

The server listens on `127.0.0.1:8000` by default; `--host` and `--port`
override these. It has no authentication or TLS: do not expose it to untrusted
networks. It handles one request at a time. Requests are JSON, limited to 16 MiB;
successful responses are raw PNG or WAV bytes, and errors are JSON with an
`error` field. The `model` field uses registry keys, not provider URLs.

```sh
curl -sS http://127.0.0.1:8000/character \
  -H 'Content-Type: application/json' \
  -d '{"name":"Ada","prompt":"an astronaut in a blue suit","model":"flux_dev"}' \
  -o character.png
```

`POST /character`: `name` and `prompt` are required; `model` defaults to
`flux_dev` and may be `flux_dev`, `flux_klein`, or `sdxl`. The character-sheet
layout is prompt-directed and model output is not guaranteed to follow it.

`POST /scene`: `prompt` and `image_base64` (raw base64 of the character image,
not a data URL) are required. `model` defaults to `flux_klein`, whose reference
pipeline conditions on the supplied image. `flux_dev` and `sdxl` use the
existing image-to-image pipeline, which also tries to preserve pose and framing.
Identity consistency is not guaranteed.

```sh
python -c 'import base64,json; print(json.dumps({"prompt":"Ada enters a cave", "image_base64":base64.b64encode(open("character.png","rb").read()).decode()}))' |
  curl -sS http://127.0.0.1:8000/scene -H 'Content-Type: application/json' --data-binary @- -o scene.png
```

`POST /voice`: `text` is the words to speak; `prompt` describes the desired
voice. Optional `language` defaults to `English`; `model` must be
`qwen3_tts_voicedesign`.

```sh
curl -sS http://127.0.0.1:8000/voice \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello there","prompt":"a warm and calm voice","language":"English"}' \
  -o voice.wav
```

## MCP

The stdio MCP server exposes `character`, `scene`, and `voice` tools with the
same fields and defaults. Each returns `content_type` and `data_base64`; decode
the latter to obtain the PNG or WAV. It does not need the HTTP server running.
Generation runs serially within the MCP process.

The shared `.github/mcp.json` configures the `story-engine` local stdio server.
In each checkout or worktree, create `.venv` at the repository root and install
the dependencies there (macOS/Linux):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In the Copilot app, open **Settings > story-engine > Repository customizations
> MCP servers**, click **Refresh**, and review and trust the repository and
server if prompted. Enable the server or its tools if necessary. The command
and script paths in the configuration are relative to the repository workspace;
the `.venv` must exist in the active worktree, not just another checkout.
The server can start without downloaded model weights, but generation needs the
selected model installed locally or available through the Hugging Face cache;
an uncached model may trigger a download. See the model licenses and hardware
requirements before generating. Avoid concurrent HTTP/MCP generation when
memory is limited.

## Experimental video

Cosmos3 Nano and MiniMax-H3 are listed in `models.py`, and their model cards
describe image-to-video support. However, the existing generic benchmark
loader does not implement their model-specific requirements. Cosmos3's
Diffusers pipeline requires `cosmos-guardrail` by default, whose available
versions conflict with the project's pinned Torch or Transformers versions.
MiniMax-H3 requires a modular pipeline, not the legacy `DiffusionPipeline`.
NVIDIA documents Linux and NVIDIA GPUs as the tested Cosmos3 platform.
Consequently neither `/animate` nor an MCP animation tool is exposed until a
compatible dependency stack and real inference can be validated.

Sources: [Cosmos3 model card](https://huggingface.co/nvidia/Cosmos3-Nano),
[Cosmos3 Diffusers pipeline](https://huggingface.co/docs/diffusers/v0.39.0/en/api/pipelines/cosmos3),
[MiniMax-H3 Diffusers pipeline](https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3).
