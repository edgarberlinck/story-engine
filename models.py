"""Model registry for Story Engine.

Only models used by the agent API/MCP live here.
``scripts/install.py`` and the ``dev/models-ui`` TUI read this file; keep the
``MODEL_METADATA`` entry layout (name, type, size, description, repo_id, then
optional revision/include/license_url) because the TUI parses it textually.
``revision`` pins a commit; ``include`` limits the download to matching files.
"""

import torch

# Auxiliary image model: character sheets, scenes and video keyframes, with
# or without reference images.
DIFFUSION_MODELS = {
    "flux_klein": "black-forest-labs/FLUX.2-klein-4B",
}

# Video with native synchronized audio (dialogue, foley, music), run on Apple
# Metal through the minimax-h3-mac MLX runtime (.venv-minimax): the FL2VA
# release supplies the VAEs and text encoder, plus an INT8 DiT and Turbo adapter.
TEXT_TO_VIDEO_MODELS = {
    "minimax_h3": "MiniMaxAI/MiniMax-H3",
    "minimax_h3_int8": "water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8",
    "minimax_h3_turbo": "water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX",
    "minimax_h3_upscaler": "SOLRICKS/MiniMax-H3-Upscaler",
}

# Speech: Qwen3-TTS designs a voice from a description, Drama 3 (.venv-drama)
# clones it and speaks with delivery cues.
TEXT_TO_SPEECH_MODELS = {
    "fish_drama3": "mlx-community/fish-audio-drama-3-4bit",
    "qwen3_tts_voicedesign": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}

# Music, sound effects and non-verbal audio.
MUSIC_MODELS = {
    "bark": "suno/bark",
}

# Auxiliary speech recognition: finds where the video model speaks each line,
# so dubbed lines land on the moving mouths.
SPEECH_TO_TEXT_MODELS = {
    "whisper_small": "openai/whisper-small",
}

MODEL_REGISTRIES = {
    "diffusion": DIFFUSION_MODELS,
    "text_to_video": TEXT_TO_VIDEO_MODELS,
    "text_to_speech": TEXT_TO_SPEECH_MODELS,
    "music": MUSIC_MODELS,
    "speech_to_text": SPEECH_TO_TEXT_MODELS,
}

# Model paths (relative to the data directory)
MODEL_PATHS = {
    "diffusion": "models/diffusion",
    "text_to_video": "models/text_to_video",
    "text_to_speech": "models/text_to_speech",
    "music": "models/music",
    "speech_to_text": "models/speech_to_text",
}

DEFAULT_MODEL_DTYPES = {
    "diffusion": torch.float16,
}

MODEL_METADATA = {
    "flux_klein": {
        "name": "FLUX.2 Klein 4B",
        "type": "diffusion",
        "size": "22GB",
        "description": "Character sheets, scenes and video keyframes, with or without reference images",
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
    },
    "minimax_h3": {
        "name": "MiniMax-H3 (FL2VA assets)",
        "type": "text_to_video",
        "size": "78GB",
        "description": "H3 text encoder and video/audio VAEs; the 33B DiT comes from minimax_h3_int8",
        "repo_id": "MiniMaxAI/MiniMax-H3",
        "include": [
            "FL2VA/model_index.json",
            "FL2VA/tokenizer/**",
            "FL2VA/processor/**",
            "FL2VA/text_encoder/**",
            "FL2VA/video_vae/**",
            "FL2VA/audio_vae/**",
        ],
    },
    "minimax_h3_int8": {
        "name": "MiniMax-H3 DiT INT8 (MLX)",
        "type": "text_to_video",
        "size": "38GB",
        "description": "Calibrated INT8 MLX transformer for the minimax-h3-mac runtime",
        "repo_id": "water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8",
        "revision": "70505b09c80e298e684d798d8e0f946937dcfad4",
    },
    "minimax_h3_turbo": {
        "name": "MiniMax-H3 Turbo adapter (MLX)",
        "type": "text_to_video",
        "size": "1.6GB",
        "description": "Few-step Turbo LoRA (8 denoiser steps) for the minimax-h3-mac runtime",
        "repo_id": "water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX",
        "revision": "9771f9c606a50671bb94ee57191461602f02d1fc",
    },
    "minimax_h3_upscaler": {
        "name": "MiniMax-H3 Upscaler (SOLRICKS)",
        "type": "text_to_video",
        "size": "2.6GB",
        "description": "Latent upscaler and refiner LoRA that re-draw H3 shots at 1312x768",
        "repo_id": "SOLRICKS/MiniMax-H3-Upscaler",
        "revision": "45906eab5ce1693c1327db65775440ce098fe538",
        "include": ["*.safetensors", "LICENSE*", "NOTICE", "manifest.json"],
    },
    "fish_drama3": {
        "name": "Fish Audio Drama 3 (MLX 4-bit)",
        "type": "text_to_speech",
        "size": "24GB",
        "description": "Expressive multi-speaker speech with voice cloning and [cues], run via mlx-audio",
        "repo_id": "mlx-community/fish-audio-drama-3-4bit",
        "revision": "2b0c8028998533972e77359cce56b8bf1c5d6d4a",
        "license_url": "https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE",
    },
    "qwen3_tts_voicedesign": {
        "name": "Qwen3-TTS VoiceDesign 1.7B",
        "type": "text_to_speech",
        "size": "4.2GB",
        "description": "Speech in a new voice designed from a natural-language description (Apache-2.0)",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    },
    "bark": {
        "name": "Suno Bark",
        "type": "music",
        "size": "4.6GB",
        "description": "Background music, sound effects and non-verbal audio (laughs, sighs) from text, MIT",
        "repo_id": "suno/bark",
        "revision": "70a8a7d34168586dc5d028fa9666aceade177992",
        "include": ["*.json", "pytorch_model.bin", "speaker_embeddings/*"],
    },
    "whisper_small": {
        "name": "Whisper small",
        "type": "speech_to_text",
        "size": "1GB",
        "description": "Optional: aligns dubbed lines with the speech MiniMax-H3 generated, MIT",
        "repo_id": "openai/whisper-small",
        "include": ["*.json", "*.txt", "model.safetensors"],
    },
}


def get_device() -> str:
    """Return the best available torch device (mps > cuda > cpu)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_model_config(model_type: str):
    """Return ``(device, torch_dtype)`` for a model type."""
    return get_device(), DEFAULT_MODEL_DTYPES.get(model_type, torch.float32)
