"""Model registry for Story Engine.

Only models used by the agent API/MCP live here. ``scripts/install.py`` and the
``dev/models-ui`` TUI read this file; keep the ``MODEL_METADATA`` entry layout
(name, type, size, description, repo_id) because the TUI parses it textually.
"""

import torch

# Text-to-image (character sheets without a reference image).
# Reference-conditioned images (character sheets from a reference, scenes and
# video start frames) use FLUX.2 Klein, the only model here that accepts
# reference images.
DIFFUSION_MODELS = {
    "flux_dev": "black-forest-labs/FLUX.1-dev",
    "flux_klein": "black-forest-labs/FLUX.2-klein-4B",
}

# Image-to-video, run on Apple Metal through an MLX port (.venv-cosmos-mlx).
IMAGE_TO_VIDEO_MODELS = {
    "cosmos3_nano": "nvidia/Cosmos3-Nano",
}

# Speech from a natural-language voice description.
TEXT_TO_SPEECH_MODELS = {
    "qwen3_tts_voicedesign": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}

# Lip sync of generated video to speech (runs from .venv-latentsync).
LIP_SYNC_MODELS = {
    "latentsync_1_6": "ByteDance/LatentSync-1.6",
}

# Ambient sound and sound effects for video soundtracks.
SOUND_EFFECT_MODELS = {
    "stable_audio_open": "stabilityai/stable-audio-open-1.0",
}

MODEL_REGISTRIES = {
    "diffusion": DIFFUSION_MODELS,
    "image_to_video": IMAGE_TO_VIDEO_MODELS,
    "text_to_speech": TEXT_TO_SPEECH_MODELS,
    "lip_sync": LIP_SYNC_MODELS,
    "sound_effects": SOUND_EFFECT_MODELS,
}

# Model paths (relative to project root)
MODEL_PATHS = {
    "diffusion": "models/diffusion",
    "image_to_video": "models/image_to_video",
    "text_to_speech": "models/text_to_speech",
    "lip_sync": "models/lip_sync",
    "sound_effects": "models/sound_effects",
}

DEFAULT_MODEL_DTYPES = {
    "diffusion": torch.float16,
    "sound_effects": torch.float32,
}

MODEL_METADATA = {
    "flux_dev": {
        "name": "FLUX.1 Dev",
        "type": "diffusion",
        "size": "34GB",
        "description": "Text-to-image character sheets (gated: accept the license on Hugging Face)",
        "repo_id": "black-forest-labs/FLUX.1-dev",
    },
    "flux_klein": {
        "name": "FLUX.2 Klein 4B",
        "type": "diffusion",
        "size": "22GB",
        "description": "Reference-conditioned images: sheets from a reference, scenes, video start frames",
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
    },
    "cosmos3_nano": {
        "name": "NVIDIA Cosmos3 Nano",
        "type": "image_to_video",
        "size": "33GB",
        "description": "Image-to-video, run on Apple Metal via the cosmos3-mlx port",
        "repo_id": "nvidia/Cosmos3-Nano",
        "license_url": "https://huggingface.co/nvidia/Cosmos3-Nano",
    },
    "qwen3_tts_voicedesign": {
        "name": "Qwen3-TTS VoiceDesign 1.7B",
        "type": "text_to_speech",
        "size": "4.2GB",
        "description": "Speech in a new voice designed from a natural-language description (Apache-2.0)",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    },
    "latentsync_1_6": {
        "name": "LatentSync 1.6",
        "type": "lip_sync",
        "size": "9GB",
        "description": "ByteDance diffusion lip sync, 512x512 (Apple Silicon fork, ~18GB unified memory)",
        "repo_id": "ByteDance/LatentSync-1.6",
    },
    "stable_audio_open": {
        "name": "Stable Audio Open 1.0",
        "type": "sound_effects",
        "size": "15GB",
        "description": "44.1 kHz ambient sound and effects, up to 47 seconds (gated: accept the license)",
        "repo_id": "stabilityai/stable-audio-open-1.0",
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
