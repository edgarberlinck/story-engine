"""Image generation: FLUX.1 Dev text-to-image and FLUX.2 Klein with references."""

from pathlib import Path

from PIL import Image

from generators.common import local_model_path, release_memory

# Multiple references inflate attention/VAE cost; downscale them first.
MAX_REFERENCE_SIDE = 512
MIN_REFERENCE_SIDE = 64


def _fit_reference(image: Image.Image) -> Image.Image:
    """Downscale to a long side <= 512 with both sides multiples of 16."""
    width, height = image.size
    scale = min(1.0, MAX_REFERENCE_SIDE / max(width, height))
    new_w = max(int(width * scale) // 16 * 16, MIN_REFERENCE_SIDE)
    new_h = max(int(height * scale) // 16 * 16, MIN_REFERENCE_SIDE)
    if (new_w, new_h) != (width, height):
        image = image.resize((new_w, new_h), Image.LANCZOS)
    return image


def text_to_image(
    prompt: str, output: Path, *, model: str = "flux_dev", seed: int = 42,
    width: int = 1024, height: int = 1024,
) -> Path:
    import torch
    from diffusers import Flux2KleinPipeline, FluxPipeline

    from models import get_model_config

    if model == "flux_dev":
        pipeline_cls, steps, guidance = FluxPipeline, 30, 7.5
    elif model == "flux_klein":
        pipeline_cls, steps, guidance = Flux2KleinPipeline, 4, 7.5
    else:
        raise ValueError(f"Unsupported image model: {model}")

    device, dtype = get_model_config("diffusion")
    pipe = None
    try:
        pipe = pipeline_cls.from_pretrained(
            str(local_model_path("diffusion", model)), torch_dtype=dtype
        ).to(device)
        image = pipe(
            prompt,
            generator=torch.Generator(device=device).manual_seed(seed),
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            max_sequence_length=512,
        ).images[0]
    finally:
        del pipe
        release_memory()
    image.save(output)
    return output


def image_from_references(
    prompt: str, references: list[Path], output: Path, *, seed: int = 42,
    width: int = 1024, height: int = 1024,
) -> Path:
    """Render one image conditioned on reference images with FLUX.2 Klein."""
    if not references:
        raise ValueError("At least one reference image is required")
    import torch
    from diffusers import Flux2KleinPipeline

    from models import get_model_config

    images = []
    for path in references:
        with Image.open(path) as image:
            images.append(_fit_reference(image.convert("RGB")))

    device, dtype = get_model_config("diffusion")
    pipe = None
    try:
        pipe = Flux2KleinPipeline.from_pretrained(
            str(local_model_path("diffusion", "flux_klein")), torch_dtype=dtype
        ).to(device)
        image = pipe(
            image=images,
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=4,
            generator=torch.Generator(device=device).manual_seed(seed),
            max_sequence_length=512,
        ).images[0]
    finally:
        del pipe
        release_memory()
    image.save(output)
    return output
