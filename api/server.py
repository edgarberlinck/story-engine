"""Local HTTP API for stateless media generation."""

import argparse
import base64
import binascii
import io
import json
import logging
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 16 * 1024 * 1024
IMAGE_MODELS = {"flux_dev", "flux_klein", "sdxl"}
SCENE_MODELS = {"flux_dev", "flux_klein", "sdxl"}


class InvalidRequest(ValueError):
    pass


def required_text(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{key} must be a non-empty string")
    return value.strip()


def selected_model(payload, default, supported):
    model = payload.get("model", default)
    if not isinstance(model, str) or model not in supported:
        raise InvalidRequest(f"model must be one of: {', '.join(sorted(supported))}")
    return model


def reference_image(payload, destination):
    encoded = required_text(payload, "image_base64")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequest("image_base64 must contain valid base64") from exc
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            image.convert("RGB").save(destination, format="PNG")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidRequest("image_base64 must contain a valid image") from exc


def generate_character(payload):
    name = required_text(payload, "name")
    prompt = required_text(payload, "prompt")
    model = selected_model(payload, "flux_dev", IMAGE_MODELS)
    from generators.image_generator import generate_images

    sheet_prompt = (
        f"Character design sheet for {name}: {prompt}. "
        "Show the same character in consistent full-body front, side and back "
        "views, with a detailed face view, on a plain background."
    )
    with tempfile.TemporaryDirectory(prefix="story-engine-api-") as directory:
        paths = generate_images(
            sheet_prompt, model_name=model, task_name="character",
            output_dir=directory, save_metrics=False,
            steps=4 if model == "flux_klein" else 30,
        )
        return Path(paths[0]).read_bytes(), "image/png"


def generate_scene(payload):
    prompt = required_text(payload, "prompt")
    model = selected_model(payload, "flux_klein", SCENE_MODELS)
    with tempfile.TemporaryDirectory(prefix="story-engine-api-") as directory:
        reference = Path(directory) / "reference.png"
        reference_image(payload, reference)
        if model == "flux_klein":
            from generators.reference_scene_generator import generate_reference_conditioned_scene

            paths = generate_reference_conditioned_scene(
                prompt, [str(reference)], model_name=model, output_dir=directory
            )
            result = paths[0]
        else:
            from generators.img2img_engine import generate_image_from_reference

            result = generate_image_from_reference(
                str(reference), prompt, model_name=model,
                output_path=str(Path(directory) / "scene.png"),
            )
        return Path(result).read_bytes(), "image/png"


def generate_voice(payload):
    text = required_text(payload, "text")
    prompt = required_text(payload, "prompt")
    language = payload.get("language", "English")
    if not isinstance(language, str) or not language.strip():
        raise InvalidRequest("language must be a non-empty string")
    selected_model(payload, "qwen3_tts_voicedesign", {"qwen3_tts_voicedesign"})
    import soundfile
    from core.voice_engine import VoiceEngine

    engine = VoiceEngine.get_instance()
    if not engine.design_model_available():
        raise RuntimeError("Qwen3-TTS VoiceDesign is not installed")
    samples, sample_rate = engine.generate_designed_voice(text, prompt, language.strip())
    output = io.BytesIO()
    soundfile.write(output, samples, sample_rate, format="WAV")
    return output.getvalue(), "audio/wav"


ROUTES = {
    "/character": generate_character,
    "/scene": generate_scene,
    "/voice": generate_voice,
}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error_response(self, status, message):
        self.respond(status, json.dumps({"error": message}).encode(), "application/json")

    def do_POST(self):
        route = ROUTES.get(self.path)
        if route is None:
            self.error_response(404, "Unknown endpoint")
            return
        if self.headers.get_content_type() != "application/json":
            self.error_response(415, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.error_response(400, "Invalid Content-Length")
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self.error_response(400, "Content-Length is missing or exceeds 16 MiB")
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise InvalidRequest("Request body must be a JSON object")
            body, content_type = route(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, InvalidRequest) as exc:
            self.error_response(400, str(exc))
            return
        except Exception:
            logger.exception("Media generation failed")
            self.error_response(500, "Media generation failed; check server logs")
            return
        self.respond(200, body, content_type)


def main():
    parser = argparse.ArgumentParser(description="Story Engine agent API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with HTTPServer((args.host, args.port), Handler) as server:
        logger.info("Serving on http://%s:%s", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
