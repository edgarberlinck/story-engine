import base64
import http.client
import io
import json
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from api import server


def image_base64():
    output = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode()


class GenerationTests(unittest.TestCase):
    def test_character_passes_sheet_prompt_and_uses_temporary_output(self):
        seen = {}

        def fake_generate(prompt, **kwargs):
            seen.update(prompt=prompt, **kwargs)
            path = Path(kwargs["output_dir"]) / "sheet.png"
            path.write_bytes(b"png")
            return [str(path)]

        fake_module = types.ModuleType("generators.image_generator")
        fake_module.generate_images = fake_generate
        with patch.dict(sys.modules, {"generators.image_generator": fake_module}):
            result = server.generate_character({"name": "Ada", "prompt": "pilot"})
        self.assertEqual(result, (b"png", "image/png"))
        self.assertIn("Ada", seen["prompt"])
        self.assertIn("front, side and back", seen["prompt"])
        self.assertEqual(seen["model_name"], "flux_dev")
        self.assertFalse(seen["save_metrics"])
        self.assertFalse(Path(seen["output_dir"]).exists())

    def test_scene_conditions_on_image_and_cleans_up(self):
        for model in ("flux_klein", "flux_dev", "sdxl"):
            with self.subTest(model=model):
                seen = {}

                def fake_klein(prompt, references, **kwargs):
                    seen["reference"] = references[0]
                    seen["prompt"] = prompt
                    result = Path(kwargs["output_dir"]) / "scene.png"
                    result.write_bytes(b"scene")
                    return [str(result)]

                def fake_img2img(reference, prompt, **kwargs):
                    seen.update(reference=reference, prompt=prompt, **kwargs)
                    Path(kwargs["output_path"]).write_bytes(b"scene")
                    return kwargs["output_path"]

                klein = types.ModuleType("generators.reference_scene_generator")
                klein.generate_reference_conditioned_scene = fake_klein
                img2img = types.ModuleType("generators.img2img_engine")
                img2img.generate_image_from_reference = fake_img2img
                with patch.dict(sys.modules, {
                    "generators.reference_scene_generator": klein,
                    "generators.img2img_engine": img2img,
                }):
                    result = server.generate_scene({
                        "prompt": "cave", "image_base64": image_base64(), "model": model
                    })
                self.assertEqual(result, (b"scene", "image/png"))
                self.assertEqual(seen["prompt"], "cave")
                self.assertFalse(Path(seen["reference"]).exists())

    def test_invalid_images_and_models_are_rejected(self):
        for value in ("not-base64", base64.b64encode(b"not an image").decode()):
            with self.subTest(value=value), self.assertRaises(server.InvalidRequest):
                server.generate_scene({"prompt": "scene", "image_base64": value})
        with self.assertRaises(server.InvalidRequest):
            server.generate_character({"name": "Ada", "prompt": "pilot", "model": "bad"})

    def test_voice_uses_prompt_and_returns_wav(self):
        calls = []

        class FakeEngine:
            def design_model_available(self):
                return True

            def generate_designed_voice(self, *args):
                calls.append(args)
                return [0], 24000

        voice_module = types.ModuleType("core.voice_engine")
        voice_module.VoiceEngine = types.SimpleNamespace(get_instance=FakeEngine)
        soundfile = types.ModuleType("soundfile")
        soundfile.write = lambda output, samples, rate, format: output.write(b"wav")
        with patch.dict(sys.modules, {"core.voice_engine": voice_module, "soundfile": soundfile}):
            result = server.generate_voice({"text": "Hi", "prompt": "warm"})
        self.assertEqual(result, (b"wav", "audio/wav"))
        self.assertEqual(calls, [("Hi", "warm", "English")])


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.HTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.join()
        cls.httpd.server_close()

    def request(self, path, body, content_type="application/json"):
        conn = http.client.HTTPConnection(*self.httpd.server_address)
        try:
            conn.request("POST", path, body, {"Content-Type": content_type})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    def test_binary_response_and_error_handling(self):
        with patch.dict(server.ROUTES, {"/character": lambda payload: (b"png", "image/png")}):
            self.assertEqual(self.request("/character", "{}"), (200, "image/png", b"png"))
        self.assertEqual(self.request("/animate", "{}")[0], 404)
        self.assertEqual(self.request("/character", "{}", "text/plain")[0], 415)
        self.assertEqual(self.request("/character", "{")[0], 400)
        self.assertEqual(self.request("/character", "[]")[0], 400)
        self.assertEqual(self.request("/character", "{}")[0], 400)
        with patch.dict(server.ROUTES, {"/character": lambda payload: (_ for _ in ()).throw(ValueError("secret detail"))}):
            status, _, body = self.request("/character", "{}")
            self.assertEqual(status, 500)
            self.assertNotIn(b"secret detail", body)


if __name__ == "__main__":
    unittest.main()
