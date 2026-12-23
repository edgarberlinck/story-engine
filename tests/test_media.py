import asyncio
import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

from mcp.server.fastmcp.exceptions import ToolError

from api import jobs, mcp_server, media
from api.server import Handler


def png_base64(color="red", size=(32, 32)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def fake_image(*args, **kwargs):
    output = next(a for a in args if isinstance(a, Path) and a.suffix == ".png"
                  and a.name in {"character.png", "scene.png", "frame.png"})
    output.write_bytes(b"png")
    return output


def fake_file(name, data=b"data"):
    def write(*args, **kwargs):
        output = next(a for a in args if isinstance(a, Path) and a.name == name)
        output.write_bytes(data)
        return output
    return write


class ReferencePromptTests(unittest.TestCase):
    def test_numbers_scene_reference_then_characters(self):
        inputs = media.Inputs(Path("."), Path("ref.png"), [("Joana", Path("a")), ("Marcão", Path("b"))])
        prompt = media.reference_prompt("They dance", inputs)
        self.assertIn("Image 1 is the scene reference", prompt)
        self.assertIn("Image 2 is the character sheet of Joana", prompt)
        self.assertIn("Image 3 is the character sheet of Marcão", prompt)
        self.assertTrue(prompt.endswith("They dance"))
        self.assertEqual(inputs.images, [Path("ref.png"), Path("a"), Path("b")])


class InputTests(unittest.TestCase):
    def test_accepts_data_urls_and_rejects_bad_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = media.read_inputs(
                {"reference": "data:image/png;base64," + png_base64()}, Path(tmp), False
            )
            self.assertTrue(inputs.reference.is_file())
            with self.assertRaisesRegex(media.InvalidRequest, "valid image"):
                media.read_inputs({"reference": base64.b64encode(b"nope").decode()}, Path(tmp), False)

    def test_paths_only_when_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.png"
            path.write_bytes(base64.b64decode(png_base64()))
            payload = {"characters": [{"name": "Joana", "image": str(path)}]}
            with self.assertRaises(media.InvalidRequest):
                media.read_inputs(payload, Path(tmp), False)
            inputs = media.read_inputs(payload, Path(tmp), True)
            self.assertEqual(inputs.characters[0][0], "Joana")

    def test_character_entries_need_name_and_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            for characters in ([{"image": png_base64()}], [{"name": "A"}], ["x"], "x"):
                with self.assertRaises(media.InvalidRequest):
                    media.read_inputs({"characters": characters}, Path(tmp), False)


class OperationTests(unittest.TestCase):
    def test_character_without_reference_uses_flux_dev(self):
        with mock.patch("generators.image.text_to_image", side_effect=fake_image) as t2i:
            data, content_type = media.generate_character({"prompt": "a knight", "name": "Ada"})
        self.assertEqual((data, content_type), (b"png", "image/png"))
        self.assertEqual(t2i.call_args.kwargs["model"], "flux_dev")
        self.assertIn("Character design sheet for Ada: a knight", t2i.call_args.args[0])

    def test_character_with_reference_uses_klein(self):
        with mock.patch("generators.image.image_from_references", side_effect=fake_image) as refs:
            media.generate_character({"prompt": "a knight", "reference": png_base64()})
        self.assertEqual(len(refs.call_args.args[1]), 1)
        with self.assertRaisesRegex(media.InvalidRequest, "flux_klein"):
            media.generate_character({"prompt": "x", "reference": png_base64(), "model": "flux_dev"})

    def test_scene_requires_an_image_and_passes_all_references(self):
        with self.assertRaisesRegex(media.InvalidRequest, "reference and/or characters"):
            media.generate_scene({"prompt": "x"})
        with mock.patch("generators.image.image_from_references", side_effect=fake_image) as refs:
            media.generate_scene({
                "prompt": "Joana greets Marcão", "reference": png_base64(),
                "characters": [{"name": "Joana", "image": png_base64("blue")},
                               {"name": "Marcão", "image": png_base64("green")}],
            })
        self.assertEqual(len(refs.call_args.args[1]), 3)

    def test_video_composes_frame_and_adds_lip_synced_speech_and_sound(self):
        with mock.patch("generators.image.image_from_references", side_effect=fake_image) as refs, \
             mock.patch("generators.video.animate", side_effect=fake_file("video.mp4")) as animate, \
             mock.patch("generators.audio.speak", side_effect=fake_file("speech.wav")) as speak, \
             mock.patch("generators.lipsync.lip_sync", side_effect=fake_file("synced.mp4")) as sync, \
             mock.patch("generators.audio.ambient_sound", side_effect=fake_file("sound.wav")) as sound, \
             mock.patch("generators.av.duration", return_value=3.5), \
             mock.patch("generators.av.add_audio", side_effect=fake_file("final.mp4", b"mp4")) as mix:
            data, content_type = media.generate_video({
                "prompt": "Joana waves",
                "characters": [{"name": "Joana", "image": png_base64()}],
                "speech": {"text": "Olá", "voice": "warm", "language": "Portuguese"},
                "sound": "rain",
            })
        self.assertEqual((data, content_type), (b"mp4", "video/mp4"))
        self.assertEqual(refs.call_args.kwargs["width"], 832)
        self.assertEqual(animate.call_args.args[0].name, "frame.png")
        self.assertEqual(speak.call_args.kwargs["language"], "Portuguese")
        self.assertEqual(sync.call_args.args[0].name, "video.mp4")
        self.assertEqual(sound.call_args.args[1], 3.5)
        self.assertEqual(mix.call_args.args[0].name, "synced.mp4")

    def test_video_with_reference_animates_it_and_speech_without_lip_sync(self):
        with mock.patch("generators.image.image_from_references") as refs, \
             mock.patch("generators.video.animate", side_effect=fake_file("video.mp4")) as animate, \
             mock.patch("generators.audio.speak", side_effect=fake_file("speech.wav")), \
             mock.patch("generators.lipsync.lip_sync") as sync, \
             mock.patch("generators.av.add_audio", side_effect=fake_file("spoken.mp4")) as mix:
            media.generate_video({
                "prompt": "pan", "reference": png_base64(),
                "speech": {"text": "Hi", "voice": "narrator", "lip_sync": False},
            })
        refs.assert_not_called()
        sync.assert_not_called()
        self.assertEqual(animate.call_args.args[0].name, "reference.png")
        self.assertTrue(mix.call_args.kwargs["loop_video"])

    def test_video_rejects_bad_speech(self):
        for speech in ("hi", {"text": "hi"}, {"text": "hi", "voice": "v", "lip_sync": "yes"}):
            with self.assertRaises(media.InvalidRequest):
                media.generate_video({"prompt": "x", "reference": png_base64(), "speech": speech})


def slow_voice(release, data=b"wav"):
    def write(text, voice, output, **kwargs):
        release.wait(5)
        output.write_bytes(data)
        return output
    return write


class SpeechTests(unittest.TestCase):
    def speak(self, runtime, drama_error=None):
        from generators import audio

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "speech.wav"

            def drama(command, check):
                if drama_error:
                    raise drama_error
                Path(command[command.index("--output") + 1]).write_bytes(b"wav")

            with mock.patch.object(audio, "_drama_runtime", return_value=runtime), \
                 mock.patch.object(audio, "_design_voice", side_effect=lambda text, voice, out, lang: out) as design, \
                 mock.patch("subprocess.run", side_effect=drama) as run:
                result = audio.speak("[sighs] Tá foda, bicho.", "tired man", output,
                                     language="Portuguese", seed=7)
            return result, output, design, run

    def test_drama_clones_the_designed_voice_and_keeps_cues(self):
        result, output, design, run = self.speak((Path("python"), Path("drama")))
        sample = design.call_args.args[0]
        self.assertTrue(sample.startswith("Oi!"))
        self.assertEqual(design.call_args.args[1:], ("tired man", output.with_name("speech-voice.wav"), "Portuguese"))
        command = run.call_args.args[0]
        for flag, value in (("--text", "[sighs] Tá foda, bicho."), ("--ref-text", sample), ("--seed", "7")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(result, output)

    def test_without_drama_qwen_speaks_without_cues(self):
        result, output, design, run = self.speak(None)
        run.assert_not_called()
        design.assert_called_once_with("Tá foda, bicho.", "tired man", output, "Portuguese")

    def test_falls_back_to_qwen_when_drama_fails(self):
        import subprocess

        error = subprocess.CalledProcessError(1, "drama")
        result, output, design, run = self.speak((Path("python"), Path("drama")), error)
        self.assertEqual(design.call_args.args[:3], ("Tá foda, bicho.", "tired man", output))
        self.assertEqual(result, output)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, path, payload):
        request = urllib.request.Request(
            self.url + path, json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request)

    def get(self, path):
        return urllib.request.urlopen(self.url + path)

    def test_returns_media_bytes(self):
        with mock.patch("generators.audio.speak", side_effect=fake_file("voice.wav", b"wav")):
            response = self.post("/voice", {"text": "hi", "prompt": "calm"})
        self.assertEqual(response.headers["Content-Type"], "audio/wav")
        self.assertEqual(response.read(), b"wav")

    def test_validation_errors_are_400_and_paths_are_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post("/scene", {"prompt": "x", "reference": "/etc/hosts"})
        self.assertEqual(error.exception.code, 400)
        self.assertIn("base64", json.loads(error.exception.read())["error"])

    def test_job_can_be_polled_while_running_then_fetched(self):
        release = threading.Event()
        with mock.patch("generators.audio.speak", side_effect=slow_voice(release)):
            response = self.post("/jobs/voice", {"text": "hi", "prompt": "calm"})
            self.assertEqual(response.status, 202)
            job = json.loads(response.read())
            self.assertEqual(response.headers["Location"], f"/jobs/{job['job_id']}")
            status = json.loads(self.get(f"/jobs/{job['job_id']}").read())
            self.assertIn(status["status"], {"queued", "running"})
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.get(f"/jobs/{job['job_id']}/result")
            self.assertEqual(error.exception.code, 409)
            release.set()
            jobs.default_queue().get(job["job_id"]).done.wait(5)
        self.assertEqual(json.loads(self.get(f"/jobs/{job['job_id']}").read())["status"], "done")
        result = self.get(f"/jobs/{job['job_id']}/result")
        self.assertEqual((result.headers["Content-Type"], result.read()), ("audio/wav", b"wav"))

    def test_failed_job_reports_error_and_unknown_job_is_404(self):
        job = json.loads(self.post("/jobs/scene", {"prompt": "x"}).read())
        jobs.default_queue().get(job["job_id"]).done.wait(5)
        status = json.loads(self.get(f"/jobs/{job['job_id']}").read())
        self.assertEqual(status["status"], "failed")
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.get(f"/jobs/{job['job_id']}/result")
        self.assertEqual(error.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.get("/jobs/nope")
        self.assertEqual(error.exception.code, 404)


def run(coroutine):
    return asyncio.run(coroutine)


class McpTests(unittest.TestCase):
    def test_saves_to_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("generators.audio.speak", side_effect=fake_file("voice.wav", b"wav")):
            result = run(mcp_server.voice("hi", "calm", output_path=tmp))
            self.assertEqual(result["status"], "done")
            self.assertEqual(Path(result["path"]).read_bytes(), b"wav")
            self.assertTrue(Path(result["path"]).name.startswith("voice-"))

    def test_slow_job_returns_id_then_job_tool_returns_result(self):
        release = threading.Event()
        with mock.patch("generators.audio.speak", side_effect=slow_voice(release)):
            pending = run(mcp_server.voice("hi", "calm", wait_seconds=0))
            self.assertIn(pending["status"], {"queued", "running"})
            self.assertIn("job(", pending["next"])
            release.set()
            result = run(mcp_server.job(pending["job_id"], wait_seconds=5))
        self.assertEqual(base64.b64decode(result["data_base64"]), b"wav")

    def test_errors_and_relative_output_paths_are_tool_errors(self):
        with self.assertRaisesRegex(ToolError, "absolute"):
            run(mcp_server.voice("hi", "calm", output_path="out.wav"))
        with self.assertRaisesRegex(ToolError, "reference and/or characters"):
            run(mcp_server.scene("x"))
        with self.assertRaisesRegex(ToolError, "Unknown"):
            run(mcp_server.job("nope", wait_seconds=0))


class McpServiceProxyTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{self.server.server_port}"
        self.env = mock.patch.dict("os.environ", {"STORY_ENGINE_URL": url})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.server.shutdown()
        self.server.server_close()

    def test_sends_files_as_base64_and_saves_result_locally(self):
        release = threading.Event()

        def slow_image(*args, **kwargs):
            release.wait(5)
            return fake_image(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("generators.image.image_from_references", side_effect=slow_image) as refs:
            sheet = Path(tmp) / "joana.png"
            sheet.write_bytes(base64.b64decode(png_base64()))
            pending = run(mcp_server.scene(
                "Joana waves", characters=[mcp_server.Character(name="Joana", image=str(sheet))],
                output_path=tmp, wait_seconds=0,
            ))
            self.assertIn(pending["status"], {"queued", "running"})
            release.set()
            result = run(mcp_server.job(pending["job_id"], wait_seconds=5))
            self.assertEqual(Path(result["path"]).read_bytes(), b"png")
            self.assertEqual(Path(result["path"]).parent, Path(tmp).resolve())
        self.assertEqual(len(refs.call_args.args[1]), 1)

    def test_service_errors_become_tool_errors(self):
        with self.assertRaisesRegex(ToolError, "reference and/or characters"):
            run(mcp_server.scene("x"))
        with mock.patch.dict("os.environ", {"STORY_ENGINE_URL": "http://127.0.0.1:9"}), \
             self.assertRaisesRegex(ToolError, "story-engine start"):
            run(mcp_server.voice("hi", "calm"))


if __name__ == "__main__":
    unittest.main()
