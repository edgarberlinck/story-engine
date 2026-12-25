import asyncio
import base64
import io
import json
import subprocess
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
    def test_character_uses_klein_with_or_without_reference(self):
        with mock.patch("generators.image.text_to_image", side_effect=fake_image) as t2i:
            data, content_type = media.generate_character({"prompt": "a knight", "name": "Ada"})
        self.assertEqual((data, content_type), (b"png", "image/png"))
        self.assertIn("Character design sheet for Ada: a knight", t2i.call_args.args[0])
        with mock.patch("generators.image.image_from_references", side_effect=fake_image) as refs:
            media.generate_character({"prompt": "a knight", "reference": png_base64(), "seed": 3})
        self.assertEqual(len(refs.call_args.args[1]), 1)
        self.assertEqual(refs.call_args.kwargs["seed"], 3)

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

    def test_video_composes_frame_then_dubs_speech_and_adds_music(self):
        with mock.patch("generators.image.image_from_references", side_effect=fake_image) as refs, \
             mock.patch("generators.video.animate", side_effect=fake_file("shot0.mp4")) as animate, \
             mock.patch("generators.audio.speak", side_effect=lambda text, voice, out, **kw: out) as speak, \
             mock.patch("generators.dub.dub", side_effect=fake_file("dubbed.mp4")) as dub, \
             mock.patch("generators.sound.music", side_effect=fake_file("music.wav")) as music, \
             mock.patch("generators.av.duration", return_value=10.0), \
             mock.patch("generators.av.add_music", side_effect=fake_file("final.mp4", b"mp4")) as mix:
            data, content_type = media.generate_video({
                "prompt": "Joana waves at Marcão",
                "reference": png_base64(),
                "characters": [{"name": "Joana", "image": png_base64()}],
                "speech": [{"text": "[laughs] Olá!", "voice": "warm", "language": "Portuguese"},
                           {"text": "Oi", "voice": "deep"}],
                "music": "bossa nova",
            })
        self.assertEqual((data, content_type), (b"mp4", "video/mp4"))
        self.assertEqual(len(refs.call_args.args[1]), 2)
        self.assertEqual((refs.call_args.kwargs["width"], refs.call_args.kwargs["height"]), (768, 448))
        prompt = animate.call_args.args[0]
        self.assertTrue(prompt.endswith('Dialogue, in order: "Olá!" "Oi"'))
        self.assertEqual(animate.call_args.kwargs["first"].name, "frame.png")
        self.assertEqual(animate.call_args.kwargs["seconds"], 10)
        self.assertEqual([c.args[0] for c in speak.call_args_list], ["[laughs] Olá!", "Oi"])
        self.assertEqual(speak.call_args_list[0].kwargs["language"], "Portuguese")
        self.assertEqual([p.name for p in dub.call_args.args[1]], ["line0.wav", "line1.wav"])
        self.assertEqual(dub.call_args.kwargs["texts"], ["[laughs] Olá!", "Oi"])
        self.assertIsNone(dub.call_args.kwargs["language"])
        self.assertEqual(music.call_args.kwargs["seconds"], 10.0)
        self.assertEqual(mix.call_args.args[0].name, "dubbed.mp4")

    def test_long_video_chains_shots_from_the_previous_last_frame(self):
        def shot(prompt, output, **kwargs):
            output.write_bytes(b"mp4")
            return output

        with mock.patch("generators.video.animate", side_effect=shot) as animate, \
             mock.patch("generators.av.last_frame", side_effect=lambda video, out: out) as last, \
             mock.patch("generators.av.concat", side_effect=fake_file("video.mp4", b"joined")) as concat:
            data, _ = media.generate_video({
                "prompt": "rain", "duration": 20, "reference": png_base64(), "end_reference": png_base64(),
            })
        self.assertEqual(data, b"joined")
        calls = animate.call_args_list
        self.assertEqual([c.kwargs["seconds"] for c in calls], [10, 10])
        self.assertEqual(calls[0].kwargs["first"].name, "reference.png")
        self.assertIsNone(calls[0].kwargs["last"])
        self.assertEqual(calls[1].kwargs["first"].name, "shot1-first.png")
        self.assertEqual(calls[1].kwargs["last"].name, "end_reference.png")
        self.assertEqual(last.call_args.args[0].name, "shot0.mp4")
        self.assertEqual(len(concat.call_args.args[0]), 2)

    def test_upscale_conforms_other_videos_and_passes_h3_videos_through(self):
        from generators.common import ffmpeg

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        def clip(name, size, rate):
            path = Path(tmp.name) / name
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
                            "-t", "1", "-pix_fmt", "yuv420p", str(path)], check=True)
            return base64.b64encode(path.read_bytes()).decode()

        def fake_upscale(source, output, **kwargs):
            sources.append(av.video_info(source))
            output.write_bytes(b"up")
            return output

        from generators import av
        for size, rate, expected in (("640x360", 30, (768, 448, 24.0)), ("768x448", 24, (768, 448, 24.0)),
                                     ("360x640", 24, (448, 768, 24.0))):
            sources = []
            with self.subTest(size=size), mock.patch("generators.video.upscale", side_effect=fake_upscale):
                data, content_type = media.generate_upscale({"video": clip(f"{size}.mp4", size, rate)})
            self.assertEqual((data, content_type), (b"up", "video/mp4"))
            self.assertEqual(sources, [expected])

    def test_upscale_rejects_bad_requests(self):
        for payload in ({}, {"video": "not base64!"}, {"video": base64.b64encode(b"text").decode()}):
            with self.subTest(payload=payload), self.assertRaises(media.InvalidRequest):
                media.generate_upscale(payload)
        with mock.patch("generators.av.video_info", return_value=(768, 448, 24.0)), \
             mock.patch("generators.av.duration", return_value=61.0), self.assertRaises(media.InvalidRequest):
            media.generate_upscale({"video": base64.b64encode(b"mp4").decode()})

    def test_video_rejects_bad_requests(self):
        bad = (
            {"prompt": "x", "speech": "hi"},
            {"prompt": "x", "speech": [{"text": "hi"}]},
            {"prompt": "x", "duration": 61},
            {"prompt": "x", "duration": 4},
            {"prompt": "x", "shots": [{"prompt": "a", "duration": 10}]},
            {"shots": [{"prompt": "a", "duration": 16}]},
            {"shots": [{"prompt": "a"}] * 5},
        )
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(media.InvalidRequest):
                media.generate_video(payload)

    def test_sound_music_and_effects(self):
        with mock.patch("generators.sound.music", side_effect=fake_file("sound.wav", b"wav")) as music:
            data, content_type = media.generate_sound({"prompt": "bossa", "music": True, "duration": 30})
        self.assertEqual((data, content_type), (b"wav", "audio/wav"))
        self.assertEqual(music.call_args.kwargs["seconds"], 30)
        with mock.patch("generators.sound.bark", side_effect=fake_file("sound.wav")) as bark:
            media.generate_sound({"prompt": "[sighs]", "preset": "v2/en_speaker_6"})
        self.assertEqual(bark.call_args.kwargs["preset"], "v2/en_speaker_6")
        with self.assertRaisesRegex(media.InvalidRequest, "duration only applies to music"):
            media.generate_sound({"prompt": "[sighs]", "duration": 3})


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

    def test_reuses_a_designed_voice_across_lines(self):
        from generators import audio

        with tempfile.TemporaryDirectory() as tmp:
            def design(text, voice, out, lang):
                out.write_bytes(b"wav")
                return out

            voices = {}
            with mock.patch.object(audio, "_drama_runtime", return_value=(Path("python"), Path("drama"))), \
                 mock.patch.object(audio, "_design_voice", side_effect=design) as designed, \
                 mock.patch("subprocess.run", side_effect=lambda command, check: Path(
                     command[command.index("--output") + 1]).write_bytes(b"wav")):
                for index, voice in enumerate(("boss", "boss", "dev")):
                    audio.speak("Oi", voice, Path(tmp) / f"l{index}.wav", voices=voices)
        self.assertEqual([c.args[1] for c in designed.call_args_list], ["boss", "dev"])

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
