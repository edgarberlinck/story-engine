import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile
from PIL import Image

from generators import av, dub, sound
from generators.common import ffmpeg
from generators.image import _fit_reference
from generators.video import fit_frame, shot_lengths
from scripts.upscale_minimax import chunks, redraw_sigmas, target_size


class FrameTests(unittest.TestCase):
    def test_fit_frame_crops_to_the_canvas_without_distorting(self):
        image = Image.new("RGB", (1000, 1000), "red")
        image.paste((0, 0, 255), (0, 0, 1000, 100))
        frame = fit_frame(image)
        self.assertEqual(frame.size, (768, 448))
        self.assertEqual(frame.getpixel((384, 0)), (255, 0, 0))

    def test_references_are_downscaled_to_multiples_of_16(self):
        image = _fit_reference(Image.new("RGB", (2000, 1000)))
        self.assertEqual(image.size, (512, 256))

    def test_shot_lengths(self):
        self.assertEqual(shot_lengths(10), [10])
        self.assertEqual(shot_lengths(20), [10, 10])
        self.assertEqual(shot_lengths(31), [10.33] * 3)


class UpscaleTests(unittest.TestCase):
    def test_target_size_and_redraw_schedule(self):
        self.assertEqual(target_size(768, 448, 768), (1312, 768))
        self.assertEqual([round(s, 2) for s in redraw_sigmas(0.6, 3)], [0.6, 0.48, 0.3, 0.0])

    def test_long_shots_split_into_even_overlapping_chunks(self):
        self.assertEqual(chunks(241, 241, 24), [(0, 241)])
        spans = chunks(361, 241, 24)
        self.assertEqual(spans, [(0, 193), (168, 361)])
        for count in (242, 500, 1000):
            spans = chunks(count, 241, 24)
            self.assertEqual((spans[0][0], spans[-1][1]), (0, count))
            for (_, end), (start, _) in zip(spans, spans[1:]):
                self.assertGreaterEqual(end - start, 24)
            self.assertTrue(all(end - start <= 241 for start, end in spans))


class DubTests(unittest.TestCase):
    RATE = 1000

    def vocals(self, spans, length=10.0):
        audio = np.zeros((int(length * self.RATE), 2), dtype=np.float32)
        for start, end in spans:
            audio[int(start * self.RATE):int(end * self.RATE)] = 0.5
        return audio

    def test_voice_segments_merge_short_pauses_and_drop_blips(self):
        segments = dub.voice_segments(self.vocals([(1, 2), (2.2, 3), (5, 6), (8, 8.1)]), self.RATE)
        self.assertEqual([(round(a, 2), round(b, 2)) for a, b in segments], [(1.0, 3.0), (5.0, 6.0)])
        self.assertEqual(dub.voice_segments(self.vocals([]), self.RATE), [])

    def test_match_lines_prefers_the_clearest_take_and_keeps_order(self):
        heard = "vogues mil esforhos ah e teyre de pra tendra de avembro o cliente espera isso ate o final de dezembro"
        words = [(word, float(index)) for index, word in enumerate(heard.split())]
        words += [("culpa", 30.0), ("a", 31.0), ("infra", 32.0)]
        self.assertEqual(
            dub.match_lines(words, ["O cliente espera isso até o final de dezembro.", "[sighs] Culpa a infra!"]),
            [11.0, 30.0],
        )
        self.assertEqual(dub.match_lines(words, ["Diga EU QUERO"]), [None])
        self.assertEqual(dub.match_lines([], ["Oi"]), [None])

    def test_place_speeds_up_then_starts_earlier_to_fit(self):
        self.assertEqual(dub.place(2.0, 1.5, 10.0, 0.0), (2.0, 1.0))
        self.assertEqual(dub.place(7.0, 3.5, 10.0, 0.0), (7.0, 3.5 / 3.0))
        start, tempo = dub.place(7.0, 4.5, 10.0, 0.0)
        self.assertEqual(tempo, 1.25)
        self.assertAlmostEqual(start, 6.4)
        self.assertEqual(dub.place(7.0, 4.5, 10.0, 6.8)[0], 6.8)

    def test_line_starts_split_at_the_longest_pauses(self):
        segments = [(1.0, 2.0), (2.5, 3.0), (6.0, 7.0), (7.4, 8.0)]
        self.assertEqual(dub.line_starts(segments, 2), [1.0, 6.0])
        self.assertEqual(dub.line_starts(segments, 1), [1.0])
        self.assertEqual(dub.line_starts(segments[:1], 3), [1.0])
        self.assertEqual(dub.line_starts([], 2), [])


class SoundTests(unittest.TestCase):
    def test_loop_crossfades_to_exact_length(self):
        clip = np.ones((400, 2), dtype=np.float32)
        looped = sound.loop(clip, 100, 10)
        self.assertEqual(looped.shape, (1000, 2))
        np.testing.assert_allclose(looped, 1.0, atol=1e-6)


class AvTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def clip(self, name, color, seconds=2, audio=True):
        path = self.dir / name
        args = ["-f", "lavfi", "-i", f"color=c={color}:s=64x64:d={seconds}:r=24"]
        if audio:
            args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
        subprocess.run([ffmpeg(), "-loglevel", "error", *args, "-pix_fmt", "yuv420p", str(path)], check=True)
        return path

    def test_concat_and_last_frame(self):
        joined = av.concat([self.clip("a.mp4", "blue"), self.clip("b.mp4", "red")], self.dir / "ab.mp4")
        self.assertAlmostEqual(av.duration(joined), 4.0, delta=0.15)
        self.assertTrue(av.has_audio(joined))
        with Image.open(av.last_frame(joined, self.dir / "last.png")) as frame:
            red, green, blue = frame.convert("RGB").getpixel((32, 32))
        self.assertGreater(red, 200)
        self.assertLess(blue, 50)

    def test_music_keeps_video_length_with_or_without_audio(self):
        music = self.dir / "music.wav"
        soundfile.write(music, np.full((16000 * 5, 2), 0.1, dtype=np.float32), 16000)
        for audio in (True, False):
            out = av.add_music(self.clip(f"v{audio}.mp4", "blue", audio=audio), music, self.dir / f"m{audio}.mp4")
            self.assertAlmostEqual(av.duration(out), 2.0, delta=0.15)
            self.assertTrue(av.has_audio(out))

    def test_prepare_line_trims_silence_and_speeds_up(self):
        line = self.dir / "line.wav"
        tone = 0.5 * np.sin(np.linspace(0, 2000 * np.pi, 24000)).astype(np.float32)
        soundfile.write(line, np.concatenate([np.zeros(24000, np.float32), tone, np.zeros(24000, np.float32)]), 24000)
        trimmed = av.prepare_line(line, self.dir / "t.wav")
        self.assertAlmostEqual(av.duration(trimmed), 1.0, delta=0.1)
        self.assertEqual(soundfile.info(trimmed).samplerate, 44100)
        faster = av.prepare_line(line, self.dir / "f.wav", 1.25)
        self.assertAlmostEqual(av.duration(faster), 0.8, delta=0.1)


if __name__ == "__main__":
    unittest.main()
