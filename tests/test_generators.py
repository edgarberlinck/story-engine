import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile
from PIL import Image

from generators import av
from generators.common import ffmpeg
from generators.image import _fit_reference
from generators.video import fit_frame


class FrameTests(unittest.TestCase):
    def test_fit_frame_never_distorts(self):
        frame = fit_frame(Image.new("RGB", (1024, 1024), "red"))
        self.assertEqual(frame.size, (832, 480))
        self.assertEqual(frame.getpixel((0, 240)), (255, 0, 0))

    def test_references_are_downscaled_to_multiples_of_16(self):
        image = _fit_reference(Image.new("RGB", (2000, 1000)))
        self.assertEqual(image.size, (512, 256))


class AudioMuxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "video.mp4"
        subprocess.run(
            [ffmpeg(), "-loglevel", "error", "-f", "lavfi", "-i",
             "color=c=blue:s=64x64:d=2:r=24", "-pix_fmt", "yuv420p", str(self.video)],
            check=True,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def wav(self, name, seconds):
        path = self.dir / name
        soundfile.write(path, np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
        return path

    def test_sound_keeps_video_length(self):
        out = av.add_audio(self.video, self.dir / "out.mp4", sound=self.wav("s.wav", 5))
        self.assertAlmostEqual(av.duration(out), 2.0, delta=0.15)
        self.assertTrue(av._has_audio(out))

    def test_speech_loops_video_to_speech_length_and_mixes_existing_audio(self):
        spoken = av.add_audio(
            self.video, self.dir / "spoken.mp4", speech=self.wav("v.wav", 5), loop_video=True
        )
        self.assertAlmostEqual(av.duration(spoken), 5.0, delta=0.15)
        mixed = av.add_audio(spoken, self.dir / "mixed.mp4", sound=self.wav("s.wav", 5))
        self.assertAlmostEqual(av.duration(mixed), 5.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
