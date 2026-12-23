import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from generators import benchmark_video_generator as benchmark


class BenchmarkVideoGeneratorTest(unittest.TestCase):
    def test_supplied_image_skips_scene_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "cena5.jpg"
            image_path.write_bytes(b"image")
            with patch.object(
                benchmark, "next_scene_number", return_value=7
            ), patch.object(
                benchmark,
                "generate_benchmark_videos",
                return_value={"cosmos3_nano_i2v": None},
            ) as generate, patch.object(
                benchmark, "ensure_character"
            ) as ensure, patch.object(
                benchmark, "create_validated_scene"
            ) as create_scene:
                benchmark.run_walking_benchmark(
                    project="Test_ui",
                    models=["cosmos3_nano_i2v"],
                    image_path=str(image_path),
                    video_prompt="Two characters walk forward.",
                )

        ensure.assert_not_called()
        create_scene.assert_not_called()
        scene = generate.call_args.args[0]
        self.assertEqual(scene["scene_number"], 7)
        self.assertEqual(scene["image_path"], str(image_path.resolve()))
        self.assertEqual(generate.call_args.args[1], "Two characters walk forward.")


if __name__ == "__main__":
    unittest.main()
