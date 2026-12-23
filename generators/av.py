"""ffmpeg helpers for combining video and audio tracks."""

import json
import subprocess
from pathlib import Path

from generators.common import ffmpeg


def duration(path: Path) -> float:
    """Media duration in seconds (via ffprobe next to ffmpeg)."""
    ffprobe = Path(ffmpeg()).with_name("ffprobe")
    result = subprocess.run(
        [str(ffprobe), "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def add_audio(
    video: Path, output: Path, *, speech: Path | None = None,
    sound: Path | None = None, sound_volume: float = 0.35, loop_video: bool = False,
) -> Path:
    """Write ``video`` with speech and/or ambient sound as its audio track.

    Without ``loop_video`` the output keeps the video's length. With it, the
    video repeats until the speech ends. Existing audio in ``video`` (e.g. the
    lip-synced speech) is kept and mixed with ``sound``.
    """
    tracks = [(0, 1.0)] if _has_audio(video) else []
    extra = [(path, volume) for path, volume in ((speech, 1.0), (sound, sound_volume)) if path]
    tracks += [(index, volume) for index, (_, volume) in enumerate(extra, start=1)]
    if not tracks:
        raise ValueError("No audio to add")

    if loop_video and speech is not None:
        length = duration(speech)
    else:
        length = duration(video)
    graph = ";".join(
        [f"[{index}:a]volume={volume}[a{index}]" for index, volume in tracks]
        + ["".join(f"[a{index}]" for index, _ in tracks)
           + f"amix=inputs={len(tracks)}:duration=longest:normalize=0[aout]"]
    )
    command = [ffmpeg(), "-y", "-loglevel", "error", "-nostdin"]
    command += ["-stream_loop", "-1"] if loop_video else []
    command += ["-i", str(video)]
    for path, _ in extra:
        command += ["-i", str(path)]
    command += [
        "-filter_complex", graph, "-map", "0:v", "-map", "[aout]",
        "-t", f"{length:.3f}",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", str(output),
    ]
    subprocess.run(command, check=True)
    return output


def _has_audio(path: Path) -> bool:
    ffprobe = Path(ffmpeg()).with_name("ffprobe")
    result = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return bool(result.stdout.strip())
