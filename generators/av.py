"""ffmpeg helpers: frames, concatenation and soundtrack mixing."""

import json
import subprocess
from pathlib import Path

from generators.common import ffmpeg

SAMPLE_RATE = 44100
LOUDNESS = "loudnorm=I=-16:TP=-1.5"
TRIM_SILENCE = (
    "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
    "silenceremove=start_periods=1:start_threshold=-45dB,areverse"
)
VIDEO_CODEC = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]
AUDIO_CODEC = ["-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE)]


def _run(*args) -> None:
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-nostdin", *map(str, args)], check=True)


def _probe(*args) -> str:
    ffprobe = Path(ffmpeg()).with_name("ffprobe")
    return subprocess.run(
        [str(ffprobe), "-v", "error", *map(str, args)], check=True, capture_output=True, text=True
    ).stdout


def duration(path: Path) -> float:
    """Media duration in seconds."""
    return float(json.loads(_probe("-show_entries", "format=duration", "-of", "json", path))["format"]["duration"])


def video_info(path: Path) -> tuple[int, int, float]:
    """``(width, height, fps)`` of the first video stream."""
    stream = json.loads(_probe(
        "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", path,
    ))["streams"][0]
    numerator, _, denominator = stream["avg_frame_rate"].partition("/")
    return int(stream["width"]), int(stream["height"]), float(numerator) / float(denominator or 1)


def conform(video: Path, output: Path, width: int, height: int, fps: int) -> Path:
    """Scale and center-crop ``video`` to ``width``x``height`` at ``fps``, keeping its audio."""
    _run(
        "-i", video, "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},fps={fps},setsar=1", *VIDEO_CODEC, *AUDIO_CODEC, output,
    )
    return output


def has_audio(path: Path) -> bool:
    return bool(_probe("-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path).strip())


def last_frame(video: Path, output: Path) -> Path:
    """Save the final frame of ``video`` as an image."""
    _run("-sseof", "-0.5", "-i", video, "-update", "1", "-q:v", "1", output)
    return output


def concat(clips: list[Path], output: Path) -> Path:
    """Join clips with identical size and frame rate, video and audio."""
    if len(clips) == 1:
        return clips[0]
    inputs = [arg for clip in clips for arg in ("-i", clip)]
    streams = "".join(f"[{index}:v][{index}:a]" for index in range(len(clips)))
    graph = f"{streams}concat=n={len(clips)}:v=1:a=1[v][a]"
    _run(*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", *VIDEO_CODEC, *AUDIO_CODEC, output)
    return output


def extract_audio(video: Path, output: Path) -> Path:
    """The audio track as 44.1 kHz stereo WAV."""
    _run("-i", video, "-vn", "-ac", "2", "-ar", SAMPLE_RATE, output)
    return output


def prepare_line(speech: Path, output: Path, tempo: float = 1.0) -> Path:
    """Trim the silence around a spoken line, optionally speed it up, as 44.1 kHz stereo."""
    chain = TRIM_SILENCE + (f",atempo={tempo:.4f}" if tempo != 1.0 else "")
    _run("-i", speech, "-af", chain, "-ac", "2", "-ar", SAMPLE_RATE, output)
    return output


def replace_audio(video: Path, audio: Path, output: Path) -> Path:
    """Use ``audio`` (loudness-normalized) as the soundtrack of ``video``."""
    _run(
        "-i", video, "-i", audio, "-map", "0:v", "-map", "1:a",
        "-af", LOUDNESS, "-c:v", "copy", *AUDIO_CODEC, "-t", f"{duration(video):.3f}", output,
    )
    return output


def add_music(video: Path, music: Path, output: Path, volume: float = 0.3) -> Path:
    """Mix ``music`` under the video's own audio, ducking it while that audio is loud."""
    to_stereo = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    if has_audio(video):
        graph = (
            f"[0:a]{to_stereo},asplit=2[main][key];"
            f"[1:a]{to_stereo},volume={volume}[bed];"
            "[bed][key]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[ducked];"
            f"[main][ducked]amix=inputs=2:duration=first:normalize=0,{LOUDNESS}[a]"
        )
    else:
        graph = f"[1:a]{to_stereo},volume={volume},{LOUDNESS}[a]"
    _run(
        "-i", video, "-i", music, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", *AUDIO_CODEC, "-t", f"{duration(video):.3f}", output,
    )
    return output
