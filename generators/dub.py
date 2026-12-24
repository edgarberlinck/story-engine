"""Re-voice a generated video: replace its native speech with designed voices."""

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from generators import av, sound
from generators.common import DATA_DIR

WINDOW_SECONDS = 0.05
VOICE_THRESHOLD_DB = -30.0
MIN_GAP_SECONDS = 0.35
MIN_SEGMENT_SECONDS = 0.25
MAX_TEMPO = 1.25
LINE_GAP_SECONDS = 0.15
FIRST_LINE_SECONDS = 0.5
WHISPER_MODEL = "whisper_small"
WHISPER_RATE = 16000
MIN_MATCH = 0.55


def voice_segments(vocals: np.ndarray, sample_rate: int) -> list[tuple[float, float]]:
    """Time spans (seconds) where the vocal stem is active."""
    window = int(WINDOW_SECONDS * sample_rate)
    mono = vocals.mean(axis=1) if vocals.ndim == 2 else vocals
    count = len(mono) // window
    if count == 0:
        return []
    rms = np.sqrt(np.mean(mono[: count * window].reshape(count, window) ** 2, axis=1))
    peak = rms.max()
    if peak < 1e-4:
        return []
    active = 20 * np.log10(np.maximum(rms, 1e-10) / peak) > VOICE_THRESHOLD_DB
    segments = []
    start = None
    for index, on in enumerate(np.append(active, False)):
        if on and start is None:
            start = index
        elif not on and start is not None:
            segments.append([start * WINDOW_SECONDS, index * WINDOW_SECONDS])
            start = None
    merged = []
    for segment in segments:
        if merged and segment[0] - merged[-1][1] < MIN_GAP_SECONDS:
            merged[-1][1] = segment[1]
        else:
            merged.append(segment)
    return [(a, b) for a, b in merged if b - a >= MIN_SEGMENT_SECONDS]


def line_starts(segments: list[tuple[float, float]], lines: int) -> list[float]:
    """Where each of ``lines`` spoken lines starts.

    Speech segments are grouped into one group per line by splitting at the
    largest pauses. With fewer segments than lines, the extra lines have no
    start here and are placed after the previous line.
    """
    if not segments:
        return []
    groups = min(lines, len(segments))
    gaps = sorted(
        range(1, len(segments)),
        key=lambda index: segments[index][0] - segments[index - 1][1],
        reverse=True,
    )[: groups - 1]
    return [segments[0][0]] + [segments[index][0] for index in sorted(gaps)]


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.findall(r"[a-z0-9]+", re.sub(r"\[[^\]]*\]", " ", text))


def transcribe(vocals: np.ndarray, sample_rate: int, language: str | None = None) -> list[tuple[str, float]]:
    """``(word, start)`` pairs Whisper hears in a vocal stem; empty if Whisper is not installed."""
    from models import MODEL_PATHS

    path = DATA_DIR / MODEL_PATHS["speech_to_text"] / WHISPER_MODEL
    if not (path / "model.safetensors").is_file():
        return []
    import librosa
    from transformers import pipeline

    mono = vocals.mean(axis=1) if vocals.ndim == 2 else vocals
    audio = librosa.resample(mono.astype(np.float32), orig_sr=sample_rate, target_sr=WHISPER_RATE)
    recognizer = pipeline("automatic-speech-recognition", model=str(path), device="cpu")
    from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

    known = language and language.lower() in TO_LANGUAGE_CODE
    options = {"language": language.lower()} if known else {}
    result = recognizer(audio, return_timestamps="word", generate_kwargs=options)
    words = []
    for chunk in result.get("chunks", []):
        start = chunk["timestamp"][0]
        if start is not None:
            words += [(word, float(start)) for word in _words(chunk["text"])]
    return words


def match_lines(words: list[tuple[str, float]], texts: list[str]) -> list[float | None]:
    """Where each line is spoken in ``words``, in order; None where no span matches well.

    Video models often mumble a line before saying it clearly, so the
    best-matching span wins, not the first one.
    """
    starts = []
    cursor = 0
    for text in texts:
        target = " ".join(_words(text))
        count = len(target.split())
        best = (0.0, 0, 0)
        for index in range(cursor, len(words)):
            for size in range(max(1, count - 2), count + 3):
                if index + size > len(words):
                    break
                spoken = " ".join(word for word, _ in words[index: index + size])
                score = SequenceMatcher(None, target, spoken).ratio()
                if score > best[0]:
                    best = (score, index, size)
        if target and best[0] >= MIN_MATCH:
            starts.append(words[best[1]][1])
            cursor = best[1] + best[2]
        else:
            starts.append(None)
    return starts


def dub(
    video: Path, lines: list[Path], output: Path, *, texts: list[str] | None = None,
    language: str | None = None,
) -> Path:
    """Replace the speech in ``video`` with ``lines``, keeping its effects and music.

    With the ``texts`` of the lines, each one is placed where Whisper hears the
    video model say it; otherwise (or when it is not found) at the start of a
    burst of speech.
    """
    import soundfile

    workdir = output.parent
    track = av.extract_audio(video, workdir / f"{output.stem}-native.wav")
    vocals, rest, sample_rate = sound.separate(track)
    length = len(rest) / sample_rate
    starts = _starts(vocals, sample_rate, len(lines), texts, language)

    mix = rest.astype(np.float32)
    cursor = FIRST_LINE_SECONDS
    earliest = 0.0
    for index, line in enumerate(lines):
        start = starts[index] if starts[index] is not None else cursor
        following = next((value for value in starts[index + 1:] if value is not None), None)
        end = following - LINE_GAP_SECONDS if following is not None else length
        trimmed = av.prepare_line(line, workdir / f"{output.stem}-line{index}.wav")
        start, tempo = place(start, av.duration(trimmed), end, earliest)
        if tempo > 1.0:
            trimmed = av.prepare_line(line, workdir / f"{output.stem}-line{index}-fast.wav", tempo)
        audio, rate = soundfile.read(trimmed, dtype="float32", always_2d=True)
        if rate != sample_rate:
            raise RuntimeError(f"Unexpected sample rate {rate} for a spoken line")
        offset = int(start * sample_rate)
        end = min(len(mix), offset + len(audio))
        if offset < end:
            mix[offset:end] += audio[: end - offset]
        cursor = start + len(audio) / sample_rate + LINE_GAP_SECONDS
        earliest = cursor
    peak = np.abs(mix).max()
    if peak > 1.0:
        mix /= peak
    mixed = workdir / f"{output.stem}-mix.wav"
    soundfile.write(mixed, mix, sample_rate)
    return av.replace_audio(video, mixed, output)


def place(start: float, spoken: float, end: float, earliest: float) -> tuple[float, float]:
    """``(start, tempo)`` for a line of ``spoken`` seconds due at ``start`` that must end by ``end``.

    It is sped up to MAX_TEMPO first; if it still does not fit, it starts
    earlier, but not before ``earliest`` (the end of the previous line).
    """
    window = end - start
    if window <= 0 or spoken <= window:
        return start, 1.0
    tempo = min(spoken / window, MAX_TEMPO)
    overflow = spoken / tempo - window
    return max(earliest, start - overflow), tempo


def _starts(
    vocals: np.ndarray, sample_rate: int, count: int, texts: list[str] | None, language: str | None,
) -> list[float | None]:
    """Start of each line: Whisper matches first, speech bursts for the rest; never going back in time."""
    energy = line_starts(voice_segments(vocals, sample_rate), count)
    matched = match_lines(transcribe(vocals, sample_rate, language), texts) if texts else [None] * count
    starts = []
    for index in range(count):
        start = matched[index]
        if start is None and not any(matched) and index < len(energy):
            start = energy[index]
        if start is not None and starts and starts[-1] is not None and start < starts[-1]:
            start = None
        starts.append(start)
    return starts
