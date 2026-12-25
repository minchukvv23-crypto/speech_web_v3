"""One unfiltered Silero pass, separate FFmpeg settings for ASR and speakers."""

import os
from tempfile import TemporaryDirectory

import numpy as np


RATE = 16000
FRAME = 320  # 20 ms


def choose(contrast, level, clip_ratio, active_frames, pause_frames):
    """Use unrounded values. Review means no filtering or ASR until manual input."""
    if active_frames == 0:
        return "none", "none", "no_speech"
    if clip_ratio >= 0.01:
        return "none", "none", "clipping"
    if active_frames < 50:
        return "none", "none", "short_speech"
    if pause_frames < 25:
        return "none", "none", "short_pause"
    if contrast < 10:
        return "medium", "strong", "low_contrast"
    if contrast < 20:
        return "none", "medium", "medium_contrast"
    if level < -32:
        return "medium", "medium", "quiet"
    return "none", "none", "clear"


REVIEW = {"no_speech", "clipping", "short_speech", "short_pause"}


def analyze(audio, intervals):
    """Analyze normalized mono PCM with speech intervals in seconds, [start, end)."""
    audio = np.asarray(audio)
    if audio.ndim != 1 or not audio.size:
        raise ValueError("Нет аудиоданных для анализа")

    count = audio.size // FRAME
    speech = np.zeros(count, dtype=bool)
    # A frame is active when its midpoint lies inside a Silero interval.
    # Convert seconds back to integer samples to avoid boundary roundoff.
    def first_center(seconds):
        sample = round(seconds * RATE)
        return max(0, (sample - FRAME // 2 + FRAME - 1) // FRAME)

    for seg in intervals:
        speech[first_center(seg["start"]):first_center(seg["end"])] = True

    levels = np.empty(count, dtype=np.float64)
    clipped = 0
    # Limit additional memory even for hour-long recordings. Count clipping
    # in the entire file, but measure levels only in complete frames.
    block_size = 2048 * FRAME
    for start in range(0, audio.size, block_size):
        block = np.asarray(audio[start:start + block_size], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Некорректные отсчёты аудио")
        clipped += np.count_nonzero(np.abs(block) >= 0.999)
        n = block.size // FRAME
        if n:
            frames = block[:n * FRAME].reshape(n, FRAME)
            rms = np.sqrt(np.mean(frames ** 2, axis=1))
            i = start // FRAME
            levels[i:i + n] = 20 * np.log10(np.maximum(rms, 1e-6))

    active = int(speech.sum())
    pauses = count - active
    level = float(np.median(levels[speech])) if active else None
    noise = float(np.median(levels[~speech])) if pauses else None
    contrast = level - noise if active and pauses else None
    clip_ratio = float(clipped / audio.size)
    asr, diar, reason = choose(contrast, level, clip_ratio, active, pauses)
    return {
        "state": "review" if reason in REVIEW else "auto",
        "reason": reason,
        "asr": asr,
        "diarization": diar,
        "speech_db": level,
        "pause_db": noise,
        "contrast_db": contrast,
        "clip_ratio": clip_ratio,
        "active_frames": active,
        "pause_frames": pauses,
    }


def recommend(input_path):
    from app.pipeline import ensure_mono_16k, load_wav_16k, run_vad

    with TemporaryDirectory(prefix="speech_analysis_") as folder:
        wav = os.path.join(folder, "input.wav")
        ensure_mono_16k(input_path, wav)
        audio = load_wav_16k(wav)
        intervals = run_vad(audio) if audio.size >= FRAME else []
        return analyze(audio, intervals)
