from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def synthesize_macos_say(text: str, out_wav: Path, voice: str = "Samantha", rate: int = 175) -> Path:
    """Synthesize 16 kHz mono WAV locally on macOS using `say` + `ffmpeg`."""
    if shutil.which("say") is None or shutil.which("ffmpeg") is None:
        raise RuntimeError("macOS `say` and `ffmpeg` are required for local audio synthesis.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(tmp_aiff), text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_aiff), "-ar", "16000", "-ac", "1", str(out_wav)],
        check=True,
    )
    tmp_aiff.unlink(missing_ok=True)
    return out_wav


def apply_acoustic_condition(clean_wav: Path, out_wav: Path, condition: str) -> Path:
    """Apply reproducible acoustic degradation via ffmpeg: clean | phone_8khz | noisy_room."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if condition == "clean":
        shutil.copyfile(clean_wav, out_wav)
        return out_wav
    if condition == "phone_8khz":
        # Classic PSTN narrowband telephone filter (300-3400 Hz) + μ-law-like downsample/upsample
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(clean_wav),
                "-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000",
                str(out_wav),
            ],
            check=True,
        )
        return out_wav
    if condition == "noisy_room":
        # Telephone bandpass + additive pink background noise (~10 dB SNR) simulating rural kitchen/TV/road
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(clean_wav),
                "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.04:sample_rate=16000",
                "-filter_complex", "[0:a]highpass=f=300,lowpass=f=3400[s];[s][1:a]amix=inputs=2:duration=shortest:normalize=0",
                "-ar", "16000", "-ac", "1",
                str(out_wav),
            ],
            check=True,
        )
        return out_wav
    raise ValueError(f"Unknown acoustic condition: {condition}")
