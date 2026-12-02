"""Audio measurement and verified, range-specific delivery mastering."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import config
from engine import VideoEngineError, _run_capture_command, _run_command, probe_video


MASTERING_TARGETS = {"web": (-16.0, -1.5), "broadcast": (-23.0, -1.0)}
LOUDNESS_TOLERANCE = 0.75
SAMPLE_RATE = 48_000


def _measure(path: Path, filters: str, *, timeout: int | None = None) -> dict:
    command = [
        config.FFMPEG_PATH, "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0", "-vn",
        "-af", filters, "-f", "null", "-",
    ]
    result = _run_capture_command(command, "FFmpeg could not measure the audio", timeout_sec=timeout)
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", result.stderr)
    if not matches:
        raise ValueError("FFmpeg could not measure the delivered audio.")
    values = {}
    report = json.loads(matches[-1])
    for name in ("input_i", "input_tp", "input_lra", "input_thresh"):
        value = float(report[name])
        values[name] = value if math.isfinite(value) else None
    return values


def _metrics(values: dict) -> dict:
    return {"has_audio": True, "integrated_lufs": values["input_i"], "true_peak_dbtp": values["input_tp"]}


def measure_audio(path: Path) -> dict:
    if not probe_video(str(path))["has_audio"]:
        return {"has_audio": False}
    try:
        return _metrics(_measure(path, "loudnorm=print_format=json", timeout=120))
    except (KeyError, VideoEngineError) as exc:
        raise ValueError("FFmpeg could not measure the delivered audio.") from exc


def audio_sample_bounds(start: int, end: int, fps: int) -> tuple[int, int]:
    return round(start * SAMPLE_RATE / fps), round(end * SAMPLE_RATE / fps)


def delivery_audio_window(start: int, end: int, fps: int) -> str:
    first, last = audio_sample_bounds(start, end, fps)
    return (f"aresample={SAMPLE_RATE}:async=1:first_pts=0,apad,"
            f"atrim=start_sample={first}:end_sample={last},asetpts=PTS-STARTPTS")


def packet_hash(path: Path, stream: str) -> str:
    result = _run_capture_command([config.FFMPEG_PATH, "-v", "error", "-nostdin", "-i", str(path),
                                   "-map", stream, "-c", "copy", "-f", "hash", "-hash", "sha256", "-"],
                                  "Could not verify the packaged media stream")
    value = result.stdout.strip().removeprefix("SHA256=").lower()
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("FFmpeg returned an invalid stream checksum.")
    return value


@dataclass(frozen=True)
class MasteredAudio:
    path: Path
    report: dict


def master_delivery_audio(source: Path, directory: Path, *, profile: str, start: int, end: int, fps: int) -> MasteredAudio:
    """Process just the selected audio and verify the AAC that will be shipped."""
    target, ceiling = MASTERING_TARGETS[profile]
    window = delivery_audio_window(start, end, fps)
    first, last = audio_sample_bounds(start, end, fps)
    length = last - first
    measured = _measure(source, f"{window},loudnorm=I={target}:TP={ceiling}:LRA=50:print_format=json")
    integrated = measured["input_i"]
    short = length < round(.4 * SAMPLE_RATE)
    measurable = integrated is not None and not short
    gain_target, peak_target = target, ceiling - .35
    best = None
    for attempt in range(3):
        if measurable:
            args = {"measured_I": "input_i", "measured_TP": "input_tp", "measured_LRA": "input_lra",
                    "measured_thresh": "input_thresh"}
            values = ":".join(f"{key}={measured[name]}" for key, name in args.items() if measured[name] is not None)
            mode = f"loudnorm=I={gain_target:.3f}:TP={peak_target:.3f}:LRA=50:linear=true"
            if all(measured[name] is not None for name in args.values()):
                mode += ":" + values
        else:
            peak = measured["input_tp"]
            gain = min(0, peak_target - peak) if peak is not None else 0
            mode = f"volume={gain:.3f}dB"
        path = directory / f"master-audio-{attempt}.m4a"
        filters = f"{window},{mode},aresample={SAMPLE_RATE},apad,atrim=end_sample={length},asetpts=PTS-STARTPTS"
        _run_command([config.FFMPEG_PATH, "-v", "error", "-nostdin", "-xerror", "-i", str(source),
                      "-map", "0:a:0", "-af", filters, "-c:a", "aac", "-b:a", "192k", str(path)],
                     "Could not encode the delivery audio")
        observed = _measure(path, "loudnorm=print_format=json")
        peak, level = observed["input_tp"], observed["input_i"]
        info = probe_video(str(path))
        if abs((info.get("audio_duration_sec") or info["duration_sec"]) - length / SAMPLE_RATE) > .024:
            raise ValueError("The mastered audio did not retain the selected duration.")
        difference = abs(level - target) if measurable and level is not None else float("inf")
        if peak is None or peak <= ceiling:
            if best is None or difference < best[0]:
                best = (difference, path, observed, attempt + 1)
            if not measurable or difference <= LOUDNESS_TOLERANCE:
                break
        if peak is not None and peak > ceiling:
            peak_target = max(-9.0, peak_target - (peak - ceiling) - .40)
        if measurable and level is not None:
            gain_target = max(-35.0, min(-7.0, gain_target + target - level))
    if best is None:
        raise ValueError(f"The encoded delivery audio could not be kept below {ceiling:g} dBTP.")
    difference, path, observed, attempts = best
    status = ("verified" if measurable and difference <= LOUDNESS_TOLERANCE else
              "outside_target" if measurable else "unmeasurable")
    return MasteredAudio(path, {
        "profile": profile, "status": status, "target_lufs": target, "max_true_peak_dbtp": ceiling,
        "before": _metrics(measured), "after": _metrics(observed), "selected_samples": length,
        "attempts": attempts, "packet_sha256": packet_hash(path, "0:a:0"),
    })
