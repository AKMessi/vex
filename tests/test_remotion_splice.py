from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import config
from video_generation.remotion_splice import assemble_picture, has_idr, independent_ranges, picture_packets


FPS = 30
FRAMES = 100
PATCH = (31, 63)


def _ffmpeg(*args):
    return subprocess.check_output([config.FFMPEG_PATH, "-v", "error", "-nostdin", "-y", *map(str, args)],
                                   timeout=30)


def _encode(path: Path, frames: int, *, picture=f"testsrc2=s=320x320:r={FPS}", settings=(), audio=False):
    audio_args = ["-f", "lavfi", "-i", "sine=f=330:r=48000", "-c:a", "aac",
                  "-t", f"{frames / FPS:.9f}"] if audio else []
    _ffmpeg("-f", "lavfi", "-i", picture, *audio_args, "-frames:v", frames,
            "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
            *settings, path)


def _pixels(path: Path) -> list[bytes]:
    checksums = _ffmpeg("-i", path, "-map", "0:v:0", "-f", "framemd5", "-")
    return [row.split(b",")[-1].strip() for row in checksums.splitlines() if not row.startswith(b"#")]


@pytest.mark.skipif(not shutil.which(config.FFMPEG_PATH), reason="FFmpeg is required")
def test_packet_copy_survives_repeated_edits_and_keeps_decoded_pixels_and_audio(tmp_path):
    old = tmp_path / "source.mp4"
    _encode(old, FRAMES, settings=("-force_key_frames", "1.033333333,2.1"), audio=True)
    start, end = PATCH
    untouched = _pixels(old)
    baseline = picture_packets(old, FPS, FRAMES)
    assert all(has_idr(old, baseline, frame) for frame in (0, start, end))
    assert independent_ranges(old, baseline, ((start + 4, end - 4),)) == (PATCH,)
    assert independent_ranges(old, baseline, ((start - 1, start + 1), (end - 1, end + 1))) == ()

    for index, color in enumerate(("red", "blue", "green")):
        job = tmp_path / f"revision {index} with ' spaces"
        ranges = job / "shot-ranges"
        ranges.mkdir(parents=True)
        replacement = ranges / "0.mp4"
        _encode(replacement, end - start, picture=f"color=c={color}:s=320x320:r={FPS}")
        commands = []

        final = assemble_picture(old, picture_packets(old, FPS, FRAMES), job,
                                 ranges=(PATCH,), fps=FPS, audio=True, commands=commands)

        assert _pixels(final) == untouched[:start] + _pixels(replacement) + untouched[end:]
        assert [record.name for record in commands] == ["remotion_split_picture", "remotion_copy_picture"]
        old = final

    latest = dict(picture_packets(old, FPS, FRAMES).packets)
    assert all(latest[frame] == checksum for frame, checksum in baseline.packets if not start <= frame < end)


@pytest.mark.skipif(not shutil.which(config.FFMPEG_PATH), reason="FFmpeg is required")
def test_refuses_to_concatenate_incompatible_encoder_parameters(tmp_path):
    source = tmp_path / "source.mp4"
    _encode(source, FRAMES, settings=("-force_key_frames", "1.033333333,2.1"))
    ranges = tmp_path / "shot-ranges"
    ranges.mkdir()
    _encode(ranges / "0.mp4", PATCH[1] - PATCH[0], settings=("-color_primaries", "bt709"))

    with pytest.raises(ValueError, match="does not match the source H.264"):
        assemble_picture(source, picture_packets(source, FPS, FRAMES), tmp_path,
                         ranges=(PATCH,), fps=FPS, audio=False, commands=[])
    assert not (tmp_path / "final.mp4").exists()
