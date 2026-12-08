"""Assemble a revised picture from independently decodable H.264 frame ranges."""
from __future__ import annotations

import json
import subprocess
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import config
from engine import _ffmpeg_render_timeout_sec, _ffprobe_binary
from video_generation.renderer import CommandRecord, _run_logged

Range = tuple[int, int]
_STREAM_FIELDS = (
    "codec_name", "codec_tag_string", "extradata_hash", "nal_length_size",
    "width", "height", "pix_fmt", "sample_aspect_ratio", "field_order",
    "color_range", "color_space", "color_transfer", "color_primaries", "time_base",
)


@dataclass(frozen=True)
class PicturePackets:
    stream: dict
    # Frame number and packet checksum in decode order. B-frames can change that order.
    packets: tuple[tuple[int, str], ...]
    keyframes: dict[int, tuple[int, int]]


def _probe_packets(path: Path, select: str, fields: str, stream_fields: tuple[str, ...]) -> tuple[dict, list]:
    command = [
        _ffprobe_binary(), "-v", "error", "-select_streams", select,
        "-show_streams", "-show_packets",
        "-show_entries", f"stream={','.join(stream_fields)}:packet={fields}",
        "-show_data_hash", "sha256", "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=_ffmpeg_render_timeout_sec())
    except subprocess.SubprocessError as exc:
        raise ValueError("Could not read the encoded media packet clock.") from exc
    probe = json.loads(result.stdout)
    stream, = probe["streams"]
    return {field: stream.get(field) for field in stream_fields}, probe["packets"]


def picture_packets(path: Path, fps: int, frames: int) -> PicturePackets:
    stream, rows = _probe_packets(path, "v:0", "pts,dts,flags,pos,size,data_hash", _STREAM_FIELDS)
    if (stream.get("codec_name") != "h264" or stream.get("codec_tag_string") != "avc1"
            or not stream.get("extradata_hash") or str(stream.get("nal_length_size")) != "4"):
        raise ValueError("The picture does not use a supported H.264 stream configuration.")
    keyframes = {}
    packets = []
    if len(rows) != frames:
        raise ValueError("The picture does not contain one video packet for every frame.")
    clock = Fraction(stream["time_base"]) * fps
    previous_dts = None
    for row in rows:
        frame = row["pts"] * clock
        dts = row["dts"]
        flags = row["flags"]
        if (frame.denominator != 1 or (previous_dts is not None and dts <= previous_dts)
                or "D" in flags or "C" in flags):
            raise ValueError("The picture does not have a continuous, decodable frame clock.")
        previous_dts = dts
        packets.append((frame.numerator, row["data_hash"]))
        if "K" in flags:
            keyframes[frame.numerator] = (int(row["pos"]), int(row["size"]))
    if sorted(frame for frame, _ in packets) != list(range(frames)):
        raise ValueError("The picture contains gaps or overlaps in its frame clock.")
    return PicturePackets(stream, tuple(packets), keyframes)


def has_idr(path: Path, picture: PicturePackets, frame: int) -> bool:
    """A container keyframe flag alone does not prove an independent decode boundary."""
    if frame not in picture.keyframes:
        return False
    position, remaining = picture.keyframes[frame]
    with path.open("rb") as stream:
        stream.seek(position)
        while remaining >= 5:
            size = int.from_bytes(stream.read(4), "big")
            if not 0 < size <= remaining - 4:
                return False
            head = stream.read(1)
            if not head:
                return False
            nal_type = head[0] & 0x1F
            if 1 <= nal_type <= 5:
                return nal_type == 5
            stream.seek(size - 1, 1)
            remaining -= size + 4
    return False


def picture_sections(ranges: tuple[Range, ...], total: int) -> tuple[Range, ...]:
    cuts = sorted({0, total, *(frame for span in ranges for frame in span)})
    return tuple(zip(cuts, cuts[1:]))


def independent_ranges(source: Path, picture: PicturePackets, changed: tuple[Range, ...]) -> tuple[Range, ...]:
    """Expand affected frames to the smallest independently decodable ranges."""
    total = len(picture.packets)
    boundaries = [frame for frame in sorted(picture.keyframes) if has_idr(source, picture, frame)]
    if not boundaries or boundaries[0] != 0:
        return ()
    boundaries.append(total)
    ranges: list[Range] = []
    for start, end in changed:
        left = boundaries[bisect_right(boundaries, start) - 1]
        right = boundaries[bisect_left(boundaries, end)]
        if ranges and ranges[-1][1] >= left:
            ranges[-1] = (ranges[-1][0], right)
        else:
            ranges.append((left, right))
    return tuple(ranges) if ranges != [(0, total)] else ()


def assemble_picture(
    source: Path, picture: PicturePackets, job: Path, *, ranges: tuple[Range, ...],
    fps: int, audio: bool, commands: list[CommandRecord],
) -> Path:
    """Copy the source and replacement packets and prove their exact order and clock."""
    total = len(picture.packets)
    sections = picture_sections(ranges, total)
    replacements = {}
    for index, (start, end) in enumerate(ranges):
        clip = job / "shot-ranges" / f"{index}.mp4"
        encoded = picture_packets(clip, fps, end - start)
        if encoded.stream != picture.stream or not has_idr(clip, encoded, 0):
            raise ValueError("A replacement range does not match the source H.264 stream configuration.")
        replacements[(start, end)] = (clip, encoded)

    output = job / "final.mp4"
    base = [config.FFMPEG_PATH, "-hide_banner", "-nostdin", "-v", "warning", "-y"]
    timescale = str(Fraction(picture.stream["time_base"]).denominator)
    with TemporaryDirectory(prefix="copy-picture-", dir=job, ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        split, mux = ("remotion_split_picture", "remotion_copy_picture")
        split_record = _run_logged([
            *base, "-i", str(source), "-map", "0:v:0", "-c:v", "copy", "-f", "segment",
            "-segment_frames", ",".join(str(start) for start, _ in sections[1:]),
            "-segment_format_options", f"video_track_timescale={timescale}",
            "-reset_timestamps", "1", "source-%d.mp4",
        ], cwd=work, name=split, log_path=job / f"{split}.log", timeout=_ffmpeg_render_timeout_sec())
        commands.append(split_record)
        if split_record.returncode:
            raise ValueError("Could not isolate the unchanged H.264 frame ranges.")

        playlist = ["ffconcat version 1.0"]
        expected = []
        for index, (start, end) in enumerate(sections):
            if (start, end) in replacements:
                clip, encoded = replacements[(start, end)]
                # Generated relative paths keep concat's safe-path checks active.
                name = f"new-{index}.mp4"
                copyfile(clip, work / name)
                expected.extend((start + frame, checksum) for frame, checksum in encoded.packets)
            else:
                name = f"source-{index}.mp4"
                expected.extend((frame, checksum) for frame, checksum in picture.packets if start <= frame < end)
            playlist.extend((f"file {name}", f"duration {(end - start) / fps:.9f}"))
        (work / "picture.ffconcat").write_text("\n".join(playlist) + "\n", encoding="ascii")

        command = [*base, "-f", "concat", "-auto_convert", "0", "-i", "picture.ffconcat"]
        if audio:
            command.extend(["-i", str(source), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"])
        else:
            command.extend(["-map", "0:v:0"])
        command.extend(["-c:v", "copy", "-video_track_timescale", timescale, "-movflags", "+faststart", str(output)])
        mux_record = _run_logged(
            command, cwd=work, name=mux, log_path=job / f"{mux}.log", timeout=_ffmpeg_render_timeout_sec(),
        )
        commands.append(mux_record)
        if mux_record.returncode or mux_record.stderr.strip():
            raise ValueError("Could not join the picture without adjusting packet timestamps.")

    delivered = picture_packets(output, fps, total)
    if delivered.stream != picture.stream or delivered.packets != tuple(expected):
        raise ValueError("The assembled picture changed packet payloads, decode order, or frame positions.")
    if audio:
        fields = "pts,dts,duration,data_hash:packet_side_data"
        stream = ("codec_name", "sample_rate", "channels", "time_base", "extradata_hash")
        if _probe_packets(source, "a:0", fields, stream) != _probe_packets(output, "a:0", fields, stream):
            raise ValueError("The copied audio changed content or timing.")
    return output
