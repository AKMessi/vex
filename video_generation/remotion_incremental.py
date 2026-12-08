"""Reuse picture or audio from a verified delivery when the cut permits it."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import config
from engine import VideoEngineError, _ffmpeg_render_timeout_sec, probe_video
from vex_visuals.evidence import file_digest, payload_digest
from video_generation.remotion_project import render_remotion_project, run_remotion_job
from video_generation.remotion_splice import assemble_picture, independent_ranges, picture_packets
from video_generation.renderer import CommandRecord, VideoGenerationRuntimeError, _run_logged


LOGGER = logging.getLogger(__name__)
RECEIPT_NAME = "delivery.json"
RUNTIME_FILES = (
    "entry.jsx", "remotion_scene_graph.jsx", "film_motion.mjs", "visual_motion.mjs",
    "visual_telemetry.mjs", "visual_fonts.mjs",
)
MAX_RANGES = 3
MAX_REUSE_PASSES = 2
Range = tuple[int, int]


@dataclass(frozen=True)
class ShotReuse:
    output: Path
    ranges: tuple[Range, ...]
    changed: frozenset[str]
    delivery: dict[str, Any]
    passes: int
    bundle_fingerprint: str
    has_audio: bool


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object.")
    return value


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _local_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Render input escapes its job directory.")
    return path


def _dependencies(directory: Path, timeline: dict) -> dict[str, dict[str, str]]:
    from video_generation.production_timeline import audio_assets, picture_assets

    root = directory.resolve(strict=True)
    media_names = audio_assets(timeline) | picture_assets(timeline)
    media_names.difference_update({None, ""})
    if any(not isinstance(name, str) or "/" in name or "\\" in name for name in media_names):
        raise ValueError("A staged media asset must use a local filename.")
    runtime = {name: file_digest(_local_file(root, name)) for name in RUNTIME_FILES}
    assets = {
        name: file_digest(_local_file(root, f"public/{name}"))
        for name in sorted(media_names)
    }
    return {"runtime": runtime, "assets": assets}


def record_delivery(timeline_path: Path, output: Path, delivery: dict, *, reuse_passes: int = 0) -> None:
    """Seal a successful MP4 to its authored timeline, runtime and staged media."""
    if output.name != "final.mp4" or not delivery["passed"]:
        return
    root = output.parent
    try:
        props = _read(timeline_path)
        settings = _read(root / "render_request.json")
        if (
            settings.get("render_mode") != "video" or settings.get("video_format") != "mp4"
            or payload_digest(props) != delivery["timeline_sha256"]
        ):
            return
        bundle = _read(root / "remotion_result.json").get("bundle_fingerprint")
        if not isinstance(bundle, str) or len(bundle) != 64:
            return
        record = {
            "version": 1,
            "dependencies": _dependencies(root, props["timeline"]),
            "quality": settings["video_quality"],
            "reuse_passes": reuse_passes,
            "bundle_fingerprint": bundle,
            "delivery": delivery,
        }
        temporary = root / "delivery.tmp"
        _write(temporary, {**record, "sha256": payload_digest(record)})
        os.replace(temporary, root / RECEIPT_NAME)
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.debug("Could not record a reusable final delivery for %s", root, exc_info=True)


def _shot_ranges(before: dict, after: dict) -> tuple[tuple[Range, ...], frozenset[str]]:
    visual_fields = {"scenes", "captions", "overlays"}
    if {key: value for key, value in before.items() if key not in visual_fields} != {
        key: value for key, value in after.items() if key not in visual_fields
    }:
        raise ValueError("The revision changed the canvas, clock or audio.")
    # Caption IDs exist solely for editing. Compare the values the renderer consumes.
    def visible_cues(timeline):
        try:
            return {(cue["start_frame"], cue["duration_frames"], cue["text"]) for cue in timeline["captions"]}
        except (KeyError, TypeError) as exc:
            raise ValueError("Cannot compare captions or audio for frame reuse.") from exc

    intervals = [(start, start + frames) for start, frames, _ in visible_cues(before) ^ visible_cues(after)]
    old_overlays = {row["id"]: row for row in before.get("overlays", [])}
    new_overlays = {row["id"]: row for row in after.get("overlays", [])}
    shared = old_overlays.keys() & new_overlays.keys()
    previous_order = [identity for identity in old_overlays if identity in shared]
    current_order = [identity for identity in new_overlays if identity in shared]
    reordered = {old for old, new in zip(previous_order, current_order, strict=True) if old != new}
    for identity in old_overlays.keys() | new_overlays.keys():
        old, new = old_overlays.get(identity), new_overlays.get(identity)
        if old != new or identity in reordered:
            intervals.extend((row["start_frame"], row["start_frame"] + row["duration_frames"])
                             for row in (old, new) if row)
    identity = ("id", "start_frame", "duration_frames")
    ranges: list[Range] = []
    changed = set()
    for old, new in zip(before["scenes"], after["scenes"], strict=True):
        if any(old[key] != new[key] for key in identity) or old.get("pending_producer") or new.get("pending_producer"):
            raise ValueError("The revision changed shot boundaries or has a pending shot.")
        start = new["start_frame"]
        end = start + new["duration_frames"]
        if old != new:
            intervals.append((start, end))
    for start, end in sorted(intervals):
        if ranges and ranges[-1][1] >= start:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    for shot in after["scenes"]:
        start = shot["start_frame"]
        if any(left < start + shot["duration_frames"] and start < right for left, right in ranges):
            changed.add(shot["id"])
    if not ranges or len(ranges) > MAX_RANGES or sum(end - start for start, end in ranges) >= before["duration_frames"]:
        raise ValueError("The revision needs a full render for its shot coverage.")
    return tuple(ranges), frozenset(changed)


def _plan_reuse(source: Path, job: Path, *, allow_packet_copy: bool = False) -> ShotReuse:
    from video_generation.production_timeline import audio_assets

    record = _read(source / RECEIPT_NAME)
    signature = record.pop("sha256", "")
    delivery = record["delivery"]
    if record.get("version") != 1 or signature != payload_digest(record) or delivery.get("passed") is not True:
        raise ValueError("The previous delivery receipt is invalid.")
    passes = record.get("reuse_passes", 0)
    if type(passes) is not int or passes < 0 or (passes >= MAX_REUSE_PASSES and not allow_packet_copy):
        raise ValueError("Render from the composition to refresh the picture after repeated revisions.")
    before_props = _read(source / "input_props.json")
    after_props = _read(job / "input_props.json")
    before, after = before_props["timeline"], after_props["timeline"]
    if (
        delivery["timeline_sha256"] != payload_digest(before_props)
        or {key: value for key, value in before_props.items() if key != "timeline"}
        != {key: value for key, value in after_props.items() if key != "timeline"}
        or record["quality"] != _read(job / "render_request.json").get("video_quality")
    ):
        raise ValueError("The source timeline or export settings changed.")
    ranges, changed = _shot_ranges(before, after)
    original = _dependencies(source, before)
    candidate = _dependencies(job, after)
    if original != record["dependencies"] or original["runtime"] != candidate["runtime"]:
        raise ValueError("The source media or rendering runtime changed.")
    retained = audio_assets(before)
    retained.update(
        old["media"]["src"] for old, new in zip(before["scenes"], after["scenes"], strict=True)
        if old == new and old.get("media")
    )
    retained.update(row["media"]["src"] for row in before.get("overlays", []) if row in after.get("overlays", []))
    if any(original["assets"][name] != candidate["assets"][name] for name in retained if name):
        raise ValueError("An unchanged shot or audio track has different media.")
    output = _local_file(source.resolve(), "final.mp4")
    if file_digest(output) != delivery["output_sha256"]:
        raise ValueError("The previous export no longer matches its receipt.")
    metadata = probe_video(str(output))
    if not _matches_clock(metadata, before, before["duration_frames"]):
        raise ValueError("The previous export has an incompatible MP4 frame clock.")
    return ShotReuse(output, ranges, changed, delivery, passes, record["bundle_fingerprint"],
                     bool(metadata.get("has_audio")))


def _matches_clock(metadata: dict, timeline: dict, frames: int) -> bool:
    fps = timeline["fps"]
    return (
        metadata.get("codec") == "h264" and metadata.get("pix_fmt") == "yuv420p"
        and metadata.get("width") == timeline["width"] and metadata.get("height") == timeline["height"]
        and metadata.get("video_frame_count") == frames
        and abs(float(metadata.get("fps") or 0) - fps) < 0.01
        and abs(float(metadata.get("video_duration_sec") or 0) * fps - frames) < 0.1
    )


def _splice_filter(ranges: tuple[Range, ...], total_frames: int, fps: int) -> str:
    segments: list[tuple[int, int, int]] = []
    cursor = 0
    for index, (start, end) in enumerate(ranges, 1):
        if cursor < start:
            segments.append((0, cursor, start))
        segments.append((index, 0, end - start))
        cursor = end
    if cursor < total_frames:
        segments.append((0, cursor, total_frames))
    base_count = sum(source == 0 for source, _, _ in segments)
    chain = []
    if base_count > 1:
        chain.append(f"[0:v:0]split={base_count}" + "".join(f"[base{i}]" for i in range(base_count)))
    base_index = 0
    for index, (source, start, end) in enumerate(segments):
        if source == 0 and base_count > 1:
            label = f"[base{base_index}]"
            base_index += 1
        else:
            label = f"[{source}:v:0]"
        chain.append(f"{label}trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,setsar=1[part{index}]")
    ordered = "".join(f"[part{index}]" for index in range(len(segments)))
    chain.append(f"{ordered}concat=n={len(segments)}:v=1:a=0,settb=1/{fps},setpts=N[out]")
    return ";".join(chain)


def _unchanged_frames_match(source: Path, job: Path, previous: dict, current: dict, changed: frozenset[str]) -> bool:
    for before, after in zip(previous["shots"], current["shots"], strict=True):
        if before["id"] != after["id"]:
            return False
        if before["id"] in changed:
            continue
        if not before["frames"] or len(before["frames"]) != len(after["frames"]):
            return False
        for original, revised in zip(before["frames"], after["frames"], strict=True):
            if original["frame"] != revised["frame"]:
                return False
            prior = _local_file(source.resolve(), original["path"])
            if file_digest(prior) != original["sha256"]:
                return False
            with Image.open(prior) as old_frame, Image.open(job / revised["path"]) as new_frame:
                if old_frame.size != new_frame.size:
                    return False
                delta = np.abs(
                    np.asarray(old_frame.convert("RGB"), dtype=np.int16)
                    - np.asarray(new_frame.convert("RGB"), dtype=np.int16),
                )
                if float(delta.mean()) > 3 or float(np.mean(delta.max(axis=2) > 24)) > 0.03:
                    return False
    return True


def _audio_hash(path: Path, job: Path, label: str) -> str:
    command = [
        config.FFMPEG_PATH, "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-",
    ]
    log_name = f"remotion_audio_{label}"
    result = _run_logged(command, cwd=job, name=log_name, log_path=job / f"{log_name}.log",
                         timeout=_ffmpeg_render_timeout_sec())
    checksum = result.stdout.strip()
    if result.returncode or not checksum.startswith("SHA256="):
        raise ValueError("Could not verify the copied audio track.")
    return checksum


def _attach_rendering(delivery: dict, rendering: dict) -> dict:
    evidence = {**delivery, "rendering": rendering}
    evidence.pop("receipt_sha256", None)
    return {**evidence, "receipt_sha256": payload_digest(evidence)}


def _audio_revision_source(source: Path, job: Path) -> tuple[Path, str]:
    from video_generation.production_timeline import audio_assets, picture_assets

    before, after = (_read(root / "input_props.json") for root in (source, job))
    timeline_sha = payload_digest(before)
    original, revised = before["timeline"], after["timeline"]
    if original["audio"] == revised["audio"] or not audio_assets(revised):
        raise ValueError("The revision has no updated mix to render.")
    for props in (before, after):
        props["timeline"] = {key: value for key, value in props["timeline"].items() if key not in {"audio", "markers"}}
    source_quality, job_quality = (_read(root / "render_request.json")["video_quality"] for root in (source, job))
    if before != after or source_quality != job_quality:
        raise ValueError("Picture settings changed with the audio mix.")
    manifest = source / "revision.json"
    if manifest.is_file():
        report = _read(manifest)
        if report.get("status") != "verified":
            raise ValueError("The source picture has no verified render.")
        receipt = report["receipt"]
        checksums = report.get("asset_sha256", {})
    else:
        record = _read(source / RECEIPT_NAME)
        signature = record.pop("sha256", "")
        if record.get("version") != 1 or signature != payload_digest(record):
            raise ValueError("The previous delivery receipt is invalid.")
        receipt = record["delivery"]
        checksums = record["dependencies"]["assets"]
    output = _local_file(source, "final.mp4")
    if (receipt.get("passed", True) is not True or receipt["timeline_sha256"] != timeline_sha
            or receipt["output_sha256"] != file_digest(output)
            or not _matches_clock(probe_video(str(output)), original, original["duration_frames"])):
        raise ValueError("The verified picture changed or has a different frame clock.")
    if any(checksums.get(name) != file_digest(_local_file(job, f"public/{name}")) for name in picture_assets(revised)):
        raise ValueError("A picture asset changed with the audio mix.")
    return output, receipt["output_sha256"]


def _render_audio_revision(source: Path, job: Path, *, workers: str, auto_install_runtime: bool):
    from video_generation.production_audio import delivery_audio_window, packet_hash
    from video_generation.remotion_delivery import check_remotion_delivery

    output_source, source_sha = _audio_revision_source(source, job)
    settings_path = job / "render_request.json"
    settings = settings_path.read_bytes()
    try:
        _write(settings_path, {**json.loads(settings), "render_mode": "audio"})
        audio = run_remotion_job(job, workers=workers, auto_install_runtime=auto_install_runtime, name="remotion_audio_mix")
    finally:
        settings_path.write_bytes(settings)
    mix = job / "mix.wav"
    if audio.returncode or not mix.is_file():
        raise RuntimeError(f"Audio mixing failed. See {audio.log_path}")
    timeline_path = job / "input_props.json"
    timeline = _read(timeline_path)["timeline"]
    frames, fps = timeline["duration_frames"], timeline["fps"]
    mix_info = probe_video(str(mix))
    if not mix_info["has_audio"] or abs(mix_info["duration_sec"] - frames / fps) > .024:
        raise ValueError("The audio mix did not retain the cut duration.")
    output = job / "final.mp4"
    command = [config.FFMPEG_PATH, "-hide_banner", "-nostdin", "-v", "error", "-i", str(output_source),
               "-i", str(mix), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
               "-af", delivery_audio_window(0, frames, fps), "-movflags", "+faststart",
               "-y", str(output)]
    mux = _run_logged(command, cwd=job, name="remotion_mux_audio", log_path=job / "remotion_mux_audio.log",
                      timeout=_ffmpeg_render_timeout_sec())
    if mux.returncode or file_digest(output_source) != source_sha:
        raise ValueError("The mux did not preserve the verified picture.")
    picture_hash = packet_hash(output_source, "0:v:0")
    if picture_hash != packet_hash(output, "0:v:0"):
        raise ValueError("The mux did not preserve the verified picture.")
    metadata = probe_video(str(output))
    delivery = check_remotion_delivery(timeline_path, output, metadata, reusable=False)
    if (not delivery["passed"] or not _matches_clock(metadata, timeline, frames)
            or abs((metadata.get("audio_duration_sec") or 0) - frames / fps) > .024):
        raise ValueError("The mixed delivery failed verification.")
    rendering = {"mode": "audio_only", "rendered_frames": 0,
                 "reused_frames": timeline["duration_frames"], "audio_copied": False,
                 "picture_packet_sha256": picture_hash}
    delivery = _attach_rendering(delivery, rendering)
    record_delivery(timeline_path, output, delivery)
    return output, metadata, [audio, mux], delivery, rendering


def render_revision_delivery(
    source: Path, job: Path, *,
    output_format: str, workers: str = "", auto_install_runtime: bool = True, full_render: bool = False,
) -> tuple[Path, dict, list[CommandRecord], dict, dict]:
    from video_generation.remotion_delivery import check_remotion_delivery

    timeline_path = job / "input_props.json"
    settings_path = job / "render_request.json"
    timeline = _read(timeline_path)["timeline"]
    total = timeline["duration_frames"]
    commands = []
    reason = "full_render_requested" if full_render else "format_requires_full_render"
    if output_format == "mp4" and not full_render:
        try:
            return _render_audio_revision(source, job, workers=workers, auto_install_runtime=auto_install_runtime)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, VideoEngineError) as exc:
            LOGGER.debug("Audio-only render unavailable for %s: %s", job, exc)
        finally:
            try:
                (job / "mix.wav").unlink(missing_ok=True)
            except OSError:
                LOGGER.debug("Could not remove the temporary audio mix in %s", job, exc_info=True)
        try:
            plan = _plan_reuse(source, job, allow_packet_copy=True)
            audio_copied = plan.has_audio
            source_picture = None
            try:
                candidate = picture_packets(plan.output, timeline["fps"], total)
                if packet_ranges := independent_ranges(plan.output, candidate, plan.ranges):
                    source_picture = candidate
                    plan = replace(plan, ranges=packet_ranges)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                LOGGER.debug("Could not verify independent H.264 ranges in %s: %s", plan.output, exc)
            if source_picture is None and plan.passes >= MAX_REUSE_PASSES:
                raise ValueError("Render from the composition to refresh the picture after repeated revisions.")
            settings = settings_path.read_bytes()
            try:
                _write(settings_path, {**json.loads(settings), "render_mode": "video_ranges", "frame_ranges": plan.ranges})
                record = run_remotion_job(
                    job, workers=workers, auto_install_runtime=auto_install_runtime, name="remotion_shot_ranges",
                )
                commands.append(record)
            finally:
                settings_path.write_bytes(settings)
            if record.returncode:
                raise RuntimeError(f"Shot rendering failed. See {record.log_path}")
            runner = _read(job / "remotion_result.json")
            expected = [{"start": start, "end": end} for start, end in plan.ranges]
            if runner.get("rendered_ranges") != expected:
                raise ValueError("The renderer returned different frame ranges.")
            if runner.get("bundle_fingerprint") != plan.bundle_fingerprint:
                raise ValueError("The revision loaded a different renderer dependency bundle.")
            count = sum(end - start for start, end in plan.ranges)
            if source_picture is not None:
                try:
                    output = assemble_picture(
                        plan.output, source_picture, job, ranges=plan.ranges, fps=timeline["fps"],
                        audio=audio_copied, commands=commands,
                    )
                    metadata = probe_video(str(output))
                    if not _matches_clock(metadata, timeline, total):
                        raise ValueError("The assembled output has an incompatible frame clock.")
                    delivery = check_remotion_delivery(timeline_path, output, metadata, reusable=False)
                    if not delivery["passed"]:
                        raise ValueError("The copied picture did not pass delivery verification.")
                    if file_digest(plan.output) != plan.delivery["output_sha256"]:
                        raise ValueError("The source delivery changed during picture assembly.")
                    rendering = {
                        "mode": "shot_ranges", "assembly": "packet_copy",
                        "rendered_frames": count, "reused_frames": total - count,
                        "ranges": expected, "audio_copied": audio_copied,
                        "source_output_sha256": plan.delivery["output_sha256"],
                    }
                    delivery = _attach_rendering(delivery, rendering)
                    record_delivery(timeline_path, output, delivery, reuse_passes=plan.passes)
                    return output, metadata, commands, delivery, rendering
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, VideoEngineError) as exc:
                    LOGGER.debug("Could not copy picture packets in %s: %s", job, exc)
            if plan.passes >= MAX_REUSE_PASSES:
                raise ValueError("Render from the composition to refresh the picture after repeated revisions.")
            command = [config.FFMPEG_PATH, "-hide_banner", "-nostdin", "-v", "error", "-i", str(plan.output)]
            for index, (start, end) in enumerate(plan.ranges):
                clip = job / "shot-ranges" / f"{index}.mp4"
                clip_metadata = probe_video(str(clip))
                if clip_metadata.get("has_audio") or not _matches_clock(clip_metadata, timeline, end - start):
                    raise ValueError("A shot clip has an incompatible frame clock.")
                command.extend(["-i", str(clip)])
            output = job / "final.mp4"
            fps = timeline["fps"]
            command.extend([
                "-filter_complex", _splice_filter(plan.ranges, total, fps),
                "-map", "[out]", "-map", "0:a:0?", "-c:a", "copy", "-c:v", "libx264",
                "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p", "-r", str(fps),
                "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart", "-y", str(output),
            ])
            splice = _run_logged(
                command, cwd=job, name="remotion_splice", log_path=job / "remotion_splice.log",
                timeout=_ffmpeg_render_timeout_sec(),
            )
            commands.append(splice)
            if splice.returncode:
                raise RuntimeError(f"Could not assemble the shot ranges. See {splice.log_path}")
            metadata = probe_video(str(output))
            if not _matches_clock(metadata, timeline, total):
                raise ValueError("The assembled output has an incompatible frame clock.")
            delivery = check_remotion_delivery(timeline_path, output, metadata, reusable=False)
            if not delivery["passed"] or not _unchanged_frames_match(source, job, plan.delivery, delivery, plan.changed):
                raise ValueError("The assembled output did not preserve the unchanged shots.")
            audio_copied = bool(metadata.get("has_audio"))
            if audio_copied and _audio_hash(plan.output, job, "source") != _audio_hash(output, job, "revision"):
                raise ValueError("The copied audio track does not match the source.")
            rendering = {
                "mode": "shot_ranges", "assembly": "reencode",
                "rendered_frames": count, "reused_frames": total - count,
                "ranges": expected, "audio_copied": audio_copied,
            }
            delivery = _attach_rendering(delivery, rendering)
            record_delivery(timeline_path, output, delivery, reuse_passes=plan.passes + 1)
            return output, metadata, commands, delivery, rendering
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, VideoEngineError) as exc:
            reason = "no_verified_source" if not (source / RECEIPT_NAME).is_file() else str(exc)
            LOGGER.debug("Full render fallback for %s: %s", job, reason)

    output, metadata, record = render_remotion_project(
        job, output_format=output_format, workers=workers, auto_install_runtime=auto_install_runtime,
    )
    commands.append(record)
    delivery = check_remotion_delivery(timeline_path, output, metadata, reusable=False)
    rendering = {
        "mode": "full", "rendered_frames": total, "reused_frames": 0, "reason": reason,
    }
    delivery = _attach_rendering(delivery, rendering)
    record_delivery(timeline_path, output, delivery)
    return output, metadata, commands, delivery, rendering
