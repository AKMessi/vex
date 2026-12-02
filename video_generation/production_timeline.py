"""Frame-addressed edits to a verified production composition."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from itertools import count
import math
from typing import Any

from vex_runtime.edit_graph import rational
from vex_visuals.evidence import payload_digest


def cue_id(cue: dict) -> str:
    return cue.get("id") or "cue_" + payload_digest(cue)[:20]


def audio_assets(timeline: dict) -> set[str]:
    audio = timeline["audio"]
    return {name for name in (audio.get("narration"), audio.get("music"),
                              *(clip["src"] for clip in audio.get("voice_clips", [])),
                              *(clip["src"] for track in audio.get("tracks", []) for clip in track["clips"])) if name}


def picture_assets(timeline: dict) -> set[str]:
    return {item["media"]["src"] for item in (*timeline["scenes"], *timeline.get("overlays", [])) if item.get("media")}


def _voice_clips(timeline: dict) -> list[dict]:
    audio = timeline["audio"]
    if "voice_clips" in audio:
        return audio["voice_clips"]
    if audio.get("narration"):
        return [{"src": audio["narration"], "start_frame": 0, "trim_start_frame": 0,
                 "duration_frames": timeline["duration_frames"]}]
    return []


def _intervals(items: list[dict], start: int, end: int, target: int, *, kind: str) -> list[dict]:
    mapped = []
    for item in items:
        left = max(start, item["start_frame"])
        right = min(end, item["start_frame"] + item["duration_frames"])
        if left >= right:
            continue
        result = {**item, "start_frame": target + left - start, "duration_frames": right - left}
        if kind == "audio":
            result["trim_start_frame"] += round((left - item["start_frame"]) * item.get("playback_rate", 1))
            if item.get("fade_in_frames") or item.get("fade_out_frames"):
                result["fade_offset_frames"] = item.get("fade_offset_frames", 0) + left - item["start_frame"]
                result["fade_span_frames"] = item.get("fade_span_frames", item["duration_frames"])
        elif kind == "caption":
            result["id"] = cue_id(item)
        elif kind == "overlay":
            offset = left - item["start_frame"]
            result["media"] = {**item["media"]}
            if result["media"]["kind"] == "video":
                result["media"]["trim_start_frame"] += round(offset * result["media"].get("playback_rate", 1))
            result["fade_offset_frames"] = item.get("fade_offset_frames", 0) + offset
            result["fade_span_frames"] = item.get("fade_span_frames", item["duration_frames"])
        if "id" in result and (left != item["start_frame"] or right != item["start_frame"] + item["duration_frames"]):
            result["id"] = (f"{result['id']}_{left}_{right}" if kind == "caption"
                            else "clip_" + payload_digest([result["id"], left, right])[:24])
        mapped.append(result)
    return mapped


def _slice_scene(source: dict, start: int, end: int, target: int) -> dict:
    scene = {**source, "start_frame": target, "duration_frames": end - start}
    offset = start - source["start_frame"]
    if offset or end - start != source["duration_frames"]:
        scene["source_offset_frames"] = source.get("source_offset_frames", 0) + offset
        scene["source_duration_frames"] = source.get("source_duration_frames", source["duration_frames"])
    return scene


def _reassemble(timeline: dict, shots: list[tuple[dict, int, int]]) -> None:
    scenes, captions, voice, overlays, markers = [], [], [], [], []
    tracks = [{**track, "clips": []} for track in timeline["audio"].get("tracks", [])]
    cursor = 0
    before_voice = _voice_clips(timeline)
    for source, start, end in shots:
        scenes.append(_slice_scene(source, start, end, cursor))
        captions.extend(_intervals(timeline["captions"], start, end, cursor, kind="caption"))
        voice.extend(_intervals(before_voice, start, end, cursor, kind="audio"))
        overlays.extend(_intervals(timeline.get("overlays", []), start, end, cursor, kind="overlay"))
        markers.extend({**row, "start_frame": cursor + row["start_frame"] - start}
                       for row in timeline.get("markers", []) if start <= row["start_frame"] < end)
        for source_track, track in zip(timeline["audio"].get("tracks", []), tracks, strict=True):
            track["clips"].extend(_intervals(source_track["clips"], start, end, cursor, kind="audio"))
        cursor += end - start
    timeline.update(scenes=scenes, captions=captions, duration_frames=cursor)
    if "overlays" in timeline:
        timeline["overlays"] = sorted(overlays, key=lambda row: (row["track"], row["start_frame"]))
    if "markers" in timeline:
        timeline["markers"] = markers
    if tracks:
        timeline["audio"]["tracks"] = tracks
    if timeline["audio"].get("narration") or before_voice:
        timeline["audio"].update(narration="", voice_clips=voice)


def _frame(value: object, fps: int) -> int:
    seconds = rational(value)
    # Round once to the composition grid, using a deterministic half-up rule.
    return int((seconds * fps + Fraction(1, 2)) // 1)


def _insert_picture(timeline: dict, shot: dict) -> None:
    at, length, total = shot["start_frame"], shot["duration_frames"], timeline["duration_frames"]
    left, right = [], []
    for source in timeline["scenes"]:
        start = source["start_frame"]
        end = start + source["duration_frames"]
        if end <= at:
            left.append(source)
        elif start >= at:
            right.append({**source, "start_frame": start + length})
        else:
            left.append(_slice_scene(source, start, at, start))
            tail = {**source, "id": "shot_" + payload_digest([source["id"], at, shot["id"]])[:24]}
            right.append(_slice_scene(tail, at, end, at + length))

    def ripple(rows: list[dict], kind: str) -> list[dict]:
        result = []
        for item in rows:
            start = item["start_frame"]
            if start + item["duration_frames"] <= at:
                result.append(item)
            elif start >= at:
                result.append({**item, "start_frame": start + length})
            else:
                result.extend(_intervals([item], 0, at, 0, kind=kind))
                result.extend(_intervals([item], at, total, at + length, kind=kind))
        return result

    timeline["scenes"] = [*left, shot, *right]
    timeline["captions"] = ripple(timeline["captions"], "caption")
    if "overlays" in timeline:
        timeline["overlays"] = ripple(timeline["overlays"], "overlay")
    for marker in timeline.get("markers", []):
        if marker["start_frame"] >= at:
            marker["start_frame"] += length
    audio = timeline["audio"]
    for track in audio.get("tracks", []):
        track["clips"] = ripple(track["clips"], "audio")
    if at < total and (voice := _voice_clips(timeline)):
        audio.update(narration="", voice_clips=ripple(voice, "audio"))
    elif audio.get("narration"):
        audio.update(narration="", voice_clips=_voice_clips(timeline))
    timeline["duration_frames"] += length


def _place_media(timeline: dict, operation: dict) -> None:
    asset = operation.get("media_spec")
    if not isinstance(asset, dict):
        raise ValueError("Choose a prepared project asset to place on the timeline.")
    mode, kind = operation.get("mode"), asset["kind"]
    if mode not in ("insert", "overlay", "audio"):
        raise ValueError("Choose insert, overlay, or audio placement.")
    if (mode == "audio" and not asset["audio_duration"]) or (mode != "audio" and kind == "audio"):
        raise ValueError("Choose a media asset that has the required picture or audio.")
    fps, total = timeline["fps"], timeline["duration_frames"]
    at = _frame(operation.get("at"), fps)
    trim = _frame(operation.get("source_start", 0), fps)
    duration = asset["audio_duration"] if mode == "audio" else asset["duration"]
    available = math.floor(duration * fps + 0.00001) - trim if duration is not None else None
    requested = operation.get("duration")
    if requested is None:
        length = available if available is not None else 3 * fps
        if mode != "insert":
            length = min(length, total - at)
    else:
        length = _frame(requested, fps)
    if (not 0 <= at <= total or trim < 0 or length <= 0 or (mode != "insert" and at + length > total)
            or (mode == "insert" and total + length >= 2**31) or (available is not None and length > available)
            or (kind == "image" and trim != 0)):
        raise ValueError("The placement must fit the selected source and timeline ranges.")
    gain = operation.get("gain", 1)
    fit = operation.get("fit", "contain")
    include_audio = operation.get("include_audio", True)
    if (type(gain) not in {int, float} or not 0 <= gain <= 1 or fit not in ("contain", "cover")
            or type(include_audio) is not bool):
        raise ValueError("Choose contain or cover, and an audio gain from 0 to 1.")
    audio, overlays = timeline["audio"], timeline.get("overlays", [])
    prefix = "placed_" + payload_digest([asset["id"], mode, at, trim, length])[:20]
    used = {row["id"] for row in (*timeline["scenes"], *overlays, *audio.get("tracks", []))}
    identity = next(name for index in count(1) if (name := f"{prefix}_{index}") not in used)
    interval = {"id": identity, "start_frame": at, "duration_frames": length}
    picture = {"src": asset["src"], "kind": kind, "fit": fit, "trim_start_frame": trim,
               "transparent": asset["transparent"]}
    sound = {**interval, "src": asset["src"], "trim_start_frame": trim, "gain": gain}
    if mode == "overlay":
        style = operation.get("overlay_style", "picture_in_picture")
        if style not in ("picture_in_picture", "overlay", "replace"):
            raise ValueError("Choose inset, full-frame overlay, or full-frame cutaway.")
        track = max((row["track"] for row in overlays
                     if row["start_frame"] < at + length and row["start_frame"] + row["duration_frames"] > at),
                    default=0) + 1
        if track > 64:
            raise ValueError("Too many visual layers overlap this range.")
        placed = {**interval, "track": track, "mode": style, "media": picture, "label": asset["label"]}
        if style == "replace":
            placed["opaque"] = True
        timeline["overlays"] = sorted([*overlays, placed], key=lambda row: (row["track"], row["start_frame"]))
        return
    if mode == "insert":
        _insert_picture(timeline, {**interval, "media": picture, "producer": "local_media", "label": asset["label"]})
        audio_frames = math.floor((asset["audio_duration"] or 0) * fps + 0.00001)
        sound["duration_frames"] = min(length, audio_frames - trim)
        if not include_audio or not gain or sound["duration_frames"] <= 0:
            return
    tracks = audio.setdefault("tracks", [])
    if mode == "insert":
        linked = next((track for track in tracks if track["id"] == "bin_clip_audio"), None)
        if linked is not None:
            linked["clips"] = sorted([*linked["clips"], sound], key=lambda row: row["start_frame"])
            return
        identity, name = "bin_clip_audio", "Inserted clip audio"
    else:
        name = asset["label"]
    if len(tracks) >= 32:
        raise ValueError("This cut already has 32 independent audio tracks.")
    tracks.append({"id": identity, "name": name, "clips": [sound]})


def apply_timeline_edits(timeline: dict, operations: list[dict[str, Any]]) -> dict:
    return compile_timeline_edits(timeline, operations)[0]


def compile_timeline_edits(timeline: dict, operations: list[dict[str, Any]]) -> tuple[dict, dict[str, dict]]:
    if not isinstance(operations, list) or len(operations) > 32:
        raise ValueError("A production patch supports up to 32 operations.")
    result = deepcopy(timeline)
    speech = {}
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError("Each production operation must be an object.")
        kind = operation.get("op")
        scenes = result["scenes"]
        by_id = {shot["id"]: shot for shot in scenes}
        if kind in {"trim", "remove_range"}:
            start = _frame(operation.get("start"), result["fps"])
            end = result["duration_frames"] if operation.get("end") is None else _frame(operation["end"], result["fps"])
            if not 0 <= start < end <= result["duration_frames"]:
                raise ValueError("Trim must retain a positive range within the cut.")
            if kind == "trim" and start == 0 and end == result["duration_frames"]:
                continue
            if kind == "remove_range" and start == 0 and end == result["duration_frames"]:
                raise ValueError("The cut must retain at least one frame.")
            windows = [(start, end)] if kind == "trim" else [(0, start), (end, result["duration_frames"])]
            retained = []
            for shot in scenes:
                pieces = []
                for lower, upper in windows:
                    left = max(lower, shot["start_frame"])
                    right = min(upper, shot["start_frame"] + shot["duration_frames"])
                    if left < right:
                        pieces.append((left, right))
                for index, (left, right) in enumerate(pieces):
                    piece = shot if index == 0 else {**shot, "id": "shot_" + payload_digest([shot["id"], left])[:24]}
                    retained.append((piece, left, right))
            _reassemble(result, retained)
        elif kind == "reorder":
            order = operation.get("shots")
            if (not isinstance(order, list) or any(not isinstance(item, str) for item in order)
                    or len(order) != len(scenes) or set(order) != by_id.keys()):
                raise ValueError("Provide every shot ID once in the desired order.")
            if order != list(by_id):
                _reassemble(result, [
                    (shot, shot["start_frame"], shot["start_frame"] + shot["duration_frames"])
                    for shot in (by_id[item] for item in order)
                ])
        elif kind == "split":
            identity = operation.get("id")
            shot = by_id.get(identity) if isinstance(identity, str) else None
            frame = _frame(operation.get("at"), result["fps"])
            if shot is None or not shot["start_frame"] < frame < shot["start_frame"] + shot["duration_frames"]:
                raise ValueError("Split must be inside the selected shot.")
            retained = []
            for row in scenes:
                start = row["start_frame"]
                end = start + row["duration_frames"]
                if row is shot:
                    tail = {**row, "id": "shot_" + payload_digest([identity, frame])[:24]}
                    retained.extend(((row, start, frame), (tail, frame, end)))
                else:
                    retained.append((row, start, end))
            _reassemble(result, retained)
        elif kind == "caption":
            cue = next((row for row in result["captions"] if cue_id(row) == operation.get("id")), None)
            value = operation.get("text")
            if cue is None or not isinstance(value, str) or not 0 < len(value.strip()) <= 280:
                raise ValueError("Choose a caption and enter 1 to 280 characters.")
            if value.strip() != cue["text"]:
                cue.update(id=cue_id(cue), text=value.strip())
        elif kind in {"marker_set", "marker_remove"}:
            frame = _frame(operation.get("at"), result["fps"])
            if not 0 <= frame < result["duration_frames"]:
                raise ValueError("A chapter must start on a frame inside the cut.")
            markers = [row for row in result.get("markers", []) if row["start_frame"] != frame]
            if kind == "marker_set":
                title = operation.get("text")
                if not isinstance(title, str) or not 1 <= len(title.strip()) <= 120 or not title.strip().isprintable():
                    raise ValueError("Enter a chapter title of 1 to 120 printable characters.")
                markers.append({"start_frame": frame, "text": title.strip()})
            if len(markers) > 4000:
                raise ValueError("This cut already has 4,000 chapter markers.")
            if markers:
                result["markers"] = sorted(markers, key=lambda row: row["start_frame"])
            else:
                result.pop("markers", None)
        elif kind == "caption_track":
            cues = operation.get("cues")
            if not isinstance(cues, list) or len(cues) > 4000:
                raise ValueError("Provide up to 4,000 timed caption cues.")
            cleaned = []
            cursor = 0
            for cue in cues:
                if not isinstance(cue, dict):
                    raise ValueError("Each caption cue must be an object.")
                start, span, text = cue.get("start_frame"), cue.get("duration_frames"), cue.get("text")
                if (type(start) is not int or type(span) is not int or not cursor <= start < start + span <= result["duration_frames"]
                        or not isinstance(text, str) or not text.strip()):
                    raise ValueError("Caption cues need text and ordered, non-overlapping intervals within the cut.")
                cleaned.append({"start_frame": start, "duration_frames": span, "text": text.strip()})
                cursor = start + span
            if cleaned != [{key: cue[key] for key in ("start_frame", "duration_frames", "text")}
                           for cue in result["captions"]]:
                result["captions"] = cleaned
        elif kind == "canvas":
            width, height = operation.get("width"), operation.get("height")
            if any(type(edge) is not int or edge % 2 or not 320 <= edge <= 7680 for edge in (width, height)):
                raise ValueError("Canvas dimensions must be even integers between 320 and 7680.")
            result.update(width=width, height=height)
        elif kind == "music_gain":
            gain = operation.get("gain")
            if not result["audio"].get("music") or type(gain) not in {int, float} or not 0 <= gain <= 1:
                raise ValueError("Music gain must be between zero and one and requires a music track.")
            result["audio"]["music_volume"] = gain
        elif kind == "voice_gain":
            gain = operation.get("gain")
            if not _voice_clips(result) or type(gain) not in {int, float} or not 0 <= gain <= 1:
                raise ValueError("Voice gain must be between zero and one and requires a voice track.")
            result["audio"]["voice_gain"] = gain
        elif kind == "audio_track_gain":
            track = next((row for row in result["audio"].get("tracks", []) if row["id"] == operation.get("id")), None)
            gain = operation.get("gain")
            if track is None or type(gain) not in {int, float} or not 0 <= gain <= 1:
                raise ValueError("Select an audio track and a gain between zero and one.")
            track["gain"] = gain
        elif kind == "audio_clip_mix":
            audio = result["audio"]
            track_id = operation.get("track")
            track = next((row for row in audio.get("tracks", []) if row["id"] == track_id), None)
            clips = _voice_clips(result) if track_id is None else track["clips"] if track else []
            start = _frame(operation.get("at"), result["fps"])
            clip = next((row for row in clips if row["start_frame"] == start), None)
            if clip is None:
                raise ValueError("Select an audio clip at its start on the timeline.")
            if "gain" in operation:
                gain = operation["gain"]
                if type(gain) not in {int, float} or not 0 <= gain <= 1:
                    raise ValueError("Clip volume must be between zero and one.")
                if gain != clip.get("gain", 1):
                    clip["gain"] = gain
            fades = {key + "_frames": _frame(operation[key], result["fps"])
                     for key in ("fade_in", "fade_out") if key in operation}
            if fades:
                length = clip["duration_frames"]
                if any(not 0 <= value <= length for value in fades.values()):
                    raise ValueError("Each fade must fit inside the selected clip.")
                for key in ("fade_in_frames", "fade_out_frames"):
                    clip[key] = fades.get(key, min(clip.get(key, 0), length))
                clip.pop("fade_offset_frames", None)
                clip.pop("fade_span_frames", None)
            if track_id is None:
                audio.update(narration="", voice_clips=clips)
        elif kind == "place_media":
            _place_media(result, operation)
        elif kind == "audio_track_remove":
            tracks = result["audio"].get("tracks", [])
            retained = [track for track in tracks if track["id"] != operation.get("id")]
            if len(retained) == len(tracks):
                raise ValueError("Choose an independent audio track to remove.")
            result["audio"]["tracks"] = retained
        elif kind == "overlay_remove":
            rows = result.get("overlays", [])
            retained = [row for row in rows if row["id"] != operation.get("id")]
            if len(retained) == len(rows):
                raise ValueError("Select a visual overlay to remove.")
            result["overlays"] = retained
        elif kind == "artwork":
            from video_generation.film_artwork import validate_artwork

            shot = by_id.get(operation.get("id")) if isinstance(operation.get("id"), str) else None
            if shot is None or shot.get("media") or shot.get("pending_producer"):
                raise ValueError("Choose a browser-authored shot to edit its artwork.")
            shot.update(program=None, artwork=validate_artwork(operation.get("artwork")))
        elif kind in {"manim", "hyperframes"}:
            from dataclasses import asdict

            from video_generation.film_direction import parse_film_direction

            shot = by_id.get(operation.get("id")) if isinstance(operation.get("id"), str) else None
            if shot is None:
                raise ValueError("Select a shot for native authoring.")
            palette = operation.get("palette", {"background": "#111821", "text": "#F5F2E9", "accent": "#5EEAD4"})
            if kind == "manim":
                geometry = operation.get("geometry")
                if not isinstance(geometry, dict):
                    raise ValueError("Supply an editable Manim geometry recipe.")
                direction = {key: geometry.get(key, []) for key in ("action", "intent", "marks", "labels")}
                direction["kind"] = "geometry"
            else:
                direction = {"artwork": operation.get("artwork"), "intent": "Show authored motion graphics"}
            model = parse_film_direction({"palette": palette, "shots": [
                {**direction, "renderer": kind, "narration": ""}],}, "", "", authored=True)
            recipe = {**asdict(model.shots[0]), "palette": palette}
            for field in ("artwork", "program", "editorial", "media", "source_offset_frames", "source_duration_frames"):
                shot.pop(field, None)
            shot.update(producer=kind, native_recipe=recipe)
            shot.pop("sandbox_source", None)
        elif kind == "native_code":
            from vex_runtime.native_sandbox import ENGINES, MAX_SOURCE, sandbox_image

            identity, engine, source = operation.get("id"), operation.get("engine"), operation.get("source")
            shot = by_id.get(identity) if isinstance(identity, str) else None
            if (shot is None or not isinstance(engine, str) or engine not in ENGINES or not isinstance(source, str)
                    or not 0 < len(source.encode("utf-8")) <= MAX_SOURCE):
                raise ValueError("Choose a shot, a renderer, and a bounded UTF-8 source.")
            sandbox_image()
            for field in ("artwork", "program", "editorial", "media", "native_recipe",
                          "source_offset_frames", "source_duration_frames"):
                shot.pop(field, None)
            shot.update(producer=engine, sandbox_source={"engine": engine, "source": source})
        elif kind == "narration":
            from video_generation.models import DEFAULT_VOICE, VOICE_RE

            shot = by_id.get(operation.get("id")) if isinstance(operation.get("id"), str) else None
            value = operation.get("text")
            voice = operation.get("voice") or result.get("voice_settings", {}).get("voice", DEFAULT_VOICE)
            if (shot is None or not isinstance(value, str) or not 0 < len(value.strip()) <= 280
                    or not isinstance(voice, str) or not VOICE_RE.fullmatch(voice)):
                raise ValueError("Choose a shot, enter up to 280 characters and specify a supported voice.")
            value = " ".join(value.split())
            start = shot["start_frame"]
            length = shot["duration_frames"]
            end = start + length
            words = value.split()
            if len(words) > max(1, int(length / result["fps"] * 4)):
                raise ValueError("The sentence is too long for the shot. Write a shorter line.")
            spec = {"voice": voice, "text": value, "speed": result.get("voice_settings", {}).get("speed", 1.0),
                    "frames": length, "fps": result["fps"]}
            name = f"speech_{payload_digest(spec)}.wav"
            speech[name] = spec
            result["audio"].update(voice_clips=_without_interval(_voice_clips(result), start, end,
                                                                 result["duration_frames"], voice=True),
                                   narration="")
            result["audio"]["voice_clips"].append({"src": name, "start_frame": start, "trim_start_frame": 0,
                                                  "duration_frames": length})
            result["audio"]["voice_clips"].sort(key=lambda item: item["start_frame"])
            result["captions"] = _without_interval(result["captions"], start, end, result["duration_frames"], voice=False)
            groups = [words[index:index + 6] for index in range(0, len(words), 6)]
            for index, group in enumerate(groups):
                left = start + length * index // len(groups)
                right = start + length * (index + 1) // len(groups)
                result["captions"].append({"start_frame": left, "duration_frames": right - left, "text": " ".join(group)})
            result["captions"].sort(key=lambda item: item["start_frame"])
            shot["standfirst"] = value
        else:
            raise ValueError(f"Unsupported production edit: {kind!r}.")
    return result, speech


def _without_interval(items: list[dict], start: int, end: int, duration: int, *, voice: bool) -> list[dict]:
    return _intervals(items, 0, start, 0, voice=voice) + _intervals(items, end, duration, end, voice=voice)
