import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

import config
from engine import probe_video
from vex_runtime.media_bin import import_bin_asset, list_bin, open_bin_asset
from vex_runtime.production_archive import export_history, open_history
from vex_runtime.production_edits import attach_footage, commit_production, open_timeline, preview_production
from vex_runtime.studio_projects import create_project
from vex_web.live_player import live_media, live_timeline
from video_generation.production_timeline import apply_timeline_edits


def _operation(mode, asset="fixture", **options):
    return {"op": "place_media", "asset": asset, "mode": mode, "at": "1", "duration": "1", **options}


def test_insert_splits_linked_ranges_once_and_preserves_the_source_clock():
    picture = {"src": "source.mp4", "kind": "video", "fit": "contain", "trim_start_frame": 9}
    timeline = {
        "fps": 24, "duration_frames": 96,
        "scenes": [{"id": "original", "start_frame": 0, "duration_frames": 96, "media": picture}],
        "markers": [{"start_frame": 24, "text": "Next chapter"}],
        "captions": [{"start_frame": 20, "duration_frames": 12, "text": "Crossing cue"}],
        "overlays": [{"id": "cover", "track": 1, "start_frame": 20, "duration_frames": 12, "media": picture,
                      "fade_in_frames": 6}],
        "audio": {"narration": "voice.wav", "tracks": [{"id": "effect", "name": "Effect", "clips": [
            {"id": "sound", "src": "sound.mp4", "start_frame": 20, "duration_frames": 12,
             "trim_start_frame": 8, "playback_rate": 2, "fade_in_frames": 6},
        ]}]},
    }
    media = {"kind": "video", "duration": 4, "audio_duration": 4, "transparent": False,
             "src": "insert.mp4", "id": "fixture", "label": "Insert"}
    operation = _operation("insert", source_start="1/2", media_spec=media)
    after = apply_timeline_edits(timeline, [operation])
    assert timeline["duration_frames"] == 96
    assert [(row["start_frame"], row["duration_frames"]) for row in after["scenes"]] == [(0, 24), (24, 24), (48, 72)]
    assert after["scenes"][-1]["source_offset_frames"] == 24
    assert after["scenes"][1]["media"]["trim_start_frame"] == 12
    assert after["markers"][0]["start_frame"] == 48
    assert [(row["start_frame"], row["duration_frames"]) for row in after["captions"]] == [(20, 4), (48, 8)]
    overlay = after["overlays"][1]
    assert (overlay["start_frame"], overlay["media"]["trim_start_frame"], overlay["fade_offset_frames"]) == (48, 13, 4)
    voice_tail = after["audio"]["voice_clips"][1]
    assert (voice_tail["start_frame"], voice_tail["trim_start_frame"]) == (48, 24)
    effect_tail = after["audio"]["tracks"][0]["clips"][1]
    assert (effect_tail["start_frame"], effect_tail["trim_start_frame"], effect_tail["fade_offset_frames"]) == (48, 16, 4)
    assert after["audio"]["tracks"][1]["clips"][0]["duration_frames"] == 24
    assert apply_timeline_edits(timeline, [operation]) == after


@pytest.fixture
def media_project(tmp_path, monkeypatch):
    if not shutil.which(config.FFMPEG_PATH):
        pytest.skip("requires FFmpeg")
    monkeypatch.setattr(config, "AGENT_PROJECTS_DIR", str(tmp_path / "projects"))
    source = tmp_path / "opening.mp4"
    subprocess.run([
        config.FFMPEG_PATH, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x320:r=24:d=3",
        "-f", "lavfi", "-i", "sine=f=330:r=48000:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(source),
    ], check=True)
    state = create_project(str(source), "Mixed media project", "offline", "", managed_source=True)
    attach_footage(state)
    graphic = tmp_path / "corner.png"
    Image.new("RGBA", (96, 96), (255, 40, 0, 192)).save(graphic)
    sound = tmp_path / "chime.flac"
    subprocess.run([
        config.FFMPEG_PATH, "-v", "error", "-f", "lavfi", "-i", "sine=f=900:r=48000:d=2", str(sound),
    ], check=True)
    return state, source, graphic, sound


def test_media_bin_is_deduplicated_playable_and_included_in_portable_history(media_project, tmp_path):
    state, _, graphic, sound = media_project
    revision = state.revision
    first = import_bin_asset(state, graphic)
    assert import_bin_asset(state, graphic, label="different.png") == first
    _, managed = open_bin_asset(state, first["id"])
    managed.write_bytes(b"X" * managed.stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        open_bin_asset(state, first["id"], verify=True)
    assert import_bin_asset(state, graphic) == first
    second = import_bin_asset(state, sound)
    assert Path(second["src"]).suffix == ".m4a"
    assert state.revision == revision
    graphic.unlink()
    sound.unlink()
    assert open_bin_asset(state, first["id"], verify=True)[1].is_file()
    archive = export_history(state, tmp_path / "archive")
    assert {row["id"] for row in json.loads((archive / "archive.json").read_text())["media_bin"]} == {first["id"], second["id"]}
    restored = open_history(archive, "offline", "")
    assert list_bin(restored) == list_bin(state)
    assert open_bin_asset(restored, second["id"], verify=True)[1].is_file()
    with pytest.raises(FileNotFoundError):
        open_bin_asset(state, "../production_cuts")


def test_live_placement_uses_authoritative_project_media_without_committing(media_project):
    state, _, graphic, sound = media_project
    art, audio = (import_bin_asset(state, path) for path in (graphic, sound))
    revision = state.revision
    patch = {"revision": revision, "operations": [
        _operation("overlay", art["id"], media_spec={"src": "untrusted.mp4"}),
        _operation("audio", audio["id"], gain=.25),
    ]}
    draft = live_timeline(state, patch)
    assert draft["overlays"][0]["media"]["src"] == art["src"]
    assert draft["audio"]["tracks"][-1]["clips"][0]["gain"] == .25
    assert live_media(state, art["src"]) == open_bin_asset(state, art["id"])[1]
    assert state.revision == revision
    assert not open_timeline(state)[1]["overlays"]
    patch["operations"][0]["asset"] = "bin_" + "a" * 64
    with pytest.raises(FileNotFoundError):
        live_timeline(state, patch)


@pytest.mark.skipif(os.getenv("VEX_RUN_RENDER_TESTS") != "1", reason="requires installed Remotion")
def test_mixed_media_preview_commit_and_portable_cut_use_the_same_assets(media_project, tmp_path):
    state, source, graphic, sound = media_project
    footage, art, audio = (import_bin_asset(state, path) for path in (source, graphic, sound))
    for path in (source, graphic, sound):
        path.unlink()
    version = state.revision
    patch = {"revision": version, "operations": [
        _operation("insert", footage["id"], source_start="1", duration="1/2"),
        _operation("overlay", art["id"], at="1/4", duration="1/2"),
        _operation("audio", audio["id"], at="1/2", duration="1/2", gain=.5),
    ]}
    preview = preview_production(state, patch)
    assert len(preview["frames"]) == 3
    assert state.revision == version
    assert commit_production(state, preview["cut"])["success"]
    root, timeline = open_timeline(state)
    assert len(timeline["scenes"]) == 3
    assert timeline["overlays"][0]["media"]["src"] == art["src"]
    assert probe_video(state.working_file)["video_frame_count"] == 84
    assert probe_video(state.working_file)["has_audio"]
    def decode(path, at, *args):
        return subprocess.check_output([
            config.FFMPEG_PATH, "-v", "error", "-ss", at, "-i", str(path), *args, "-",
        ])

    raw_frame = ["-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo"]
    before = np.frombuffer(decode(state.source_files[0], "0.5", *raw_frame), dtype=np.uint8).reshape(320, 320, 3)
    after = np.frombuffer(decode(state.working_file, "0.5", *raw_frame), dtype=np.uint8).reshape(320, 320, 3)
    assert np.mean(np.abs(before[180:270, 180:270].astype(int) - after[180:270, 180:270])) > 20
    samples = np.frombuffer(decode(state.working_file, "0.6", "-t", "0.2", "-ac", "1", "-ar", "48000",
                                   "-f", "s16le"), dtype="<i2")
    spectrum = np.abs(np.fft.rfft(samples))
    assert spectrum[180] > spectrum[160] * 5  # The 900 Hz layer is present in the rendered mix.
    for asset in (footage, art, audio):
        assert (root / "public" / asset["src"]).is_file()
    restored = open_history(export_history(state, tmp_path / "archive"), "offline", "")
    assert open_timeline(restored)[1] == timeline
    assert list_bin(restored) == list_bin(state)
