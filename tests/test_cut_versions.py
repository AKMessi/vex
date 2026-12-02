import json
from pathlib import Path
import shutil
import subprocess

import pytest

import config
from state import ProjectState
from tools.trim import execute as trim
from vex_runtime.cut_versions import list_versions, load_version, preview_version, restore_version, save_version
from vex_runtime.production_archive import export_history, open_history
from vex_runtime.production_delivery import publish_delivery, read_delivery
from vex_runtime.production_edits import attach_footage, open_timeline
from vex_runtime.project_catalog import ProjectRevisionConflict
from vex_runtime.studio_projects import create_project
from vex_visuals.evidence import file_digest


def _project(tmp_path, monkeypatch):
    base = tmp_path / "projects"
    monkeypatch.setattr(config, "AGENT_PROJECTS_DIR", str(base))
    workspace = base / "local"
    workspace.mkdir(parents=True)
    first = workspace / "first.mp4"
    first.write_bytes(b"first video")
    state = ProjectState("local", "Original label", "", "", [str(first)], str(first), str(workspace), str(workspace))
    state.save()
    return state


def _alternate(state):
    footage = Path(state.working_dir) / "second.mp4"
    footage.write_bytes(b"second video")
    state.working_file = str(footage)
    state.save()


def test_named_cut_is_immutable_and_opening_it_keeps_the_cut_you_leave(tmp_path, monkeypatch):
    state = _project(tmp_path, monkeypatch)
    revision = state.revision
    approved = save_version(state, "Client cut")
    assert state.revision == revision
    assert preview_version(state, approved["id"]).read_bytes() == b"first video"
    with pytest.raises(ValueError, match="already uses"):
        save_version(state, "CLIENT CUT")
    _alternate(state)
    state.project_name = "Latest project name"
    state.save()
    previous = state.revision
    report = restore_version(state, "client cut")
    assert report["revision"] == previous + 1
    assert state.project_name == "Latest project name"
    assert Path(state.working_file).read_bytes() == b"first video"
    recovered = next(row for row in list_versions(state) if row["id"] != approved["id"])
    assert preview_version(state, recovered["id"]).read_bytes() == b"second video"
    assert not restore_version(state, "Client cut")["changed"]
    restore_version(state, recovered["id"])
    assert {row["id"] for row in list_versions(state)} == {approved["id"], recovered["id"]}
    assert ProjectState.load_exact(state.project_id).working_file == state.working_file


def test_stale_restore_does_not_leave_a_stray_checkpoint(tmp_path, monkeypatch):
    state = _project(tmp_path, monkeypatch)
    saved = save_version(state, "Working cut A")
    _alternate(state)
    stale = ProjectState.load_exact(state.project_id)
    state.project_name = "Updated elsewhere"
    state.save()
    with pytest.raises(ProjectRevisionConflict):
        restore_version(stale, saved["id"])
    with pytest.raises(ProjectRevisionConflict):
        save_version(stale, "Stale named cut")
    assert list_versions(state) == [saved]
    assert Path(ProjectState.load_exact(state.project_id).working_file).name == "second.mp4"


def test_saved_cut_rejects_changed_media_even_if_file_size_matches(tmp_path, monkeypatch):
    state = _project(tmp_path, monkeypatch)
    entry = save_version(state, "Original")
    preview_version(state, entry["id"])
    Path(state.working_file).write_bytes(b"wrong video")
    with pytest.raises(ValueError, match="saved cut video changed"):
        load_version(state, entry["id"])
    with pytest.raises(ValueError, match="saved cut video changed"):
        preview_version(state, entry["id"])
    old = Path(state.working_file)
    _alternate(state)
    archive = tmp_path / "failed-archive"
    with pytest.raises(ValueError, match="changed before export"):
        export_history(state, archive)
    assert not archive.exists()
    old.write_bytes(b"first video")
    assert export_history(state, archive) == archive


def test_named_cuts_publish_and_reopen_with_edit_history_after_archive(tmp_path, monkeypatch):
    if not shutil.which(config.FFMPEG_PATH):
        pytest.skip("requires FFmpeg")
    monkeypatch.setattr(config, "AGENT_PROJECTS_DIR", str(tmp_path / "projects"))
    footage = tmp_path / "source.mp4"
    subprocess.run([config.FFMPEG_PATH, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x320:r=24:d=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(footage)], check=True)
    state = create_project(str(footage), "Two edits", "offline", "", managed_source=True)
    attach_footage(state)
    original = save_version(state, "Full length")
    assert trim({"start": "0.5", "end": "2.5"}, state)["success"]
    short = save_version(state, "Teaser")
    before = state.revision
    approved, snapshot = load_version(state, original["id"])
    output = tmp_path / "approved.zip"
    publish_delivery(snapshot, output, {"revision": snapshot.revision}, cut_version=approved)
    assert read_delivery(output, verify=True)["cut_version"] == {"id": original["id"], "name": "Full length"}
    assert ProjectState.load_exact(state.project_id).revision == before

    archive = export_history(state, tmp_path / "archive")
    index = json.loads((archive / "archive.json").read_text(encoding="utf-8"))
    assert {item["name"] for item in index["named_cuts"]} == {"Full length", "Teaser"}
    assert len(list((archive / "objects").iterdir())) < sum(len(row["cuts"]) for row in index["named_cuts"])
    restored = open_history(archive, "offline", "")
    assert {row["id"] for row in list_versions(restored)} == {original["id"], short["id"]}
    recovered, restored_snapshot = load_version(restored, "full length")
    assert recovered["media_sha256"] == file_digest(Path(snapshot.working_file))
    assert open_timeline(restored_snapshot)[1]["duration_frames"] == 72
    restore_version(restored, "Teaser")
    assert open_timeline(restored)[1]["duration_frames"] == 48
    assert len(restored.timeline) == 2
