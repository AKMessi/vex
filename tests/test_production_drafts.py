import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import pytest

import config
from state import ProjectState
from tools.trim import execute as trim
from vex_runtime.cut_versions import list_versions
from vex_runtime.production_delivery import publish_delivery
from vex_runtime.production_drafts import DraftConflict, current_draft, list_drafts, preview_draft, reopen_draft, update_draft
from vex_runtime.production_edits import attach_footage, commit_production, open_timeline
from vex_runtime.studio_projects import create_project


@pytest.fixture
def project(tmp_path, monkeypatch):
    if not shutil.which(config.FFMPEG_PATH):
        pytest.skip("requires FFmpeg")
    monkeypatch.setattr(config, "AGENT_PROJECTS_DIR", str(tmp_path / "projects"))
    source = tmp_path / "footage.mp4"
    subprocess.run([config.FFMPEG_PATH, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x320:r=24:d=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    state = create_project(str(source), "Draft fixture", "offline", "", managed_source=True)
    attach_footage(state)
    return state


def _chapter(title="Signed chapter"):
    return {"op": "marker_set", "at": "1", "text": title}


def test_draft_survives_reload_and_concurrent_client_edits(project):
    empty = current_draft(project)
    assert empty["operations"] == []
    added = update_draft(project, project.revision, empty["token"], [_chapter()])
    reloaded = ProjectState.load_exact(project.project_id)
    assert reloaded.revision == project.revision
    assert current_draft(reloaded)["timeline"]["markers"] == [{"start_frame": 24, "text": "Signed chapter"}]
    assert not open_timeline(project)[1].get("markers")
    with pytest.raises(DraftConflict, match="another session"):
        update_draft(project, project.revision, empty["token"], [_chapter("Stale client")])
    removed = update_draft(project, project.revision, added["token"], [])
    assert removed["operations"] == []
    assert list_drafts(project) == []
    with pytest.raises(DraftConflict, match="another session"):
        update_draft(project, project.revision, empty["token"], [_chapter("Stale even after clearing")])


def test_detached_draft_reopens_its_original_clip_clock(project):
    original = project.working_file
    draft = update_draft(project, project.revision, None, [_chapter()])
    assert trim({"start": "0.5", "end": "2.5"}, project)["success"]
    assert current_draft(project)["operations"] == []
    assert list_drafts(project)[0]["id"] == draft["id"]
    report = reopen_draft(project, draft["id"])
    assert report["changed"]
    assert current_draft(project)["operations"] == [_chapter()]
    assert project.working_file == original
    assert len(list_versions(project)) == 1


def test_project_promotion_rolls_back_if_review_token_changed(project):
    first = update_draft(project, project.revision, None, [_chapter()])
    revised = update_draft(project, project.revision, first["token"], [_chapter("Newer title")])
    revision = project.revision
    with pytest.raises(DraftConflict, match="after review"):
        project.save(saved_draft={"id": first["id"], "token": first["token"]})
    fresh = ProjectState.load_exact(project.project_id)
    assert fresh.revision == revision
    assert current_draft(fresh)["token"] == revised["token"]


@pytest.mark.skipif(os.getenv("VEX_RUN_RENDER_TESTS") != "1", reason="requires installed Remotion")
def test_reviewed_draft_commits_once_and_chapters_reach_the_delivery(project, tmp_path):
    draft = update_draft(project, project.revision, None, [_chapter()])
    old = preview_draft(project, project.revision, draft["token"])
    newer = update_draft(project, project.revision, draft["token"], [_chapter("Final chapter")])
    with pytest.raises(DraftConflict, match="after review"):
        commit_production(project, old["cut"])
    preview = preview_draft(project, project.revision, newer["token"])
    assert commit_production(project, preview["cut"])["success"]
    assert list_drafts(project) == []
    assert len(open_timeline(project)[1]["markers"]) == 1
    output = tmp_path / "delivery.zip"
    publish_delivery(project, output, {"revision": project.revision, "start": "0.5"})
    with ZipFile(output) as archive:
        chapters = archive.read("chapters.vtt").decode()
    assert "00:00:00.500 --> 00:00:02.500\nFinal chapter" in chapters
