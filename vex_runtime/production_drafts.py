"""Durable production drafts pinned to the composition they edit."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid

from state import ProjectState, utc_now_iso
from vex_runtime.cut_versions import _catalog, _database, reopen_cut
from vex_runtime.production_edits import _patch, open_timeline, preview_production
from vex_runtime.project_catalog import ProjectRevisionConflict, _decode_revision
from vex_visuals.evidence import payload_digest
from video_generation.production_timeline import cue_id


LIVE_OPERATIONS = {
    "caption", "canvas", "music_gain", "voice_gain", "split", "reorder", "trim", "remove_range",
    "audio_track_gain", "audio_track_remove", "audio_clip_mix", "overlay_remove", "place_media", "marker_set", "marker_remove",
}
_ID = re.compile(r"[a-f0-9]{64}")
_MAX_BYTES = 64 * 1024


class DraftConflict(ProjectRevisionConflict):
    """Another editing session changed the draft or its base."""


def _base(state: ProjectState) -> tuple[str, dict]:
    source, timeline = open_timeline(state)
    locked = state.artifacts.get("production_direction", {}).get("locked_shots", [])
    return payload_digest([str(source), timeline, locked]), timeline


def _exists(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='production_drafts'").fetchone() is not None


def _row(db: sqlite3.Connection, identity: str):
    return db.execute("SELECT * FROM production_drafts WHERE id=?", (identity,)).fetchone() if _exists(db) else None


def _card(row: sqlite3.Row) -> dict:
    return {key: row[key] for key in ("id", "base_revision", "updated_at", "edit_count")}


def list_drafts(state: ProjectState) -> list[dict]:
    path = _database(state)
    if not path.is_file():
        return []
    with _catalog(path) as db:
        if not _exists(db):
            return []
        rows = db.execute(
            "SELECT id,base_revision,updated_at,edit_count FROM production_drafts "
            "WHERE edit_count>0 ORDER BY updated_at DESC,rowid DESC"
        )
        return [_card(row) for row in rows]


def _read(state: ProjectState, identity: str):
    path = _database(state)
    if path.is_file():
        with _catalog(path) as db:
            return _row(db, identity)
    return None


def live_edit_timeline(state: ProjectState, operations: object, *, allow_noop: bool = False) -> dict:
    if not isinstance(operations, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("op"), str) or item["op"] not in LIVE_OPERATIONS
        for item in operations
    ):
        raise ValueError("This change needs a rendered preview.")
    _, _, timeline, _ = _patch(state, {"revision": state.revision, "operations": operations},
                                verify_assets=False, allow_noop=allow_noop)
    return timeline


def _response(state: ProjectState, identity: str, row, operations: list, timeline: dict, *, error: str = "") -> dict:
    timeline = {**timeline, "captions": [{**cue, "id": cue_id(cue)} for cue in timeline["captions"]]}
    return {"revision": state.revision, "id": identity, "token": row["token"] if row else None,
            "operations": operations, "timeline": timeline, "error": error,
            "entry": _card(row) if row and operations else None}


def current_draft(state: ProjectState) -> dict:
    identity, base = _base(state)
    row = _read(state, identity)
    operations = json.loads(row["operations"]) if row else []
    timeline, error = base, ""
    if operations:
        try:
            timeline = live_edit_timeline(state, operations, allow_noop=True)
        except OSError:
            error = "A source file needed by this draft is unavailable."
        except ValueError as exc:
            error = str(exc)
    return _response(state, identity, row, operations, timeline, error=error)


def update_draft(state: ProjectState, revision: object, token: object, operations: object) -> dict:
    if type(revision) is not int or revision != state.revision:
        raise DraftConflict("The working cut changed. Reload it before editing this draft.")
    if not isinstance(operations, list):
        raise ValueError("Provide a list of draft edits.")
    encoded = json.dumps(operations, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > _MAX_BYTES:
        raise ValueError("Review and save these edits before adding more to the draft.")
    identity, base = _base(state)
    timeline = live_edit_timeline(state, operations, allow_noop=True) if operations else base
    if timeline == base:
        operations, encoded = [], "[]"
    if not _database(state).is_file():
        state.save()
    with _catalog(_database(state), write=True) as db:
        latest = db.execute("SELECT MAX(revision) FROM project_revisions").fetchone()[0]
        if latest != state.revision:
            raise DraftConflict("The working cut changed. Reload it before editing this draft.")
        db.execute(
            "CREATE TABLE IF NOT EXISTS production_drafts ("
            "id TEXT PRIMARY KEY, token TEXT NOT NULL, base_revision INTEGER NOT NULL, "
            "updated_at TEXT NOT NULL, edit_count INTEGER NOT NULL, operations TEXT NOT NULL)"
        )
        row = _row(db, identity)
        if token != (row["token"] if row else None):
            raise DraftConflict("The draft changed in another session. Reload it to see the saved edits.")
        db.execute(
            "INSERT INTO production_drafts VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
            "token=excluded.token, base_revision=excluded.base_revision, updated_at=excluded.updated_at, "
            "edit_count=excluded.edit_count, operations=excluded.operations",
            (identity, uuid.uuid4().hex, state.revision, utc_now_iso(), len(operations), encoded),
        )
        return _response(state, identity, _row(db, identity), operations, timeline)


def reopen_draft(state: ProjectState, identity: object) -> dict:
    if not isinstance(identity, str) or not _ID.fullmatch(identity):
        raise FileNotFoundError("Saved draft not found.")
    path = _database(state)
    if not path.is_file():
        raise FileNotFoundError("Saved draft not found.")
    with _catalog(path) as db:
        row = _row(db, identity)
        if row is None or not row["edit_count"]:
            raise FileNotFoundError("Saved draft not found.")
        revision = db.execute(
            "SELECT revision,payload_json,payload_sha256 FROM project_revisions WHERE revision=?", (row["base_revision"],),
        ).fetchone()
        if revision is None:
            raise ValueError("The saved draft has no retained base cut.")
        snapshot = ProjectState.from_dict(_decode_revision(revision, path))
    if snapshot.project_id != state.project_id or _base(snapshot)[0] != identity:
        raise ValueError("The original draft composition changed. Recover it from a project archive.")
    try:
        same_base = _base(state)[0] == identity
    except (OSError, ValueError):
        same_base = False
    if not same_base:
        reopen_cut(state, snapshot)
    return {"id": identity, "revision": state.revision, "changed": not same_base}


def preview_draft(state: ProjectState, revision: object, token: object) -> dict:
    if type(revision) is not int or revision != state.revision:
        raise DraftConflict("The working cut changed. Reload it before reviewing the draft.")
    draft = current_draft(state)
    if draft["token"] != token:
        raise DraftConflict("The draft changed. Reload it before reviewing.")
    if draft["error"]:
        raise ValueError(draft["error"])
    if not draft["operations"]:
        raise ValueError("Add an edit to the draft before reviewing it.")
    return preview_production(state, {"revision": state.revision, "operations": draft["operations"]},
                              saved_draft={"id": draft["id"], "token": token})


def assert_draft_token(db: sqlite3.Connection, receipt: dict) -> None:
    row = _row(db, receipt["id"])
    if row is None or not row["edit_count"] or row["token"] != receipt["token"]:
        raise DraftConflict("The draft changed after review. Review it again before saving.")


def check_draft_token(state: ProjectState, receipt: dict) -> None:
    with _catalog(_database(state)) as db:
        assert_draft_token(db, receipt)


def consume_draft(db: sqlite3.Connection, receipt: dict) -> None:
    assert_draft_token(db, receipt)
    db.execute("DELETE FROM production_drafts WHERE id=?", (receipt["id"],))
