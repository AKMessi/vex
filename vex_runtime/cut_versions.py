"""Named cuts share project media and preserve their own editing state."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
import uuid
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

from state import ProjectState, utc_now_iso
from vex_runtime.project_catalog import (
    ProjectCatalogError, ProjectRevisionConflict, _assert_local_path, _check_schema, _connect,
    _decode_revision, catalog_path, read_snapshot,
)
from vex_visuals.evidence import file_digest, payload_digest


_ID = re.compile(r"[0-9a-f]{32}")
_PROJECT_ARTIFACTS = {"production_references"}


def _name(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Enter a name for the cut.")
    value = unicodedata.normalize("NFC", value.strip())
    if not 1 <= len(value) <= 80 or not value.isprintable():
        raise ValueError("Use a cut name of 1 to 80 printable characters.")
    return value


def _key(state: ProjectState) -> str:
    return payload_digest([state.working_file, state.timeline, state.redo_stack, state.edit_graph,
                           state.artifacts.get("production_direction")])


def _table(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS named_cuts ("
        "id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE, "
        "saved_at TEXT NOT NULL, cut_key TEXT NOT NULL, summary TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL)"
    )
    connection.execute("CREATE INDEX IF NOT EXISTS named_cuts_key ON named_cuts(cut_key)")


def _exists(connection: sqlite3.Connection) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='named_cuts'"
    ).fetchone() is not None


def _card(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "name": row["name"], "saved_at": row["saved_at"], **json.loads(row["summary"])}


def _database(state: ProjectState) -> Path:
    path = catalog_path(state.working_dir)
    _assert_local_path(path)
    return path


@contextmanager
def _catalog(path: Path, *, write: bool = False):
    try:
        with closing(_connect(path)) as connection, connection:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            _check_schema(connection)
            yield connection
    except sqlite3.Error as exc:
        raise ProjectCatalogError("Unable to access the saved cuts in this project.") from exc


@lru_cache(maxsize=64)
def _preview_digest(path: Path, size: int, modified: int, changed: int) -> str:
    return file_digest(path)


def _insert(connection: sqlite3.Connection, entry: dict, state: ProjectState, *, auto: bool = False) -> dict:
    from vex_runtime.production_edits import verified_composition

    _table(connection)
    key = _key(state)
    if auto and connection.execute("SELECT 1 FROM named_cuts WHERE cut_key = ?", (key,)).fetchone():
        return {}
    name = entry["name"]
    if auto and connection.execute("SELECT 1 FROM named_cuts WHERE name_key = ?", (name.casefold(),)).fetchone():
        name = f"{name} ({entry['id'][:8]})"
    try:
        verified_composition(state)
        editable = True
    except (ValueError, OSError):
        editable = False
    media = _saved_media(state)
    summary = {"revision": state.revision, "duration": state.metadata.get("duration_sec"),
               "width": state.metadata.get("width"), "height": state.metadata.get("height"),
               "edits": len(state.timeline), "editable": editable, "media_sha256": file_digest(media),
               "media_bytes": media.stat().st_size}
    payload = json.dumps(state.capture_snapshot(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    try:
        connection.execute(
            "INSERT INTO named_cuts (id, name, name_key, saved_at, cut_key, summary, payload_json, payload_sha256) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (entry["id"], name, name.casefold(), entry["saved_at"], key, json.dumps(summary), payload,
             hashlib.sha256(payload.encode("utf-8")).hexdigest()),
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError("A saved cut already uses that name or identifier.") from exc
    return {**entry, "name": name, **summary}


def _entry(name: object) -> dict:
    return {"id": uuid.uuid4().hex, "name": _name(name), "saved_at": utc_now_iso()}


def list_versions(state: ProjectState) -> list[dict]:
    path = _database(state)
    if not path.is_file():
        return []
    with _catalog(path) as connection:
        if not _exists(connection):
            return []
        rows = connection.execute("SELECT id, name, saved_at, summary FROM named_cuts ORDER BY saved_at DESC, rowid DESC")
        return [_card(row) for row in rows]


def _saved_media(state: ProjectState) -> Path:
    path = Path(state.working_file).resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The cut has no retained video. Relink its project media first.")
    return path


def save_version(state: ProjectState, name: object) -> dict:
    entry = _entry(name)
    if not _database(state).is_file():
        _saved_media(state)
        state.save()
    path = _database(state)
    with _catalog(path, write=True) as connection:
        latest = connection.execute(
            "SELECT revision, payload_json, payload_sha256 FROM project_revisions ORDER BY revision DESC LIMIT 1"
        ).fetchone()
        if latest is None or int(latest["revision"]) != state.revision:
            raise ProjectRevisionConflict("The project changed. Refresh it before saving a named cut.")
        stored = ProjectState.from_dict(_decode_revision(latest, path))
        if stored.project_id != state.project_id:
            raise ProjectCatalogError("The cut belongs to a different project.")
        return _insert(connection, entry, stored)


def load_version(state: ProjectState, selector: object, *, media: bool = True) -> tuple[dict, ProjectState]:
    name = _name(selector)
    path = _database(state)
    if path.is_file():
        with _catalog(path) as connection:
            if _exists(connection):
                row = connection.execute(
                    "SELECT * FROM named_cuts WHERE id=? OR name_key=? ORDER BY id=? DESC LIMIT 1",
                    (name, name.casefold(), name),
                ).fetchone()
                if row is not None:
                    raw = str(row["payload_json"])
                    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != row["payload_sha256"]:
                        raise ProjectCatalogError("Named cut checksum mismatch.")
                    snapshot = ProjectState.from_dict(json.loads(raw))
                    if (snapshot.project_id != state.project_id
                            or Path(snapshot.working_dir).resolve() != Path(state.working_dir).resolve()):
                        raise ProjectCatalogError("The named cut does not belong to this project.")
                    card = _card(row)
                    if media and file_digest(_saved_media(snapshot)) != card["media_sha256"]:
                        raise ValueError("The saved cut video changed. Relink it from a verified archive.")
                    return card, snapshot
    raise FileNotFoundError("No saved cut matches that name or ID.")


def preview_version(state: ProjectState, identity: object) -> Path:
    if not isinstance(identity, str) or not _ID.fullmatch(identity):
        raise FileNotFoundError("Saved cut not found.")
    card, snapshot = load_version(state, identity, media=False)
    path = _saved_media(snapshot)
    info = path.stat()
    if (info.st_size != card["media_bytes"]
            or _preview_digest(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != card["media_sha256"]):
        raise ValueError("The saved cut video changed. Relink it from a verified archive.")
    return path


def restore_version(state: ProjectState, selector: object) -> dict:
    card, target = load_version(state, selector)
    if card["editable"]:
        from vex_runtime.production_edits import open_timeline

        open_timeline(target)
    changed = reopen_cut(state, target)
    return {"version": card, "revision": state.revision, "changed": changed}


def reopen_cut(state: ProjectState, target: ProjectState) -> bool:
    if _key(state) == _key(target):
        latest = read_snapshot(state.working_dir)
        if latest is None or latest["revision"] != state.revision:
            raise ProjectRevisionConflict("The project changed. Refresh it before opening a named cut.")
        return False
    # Keep project identity and current shared resources. Editing and chat state
    # belong to the cut being reopened.
    for key in _PROJECT_ARTIFACTS:
        target.artifacts.pop(key, None)
        if key in state.artifacts:
            target.artifacts[key] = state.artifacts[key]
    for field in ("project_name", "provider", "model", "output_dir"):
        setattr(target, field, getattr(state, field))
    target.revision = state.revision
    entry = _entry(f"Before opening cut (revision {state.revision})")
    target.save(previous_cut=entry)
    state.restore_snapshot(target.capture_snapshot(), persist=False)
    return True


def keep_previous(connection: sqlite3.Connection, entry: dict, snapshot: dict) -> None:
    state = ProjectState.from_dict(snapshot)
    if state.working_file and Path(state.working_file).is_file():
        _insert(connection, entry, state, auto=True)


def archive_version_card(row: object) -> dict:
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not _ID.fullmatch(row["id"]):
        raise ValueError("Invalid archived cut identifier.")
    saved_at = row.get("saved_at")
    if not isinstance(saved_at, str) or not 1 <= len(saved_at) <= 64:
        raise ValueError("Invalid archived cut date.")
    return {"id": row["id"], "name": _name(row.get("name")), "saved_at": saved_at}


def restore_version_records(state: ProjectState, versions: list[tuple[dict, ProjectState]]) -> None:
    if not versions:
        return
    from vex_runtime.project_catalog import initialize_catalog

    initialize_catalog(state.working_dir)
    with _catalog(_database(state), write=True) as connection:
        for entry, version in versions:
            _insert(connection, archive_version_card(entry), version)
