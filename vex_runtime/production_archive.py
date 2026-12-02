"""Portable, deduplicated edit history with checksum-based media relinking."""
from __future__ import annotations

import json
import copy
import os
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from engine import probe_video
from state import ProjectState
from timeline import normalize_timeline
from tools.path_security import resolve_existing_project_file
from vex_runtime.cut_versions import archive_version_card, list_versions, load_version, restore_version_records
from vex_runtime.edit_graph import EditGraph
from vex_runtime.locking import exclusive_file_lock
from vex_runtime.media_bin import list_bin, open_bin_asset, restore_bin, validate_bin_records
from vex_runtime.production_bundle import DELIVERIES
from vex_runtime.production_edits import open_timeline
from vex_runtime.studio_projects import create_project
from vex_visuals.evidence import file_digest, payload_digest
from video_generation.production_timeline import audio_assets, picture_assets
from video_generation.remotion_revisions import _project_asset, _read_object, _validate_timeline, _write
from vex_runtime.production_references import open_reference, reference_path, references, validate_references


VERSION = "vex-edit-history-v1"
HASH = re.compile(r"[a-f0-9]{64}")
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".flv", ".m4v"}
MAX_CUTS = 200
GRAPH_MEDIA = VIDEO_SUFFIXES | {".png", ".jpg", ".jpeg", ".webp"}
GRAPH_REF = re.compile(r"([a-f0-9]{64})(\.[a-z0-9]{2,5})")


def _object_path(root: Path, key: object) -> Path:
    if not isinstance(key, str) or not HASH.fullmatch(key):
        raise ValueError("Invalid media checksum in archive.")
    path = root / "objects" / key
    if path.resolve() != path:
        raise ValueError("Archive media must stay in the object directory.")
    return path


def _copy_verified(source: Path, target: Path, digest: str) -> None:
    target.parent.mkdir(exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".asset-", dir=target.parent)
    os.close(handle)
    staged = Path(name)
    try:
        shutil.copyfile(source, staged)
        if file_digest(staged) != digest:
            raise ValueError("Media changed while it was copied.")
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _add_object(root: Path, source: Path) -> str:
    identity = file_digest(source)
    target = _object_path(root, identity)
    if not target.is_file():
        _copy_verified(source, target, identity)
    return identity


def _media_refs(timeline: dict) -> set[str]:
    return audio_assets(timeline) | picture_assets(timeline)


def _portable_graph(state: ProjectState, root: Path, graph: dict) -> dict:
    payload = EditGraph.from_mapping(graph).to_dict()
    for field, path_field in (("sources", "media_path"), ("layers", "asset_path")):
        for item in payload[field]:
            source = resolve_existing_project_file(item[path_field], state, allowed_suffixes=GRAPH_MEDIA)
            identity = _add_object(root, source)
            if item.get("checksum_sha256") and item["checksum_sha256"] != identity:
                raise ValueError("A source layer changed before the project was archived.")
            item[path_field] = identity + source.suffix.lower()
    return payload


def _materialize_graph(raw: dict, directory: Path, *, copy_from: Path | None = None) -> tuple[dict, set[str]]:
    graph = copy.deepcopy(raw)
    if not isinstance(graph, dict):
        raise ValueError("Invalid archived source graph.")
    objects = set()
    for field, path_field in (("sources", "media_path"), ("layers", "asset_path")):
        rows = graph.get(field, [])
        if not isinstance(rows, list) or len(rows) > 1000:
            raise ValueError("Invalid archived source graph inventory.")
        for item in rows:
            path = item.get(path_field) if isinstance(item, dict) else None
            match = GRAPH_REF.fullmatch(path) if isinstance(path, str) else None
            if not match or match[2] not in GRAPH_MEDIA:
                raise ValueError("Invalid source media reference in archive.")
            identity = match[1]
            path = directory / path
            if path.resolve() != path:
                raise ValueError("Archived source graph media must stay in the project.")
            if item.get("checksum_sha256") and item["checksum_sha256"] != identity:
                raise ValueError("Archived overlay checksum does not match its media reference.")
            if copy_from is not None and not path.is_file():
                _copy_verified(copy_from / identity, path, identity)
            item[path_field] = str(path)
            objects.add(identity)
    return EditGraph.from_mapping(graph).to_dict(), objects


def _export_history(state: ProjectState, target: Path, objects: dict[Path, str]) -> dict:
    operations = [*state.timeline, *reversed(state.redo_stack)]
    if len(operations) >= MAX_CUTS:
        raise ValueError(f"An archive can store up to {MAX_CUTS} cuts.")
    def add(path: Path) -> str:
        if path not in objects:
            objects[path] = _add_object(target, path)
        return objects[path]

    cuts = []
    for index in range(len(operations) + 1):
        operation = operations[index - 1] if index else {}
        active = index == len(state.timeline)
        video = state.working_file if active else operation.get("result_file") if index else state.source_files[0]
        if not isinstance(video, str) or not video:
            raise ValueError(f"Cut {index + 1} has no retained video.")
        media = Path(video).resolve(strict=True)
        if media.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"Cut {index + 1} has an unsupported video format.")
        snapshot = replace(state, timeline=operations[:index], working_file=str(media))
        entry = {"video": add(media), "suffix": media.suffix.lower(),
                 "label": str(operation.get("description") or "Source")[:240]}
        try:
            source, timeline = open_timeline(snapshot)
        except ValueError:
            source = None
        if source is not None:
            entry["timeline"] = timeline
            entry["media"] = {name: add(_project_asset(source / "public", name))
                              for name in sorted(_media_refs(timeline))}
        graph = state.edit_graph if active else state.artifacts.get("archived_graphs", {}).get(str(media))
        if source is None and graph and graph.get("provenance") == "source":
            entry["graph"] = _portable_graph(state, target, graph)
        cuts.append(entry)
    return {"active": len(state.timeline), "direction": state.artifacts.get("production_direction"), "cuts": cuts}


def export_history(state: ProjectState, destination: Path) -> Path:
    requested = destination.expanduser().absolute()
    target = requested.parent.resolve() / requested.name
    target.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(target.with_name(f".{target.name}.archive.lock")):
        if target.exists() or target.is_symlink():
            raise FileExistsError("The project archive destination already exists.")
        with tempfile.TemporaryDirectory(prefix=".vex-archive-", dir=target.parent) as temporary:
            stage = Path(temporary) / "project"
            stage.mkdir()
            _write_history_archive(state, stage)
            stage.rename(target)
    return target


def _write_history_archive(state: ProjectState, target: Path) -> None:
    objects: dict[Path, str] = {}
    history = _export_history(state, target, objects)
    versions = []
    for row in list_versions(state):
        _, version = load_version(state, row["id"], media=False)
        saved = _export_history(version, target, objects)
        if saved["cuts"][saved["active"]]["video"] != row["media_sha256"]:
            raise ValueError(f"The video for saved cut {row['name']!r} changed before export.")
        versions.append({**archive_version_card(row), "revision": row["revision"], **saved})
    attached = references(state)
    for row in attached:
        _add_object(target, open_reference(state, row["id"]))
    media_bin = list_bin(state)
    for asset in media_bin:
        _, path = open_bin_asset(state, asset["id"])
        if _add_object(target, path) != asset["sha256"]:
            raise ValueError("A prepared media bin asset changed before export.")
    document = {"version": VERSION, "title": state.project_name, "references": attached,
                "media_bin": media_bin, "named_cuts": versions, **history}
    _write(target / "archive.json", document)


def _load_archive(root: Path) -> tuple[dict, set[str]]:
    path = root / "archive.json"
    if path.resolve(strict=True) != path or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("The project archive manifest is unavailable.")
    metadata = _read_object(path)
    if metadata.get("version") != VERSION:
        raise ValueError("Unsupported project archive.")
    keys = set()
    for row in validate_references(metadata.get("references", [])):
        _object_path(root, row["id"])
        keys.add(row["id"])
    for asset in validate_bin_records(metadata.get("media_bin", [])):
        _object_path(root, asset["sha256"])
        keys.add(asset["sha256"])
    _validate_history(root, metadata, keys)
    versions = metadata.get("named_cuts", [])
    if not isinstance(versions, list):
        raise ValueError("Invalid archived cut inventory.")
    ids, names = set(), set()
    for row in versions:
        card = archive_version_card(row)
        name = card["name"].casefold()
        if (card["id"] in ids or name in names or type(row.get("revision")) is not int or row["revision"] < 1):
            raise ValueError("Invalid or duplicate saved cut in archive.")
        ids.add(card["id"])
        names.add(name)
        _validate_history(root, row, keys)
    return metadata, keys


def _validate_history(root: Path, history: dict, keys: set[str]) -> None:
    cuts, active = history.get("cuts"), history.get("active")
    if (not isinstance(cuts, list) or not 1 <= len(cuts) <= MAX_CUTS
            or type(active) is not int or not 0 <= active < len(cuts)):
        raise ValueError("Invalid archived edit history.")
    for cut in cuts:
        if not isinstance(cut, dict) or not isinstance(cut.get("suffix"), str) or cut["suffix"] not in VIDEO_SUFFIXES:
            raise ValueError("An archived cut has an invalid format.")
        refs = cut.get("media", {})
        if not isinstance(refs, dict):
            raise ValueError("Invalid archived media inventory.")
        if "timeline" in cut:
            from video_generation.remotion_revisions import ASSET_NAME

            timeline = _validate_timeline({"timeline": cut["timeline"]})
            if cut["suffix"] not in {Path(filename).suffix for filename in DELIVERIES} or (
                refs.keys() != _media_refs(timeline)
                or any(not ASSET_NAME.fullmatch(name) or name.endswith(".") for name in refs)
            ):
                raise ValueError("The composition does not match its archived media.")
        elif refs:
            raise ValueError("A baked cut cannot refer to composition media.")
        if "graph" in cut:
            _, objects = _materialize_graph(cut["graph"], root / "objects")
            for identity in objects:
                _object_path(root, identity)
            keys.update(objects)
        for key in (cut.get("video"), *refs.values()):
            _object_path(root, key)
            keys.add(key)


def relink_archive(root: Path, directory: Path) -> dict:
    root = root.resolve(strict=True)
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Choose a folder containing the relocated media.")
    _, keys = _load_archive(root)
    missing = set()
    for key in keys:
        stored = _object_path(root, key)
        if not stored.is_file() or file_digest(stored) != key:
            missing.add(key)
    repaired = []
    for parent, directories, names in os.walk(directory, followlinks=False):
        directories.sort()
        for name in sorted(names):
            if not missing:
                return {"relinked": repaired, "missing": []}
            candidate = Path(parent) / name
            if candidate.is_symlink() or not candidate.is_file() or not candidate.resolve().is_relative_to(directory):
                continue
            digest = file_digest(candidate)
            if digest in missing:
                _copy_verified(candidate, _object_path(root, digest), digest)
                repaired.append(digest)
                missing.remove(digest)
    return {"relinked": repaired, "missing": sorted(missing)}


def relink_project_source(state: ProjectState, relocated: Path) -> Path:
    """Link the primary footage again using the bytes in its original managed copy."""
    workspace = Path(state.working_dir).resolve()
    if not state.source_files:
        raise ValueError("This project has no original footage to relink.")
    original = Path(state.source_files[0]).absolute()
    saved = state.artifacts.get("relink_anchor")
    if isinstance(saved, str):
        managed = workspace / saved
    elif original.is_relative_to(workspace):
        managed = original
    else:
        managed = workspace / f"source_{original.name}"
    if not managed.is_relative_to(workspace) or managed.resolve() != managed or not managed.is_file():
        raise ValueError("The managed original is unavailable. Relink from a portable archive instead.")
    candidate = relocated.resolve(strict=True)
    if not candidate.is_file() or candidate.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("Choose the relocated video file.")
    if file_digest(candidate) != file_digest(managed):
        raise ValueError("This file does not match the original video checksum.")
    with exclusive_file_lock(workspace / ".source-relink.lock"):
        state.source_files[0] = str(candidate)
        state.artifacts["relink_anchor"] = managed.relative_to(workspace).as_posix()
        state.save()
    return candidate


def _restore_history(state: ProjectState, history: dict, cache: Path, cut_root: Path) -> None:
    videos = []
    graphs = {}
    operations = []
    for index, cut in enumerate(history["cuts"]):
        folder = Path(tempfile.mkdtemp(prefix="remotion-", dir=cut_root))
        output = folder / f"final{cut['suffix']}"
        try:
            os.link(cache / cut["video"], output)
        except OSError:
            shutil.copyfile(cache / cut["video"], output)
        report = folder / "revision.json"
        seal = {"output_sha256": cut["video"]}
        manifest = {"version": "vex-remotion-revision-v1", "status": "verified", "output": output.name, "receipt": seal}
        if "timeline" in cut:
            props = {"timeline": cut["timeline"]}
            _write(folder / "input_props.json", props)
            seal["timeline_sha256"] = payload_digest(props)
            manifest["asset_sha256"] = cut["media"]
            _write(folder / "render_request.json", {"render_mode": "video", "video_quality": "standard",
                                                    "video_format": output.suffix[1:]})
            for name, key in cut["media"].items():
                destination = folder / "public" / name
                destination.parent.mkdir(exist_ok=True)
                try:
                    os.link(cache / key, destination)
                except OSError:
                    shutil.copyfile(cache / key, destination)
            if index == 0:
                state.artifacts["generated_source"] = {"manifest_path": str(report)}
        _write(report, manifest)
        if "graph" in cut:
            graph, _ = _materialize_graph(cut["graph"], cache, copy_from=cache)
            graphs[str(output)] = graph
        if index:
            operations.append({"op": "edit_production" if "timeline" in cut else "archived_checkpoint",
                               "params": {"cut": folder.name}, "previous_file": str(videos[-1]),
                               "result_file": str(output), "description": str(cut.get("label", ""))[:240]})
        videos.append(output)
    active = history["active"]
    operations = normalize_timeline(operations)
    state.source_files = [str(videos[0])]
    state.timeline = operations[:active]
    state.redo_stack = list(reversed(operations[active:]))
    state.working_file = str(videos[active])
    state.metadata = probe_video(state.working_file)
    if graphs:
        state.artifacts["archived_graphs"] = graphs
    state.edit_graph = graphs.get(state.working_file) or EditGraph.from_source(state.working_file, duration=state.metadata["duration_sec"],
                                             fps=state.metadata["fps_ratio"] or state.metadata["fps"],
                                             provenance="rendered_anchor").to_dict()
    direction = history.get("direction")
    if (isinstance(direction, dict) and isinstance(direction.get("notes"), str)
            and isinstance(direction.get("locked_shots"), list)):
        state.artifacts["production_direction"] = {
            "notes": direction["notes"][:3000],
            "locked_shots": [item for item in direction["locked_shots"][:200] if isinstance(item, str)],
        }


def open_history(root: Path, provider: str, model: str) -> ProjectState:
    root = root.resolve(strict=True)
    archive, keys = _load_archive(root)
    for key in keys:
        path = _object_path(root, key)
        if not path.is_file() or file_digest(path) != key:
            raise ValueError(f"Media object {key} is missing or different. Relink the archive first.")

    def initialize(state: ProjectState) -> None:
        workspace = Path(state.working_dir)
        cache = workspace / ".archive-media"
        cache.mkdir()
        for key in keys:
            _copy_verified(_object_path(root, key), cache / key, key)
        restore_bin(state, archive.get("media_bin", []), cache)
        cut_root = workspace / "production_cuts"
        cut_root.mkdir()
        _restore_history(state, archive, cache, cut_root)
        attached = validate_references(archive.get("references", []))
        for row in attached:
            identity = row["id"]
            _copy_verified(cache / identity, reference_path(workspace, identity), identity)
        if attached:
            state.artifacts["production_references"] = attached
        named = []
        for entry in archive.get("named_cuts", []):
            saved = replace(state, artifacts={}, revision=entry["revision"])
            _restore_history(saved, entry, cache, cut_root)
            named.append((entry, saved))
        restore_version_records(state, named)

    first = archive["cuts"][0]
    title = str(archive.get("title") or "Restored project")[:120]
    return create_project(str(_object_path(root, first["video"])), title, provider, model,
                          managed_source=True, initialize=initialize)
