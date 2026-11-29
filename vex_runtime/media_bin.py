"""Durable, content-addressed media owned by one Studio project."""
from __future__ import annotations

import math
import re
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from engine import probe_video
from state import ProjectState
from vex_runtime.editorial_sources import EditorialMedia, MediaInput
from vex_runtime.locking import exclusive_file_lock
from vex_visuals.evidence import file_digest
from video_generation.remotion_revisions import _read_object, _write


_VIDEO = dict.fromkeys((".mp4", ".mov", ".m4v"), "mov") | {
    ".webm": "matroska", ".mkv": "matroska", ".avi": "avi",
}
_AUDIO = {".wav": "wav", ".mp3": "mp3", ".m4a": "mov", ".aac": "aac",
          ".flac": "flac", ".ogg": "ogg", ".opus": "ogg"}
_IMAGES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
EXTENSIONS = set(_VIDEO | _AUDIO | _IMAGES)
_PREPARED_EXTENSIONS = set(_IMAGES) | {".mp4", ".webm", ".wav", ".mp3", ".m4a"}
_ID = re.compile(r"bin_[a-f0-9]{64}")
_VERSION = "vex-media-bin-v1"


def _root(state: ProjectState) -> Path:
    root = Path(state.working_dir).resolve() / "media_bin"
    if root.resolve() != root or root.is_symlink():
        raise ValueError("The media bin must stay in the project workspace.")
    return root


def _validate_record(asset: object, identity: object) -> dict:
    if not isinstance(asset, dict) or not isinstance(identity, str) or not _ID.fullmatch(identity):
        raise ValueError("Invalid media bin record.")
    name, kind, label = (asset.get(key) for key in ("src", "kind", "label"))
    if (asset.get("version") != _VERSION or asset.get("id") != identity
            or not isinstance(label, str) or not 1 <= len(label) <= 120
            or not isinstance(name, str) or name != identity + Path(name).suffix
            or Path(name).suffix not in _PREPARED_EXTENSIONS or kind not in ("image", "video", "audio")
            or type(asset.get("size")) is not int or asset["size"] <= 0
            or not re.fullmatch(r"[a-f0-9]{64}", str(asset.get("sha256")))
            or type(asset.get("transparent")) is not bool
            or any(type(asset.get(key)) is not int or asset[key] < 0 for key in ("width", "height"))):
        raise ValueError("Invalid media bin record.")
    for key in ("duration", "audio_duration"):
        if key not in asset:
            raise ValueError("Invalid media bin record.")
        duration = asset.get(key)
        if duration is not None and (type(duration) not in {float, int} or not 0 < duration < 2**31):
            raise ValueError("Invalid media bin duration.")
    if (kind == "image" and (Path(name).suffix not in _IMAGES or asset.get("duration") is not None
                              or asset.get("audio_duration") is not None)
            or kind == "video" and (Path(name).suffix not in {".mp4", ".webm"} or not asset.get("duration"))
            or kind == "audio" and (Path(name).suffix not in {".wav", ".mp3", ".m4a"}
                                    or not asset.get("duration") or not asset.get("audio_duration"))):
        raise ValueError("The prepared file does not match its media bin record.")
    return asset


def validate_bin_records(rows: object) -> list[dict]:
    if not isinstance(rows, list):
        raise ValueError("Invalid media bin inventory.")
    valid = [_validate_record(row, row.get("id") if isinstance(row, dict) else None) for row in rows]
    if len({row["id"] for row in valid}) != len(valid):
        raise ValueError("Duplicate media bin entries.")
    return valid


def open_bin_asset(state: ProjectState, identity: object, *, verify: bool = False) -> tuple[dict, Path]:
    if not isinstance(identity, str) or not _ID.fullmatch(identity):
        raise FileNotFoundError("Select a media asset from this project.")
    directory = _root(state) / identity
    manifest = directory / "asset.json"
    if manifest.resolve(strict=True) != manifest or manifest.stat().st_size > 8192:
        raise FileNotFoundError("The media bin record is unavailable.")
    asset = _validate_record(_read_object(manifest), identity)
    path = directory / asset["src"]
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size != asset.get("size"):
        raise FileNotFoundError("The prepared media is missing or changed. Reimport the original file.")
    if verify and file_digest(path) != asset.get("sha256"):
        raise ValueError("The prepared media failed its checksum. Reimport the original file.")
    return asset, path


def open_bin_filename(state: ProjectState, name: str) -> tuple[dict, Path]:
    asset, path = open_bin_asset(state, Path(name).stem)
    if path.name != name:
        raise FileNotFoundError("Media is unavailable in this project.")
    return asset, path


def list_bin(state: ProjectState) -> list[dict]:
    assets = []
    for path in _root(state).glob("bin_*"):
        try:
            asset, _ = open_bin_asset(state, path.name)
            assets.append(asset)
        except (OSError, ValueError):
            continue
    return sorted(assets, key=lambda item: (item["label"].casefold(), item["id"]))


def import_bin_asset(state: ProjectState, source: Path, *, label: str | None = None) -> dict:
    suffix = source.suffix.lower()
    if suffix not in EXTENSIONS:
        raise ValueError("Choose a supported video, PNG, JPEG, WebP, or audio file.")
    source = source.expanduser().resolve(strict=True)
    if not source.is_file() or not source.stat().st_size:
        raise ValueError("The selected media file is empty or unavailable.")
    digest = file_digest(source)
    identity = "bin_" + digest
    root = _root(state)
    root.mkdir(exist_ok=True)
    target = root / identity
    with exclusive_file_lock(root / f"{identity}.lock", timeout_sec=45):
        repair = False
        if target.exists():
            if target.resolve() != target or not target.is_dir():
                raise ValueError("The media bin entry is outside its managed directory.")
            try:
                return open_bin_asset(state, identity, verify=True)[0]
            except (FileNotFoundError, ValueError):
                repair = True
        with tempfile.TemporaryDirectory(prefix=".import-", dir=root) as temporary:
            staging = Path(temporary)
            package = staging / "asset"
            depot = EditorialMedia(package)
            metadata = None
            if suffix in _IMAGES:
                with Image.open(source, formats=[_IMAGES[suffix]]) as image:
                    width, height = image.size
                    if getattr(image, "is_animated", False):
                        raise ValueError("Import an animated image as a video clip.")
                    transparent = "A" in image.getbands() or "transparency" in image.info
                    image.verify()
                src = depot.stage(source, prepared=MediaInput(identity, "", {}))
                kind, duration, audio_duration = "image", None, None
            else:
                kind = "audio" if suffix in _AUDIO else "video"
                demuxer = (_AUDIO if kind == "audio" else _VIDEO)[suffix]
                metadata = probe_video(str(source), input_format=demuxer)
                src = depot.stage(source, audio=kind == "audio", prepared=MediaInput(identity, demuxer, metadata))
            prepared = package / src
            prepared_digest = file_digest(prepared)
            if prepared_digest != digest and file_digest(source) != digest:
                raise ValueError("The file changed during import. Try again from a stable copy.")
            if metadata is not None:
                if prepared_digest != digest:
                    metadata = depot.probe(prepared)
                width, height = metadata["width"], metadata["height"]
                audio_duration = (metadata["audio_duration_sec"] or metadata["duration_sec"]) if metadata["has_audio"] else None
                duration = audio_duration if kind == "audio" else metadata["video_duration_sec"] or metadata["duration_sec"]
                transparent = kind == "video" and metadata["has_alpha"]
                if not duration or not math.isfinite(duration) or duration <= 0:
                    raise ValueError("The selected asset has no usable media duration.")
            display = Path((label or source.name).replace("\\", "/")).name
            display = "".join(character for character in display if character.isprintable()).strip()[:120]
            asset = {"version": _VERSION, "id": identity, "src": src, "label": display or kind.title(), "kind": kind,
                     "size": prepared.stat().st_size, "sha256": prepared_digest, "duration": duration,
                     "audio_duration": audio_duration, "width": width, "height": height, "transparent": transparent}
            _write(package / "asset.json", _validate_record(asset, identity))
            previous = staging / "previous"
            if repair:
                target.rename(previous)
            try:
                package.rename(target)
            except OSError:
                if repair:
                    previous.rename(target)
                raise
    return asset


def restore_bin(state: ProjectState, rows: list[dict], objects: Path) -> None:
    """Restore validated media entries while initializing a new project."""
    for asset in rows:
        source = objects / asset["sha256"]
        if source.stat().st_size != asset["size"]:
            raise ValueError("A portable media bin file has the wrong size.")
        directory = _root(state) / asset["id"]
        directory.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, directory / asset["src"])
        _write(directory / "asset.json", asset)


def resolve_placements(state: ProjectState, operations: list[dict], *, verify: bool = True) -> tuple[list[dict], dict[str, Path]]:
    """Resolve user-visible identifiers to metadata and sealed files for the renderer."""
    edits, assets, resolved = [], {}, {}
    for operation in operations:
        if isinstance(operation, dict) and operation.get("op") == "place_media":
            identity = operation.get("asset")
            if not isinstance(identity, str) or not _ID.fullmatch(identity):
                raise ValueError("Select a media asset from this project.")
            if identity not in resolved:
                resolved[identity] = open_bin_asset(state, identity, verify=verify)
            asset, path = resolved[identity]
            operation = {**operation, "media_spec": asset}
            assets[path.name] = path
        edits.append(operation)
    return edits, assets
