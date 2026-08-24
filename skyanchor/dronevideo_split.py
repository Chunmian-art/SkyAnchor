"""Fail-closed split handling for the DroneVideo training adapter.

This module intentionally has no ML dependencies so split validation can be
tested and run before videos, masks, or model code are loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


_VIDEO_ID_FIELDS = (
    "vid",
    "video_id",
    "video_name",
    "video_path",
    "video",
    "filename",
    "file",
    "path",
)
_CONTAINER_FIELDS = (
    "video_ids",
    "videos",
    "train",
    "test",
    "exclude",
    "data",
    "items",
    "annotations",
)
_VIDEO_SUFFIXES = (".json", ".pkl", ".mp4", ".mov", ".avi", ".mkv", ".webm")
_SPLIT_AUDIT_SCHEMA_VERSION = 3


class DroneVideoSplitError(ValueError):
    """Raised when a DroneVideo split cannot be proven safe for training."""


@dataclass(frozen=True)
class DroneVideoSplit:
    """Validated canonical video IDs and the manifests that produced them."""

    train_ids: frozenset[str]
    excluded_ids: frozenset[str]
    train_manifest: Path
    exclusion_manifests: tuple[Path, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_ids(video_ids: Iterable[str]) -> str:
    payload = json.dumps(
        sorted(map(str, video_ids)), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _training_protocol(oracle_positive_frames: bool) -> dict[str, object]:
    """Describe the temporal/Level1 policy that materially defines a run."""

    if not isinstance(oracle_positive_frames, bool):
        raise DroneVideoSplitError(
            "oracle_positive_frames must be an explicit boolean in the training audit")
    if oracle_positive_frames:
        return {
            "dronevideo_oracle_positive_frames": True,
            "temporal_sampling": "gt_positive_timestamp_candidate_pool",
            "level1_policy": "include_untimestamped_boxes_via_gt_positive_frames",
            "reporting_class": "ORACLE_TEMPORAL_ABLATION_NOT_STANDARD",
        }
    return {
        "dronevideo_oracle_positive_frames": False,
        "temporal_sampling": "complete_decoded_video_timeline",
        "level1_policy": "exclude_untimestamped_box_prompts",
        "reporting_class": "STANDARD_FULL_TIMELINE",
    }


def build_split_audit_record(
        split: DroneVideoSplit, *, oracle_positive_frames: bool) -> dict[str, object]:
    """Build a durable, content-bound split and training-protocol record."""

    overlap = sorted(split.train_ids.intersection(split.excluded_ids))
    if overlap:
        raise DroneVideoSplitError(
            "cannot audit an unsafe DroneVideo split with train/exclusion overlap")
    current_train_ids = read_video_manifest(split.train_manifest)
    if current_train_ids != split.train_ids:
        raise DroneVideoSplitError(
            "DroneVideo train manifest changed between split validation and audit")
    exclusion_records = []
    current_excluded_ids: set[str] = set()
    for path in split.exclusion_manifests:
        ids = read_video_manifest(path)
        current_excluded_ids.update(ids)
        exclusion_records.append({
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
            "normalized_id_count": len(ids),
            "normalized_ids_sha256": _sha256_ids(ids),
        })
    if frozenset(current_excluded_ids) != split.excluded_ids:
        raise DroneVideoSplitError(
            "DroneVideo exclusion manifest changed between split validation and audit")
    return {
        "schema_version": _SPLIT_AUDIT_SCHEMA_VERSION,
        "kind": "skyanchor_dronevideo_training_split",
        "training_protocol": _training_protocol(oracle_positive_frames),
        "train_manifest": {
            "path": str(split.train_manifest.resolve()),
            "sha256": _sha256_file(split.train_manifest),
            "normalized_id_count": len(split.train_ids),
            "normalized_ids_sha256": _sha256_ids(split.train_ids),
        },
        "exclusion_manifests": exclusion_records,
        "excluded_normalized_id_count": len(split.excluded_ids),
        "excluded_normalized_ids_sha256": _sha256_ids(split.excluded_ids),
        "normalized_overlap_count": 0,
        "validation": "CALLER_SUPPLIED_NORMALIZED_VIDEO_ID_DISJOINTNESS_ONLY",
        "publisher_exclusion_manifest_authenticated": False,
        "content_duplicate_check": "NOT_PERFORMED_RENAMED_COPIES_NOT_EXCLUDED",
        "reportable_as_test_leakage_proof": False,
        "limitation": (
            "This self-authored audit does not authenticate a publisher test manifest "
            "and cannot exclude renamed or transcoded copies of held-out content."),
    }


def _load_split_audit_record(path: Path) -> dict[str, object]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            record = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DroneVideoSplitError(
            f"failed to read DroneVideo split audit {path}: {exc}") from exc
    if (not isinstance(record, dict)
            or record.get("schema_version") != _SPLIT_AUDIT_SCHEMA_VERSION
            or record.get("kind") != "skyanchor_dronevideo_training_split"):
        raise DroneVideoSplitError(f"unsupported DroneVideo split audit: {path}")
    return record


def _split_audit_identity(record: Mapping[str, object]) -> dict[str, object]:
    """Return path-independent fields that define the actual train split."""

    try:
        train = record["train_manifest"]
        exclusions = record["exclusion_manifests"]
        if not isinstance(train, Mapping) or not isinstance(exclusions, list):
            raise TypeError
        normalized_exclusions = []
        for item in exclusions:
            if not isinstance(item, Mapping):
                raise TypeError
            normalized_exclusions.append({
                "sha256": item["sha256"],
                "normalized_id_count": item["normalized_id_count"],
                "normalized_ids_sha256": item["normalized_ids_sha256"],
            })
        identity = {
            "schema_version": record["schema_version"],
            "kind": record["kind"],
            "training_protocol": record["training_protocol"],
            "train_manifest": {
                "sha256": train["sha256"],
                "normalized_id_count": train["normalized_id_count"],
                "normalized_ids_sha256": train["normalized_ids_sha256"],
            },
            "exclusion_manifests": normalized_exclusions,
            "excluded_normalized_id_count": record["excluded_normalized_id_count"],
            "excluded_normalized_ids_sha256": record["excluded_normalized_ids_sha256"],
            "normalized_overlap_count": record["normalized_overlap_count"],
            "validation": record["validation"],
            "publisher_exclusion_manifest_authenticated":
                record["publisher_exclusion_manifest_authenticated"],
            "content_duplicate_check": record["content_duplicate_check"],
            "reportable_as_test_leakage_proof":
                record["reportable_as_test_leakage_proof"],
        }
    except (KeyError, TypeError) as exc:
        raise DroneVideoSplitError("incomplete DroneVideo split audit record") from exc
    if identity["normalized_overlap_count"] != 0:
        raise DroneVideoSplitError("DroneVideo split audit does not prove zero overlap")
    if identity["reportable_as_test_leakage_proof"] is not False:
        raise DroneVideoSplitError(
            "self-authored DroneVideo split audit cannot claim publisher-authenticated leakage safety")
    return identity


def _resume_audit_provenance(resume_from_checkpoint: str | os.PathLike[str],
                             current_record: Mapping[str, object]) -> dict[str, object]:
    checkpoint = Path(resume_from_checkpoint).expanduser().resolve()
    candidates = (
        checkpoint / "dronevideo_split_audit.json",
        checkpoint.parent / "dronevideo_split_audit.json",
    )
    found = [path for path in candidates if path.is_file()]
    if not found:
        raise DroneVideoSplitError(
            "refusing DroneVideo checkpoint continuation without a prior "
            f"split audit: {checkpoint}")

    current_identity = _split_audit_identity(current_record)
    for path in found:
        prior_record = _load_split_audit_record(path)
        if _split_audit_identity(prior_record) != current_identity:
            raise DroneVideoSplitError(
                "DroneVideo resume checkpoint was trained with a different or "
                f"unverifiable split audit: {path}")
    selected = found[0]
    return {
        "checkpoint": str(checkpoint),
        "audit_path": str(selected.resolve()),
        "audit_sha256": _sha256_file(selected),
    }


def write_split_audit_record(path: str | os.PathLike[str],
                             split: DroneVideoSplit, *,
                             oracle_positive_frames: bool,
                             resume_from_checkpoint: str | os.PathLike[str] | None = None,
                             write: bool = True) -> dict[str, object]:
    """Validate and, on the global writer, atomically install split provenance.

    Existing records are immutable: a different split aborts instead of being
    overwritten. Checkpoint continuation additionally requires a matching
    audit beside the checkpoint or at its run root.
    """

    destination = Path(path)
    record = build_split_audit_record(
        split, oracle_positive_frames=oracle_positive_frames)
    if resume_from_checkpoint is not None:
        record["resumed_from"] = _resume_audit_provenance(
            resume_from_checkpoint, record)

    if destination.exists():
        existing = _load_split_audit_record(destination)
        if _split_audit_identity(existing) != _split_audit_identity(record):
            raise DroneVideoSplitError(
                "refusing to overwrite an existing DroneVideo split audit with "
                f"different manifests: {destination}")
        return existing
    if not write:
        return record

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            existing = _load_split_audit_record(destination)
            if _split_audit_identity(existing) != _split_audit_identity(record):
                raise DroneVideoSplitError(
                    "concurrent DroneVideo split audit has different manifests: "
                    f"{destination}")
            return existing
    except BaseException:
        raise
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return record


def normalize_video_id(value: object) -> str:
    """Return a path- and extension-independent canonical video ID."""

    if not isinstance(value, (str, os.PathLike)):
        raise DroneVideoSplitError(
            f"video ID must be a string or path, got {type(value).__name__}")

    raw = os.fspath(value).strip().replace("\\", "/")
    if not raw:
        raise DroneVideoSplitError("video ID must not be empty")

    video_id = raw.rsplit("/", 1)[-1].strip()
    # Some exports use compound names such as ``clip.mp4.json``. Strip every
    # recognized container/annotation suffix so those cannot evade overlap
    # detection against a plain ``clip`` or ``clip.mp4`` manifest entry.
    while True:
        lower_id = video_id.casefold()
        matched = next((suffix for suffix in _VIDEO_SUFFIXES if lower_id.endswith(suffix)), None)
        if matched is None:
            break
        video_id = video_id[: -len(matched)]

    video_id = video_id.strip()
    if not video_id or video_id in {".", ".."}:
        raise DroneVideoSplitError(f"invalid video ID: {raw!r}")
    return video_id.casefold()


def _extract_json_video_ids(value: object, *, location: str) -> Iterable[object]:
    if isinstance(value, (str, os.PathLike)):
        yield value
        return

    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _extract_json_video_ids(item, location=f"{location}[{index}]")
        return

    if isinstance(value, dict):
        for field in _VIDEO_ID_FIELDS:
            if field in value and isinstance(value[field], (str, os.PathLike)):
                yield value[field]
                return

        matched_container = False
        for field in _CONTAINER_FIELDS:
            if field in value:
                matched_container = True
                yield from _extract_json_video_ids(
                    value[field], location=f"{location}.{field}")
        if matched_container:
            return

        raise DroneVideoSplitError(
            f"cannot find a video ID field at {location}; expected one of "
            f"{', '.join(_VIDEO_ID_FIELDS)}")

    raise DroneVideoSplitError(
        f"unsupported manifest value at {location}: {type(value).__name__}")


def read_video_manifest(path: str | os.PathLike[str]) -> frozenset[str]:
    """Read video IDs from a text list or a JSON dataset/manifest."""

    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise DroneVideoSplitError(f"manifest does not exist or is not a file: {manifest_path}")

    try:
        if manifest_path.suffix.casefold() == ".json":
            with manifest_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            raw_ids = list(_extract_json_video_ids(payload, location=str(manifest_path)))
        else:
            with manifest_path.open("r", encoding="utf-8") as handle:
                raw_ids = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DroneVideoSplitError(f"failed to read manifest {manifest_path}: {exc}") from exc

    try:
        video_ids = frozenset(normalize_video_id(item) for item in raw_ids)
    except DroneVideoSplitError as exc:
        raise DroneVideoSplitError(f"invalid entry in manifest {manifest_path}: {exc}") from exc

    if not video_ids:
        raise DroneVideoSplitError(f"manifest contains no video IDs: {manifest_path}")
    return video_ids


def _resolve_path(value: str, data_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else data_root / path


def _split_path_list(value: str, data_root: Path) -> list[Path]:
    return [
        _resolve_path(item.strip(), data_root)
        for item in value.split(os.pathsep)
        if item.strip()
    ]


def _existing_candidates(data_root: Path, relative_paths: Iterable[str]) -> list[Path]:
    return [data_root / relative_path for relative_path in relative_paths
            if (data_root / relative_path).is_file()]


def resolve_dronevideo_split(
        data_root: str | os.PathLike[str],
        environ: Mapping[str, str] | None = None) -> DroneVideoSplit:
    """Resolve and validate an explicit DroneVideo train allowlist.

    A train manifest is mandatory. At least one test or exclusion manifest is
    also mandatory so an accidental train/test overlap fails before any sample
    is loaded.
    """

    env = os.environ if environ is None else environ
    root = Path(data_root).expanduser()

    train_value = env.get("DRONEVIDEO_TRAIN_MANIFEST", "").strip()
    if train_value:
        train_manifest = _resolve_path(train_value, root)
    else:
        candidates = _existing_candidates(root, (
            "train_videos.txt",
            "splits/train_videos.txt",
            "splits/train.txt",
            "manifests/train_videos.txt",
            "manifests/train.json",
        ))
        if len(candidates) > 1:
            choices = ", ".join(str(path) for path in candidates)
            raise DroneVideoSplitError(
                "multiple default DroneVideo train manifests were found; set "
                f"DRONEVIDEO_TRAIN_MANIFEST explicitly. Candidates: {choices}")
        if not candidates:
            raise DroneVideoSplitError(
                "DroneVideo training requires an explicit train video allowlist. "
                f"Create {root / 'train_videos.txt'} or set "
                "DRONEVIDEO_TRAIN_MANIFEST. The loader will not infer training "
                "videos by scanning vlm_label/.")
        train_manifest = candidates[0]

    exclusion_manifests: list[Path] = []
    test_value = env.get("DRONEVIDEO_TEST_MANIFEST", "").strip()
    if test_value:
        exclusion_manifests.extend(_split_path_list(test_value, root))
    else:
        exclusion_manifests.extend(_existing_candidates(root, (
            "test_videos.txt",
            "splits/test_videos.txt",
            "splits/test.txt",
            "manifests/test_videos.txt",
            "manifests/test.json",
        )))

    exclude_values = [
        env.get("DRONEVIDEO_EXCLUDE_MANIFEST", "").strip(),
        env.get("DRONEVIDEO_EXCLUDE_MANIFESTS", "").strip(),
    ]
    for value in exclude_values:
        if value:
            exclusion_manifests.extend(_split_path_list(value, root))

    # Preserve order for useful diagnostics while avoiding duplicate reads.
    exclusion_manifests = list(dict.fromkeys(exclusion_manifests))
    if not exclusion_manifests:
        raise DroneVideoSplitError(
            "DroneVideo training requires a test/exclusion manifest for leakage "
            "validation. Set DRONEVIDEO_TEST_MANIFEST or "
            "DRONEVIDEO_EXCLUDE_MANIFEST; test_videos.txt under DRONEVIDEO_ROOT "
            "is detected automatically.")

    train_ids = read_video_manifest(train_manifest)
    excluded_ids: set[str] = set()
    for manifest in exclusion_manifests:
        excluded_ids.update(read_video_manifest(manifest))

    overlap = sorted(train_ids.intersection(excluded_ids))
    if overlap:
        preview = ", ".join(overlap[:10])
        remainder = "" if len(overlap) <= 10 else f" (and {len(overlap) - 10} more)"
        raise DroneVideoSplitError(
            f"DroneVideo split leakage: {len(overlap)} train video ID(s) also "
            f"appear in test/exclusion manifests: {preview}{remainder}. "
            f"Train manifest: {train_manifest}; exclusion manifests: "
            f"{', '.join(str(path) for path in exclusion_manifests)}")

    return DroneVideoSplit(
        train_ids=train_ids,
        excluded_ids=frozenset(excluded_ids),
        train_manifest=train_manifest,
        exclusion_manifests=tuple(exclusion_manifests),
    )


def select_training_annotations(
        vlm_root: str | os.PathLike[str],
        train_ids: Iterable[str]) -> list[Path]:
    """Index annotations, then return exactly the allowlisted training files."""

    root = Path(vlm_root)
    if not root.is_dir():
        raise DroneVideoSplitError(f"DroneVideo annotation directory is missing: {root}")

    annotation_index: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    candidates = list(root.glob("*.json")) + list(root.glob("*/*.json"))
    for annotation_path in sorted(candidates):
        video_id = normalize_video_id(annotation_path.name)
        if video_id in annotation_index:
            duplicates.setdefault(video_id, [annotation_index[video_id]]).append(annotation_path)
        else:
            annotation_index[video_id] = annotation_path

    if duplicates:
        video_id = sorted(duplicates)[0]
        paths = ", ".join(str(path) for path in duplicates[video_id])
        raise DroneVideoSplitError(
            f"ambiguous DroneVideo annotation ID {video_id!r}; found multiple files: {paths}")

    canonical_train_ids = frozenset(normalize_video_id(item) for item in train_ids)
    missing = sorted(canonical_train_ids.difference(annotation_index))
    if missing:
        preview = ", ".join(missing[:10])
        remainder = "" if len(missing) <= 10 else f" (and {len(missing) - 10} more)"
        raise DroneVideoSplitError(
            f"{len(missing)} allowlisted DroneVideo video ID(s) have no JSON "
            f"annotation under {root}: {preview}{remainder}")

    return [annotation_index[video_id] for video_id in sorted(canonical_train_ids)]


def select_training_assets(
        asset_root: str | os.PathLike[str],
        train_ids: Iterable[str],
        suffix: str) -> dict[str, Path]:
    """Resolve allowlisted assets while preserving case-sensitive paths."""

    root = Path(asset_root)
    normalized_suffix = suffix.casefold()
    if not root.is_dir():
        raise DroneVideoSplitError(f"DroneVideo asset directory is missing: {root}")

    asset_index: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    for asset_path in sorted(path for path in root.iterdir()
                             if path.is_file() and path.suffix.casefold() == normalized_suffix):
        video_id = normalize_video_id(asset_path.name)
        if video_id in asset_index:
            duplicates.setdefault(video_id, [asset_index[video_id]]).append(asset_path)
        else:
            asset_index[video_id] = asset_path

    if duplicates:
        video_id = sorted(duplicates)[0]
        paths = ", ".join(str(path) for path in duplicates[video_id])
        raise DroneVideoSplitError(
            f"ambiguous DroneVideo {suffix} asset ID {video_id!r}; "
            f"found multiple files: {paths}")

    canonical_ids = frozenset(normalize_video_id(item) for item in train_ids)
    missing = sorted(canonical_ids.difference(asset_index))
    if missing:
        preview = ", ".join(missing[:10])
        remainder = "" if len(missing) <= 10 else f" (and {len(missing) - 10} more)"
        raise DroneVideoSplitError(
            f"{len(missing)} allowlisted DroneVideo video ID(s) have no "
            f"{suffix} asset under {root}: {preview}{remainder}")
    return {video_id: asset_index[video_id] for video_id in sorted(canonical_ids)}
