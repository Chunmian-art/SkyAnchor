"""Fail-closed protocol helpers for the standalone DroneVideo evaluators.

This module deliberately has no model or dataset dependencies.  It owns the
cache format and deterministic protocol bindings.  Those bindings detect stale
or accidentally mixed results; they are not signatures and cannot authenticate
raw prediction artifacts against a malicious local editor.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROTOCOL_SCHEMA_VERSION = 1
RAW_RESULT_SCHEMA_VERSION = 2
PROTOCOL_FILE = "protocol.json"
LEVEL1_RAW_KIND = "dronevideo_level1_raw_text"
LEVEL2_RAW_KIND = "dronevideo_level2_raw_masks"
TRAINING_PROTOCOL_FILE = "training_protocol.json"
CHECKPOINT_MANIFEST_FILE = "checkpoint_manifest.json"
MODEL_MANIFEST_FILE = "model_manifest.json"
EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION = 2

_RUNTIME_SOURCE_DIRECTORIES = (
    "skyanchor/model",
    "sam2",
)
_RUNTIME_SOURCE_FILES = (
    "skyanchor/checkpoint_contract.py",
    "skyanchor/constants.py",
    "skyanchor/eval/dronevideo_protocol.py",
    "skyanchor/training_protocol.py",
    "skyanchor/utils/env.py",
    "requirements.txt",
)
_RUNTIME_SOURCE_SUFFIXES = {
    ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".yaml", ".yml",
}
_RUNTIME_DISTRIBUTIONS = (
    "accelerate",
    "hydra-core",
    "nncore",
    "peft",
    "safetensors",
    "torch",
    "torchvision",
    "transformers",
)

_STANDARD_TRAINING_REPORTING_CLASSES = {
    "STANDARD_CONTENT_BOUND_TRAINING_PROTOCOL",
}
_GT_CONDITIONED_TRAINING_DATASETS = {
    "groundmore": "annotation_mask_frames_only",
    "revos": "tao_subset_first_to_last_gt_positive_crop",
    "videorefer_short_caption": "annotation_timestamp_candidate_pool",
    "videorefer_detailed_caption": "annotation_timestamp_candidate_pool",
    "videorefer_qa": "annotation_timestamp_candidate_pool",
    "videorefer_qa_mem": "annotation_timestamp_candidate_pool_and_gt_mask_prompt_frame",
    "videorefer_short_caption_ref": "annotation_timestamp_single_frame_candidate_pool",
}
_ANSWER_CONDITIONED_TRAINING_DATASETS = {
    "videorefer_qa_mem": "ground_truth_response_appended_to_localization_input",
    "inst_it_video_qa_raw_mem": "ground_truth_answer_appended_to_localization_input",
}
_GT_DERIVED_PROMPT_TRAINING_DATASETS = {
    "videorefer_short_caption": "ground_truth_mask_highlighted_region_input",
    "videorefer_detailed_caption": "ground_truth_mask_highlighted_region_input",
    "videorefer_qa": "ground_truth_mask_highlighted_region_input",
    "inst_it_video_qa_raw": "ground_truth_mask_highlighted_region_input",
    "osprey_conversation": "ground_truth_mask_highlighted_region_input",
    "osprey_pos_neg": "ground_truth_mask_highlighted_region_input",
    "osprey_detail_description": "ground_truth_mask_highlighted_region_input",
    "videorefer_short_caption_ref": "ground_truth_mask_derived_point_or_box_prompt",
    "inst_it_image_short_caption_raw_ref": "ground_truth_mask_derived_point_or_box_prompt",
    "videorefer_qa_mem": "ground_truth_mask_derived_point_or_box_prompt",
    "inst_it_video_qa_raw_mem": "ground_truth_mask_derived_point_or_box_prompt",
}


class ProtocolError(RuntimeError):
    """Raised when an evaluation cache or expected-set contract is invalid."""


def validate_safe_video_name(value: object) -> str:
    """Validate a manifest video ID before using it as a cache filename."""

    if not isinstance(value, str):
        raise ProtocolError(f"video ID must be a string, got {type(value).__name__}")
    video = value.strip()
    if (not video or video in {".", ".."} or "\x00" in video
            or os.path.isabs(video) or "/" in video or "\\" in video):
        raise ProtocolError(f"unsafe video ID for result cache: {value!r}")
    if video.casefold() in {"protocol", "summary"}:
        raise ProtocolError(f"reserved video ID for result cache: {value!r}")
    return video


def video_result_path(result_dir: str, video: object) -> str:
    return os.path.join(result_dir, validate_safe_video_name(video) + ".json")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _hash_file_contents(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def fingerprint_path(path: str) -> dict[str, Any]:
    """Content-hash a file or directory and return an auditable manifest.

    Directory fingerprints include every regular file's relative path, size,
    and content digest. Symlink target text is recorded; a symlink to a regular
    file also includes the target content digest (important for model-cache
    snapshots whose weight files are links).
    """
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise ProtocolError(f"Cannot fingerprint missing path: {root}")

    if root.is_file():
        digest, size = _hash_file_contents(root)
        return {
            "kind": "file",
            "path": str(root),
            "sha256": digest,
            "file_count": 1,
            "size_bytes": size,
        }

    if not root.is_dir():
        raise ProtocolError(f"Unsupported fingerprint path type: {root}")

    entries: list[dict[str, Any]] = []
    total_size = 0
    for child in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = child.relative_to(root).as_posix()
        if child.is_symlink():
            target = os.readlink(child)
            entry: dict[str, Any] = {"path": relative, "kind": "symlink", "target": target}
            try:
                resolved_target = child.resolve(strict=True)
            except (OSError, RuntimeError):
                entry["target_kind"] = "missing_or_unresolvable"
            else:
                if resolved_target.is_file():
                    digest, size = _hash_file_contents(resolved_target)
                    entry.update(target_kind="file", target_sha256=digest, size_bytes=size)
                    total_size += size
                elif resolved_target.is_dir():
                    # Path.rglob does not recursively bind the content of a
                    # symlinked directory. Merely hashing its link text would
                    # let an external checkpoint directory change without
                    # changing the fingerprint, so reject it fail-closed.
                    raise ProtocolError(
                        f"Directory symlinks are unsupported in fingerprinted trees: {child}"
                    )
                else:
                    entry["target_kind"] = "other"
            entries.append(entry)
        elif child.is_file():
            digest, size = _hash_file_contents(child)
            entries.append({"path": relative, "kind": "file", "size_bytes": size, "sha256": digest})
            total_size += size

    return {
        "kind": "directory",
        "path": str(root),
        "sha256": hash_json(entries),
        "file_count": sum(
            entry["kind"] == "file" or entry.get("target_kind") == "file"
            for entry in entries
        ),
        "size_bytes": total_size,
    }


def fingerprint_paths(paths: Iterable[str], *, allow_missing: bool = False) -> dict[str, Any]:
    """Content-hash a deterministic set of source assets.

    Missing entries can be represented in the manifest so an incomplete debug
    run remains auditable. Restoring or replacing any selected asset changes
    the aggregate hash and therefore invalidates the old evaluation cache.
    """
    normalized_paths = sorted({str(Path(path).expanduser().resolve()) for path in paths})
    entries: list[dict[str, Any]] = []
    for path in normalized_paths:
        if not os.path.exists(path):
            if not allow_missing:
                raise ProtocolError(f"Cannot fingerprint missing source asset: {path}")
            entries.append({"path": path, "kind": "missing"})
            continue
        entries.append(fingerprint_path(path))
    return {
        "sha256": hash_json(entries),
        "asset_count": len(entries),
        "missing_count": sum(entry["kind"] == "missing" for entry in entries),
        "size_bytes": sum(int(entry.get("size_bytes", 0)) for entry in entries),
        "assets": entries,
    }


def _runtime_model_implementation_provenance() -> dict[str, Any]:
    """Bind the project source and installed stack that interpret model bytes.

    This deliberately selects source/config files instead of hashing whole
    directories with generated ``__pycache__`` entries.  Paths in the identity
    are repository-relative, so relocating an unchanged checkout does not
    change the effective model SHA.
    """
    repo_root = Path(__file__).resolve().parents[2]
    selected: dict[str, Path] = {}
    for relative in _RUNTIME_SOURCE_DIRECTORIES:
        directory = repo_root / relative
        if not directory.is_dir() or directory.is_symlink():
            raise ProtocolError(
                f"Runtime model implementation directory is missing or symlinked: {directory}")
        for path in directory.rglob("*"):
            if path.is_symlink():
                if path.suffix.lower() in _RUNTIME_SOURCE_SUFFIXES:
                    raise ProtocolError(
                        f"Runtime model implementation refuses symlink source: {path}")
                continue
            if path.is_file() and path.suffix.lower() in _RUNTIME_SOURCE_SUFFIXES:
                selected[path.relative_to(repo_root).as_posix()] = path
    for relative in _RUNTIME_SOURCE_FILES:
        path = repo_root / relative
        if not path.is_file() or path.is_symlink():
            raise ProtocolError(
                f"Runtime model implementation file is missing or symlinked: {path}")
        selected[relative] = path

    assets: list[dict[str, Any]] = []
    for relative, path in sorted(selected.items()):
        digest, size = _hash_file_contents(path)
        assets.append({"path": relative, "size_bytes": size, "sha256": digest})
    if not assets:
        raise ProtocolError("Runtime model implementation source set is empty")

    distributions: list[dict[str, str]] = []
    for name in _RUNTIME_DISTRIBUTIONS:
        try:
            version = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            version = "NOT_INSTALLED"
        distributions.append({"distribution": name, "version": version})
    environment = {
        "python_implementation": sys.implementation.name,
        "python_version": ".".join(str(value) for value in sys.version_info[:3]),
        "distributions": distributions,
    }
    identity = {"assets": assets, "environment": environment}
    return {
        "schema_version": 1,
        "kind": "skyanchor_runtime_model_implementation",
        "sha256": hash_json(identity),
        "source_sha256": hash_json(assets),
        "asset_count": len(assets),
        "assets": assets,
        "environment": environment,
    }


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Cannot read JSON provenance file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ProtocolError(f"JSON provenance file must contain an object: {path}")
    return value


def _verified_checkpoint_load_plan(
        integrity: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the exact external sources the current composite builder loads."""
    if integrity.get("kind") != "checkpoint_manifest":
        raise ProtocolError(
            "adapter/partial model requires an exact checkpoint manifest")
    recipe = integrity.get("load_recipe")
    if not isinstance(recipe, Mapping):
        raise ProtocolError("checkpoint integrity result omits its load recipe")
    try:
        from skyanchor.training_protocol import (
            TrainingProtocolError,
            verify_load_recipe_sources,
        )
    except ImportError as exc:
        raise ProtocolError(
            f"cannot load model load-recipe verifier: {exc}") from exc
    verification_error: str | None = None
    try:
        resolved = verify_load_recipe_sources(
            recipe,
            effective_config={
                "base_model_path": config.get("base_model_path"),
                "sam2_checkpoint": config.get("sam2_checkpoint"),
            },
        )
    except TrainingProtocolError as exc:
        # Preserve a useful, explicitly non-reportable audit for a stale source
        # rather than presenting the old declared fingerprint as if it still
        # described the bytes the loader would dereference.
        verification_error = str(exc)
        resolved = {}
        for descriptor in recipe["sources"]:
            role = str(descriptor["role"])
            path_value = descriptor.get("resolved_path")
            if not isinstance(path_value, str) or not path_value:
                raise ProtocolError(
                    f"effective checkpoint source {role} has no auditable path") from exc
            source_path = Path(path_value).expanduser().resolve()
            if not source_path.exists():
                raise ProtocolError(
                    f"effective checkpoint source is missing: {role}={source_path}") from exc
            resolved[role] = str(source_path)

    loader_mode = str(recipe["loader_mode"])
    base_role = (
        "config.base_model_path"
        if loader_mode == "builder_composite" else "model_name_or_path"
    )
    sam2_role = recipe["sam2_source_role"]
    partial_roles = list(recipe["partial_source_roles"])
    sources: list[dict[str, Any]] = []
    by_role: dict[str, dict[str, Any]] = {}
    for descriptor in recipe["sources"]:
        role = str(descriptor["role"])
        source_path = Path(resolved[role]).resolve()
        if role in {base_role, "model_name_or_path"} and not source_path.is_dir():
            raise ProtocolError(
                f"load-recipe model source must be a directory: {role}={source_path}")
        if role == sam2_role and not source_path.is_file():
            raise ProtocolError(
                f"load-recipe SAM2 source must be a file: {source_path}")
        purpose = "verified_recipe_source"
        if role == base_role:
            purpose = "base_model"
        if loader_mode == "builder_composite" and role == "model_name_or_path":
            purpose = "training_start_composite"
        if role == sam2_role:
            purpose = "sam2_checkpoint"
        if role in partial_roles:
            purpose = "partial_checkpoint"
        source = {
            "role": role,
            "purpose": purpose,
            "configured_path": descriptor.get("requested"),
            "resolved_path": str(source_path),
            "fingerprint": fingerprint_path(str(source_path)),
        }
        sources.append(source)
        by_role[role] = source

    if base_role not in by_role:
        raise ProtocolError(f"checkpoint load recipe omits effective base role {base_role}")
    if sam2_role is not None and sam2_role not in by_role:
        raise ProtocolError("checkpoint load recipe omits its declared SAM2 source")
    if any(role not in by_role for role in partial_roles):
        raise ProtocolError("checkpoint load recipe omits a declared partial source")
    initial_model = (
        by_role["model_name_or_path"]
        if loader_mode == "builder_composite" else None
    )
    configured_but_not_loaded = {}
    configured = recipe["configured_values"]
    for field, role in (
            ("base_model_path", "config.base_model_path"),
            ("sam2_checkpoint", sam2_role)):
        value = configured[field]
        if value is not None and role not in by_role:
            configured_but_not_loaded[field] = value
    return {
        "loader": recipe["loader"],
        "loader_mode": loader_mode,
        "recipe_sha256": recipe["recipe_sha256"],
        "sources": sources,
        "base_model": by_role[base_role],
        "sam2_checkpoint": by_role.get(sam2_role),
        "training_start_composite": initial_model,
        "partial_checkpoints": [by_role[role] for role in partial_roles],
        "configured_but_not_loaded": configured_but_not_loaded,
        "source_verification": {
            "valid": verification_error is None,
            "detail": verification_error,
        },
        "restrictions": (
            [] if verification_error is None else
            ["EFFECTIVE_LOAD_RECIPE_SOURCE_VERIFICATION_FAILED"]
        ),
    }


def _checkpoint_load_recipe_for_audit(
        model_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a strict recipe, preserving an invalid-manifest audit restriction.

    A malformed schema-2 manifest makes the checkpoint unloadable and therefore
    non-reportable, but its independently valid load recipe still lets the
    evaluator fingerprint the intended effective sources and emit explicit
    ``matched:false`` ancestry checks.  Schema-1/recipe-less manifests remain a
    hard failure because their actual builder load plan is unknowable.
    """
    try:
        integrity = _validate_integrity_manifest(model_root)
    except ProtocolError as integrity_error:
        path = model_root / CHECKPOINT_MANIFEST_FILE
        if not path.is_file() or (model_root / MODEL_MANIFEST_FILE).is_file():
            raise
        record = _load_json_object(path)
        if (record.get("schema_version") != 2
                or record.get("kind") != "skyanchor_exact_checkpoint"
                or not isinstance(record.get("load_recipe"), Mapping)):
            raise integrity_error
        try:
            from skyanchor.training_protocol import (
                TrainingProtocolError,
                validate_load_recipe,
            )
        except ImportError as exc:
            raise ProtocolError(
                f"cannot load model load-recipe validator: {exc}") from exc
        try:
            recipe = validate_load_recipe(record["load_recipe"])
        except TrainingProtocolError:
            raise integrity_error
        return ({
            "kind": "checkpoint_manifest",
            "load_recipe": recipe,
        }, {
            "valid": False,
            "detail": str(integrity_error),
        })
    return integrity, {"valid": True, "detail": None}


def _declared_restrictions(record: Mapping[str, Any]) -> list[str]:
    restrictions: list[str] = []
    for key in ("restriction", "reporting_restriction"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            restrictions.append(value.strip())
    for key in ("restrictions", "reporting_restrictions"):
        value = record.get(key)
        if isinstance(value, list):
            restrictions.extend(
                item.strip() for item in value if isinstance(item, str) and item.strip()
            )
    return restrictions


def _strict_training_protocol_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the public schema-v3 training audit without importing it.

    ``skyanchor.training_protocol`` imports this module for hashing, so importing
    its private validator here would create a cycle.  Keep this fail-closed
    equivalent in the lightweight evaluation layer.
    """
    required = {
        "schema_version", "kind", "datasets_expression", "datasets", "sampling",
        "dronevideo_oracle_positive_frames", "allow_gt_positive_temporal_training",
        "allow_answer_conditioned_training", "allow_gt_derived_prompt_training",
        "temporal_conditioning", "model_loading",
        "model_ancestry", "training_data_provenance", "reportable",
        "reporting_restrictions", "reporting_class",
    }
    if (record.get("schema_version") != 3
            or record.get("kind") != "skyanchor_training_protocol"
            or not required.issubset(record)):
        raise ProtocolError("unsupported or incomplete schema-v3 training protocol audit")
    for key in (
            "dronevideo_oracle_positive_frames",
            "allow_gt_positive_temporal_training",
            "allow_answer_conditioned_training",
            "allow_gt_derived_prompt_training",
            "reportable"):
        if not isinstance(record.get(key), bool):
            raise ProtocolError(f"training protocol {key} must be boolean")
    if not isinstance(record.get("datasets_expression"), str) or not \
            record["datasets_expression"].strip():
        raise ProtocolError("training protocol datasets_expression must be non-empty")
    datasets = record.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ProtocolError("training protocol datasets must be a non-empty list")
    for component in datasets:
        if (not isinstance(component, Mapping)
                or not isinstance(component.get("name"), str)
                or not component["name"].strip()
                or isinstance(component.get("repeat"), bool)
                or not isinstance(component.get("repeat"), (int, float))
                or not math.isfinite(component["repeat"])
                or component["repeat"] <= 0):
            raise ProtocolError("training protocol contains an invalid dataset component")
    parsed_components: list[dict[str, Any]] = []
    for raw in record["datasets_expression"].split(","):
        item = raw.strip()
        parts = item.split(":")
        if len(parts) > 2 or not parts[0].strip():
            raise ProtocolError("training protocol datasets_expression is invalid")
        try:
            repeat = 1.0 if len(parts) == 1 else float(parts[1])
        except ValueError as exc:
            raise ProtocolError("training protocol dataset repeat is invalid") from exc
        if not math.isfinite(repeat) or repeat <= 0:
            raise ProtocolError("training protocol dataset repeat is invalid")
        parsed_components.append({"name": parts[0].strip(), "repeat": repeat})
    if parsed_components != datasets:
        raise ProtocolError(
            "training protocol datasets_expression and datasets list disagree")

    sampling = record.get("sampling")
    if (not isinstance(sampling, Mapping)
            or not all(key in sampling for key in (
                "sample_frames", "sample_type", "sample_for_llm_only"))
            or not isinstance(sampling.get("sample_for_llm_only"), bool)):
        raise ProtocolError("training protocol sampling contract is invalid")
    conditioning = record.get("temporal_conditioning")
    if not isinstance(conditioning, list) or any(
            not isinstance(item, Mapping)
            or not isinstance(item.get("dataset"), str)
            or not isinstance(item.get("method"), str)
            or not isinstance(item.get("category"), str)
            for item in conditioning):
        raise ProtocolError("training protocol temporal_conditioning is invalid")
    dataset_names = [str(component["name"]) for component in datasets]
    expected_conditioning: list[dict[str, str]] = []
    if record["dronevideo_oracle_positive_frames"]:
        if "dronevideo" not in dataset_names:
            raise ProtocolError("DroneVideo oracle flag is set without the dataset")
        expected_conditioning.append({
            "dataset": "dronevideo",
            "method": "gt_positive_timestamp_candidate_pool_and_untimestamped_level1",
            "category": "GT_POSITIVE_TEMPORAL_CONDITIONING",
        })
    gt_names = sorted(set(dataset_names).intersection(
        _GT_CONDITIONED_TRAINING_DATASETS))
    if gt_names and not record["allow_gt_positive_temporal_training"]:
        raise ProtocolError("GT-positive dataset conditioning lacks its explicit allow flag")
    expected_conditioning.extend({
        "dataset": name,
        "method": _GT_CONDITIONED_TRAINING_DATASETS[name],
        "category": "GT_POSITIVE_TEMPORAL_CONDITIONING",
    } for name in gt_names)
    answer_names = sorted(set(dataset_names).intersection(
        _ANSWER_CONDITIONED_TRAINING_DATASETS))
    if answer_names and not record["allow_answer_conditioned_training"]:
        raise ProtocolError("answer-conditioned dataset lacks its explicit allow flag")
    expected_conditioning.extend({
        "dataset": name,
        "method": _ANSWER_CONDITIONED_TRAINING_DATASETS[name],
        "category": "ANSWER_CONDITIONED_LOCALIZATION",
    } for name in answer_names)
    prompt_names = sorted(set(dataset_names).intersection(
        _GT_DERIVED_PROMPT_TRAINING_DATASETS))
    if prompt_names and not record["allow_gt_derived_prompt_training"]:
        raise ProtocolError("GT-derived prompt dataset lacks its explicit allow flag")
    expected_conditioning.extend({
        "dataset": name,
        "method": _GT_DERIVED_PROMPT_TRAINING_DATASETS[name],
        "category": "GT_DERIVED_SPATIAL_PROMPT",
    } for name in prompt_names)
    if conditioning != expected_conditioning:
        raise ProtocolError(
            "training protocol omits or alters known dataset conditioning")

    model_loading = record.get("model_loading")
    if (not isinstance(model_loading, Mapping)
            or not isinstance(model_loading.get("base_model"), str)
            or not model_loading["base_model"].strip()
            or not isinstance(model_loading.get("merge_adapter"), bool)):
        raise ProtocolError("training protocol model_loading contract is invalid")
    ancestry = record.get("model_ancestry")
    if (not isinstance(ancestry, Mapping)
            or not isinstance(ancestry.get("reportable"), bool)
            or not isinstance(ancestry.get("sources"), list)
            or not isinstance(ancestry.get("unverified_sources"), list)
            or not isinstance(ancestry.get("inherited_nonreportable_sources"), list)):
        raise ProtocolError("training protocol model_ancestry contract is invalid")
    if (ancestry["reportable"]
            and (ancestry["unverified_sources"]
                 or ancestry["inherited_nonreportable_sources"])):
        raise ProtocolError("reportable model ancestry contains unverified/restricted sources")

    data_provenance = record.get("training_data_provenance")
    if (not isinstance(data_provenance, Mapping)
            or not isinstance(data_provenance.get("annotation_and_media_content_bound"), bool)
            or not isinstance(data_provenance.get("publisher_split_authenticated"), bool)):
        raise ProtocolError("training protocol data provenance contract is invalid")
    restrictions = record.get("reporting_restrictions")
    if (not isinstance(restrictions, list)
            or any(not isinstance(item, str) or not item.strip() for item in restrictions)
            or len(restrictions) != len(set(restrictions))):
        raise ProtocolError("training protocol reporting_restrictions is invalid")
    reporting_class = record.get("reporting_class")
    if not isinstance(reporting_class, str) or not reporting_class.strip():
        raise ProtocolError("training protocol reporting_class must be non-empty")

    required_restrictions = {
        str(item["category"]) for item in conditioning
    }
    if not ancestry["reportable"]:
        required_restrictions.add("UNVERIFIED_OR_INHERITED_MODEL_ANCESTRY")
    if not data_provenance["publisher_split_authenticated"]:
        required_restrictions.add(
            "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED")
    if not required_restrictions.issubset(restrictions):
        raise ProtocolError(
            "training protocol omits restrictions required by its conditioning/ancestry/data")

    # Schema v3 is intentionally a self-authored, unsigned local declaration.
    # The public writer cannot authenticate publisher splits, so no combination
    # of caller-supplied booleans may upgrade it into a reportable attestation.
    if (data_provenance["annotation_and_media_content_bound"] is not False
            or data_provenance["publisher_split_authenticated"] is not False
            or record["reportable"] is not False
            or "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED"
            not in restrictions):
        raise ProtocolError(
            "schema-v3 local training audit cannot self-attest reportable publisher data")
    if reporting_class != "NOT_REPORTABLE__" + "__".join(restrictions):
        raise ProtocolError(
            "non-reportable training protocol class does not preserve all restrictions")
    return {key: record[key] for key in sorted(required)}


def _classify_training_protocol(record: Mapping[str, Any]) -> tuple[str, bool, list[str]]:
    _strict_training_protocol_identity(record)
    reporting_class = record.get("reporting_class")
    restrictions = _declared_restrictions(record)
    if not isinstance(reporting_class, str) or not reporting_class.strip():
        return (
            "UNVERIFIED_TRAINING_REPORTING_CLASS",
            False,
            [*restrictions, "UNVERIFIED_TRAINING_REPORTING_CLASS"],
        )
    reporting_class = reporting_class.strip()

    declared_reportable = record["reportable"]

    temporal_conditioning = record.get("temporal_conditioning")
    has_conditioning = isinstance(temporal_conditioning, list) and bool(temporal_conditioning)
    oracle_flag = record.get("dronevideo_oracle_positive_frames") is True
    class_upper = reporting_class.upper()
    restricted_class = any(token in class_upper for token in (
        "ORACLE", "GT_POSITIVE", "NOT_STANDARD", "UNVERIFIED", "NOT_REPORTABLE"
    ))
    known_standard = reporting_class in _STANDARD_TRAINING_REPORTING_CLASSES

    if declared_reportable is False:
        restrictions.append("TRAINING_PROTOCOL_DECLARED_NOT_REPORTABLE")
        restrictions.append("UNSIGNED_SELF_ATTESTED_MODEL_AND_TRAINING_PROVENANCE")
    if has_conditioning:
        restrictions.append("GT_CONDITIONED_TRAINING_ANCESTRY")
    if oracle_flag or restricted_class:
        restrictions.append(f"RESTRICTED_TRAINING_REPORTING_CLASS:{reporting_class}")
    if not known_standard and not restricted_class:
        restrictions.append(f"UNVERIFIED_TRAINING_REPORTING_CLASS:{reporting_class}")

    reportable = (
        declared_reportable is True
        and known_standard
        and not has_conditioning
        and not oracle_flag
        and not restricted_class
    )
    return reporting_class, reportable, restrictions


def _training_protocol_sources(model_root: Path) -> list[tuple[Path, str]]:
    direct = model_root / TRAINING_PROTOCOL_FILE
    sources = [(direct, "requested_model")] if direct.is_file() else []
    parent = model_root.parent / TRAINING_PROTOCOL_FILE
    # A parent audit is a legitimate trainer layout only for checkpoint-N
    # directories.  Arbitrary sibling/parent sidecars must not bless a model.
    if re.fullmatch(r"checkpoint-\d+", model_root.name) and parent.is_file():
        sources.append((parent, "requested_model_parent"))
    return sources


def _effective_source_descriptor_check(
        *, asset: str, actual: Mapping[str, Any], sources: Sequence[object],
        accepted_roles: set[str]) -> dict[str, Any]:
    """Require one training source descriptor for an actually loaded asset."""
    label = asset.upper()
    actual_path = Path(str(actual["resolved_path"])).resolve()
    actual_fingerprint = actual["fingerprint"]
    role_candidates = [
        source for source in sources
        if isinstance(source, Mapping) and source.get("role") in accepted_roles
    ]
    path_matches: list[Mapping[str, Any]] = []
    for source in role_candidates:
        declared = source.get("resolved_path")
        if not isinstance(declared, str) or not declared or not Path(declared).is_absolute():
            continue
        try:
            declared_path = Path(declared).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        if declared_path == actual_path:
            path_matches.append(source)

    result: dict[str, Any] = {
        "asset": asset,
        "accepted_roles": sorted(accepted_roles),
        "actual": {
            "resolved_path": str(actual_path),
            "kind": actual_fingerprint.get("kind"),
            "sha256": actual_fingerprint.get("sha256"),
            "file_count": actual_fingerprint.get("file_count"),
            "size_bytes": actual_fingerprint.get("size_bytes"),
        },
        "role_candidate_count": len(role_candidates),
        "path_match_count": len(path_matches),
        "matched": False,
    }
    if not role_candidates:
        result["restriction"] = (
            f"EFFECTIVE_{label}_TRAINING_ANCESTRY_DESCRIPTOR_MISSING")
        return result
    if not path_matches:
        result["restriction"] = (
            f"EFFECTIVE_{label}_TRAINING_ANCESTRY_PATH_MISMATCH")
        result["declared_paths"] = sorted({
            str(source.get("resolved_path")) for source in role_candidates
        })
        return result
    if len(path_matches) != 1:
        result["restriction"] = (
            f"EFFECTIVE_{label}_TRAINING_ANCESTRY_DESCRIPTOR_AMBIGUOUS")
        return result

    descriptor = path_matches[0]
    declared_fingerprint = descriptor.get("content_fingerprint")
    result["descriptor"] = {
        "role": descriptor.get("role"),
        "requested": descriptor.get("requested"),
        "resolved_path": descriptor.get("resolved_path"),
        "source_kind": descriptor.get("source_kind"),
        "content_fingerprint": declared_fingerprint,
    }
    matches_content = (
        isinstance(declared_fingerprint, Mapping)
        and descriptor.get("source_kind") == actual_fingerprint.get("kind")
        and declared_fingerprint.get("sha256") == actual_fingerprint.get("sha256")
        and declared_fingerprint.get("file_count") == actual_fingerprint.get("file_count")
        and declared_fingerprint.get("size_bytes") == actual_fingerprint.get("size_bytes")
    )
    if not matches_content:
        result["restriction"] = (
            f"EFFECTIVE_{label}_TRAINING_ANCESTRY_CONTENT_MISMATCH")
        return result
    result["matched"] = True
    return result


def _crosscheck_effective_composite_training_sources(
        model_root: Path, *, effective_sources: Sequence[Mapping[str, Any]],
        ) -> dict[str, Any]:
    """Cross-check builder-dereferenced assets against the current training audit."""
    identities: list[dict[str, Any]] = []
    protocol_paths: list[str] = []
    protocol_errors: list[dict[str, str]] = []
    for path, _ in _training_protocol_sources(model_root):
        resolved = path.resolve()
        try:
            identity = _strict_training_protocol_identity(_load_json_object(resolved))
        except ProtocolError as exc:
            protocol_errors.append({"path": str(resolved), "detail": str(exc)})
            continue
        identities.append(identity)
        protocol_paths.append(str(resolved))

    restrictions: list[str] = []
    sources: Sequence[object] = []
    if identities and all(identity == identities[0] for identity in identities[1:]):
        ancestry = identities[0].get("model_ancestry")
        if isinstance(ancestry, Mapping) and isinstance(ancestry.get("sources"), list):
            sources = ancestry["sources"]
    elif len(identities) > 1:
        restrictions.append("EFFECTIVE_COMPOSITE_TRAINING_PROTOCOL_CONFLICT")

    purpose_counts: dict[str, int] = {}
    checks = []
    for actual in effective_sources:
        purpose = str(actual["purpose"])
        index = purpose_counts.get(purpose, 0)
        purpose_counts[purpose] = index + 1
        asset = purpose if index == 0 else f"{purpose}_{index}"
        checks.append(_effective_source_descriptor_check(
            asset=asset,
            actual=actual,
            sources=sources,
            accepted_roles={str(actual["role"])},
        ))
    restrictions.extend(
        str(check["restriction"]) for check in checks if "restriction" in check)
    restrictions = sorted(set(restrictions))
    matched = bool(identities) and not restrictions and all(
        check["matched"] is True for check in checks)
    return {
        "applicable": True,
        "status": "MATCHED" if matched else "MISMATCHED",
        "matched": matched,
        "protocol_paths": protocol_paths,
        "protocol_errors": protocol_errors,
        "checks": checks,
        "restrictions": restrictions,
    }


def _validate_integrity_manifest(root: Path, *, seen: set[Path] | None = None) -> dict[str, Any]:
    """Validate schema-2 tensor/load contracts and every declared ancestor.

    The training module owns the writer and the exact schema validator.  Import
    it lazily to avoid the module-level cycle (training provenance uses this
    evaluator's path fingerprint helper), while ensuring evaluation applies the
    same byte inventory, safetensors-header, and load-recipe checks as resume
    and merge.
    """
    root = root.resolve()
    seen = set() if seen is None else seen
    if root in seen:
        raise ProtocolError(f"model integrity manifest ancestry cycle: {root}")
    seen.add(root)
    checkpoint_path = root / CHECKPOINT_MANIFEST_FILE
    model_path = root / MODEL_MANIFEST_FILE
    present = [path for path in (checkpoint_path, model_path) if path.is_file()]
    if len(present) != 1:
        raise ProtocolError(
            f"model directory must contain exactly one checkpoint/model integrity manifest: {root}")
    path = present[0]
    is_checkpoint = path.name == CHECKPOINT_MANIFEST_FILE
    try:
        from skyanchor.training_protocol import (
            TrainingProtocolError,
            validate_checkpoint_manifest,
            validate_model_manifest,
        )
    except ImportError as exc:
        raise ProtocolError(
            f"cannot load exact model integrity validator for {path}: {exc}") from exc
    try:
        record = (
            validate_checkpoint_manifest(root)
            if is_checkpoint else validate_model_manifest(root)
        )
    except TrainingProtocolError as exc:
        raise ProtocolError(f"invalid exact model integrity manifest {path}: {exc}") from exc

    parameter_contract = (
        record["parameter_contract"]
        if is_checkpoint else record["final_state_contract"]
    )
    parameter_contract_sha256 = str(parameter_contract["contract_sha256"])
    load_recipe = record["load_recipe"] if is_checkpoint else record["merge"]["load_recipe"]
    load_recipe_sha256 = str(load_recipe["recipe_sha256"])
    assets_sha256 = str(record["assets_sha256"])

    ancestors: list[dict[str, Any]] = []
    if is_checkpoint and record.get("resumed_from") is not None:
        resumed = record["resumed_from"]
        ancestor_root = Path(resumed["path"]).expanduser().resolve()
        ancestor = _validate_integrity_manifest(ancestor_root, seen=seen)
        ancestor_manifest = ancestor_root / CHECKPOINT_MANIFEST_FILE
        if (ancestor["kind"] != "checkpoint_manifest"
                or fingerprint_path(str(ancestor_manifest))["sha256"]
                != resumed["manifest_sha256"]
                or ancestor["assets_sha256"] != resumed["assets_sha256"]
                or ancestor["parameter_contract_sha256"]
                != resumed["parameter_contract_sha256"]
                or ancestor["load_recipe_sha256"]
                != resumed["load_recipe_sha256"]):
            raise ProtocolError(f"checkpoint resume ancestry does not match manifest: {path}")
        ancestors.append(ancestor)
    if not is_checkpoint:
        source = record.get("source_checkpoint")
        source_root = Path(source["path"]).expanduser().resolve()
        ancestor = _validate_integrity_manifest(source_root, seen=seen)
        source_manifest = source_root / CHECKPOINT_MANIFEST_FILE
        if (ancestor["kind"] != "checkpoint_manifest"
                or fingerprint_path(str(source_manifest))["sha256"]
                != source["manifest_sha256"]
                or ancestor["assets_sha256"] != source["assets_sha256"]
                or ancestor["parameter_contract_sha256"]
                != source["parameter_contract_sha256"]
                or ancestor["load_recipe_sha256"]
                != source["load_recipe_sha256"]):
            raise ProtocolError(f"derived model source ancestry does not match manifest: {path}")
        ancestors.append(ancestor)
    return {
        "kind": "checkpoint_manifest" if is_checkpoint else "model_manifest",
        "path": str(path),
        "sha256": fingerprint_path(str(path))["sha256"],
        "schema_version": record["schema_version"],
        "assets_sha256": assets_sha256,
        "parameter_contract_sha256": parameter_contract_sha256,
        "load_recipe_sha256": load_recipe_sha256,
        "load_recipe": load_recipe,
        "merge_runtime_sha256": (
            record["merge"]["runtime_sha256"] if not is_checkpoint else None
        ),
        "signed": False,
        "ancestors": ancestors,
    }


def _collect_training_ancestry(
        model_root: Path,
        loaded_sources: Sequence[Mapping[str, Any]] = (),
        ) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    restrictions: list[str] = []
    seen: set[Path] = set()
    integrity_manifests: list[dict[str, Any]] = []
    integrity_errors: list[dict[str, str]] = []

    def mark_unverified(reason: str) -> None:
        restrictions.append(reason)

    def visit(path: Path, role: str, *, expected_sha256: str | None = None,
              allow_seen: bool = False) -> None:
        resolved = path.resolve()
        if resolved in seen:
            if allow_seen:
                return
            mark_unverified(f"UNVERIFIED_TRAINING_ANCESTRY_CYCLE:{role}")
            return
        if not resolved.is_file():
            mark_unverified(f"UNVERIFIED_TRAINING_ANCESTOR_MISSING:{role}")
            return
        seen.add(resolved)
        fingerprint = fingerprint_path(str(resolved))
        if (expected_sha256 is not None
                and fingerprint["sha256"] != expected_sha256.lower()):
            records.append({
                "role": role,
                "path": str(resolved),
                "fingerprint": fingerprint,
                "valid": False,
                "restriction": "TRAINING_ANCESTOR_SHA256_MISMATCH",
            })
            mark_unverified(f"UNVERIFIED_TRAINING_ANCESTOR_SHA256_MISMATCH:{role}")
            return
        try:
            record = _load_json_object(resolved)
            identity = _strict_training_protocol_identity(record)
            reporting_class, reportable, local_restrictions = \
                _classify_training_protocol(record)
        except ProtocolError as exc:
            records.append({
                "role": role,
                "path": str(resolved),
                "fingerprint": fingerprint,
                "valid": False,
                "restriction": "INVALID_OR_UNREADABLE_TRAINING_PROTOCOL",
                "detail": str(exc),
            })
            mark_unverified(f"UNVERIFIED_TRAINING_PROTOCOL:{role}")
            return

        records.append({
            "role": role,
            "path": str(resolved),
            "fingerprint": fingerprint,
            "valid": True,
            "identity_sha256": hash_json(identity),
            "reporting_class": reporting_class,
            "declared_reportable": record.get("reportable"),
            "reportable": reportable,
            "restrictions": sorted(set(local_restrictions)),
        })
        restrictions.extend(local_restrictions)

        resumed = record.get("resumed_from")
        if resumed is None:
            return
        if not isinstance(resumed, Mapping):
            mark_unverified(f"UNVERIFIED_TRAINING_RESUME_RECORD:{role}")
            return
        audit_path = resumed.get("audit_path")
        audit_sha256 = resumed.get("audit_sha256")
        checkpoint_path = resumed.get("checkpoint")
        checkpoint_manifest_sha256 = resumed.get("checkpoint_manifest_sha256")
        checkpoint_assets_sha256 = resumed.get("checkpoint_assets_sha256")
        if (not isinstance(audit_path, str) or not audit_path
                or not isinstance(audit_sha256, str) or len(audit_sha256) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in audit_sha256)
                or not isinstance(checkpoint_path, str) or not checkpoint_path
                or not isinstance(checkpoint_manifest_sha256, str)
                or len(checkpoint_manifest_sha256) != 64
                or not isinstance(checkpoint_assets_sha256, str)
                or len(checkpoint_assets_sha256) != 64):
            mark_unverified(f"UNVERIFIED_TRAINING_RESUME_RECORD:{role}")
            return
        try:
            ancestor_integrity = _validate_integrity_manifest(
                Path(checkpoint_path).expanduser().resolve())
            ancestor_manifest = Path(checkpoint_path).expanduser().resolve() / \
                CHECKPOINT_MANIFEST_FILE
            if (ancestor_integrity["kind"] != "checkpoint_manifest"
                    or fingerprint_path(str(ancestor_manifest))["sha256"]
                    != checkpoint_manifest_sha256.lower()
                    or ancestor_integrity["assets_sha256"]
                    != checkpoint_assets_sha256.lower()):
                raise ProtocolError("resume checkpoint integrity hashes differ")
        except ProtocolError as exc:
            mark_unverified(f"UNVERIFIED_TRAINING_RESUME_CHECKPOINT:{role}")
            integrity_errors.append({"role": f"{role}.resumed_from", "detail": str(exc)})
        else:
            integrity_manifests.append(ancestor_integrity)
        visit(Path(audit_path), f"{role}.resumed_from", expected_sha256=audit_sha256)

    def visit_manifest_ancestor_protocols(
            manifest: Mapping[str, Any], role: str) -> None:
        for index, ancestor in enumerate(manifest.get("ancestors", [])):
            ancestor_role = f"{role}.manifest_ancestor[{index}]"
            ancestor_root = Path(str(ancestor["path"])).parent
            sources = _training_protocol_sources(ancestor_root)
            if not sources:
                mark_unverified(
                    f"UNVERIFIED_MANIFEST_ANCESTOR_TRAINING_PROTOCOL:{ancestor_role}")
            else:
                if len(sources) > 1:
                    try:
                        identities = [
                            _strict_training_protocol_identity(
                                _load_json_object(path.resolve()))
                            for path, _ in sources
                        ]
                    except ProtocolError:
                        mark_unverified(
                            f"UNVERIFIED_CONFLICTING_ANCESTOR_TRAINING_PROTOCOLS:"
                            f"{ancestor_role}")
                    else:
                        if any(identity != identities[0]
                               for identity in identities[1:]):
                            mark_unverified(
                                f"CONFLICTING_ANCESTOR_TRAINING_PROTOCOLS:{ancestor_role}")
                for source, source_role in sources:
                    visit(source, f"{ancestor_role}.{source_role}", allow_seen=True)
            visit_manifest_ancestor_protocols(ancestor, ancestor_role)

    root_sources = _training_protocol_sources(model_root)
    if not root_sources:
        mark_unverified("UNVERIFIED_TRAINING_ANCESTRY:NO_TRAINING_PROTOCOL")
    else:
        if len(root_sources) > 1:
            try:
                identities = [
                    _strict_training_protocol_identity(_load_json_object(path.resolve()))
                    for path, _ in root_sources
                ]
            except ProtocolError:
                mark_unverified("UNVERIFIED_CONFLICTING_MODEL_AND_PARENT_TRAINING_PROTOCOLS")
            else:
                if any(identity != identities[0] for identity in identities[1:]):
                    mark_unverified("CONFLICTING_MODEL_AND_PARENT_TRAINING_PROTOCOLS")
        for root_protocol, root_role in root_sources:
            visit(root_protocol, root_role, allow_seen=True)
    try:
        root_integrity = _validate_integrity_manifest(model_root)
        integrity_manifests.append(root_integrity)
        visit_manifest_ancestor_protocols(root_integrity, "requested_model")
    except ProtocolError as exc:
        mark_unverified("UNVERIFIED_MODEL_WEIGHT_AUDIT_BINDING")
        integrity_errors.append({"role": "requested_model", "detail": str(exc)})

    # Any actually dereferenced project source can carry inherited restrictions.
    # Foundation directories normally have no audit; that absence alone is not
    # an error.  If an audit is present, however, it must remain byte-bound to
    # its source and all of its manifest ancestors are visited.
    visited_source_roots: set[Path] = set()
    for loaded_source in loaded_sources:
        source_path = Path(str(loaded_source["resolved_path"])).resolve()
        if not source_path.is_dir():
            continue
        source_root = source_path
        if source_root == model_root or source_root in visited_source_roots:
            continue
        visited_source_roots.add(source_root)
        source_protocols = _training_protocol_sources(source_root)
        if not source_protocols:
            continue
        source_role = "effective_load_source:" + str(loaded_source["role"])
        if len(source_protocols) > 1:
            try:
                identities = [
                    _strict_training_protocol_identity(
                        _load_json_object(path.resolve()))
                    for path, _ in source_protocols
                ]
            except ProtocolError:
                mark_unverified(
                    f"UNVERIFIED_CONFLICTING_EFFECTIVE_SOURCE_PROTOCOLS:{source_role}")
            else:
                if any(identity != identities[0] for identity in identities[1:]):
                    mark_unverified(
                        f"CONFLICTING_EFFECTIVE_SOURCE_PROTOCOLS:{source_role}")
        for protocol_path, protocol_role in source_protocols:
            visit(
                protocol_path,
                f"{source_role}.{protocol_role}",
                allow_seen=True,
            )
        try:
            source_integrity = _validate_integrity_manifest(source_root)
            integrity_manifests.append(source_integrity)
            visit_manifest_ancestor_protocols(source_integrity, source_role)
        except ProtocolError as exc:
            mark_unverified("UNVERIFIED_EFFECTIVE_SOURCE_WEIGHT_AUDIT_BINDING")
            integrity_errors.append({"role": source_role, "detail": str(exc)})

    restrictions = sorted(set(restrictions))
    valid_records = [record for record in records if record.get("valid")]
    reporting_classes = sorted({
        str(record["reporting_class"]) for record in valid_records
        if isinstance(record.get("reporting_class"), str)
    })
    reportable = not restrictions and bool(valid_records) and all(
        record.get("reportable") is True for record in valid_records
    )
    if reportable and len(reporting_classes) == 1:
        reporting_class = reporting_classes[0]
    elif reportable:
        reporting_class = "VERIFIED_STANDARD_TRAINING_ANCESTRY"
    elif any("ORACLE" in value or "GT_" in value for value in restrictions):
        reporting_class = "ORACLE_OR_GT_CONDITIONED_TRAINING_ANCESTRY"
    else:
        reporting_class = "UNVERIFIED_OR_RESTRICTED_TRAINING_ANCESTRY"
    return {
        "reporting_class": reporting_class,
        "source_reporting_classes": reporting_classes,
        "reportable": reportable,
        "restrictions": restrictions,
        "records": records,
        "integrity_manifests": integrity_manifests,
        "integrity_errors": integrity_errors,
    }


def effective_model_provenance(model_path: str) -> dict[str, Any]:
    """Fingerprint every local asset that ``builder.build_model`` will load.

    A checkpoint directory alone is not an effective model identity when it is
    an adapter/partial checkpoint: builder.py replays the exact manifest load
    recipe, which can include a foundation, an earlier composite checkpoint,
    SAM2, and partial overlays.  This helper mirrors that branch, binds all
    effective content, and carries the immutable training protocol (including
    resume and merge ancestors) into evaluation reportability decisions.

    Remote model IDs are intentionally rejected.  Their mutable resolution
    cannot provide the content-bound provenance required by these evaluators.
    """
    model_root = Path(model_path).expanduser().resolve()
    if not model_root.is_dir():
        raise ProtocolError(f"Model path must be a local checkpoint directory: {model_root}")

    runtime_implementation = _runtime_model_implementation_provenance()
    requested_model = fingerprint_path(str(model_root))
    config_path = model_root / "config.json"
    if not config_path.is_file():
        raise ProtocolError(
            f"Cannot resolve builder configuration without local config.json: {config_path}"
        )
    config = _load_json_object(config_path)
    config_fingerprint = fingerprint_path(str(config_path))

    adapter_present = (model_root / "adapter_model.safetensors").is_file()
    partial_present = (model_root / "pytorch_model.safetensors").is_file()
    composite_load = adapter_present or partial_present
    base_model: dict[str, Any] | None = None
    sam2_checkpoint: dict[str, Any] | None = None
    verified_recipe_plan: dict[str, Any] | None = None
    effective_sources: list[dict[str, Any]] = []

    if composite_load:
        root_integrity, root_manifest_validation = \
            _checkpoint_load_recipe_for_audit(model_root)
        verified_recipe_plan = _verified_checkpoint_load_plan(
            root_integrity, config)
        verified_recipe_plan["manifest_validation"] = root_manifest_validation
        effective_sources = verified_recipe_plan["sources"]
        base_model = verified_recipe_plan["base_model"]
        sam2_checkpoint = verified_recipe_plan["sam2_checkpoint"]
        initial_composite = verified_recipe_plan["training_start_composite"]
        if initial_composite is not None:
            try:
                initial_integrity = _validate_integrity_manifest(
                    Path(initial_composite["resolved_path"]))
                if initial_integrity["kind"] != "checkpoint_manifest":
                    raise ProtocolError(
                        "builder_composite training start is not an exact checkpoint")
            except ProtocolError as exc:
                verified_recipe_plan["training_start_integrity"] = {
                    "valid": False,
                    "detail": str(exc),
                }
            else:
                verified_recipe_plan["training_start_integrity"] = {
                    "valid": True,
                    "manifest": initial_integrity,
                }

    training = _collect_training_ancestry(model_root, effective_sources)
    if composite_load:
        assert verified_recipe_plan is not None
        training_source_crosscheck = _crosscheck_effective_composite_training_sources(
            model_root,
            effective_sources=effective_sources,
        )
        if verified_recipe_plan["restrictions"]:
            training_source_crosscheck["restrictions"] = sorted(set([
                *training_source_crosscheck["restrictions"],
                *verified_recipe_plan["restrictions"],
            ]))
            training_source_crosscheck["matched"] = False
            training_source_crosscheck["status"] = "MISMATCHED"
        if training_source_crosscheck["restrictions"]:
            training["restrictions"] = sorted(set([
                *training["restrictions"],
                *training_source_crosscheck["restrictions"],
            ]))
            training["reportable"] = False
            if any("ORACLE" in value or "GT_" in value
                   for value in training["restrictions"]):
                training["reporting_class"] = \
                    "ORACLE_OR_GT_CONDITIONED_TRAINING_ANCESTRY"
            else:
                training["reporting_class"] = \
                    "UNVERIFIED_OR_RESTRICTED_TRAINING_ANCESTRY"
    else:
        training_source_crosscheck = {
            "applicable": False,
            "status": "NOT_APPLICABLE_FULL_CHECKPOINT",
            "matched": None,
            "protocol_paths": [],
            "protocol_errors": [],
            "checks": [],
            "restrictions": [],
        }
    training["effective_load_source_crosscheck"] = training_source_crosscheck
    load_plan = {
        "mode": "adapter_or_partial" if composite_load else "full_checkpoint",
        "adapter_model_present": adapter_present,
        "partial_model_present": partial_present,
        "config": config_fingerprint,
        "loader": (
            verified_recipe_plan["loader"]
            if verified_recipe_plan is not None else
            "skyanchor.model.builder.build_model"
        ),
        "loader_mode": (
            verified_recipe_plan["loader_mode"]
            if verified_recipe_plan is not None else "full_checkpoint"
        ),
        "load_recipe_sha256": (
            verified_recipe_plan["recipe_sha256"]
            if verified_recipe_plan is not None else None
        ),
        "manifest_validation": (
            verified_recipe_plan["manifest_validation"]
            if verified_recipe_plan is not None else None
        ),
        "source_verification": (
            verified_recipe_plan["source_verification"]
            if verified_recipe_plan is not None else None
        ),
        "effective_sources": effective_sources,
        "base_model": base_model,
        "sam2_checkpoint": sam2_checkpoint,
        "training_start_composite": (
            verified_recipe_plan["training_start_composite"]
            if verified_recipe_plan is not None else None
        ),
        "training_start_integrity": (
            verified_recipe_plan.get("training_start_integrity")
            if verified_recipe_plan is not None else None
        ),
        "partial_checkpoints": (
            verified_recipe_plan["partial_checkpoints"]
            if verified_recipe_plan is not None else []
        ),
        "training_source_crosscheck": training_source_crosscheck,
        "configured_but_not_loaded": (
            verified_recipe_plan["configured_but_not_loaded"]
            if verified_recipe_plan is not None else {
                "base_model_path": config.get("base_model_path"),
                "sam2_checkpoint": config.get("sam2_checkpoint"),
            }
        ),
    }

    # Keep absolute paths in the audit record, while making the aggregate SHA a
    # content/load-plan identity rather than an installation-location identity.
    training_identity = [{
        "role": record.get("role"),
        "sha256": record.get("fingerprint", {}).get("sha256"),
        "valid": record.get("valid"),
        "reporting_class": record.get("reporting_class"),
        "reportable": record.get("reportable"),
        "restrictions": record.get("restrictions", [record.get("restriction")]),
    } for record in training["records"]]
    def manifest_identity(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "kind": record.get("kind"),
            "schema_version": record.get("schema_version"),
            "sha256": record.get("sha256"),
            "assets_sha256": record.get("assets_sha256"),
            "parameter_contract_sha256": record.get(
                "parameter_contract_sha256"),
            "load_recipe_sha256": record.get("load_recipe_sha256"),
            "merge_runtime_sha256": record.get("merge_runtime_sha256"),
            "ancestors": [manifest_identity(item)
                          for item in record.get("ancestors", [])],
        }

    source_crosscheck_identity = [{
        "asset": check.get("asset"),
        "matched": check.get("matched"),
        "restriction": check.get("restriction"),
        "actual_sha256": check.get("actual", {}).get("sha256"),
        "descriptor_role": check.get("descriptor", {}).get("role"),
        "descriptor_sha256": check.get("descriptor", {}).get(
            "content_fingerprint", {}).get("sha256"),
    } for check in training_source_crosscheck["checks"]]

    aggregate_identity = {
        "schema_version": EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION,
        "runtime_implementation_sha256": runtime_implementation["sha256"],
        "requested_model_sha256": requested_model["sha256"],
        "load_mode": load_plan["mode"],
        "loader": load_plan["loader"],
        "loader_mode": load_plan["loader_mode"],
        "load_recipe_sha256": load_plan["load_recipe_sha256"],
        "adapter_model_present": adapter_present,
        "partial_model_present": partial_present,
        "config_sha256": config_fingerprint["sha256"],
        "effective_sources": [{
            "role": source["role"],
            "purpose": source["purpose"],
            "sha256": source["fingerprint"]["sha256"],
        } for source in effective_sources],
        "base_model_sha256": (
            base_model["fingerprint"]["sha256"] if base_model is not None else None
        ),
        "sam2_checkpoint_sha256": (
            sam2_checkpoint["fingerprint"]["sha256"]
            if sam2_checkpoint is not None else None
        ),
        "training_source_crosscheck": source_crosscheck_identity,
        "training_ancestry": training_identity,
        "integrity_manifests": [
            manifest_identity(record) for record in training["integrity_manifests"]
        ],
        "training_reporting_class": training["reporting_class"],
        "reportable": training["reportable"],
        "restrictions": training["restrictions"],
    }
    return {
        "schema_version": EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION,
        "kind": "effective_model_provenance",
        "path": str(model_root),
        "sha256": hash_json(aggregate_identity),
        "runtime_implementation": runtime_implementation,
        "requested_model": requested_model,
        "load_plan": load_plan,
        "training_protocol": training,
        "reporting_class": training["reporting_class"],
        "reportable": training["reportable"],
        "restrictions": training["restrictions"],
    }


def expected_ids_by_video(samples: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Return sorted expected IDs and reject ambiguous/duplicate test entries."""
    expected: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for sample in samples:
        video = validate_safe_video_name(sample["video_name"])
        if video in expected:
            raise ProtocolError(f"Duplicate video bucket after collection: {video}")
        ids: list[str] = []
        for item in sample["items"]:
            obj_id = str(item["obj_id"])
            pair = (video, obj_id)
            if pair in seen_pairs:
                raise ProtocolError(f"Duplicate expected sample ID: video={video!r}, obj_id={obj_id!r}")
            seen_pairs.add(pair)
            ids.append(obj_id)
        if not ids:
            raise ProtocolError(f"Video has no expected samples: {video}")
        expected[video] = sorted(ids)
    if not expected:
        raise ProtocolError("The selected evaluation set is empty")
    return dict(sorted(expected.items()))


def build_protocol(
    *,
    task: str,
    model_fingerprint: Mapping[str, Any],
    testset_fingerprint: Mapping[str, Any],
    evaluator_fingerprint: Mapping[str, Any],
    config: Mapping[str, Any],
    expected: Mapping[str, Sequence[str]],
    partial_reasons: Sequence[str],
) -> dict[str, Any]:
    expected_canonical = {video: sorted(map(str, ids)) for video, ids in sorted(expected.items())}
    effective_model = (
        model_fingerprint.get("kind") == "effective_model_provenance"
        and model_fingerprint.get("schema_version")
        == EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION
        and isinstance(model_fingerprint.get("runtime_implementation"), Mapping)
        and model_fingerprint["runtime_implementation"].get("kind")
        == "skyanchor_runtime_model_implementation"
    )
    model_reportable = effective_model and model_fingerprint.get("reportable") is True
    model_restrictions = list(model_fingerprint.get("restrictions", []))
    if not effective_model:
        model_restrictions.append("UNVERIFIED_EFFECTIVE_MODEL_PROVENANCE")
    reporting_restrictions = sorted(set([
        *model_restrictions,
        *(["PARTIAL_EVALUATION_PROTOCOL"] if partial_reasons else []),
    ]))
    protocol = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "task": task,
        "model": dict(model_fingerprint),
        "testset": dict(testset_fingerprint),
        "evaluator": dict(evaluator_fingerprint),
        "config": dict(config),
        "expected": {
            "videos": len(expected_canonical),
            "items": sum(len(ids) for ids in expected_canonical.values()),
            "ids_sha256": hash_json(expected_canonical),
        },
        "partial": bool(partial_reasons),
        "partial_reasons": list(partial_reasons),
        "reportable": model_reportable and not partial_reasons,
        "reporting_class": model_fingerprint.get(
            "reporting_class", "UNVERIFIED_EFFECTIVE_MODEL_PROVENANCE"),
        "reporting_restrictions": reporting_restrictions,
    }
    return {"protocol": protocol, "protocol_fingerprint": hash_json(protocol)}


def atomic_write_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def initialize_protocol_dir(
    result_dir: str,
    protocol_record: Mapping[str, Any],
    *,
    overwrite_incompatible: bool = False,
) -> None:
    """Create/validate a result directory's protocol contract.

    Existing legacy JSON files without ``protocol.json`` are rejected by
    default.  ``overwrite_incompatible`` only replaces the protocol contract;
    stale per-video files remain harmless because their embedded fingerprint
    will fail validation and be recomputed.
    """
    os.makedirs(result_dir, exist_ok=True)
    protocol_path = os.path.join(result_dir, PROTOCOL_FILE)
    existing_json = [
        name for name in os.listdir(result_dir)
        if name.endswith(".json") and name not in {PROTOCOL_FILE, "summary.json"}
    ]
    if not os.path.isfile(protocol_path):
        if existing_json and not overwrite_incompatible:
            raise ProtocolError(
                f"Legacy/unidentified caches exist in {result_dir}. Use a fresh --result-dir or "
                "pass --overwrite-incompatible-cache to recompute them."
            )
        atomic_write_json(protocol_path, dict(protocol_record))
        return

    try:
        with open(protocol_path, encoding="utf-8") as stream:
            existing = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        if not overwrite_incompatible:
            raise ProtocolError(f"Unreadable protocol manifest {protocol_path}: {exc}") from exc
        atomic_write_json(protocol_path, dict(protocol_record))
        return

    old_fingerprint = existing.get("protocol_fingerprint")
    new_fingerprint = protocol_record["protocol_fingerprint"]
    if old_fingerprint != new_fingerprint:
        if not overwrite_incompatible:
            raise ProtocolError(
                "Result directory belongs to another checkpoint/testset/config "
                f"({old_fingerprint!r} != {new_fingerprint!r}). Use a fresh --result-dir or "
                "pass --overwrite-incompatible-cache to recompute all incompatible caches."
            )
        atomic_write_json(protocol_path, dict(protocol_record))


def rows_with_failures_as_zero(
    records: Iterable[Mapping[str, Any]],
    failures: Iterable[Mapping[str, Any]],
    metric_bounds: Mapping[str, Sequence[float]],
) -> list[dict[str, Any]]:
    """Materialize the fixed-denominator scoring rows.

    Explicit inference errors and missing/invalid cache rows receive zero for
    every requested metric.  Callers can still fail the run after writing an
    auditable summary; zeros ensure even partial/debug summaries cannot improve
    by silently dropping failures.
    """
    rows: list[dict[str, Any]] = []
    for source in [*records, *failures]:
        row = dict(source)
        if "error" in row:
            for metric in metric_bounds:
                row[metric] = 0.0
        rows.append(row)
    return rows


def _validate_error_record(raw: Mapping[str, Any], *, video: str, obj_id: str) -> dict[str, Any]:
    allowed = {"video", "obj_id", "error"}
    if set(raw) != allowed:
        raise ProtocolError(
            f"{video}/{obj_id}: error row must contain exactly {sorted(allowed)}; "
            f"found {sorted(raw)}"
        )
    error = raw.get("error")
    if not isinstance(error, str) or not error.strip():
        raise ProtocolError(f"{video}/{obj_id}: error must be a non-empty string")
    return {"video": video, "obj_id": obj_id, "error": error}


def _validate_level1_raw_record(
    raw: Mapping[str, Any], *, video: str, obj_id: str
) -> dict[str, Any]:
    allowed = {"video", "obj_id", "pred_answer"}
    if set(raw) != allowed:
        raise ProtocolError(
            f"{video}/{obj_id}: Level1 cache may contain only raw prediction fields "
            f"{sorted(allowed)}; found {sorted(raw)}"
        )
    prediction = raw.get("pred_answer")
    if not isinstance(prediction, str):
        raise ProtocolError(f"{video}/{obj_id}: pred_answer must be a string")
    return {"video": video, "obj_id": obj_id, "pred_answer": prediction}


def _validate_sha256(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ProtocolError(f"{label} must be 64 lowercase hexadecimal characters")
    return value


def prediction_asset_relpath(video: object, obj_id: object) -> str:
    """Return the only permitted raw-mask asset path for an identity.

    Neither publisher-controlled IDs nor cache-provided strings are placed in a
    path. The digest is deterministic, and callers reject any non-exact asset
    reference rather than trying to sanitize it.
    """

    safe_video = validate_safe_video_name(video)
    identity = {"video": safe_video, "obj_id": str(obj_id)}
    return f"raw_predictions/{hash_json(identity)}.npy"


def resolve_prediction_asset(
    result_dir: str,
    asset_ref: object,
    *,
    video: object,
    obj_id: object,
) -> Path:
    """Resolve an exact deterministic asset reference within ``result_dir``."""

    expected = prediction_asset_relpath(video, obj_id)
    if not isinstance(asset_ref, str) or asset_ref != expected:
        raise ProtocolError(
            f"{video}/{obj_id}: prediction_asset must be exactly {expected!r}; "
            f"found {asset_ref!r}"
        )
    if os.path.isabs(asset_ref) or "\\" in asset_ref or ".." in Path(asset_ref).parts:
        raise ProtocolError(f"{video}/{obj_id}: unsafe prediction_asset {asset_ref!r}")
    root = Path(result_dir).expanduser().resolve()
    candidate = root.joinpath(*asset_ref.split("/"))
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ProtocolError(
            f"{video}/{obj_id}: prediction asset escapes result directory: {asset_ref!r}"
        ) from exc
    return candidate


def _validate_level2_raw_record(
    raw: Mapping[str, Any], *, video: str, obj_id: str
) -> dict[str, Any]:
    allowed = {
        "video",
        "obj_id",
        "sampled_frame_indices",
        "prediction_asset",
        "prediction_sha256",
        "prediction_shape",
    }
    if set(raw) != allowed:
        raise ProtocolError(
            f"{video}/{obj_id}: Level2 cache may contain only raw prediction fields "
            f"{sorted(allowed)}; found {sorted(raw)}"
        )

    indices = raw.get("sampled_frame_indices")
    if (
        not isinstance(indices, list)
        or not indices
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in indices)
        or indices != sorted(set(indices))
    ):
        raise ProtocolError(
            f"{video}/{obj_id}: sampled_frame_indices must be non-empty, unique, "
            "strictly increasing non-negative integers"
        )

    shape = raw.get("prediction_shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape)
        or shape[0] != len(indices)
    ):
        raise ProtocolError(
            f"{video}/{obj_id}: prediction_shape must be [sampled_frames, height, width]"
        )

    asset_ref = raw.get("prediction_asset")
    expected_ref = prediction_asset_relpath(video, obj_id)
    if asset_ref != expected_ref:
        raise ProtocolError(
            f"{video}/{obj_id}: prediction_asset must be exactly {expected_ref!r}; "
            f"found {asset_ref!r}"
        )
    digest = _validate_sha256(
        raw.get("prediction_sha256"), label=f"{video}/{obj_id} prediction_sha256"
    )
    return {
        "video": video,
        "obj_id": obj_id,
        "sampled_frame_indices": list(indices),
        "prediction_asset": asset_ref,
        "prediction_sha256": digest,
        "prediction_shape": list(shape),
    }


def validate_raw_result_records(
    records: Any,
    *,
    video: str,
    expected_ids: Sequence[str],
    record_kind: str,
) -> list[dict[str, Any]]:
    """Validate a cache that stores raw outputs and no derived metrics."""

    video = validate_safe_video_name(video)
    if record_kind not in {LEVEL1_RAW_KIND, LEVEL2_RAW_KIND}:
        raise ProtocolError(f"Unsupported DroneVideo raw record kind: {record_kind!r}")
    if not isinstance(records, list):
        raise ProtocolError(f"Results for {video} must be a JSON list")
    expected = list(map(str, expected_ids))
    if len(records) != len(expected):
        raise ProtocolError(f"{video}: expected {len(expected)} rows, found {len(records)}")

    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise ProtocolError(f"{video}: row {index} is not an object")
        if raw.get("video") != video:
            raise ProtocolError(f"{video}: row {index} has mismatched video={raw.get('video')!r}")
        obj_value = raw.get("obj_id")
        if not isinstance(obj_value, str):
            raise ProtocolError(f"{video}: row {index} obj_id must be a string")
        obj_id = obj_value
        if obj_id in seen:
            raise ProtocolError(f"{video}: duplicate obj_id={obj_id!r}")
        seen.add(obj_id)
        if "error" in raw:
            normalized.append(_validate_error_record(raw, video=video, obj_id=obj_id))
        elif record_kind == LEVEL1_RAW_KIND:
            normalized.append(_validate_level1_raw_record(raw, video=video, obj_id=obj_id))
        else:
            normalized.append(_validate_level2_raw_record(raw, video=video, obj_id=obj_id))

    if seen != set(expected):
        missing = sorted(set(expected) - seen)
        extra = sorted(seen - set(expected))
        raise ProtocolError(f"{video}: result IDs differ from expected IDs; missing={missing}, extra={extra}")
    return normalized


def make_raw_video_payload(
    *,
    protocol_fingerprint: str,
    video: str,
    expected_ids: Sequence[str],
    results: Sequence[Mapping[str, Any]],
    record_kind: str,
) -> dict[str, Any]:
    normalized = validate_raw_result_records(
        list(results),
        video=video,
        expected_ids=expected_ids,
        record_kind=record_kind,
    )
    return {
        "schema_version": RAW_RESULT_SCHEMA_VERSION,
        "record_kind": record_kind,
        "protocol_fingerprint": protocol_fingerprint,
        "video": video,
        "expected_ids": sorted(map(str, expected_ids)),
        "results": normalized,
    }


def load_raw_video_payload(
    path: str,
    *,
    protocol_fingerprint: str,
    video: str,
    expected_ids: Sequence[str],
    record_kind: str,
) -> list[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Cannot read cache {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != RAW_RESULT_SCHEMA_VERSION:
        raise ProtocolError(f"Legacy/unsupported raw cache format: {path}")
    if payload.get("record_kind") != record_kind:
        raise ProtocolError(f"Raw cache record kind mismatch: {path}")
    if payload.get("protocol_fingerprint") != protocol_fingerprint:
        raise ProtocolError(f"Cache protocol fingerprint mismatch: {path}")
    if payload.get("video") != video:
        raise ProtocolError(f"Cache video mismatch: {path}")
    if sorted(map(str, payload.get("expected_ids", []))) != sorted(map(str, expected_ids)):
        raise ProtocolError(f"Cache expected IDs mismatch: {path}")
    return validate_raw_result_records(
        payload.get("results"),
        video=video,
        expected_ids=expected_ids,
        record_kind=record_kind,
    )


def find_completed_raw_videos(
    result_dir: str,
    *,
    expected: Mapping[str, Sequence[str]],
    protocol_fingerprint: str,
    record_kind: str,
) -> tuple[set[str], dict[str, str]]:
    completed: set[str] = set()
    invalid: dict[str, str] = {}
    for video, ids in expected.items():
        path = video_result_path(result_dir, video)
        if not os.path.isfile(path):
            continue
        try:
            records = load_raw_video_payload(
                path,
                protocol_fingerprint=protocol_fingerprint,
                video=video,
                expected_ids=ids,
                record_kind=record_kind,
            )
        except ProtocolError as exc:
            invalid[video] = str(exc)
            continue
        errors = [str(record.get("error")) for record in records if "error" in record]
        if errors:
            invalid[video] = f"cache contains {len(errors)} failed rows and will be retried"
            continue
        completed.add(video)
    return completed, invalid


def aggregate_raw_video_payloads(
    result_dir: str,
    *,
    expected: Mapping[str, Sequence[str]],
    protocol_fingerprint: str,
    record_kind: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for video, ids in expected.items():
        path = video_result_path(result_dir, video)
        try:
            video_records = load_raw_video_payload(
                path,
                protocol_fingerprint=protocol_fingerprint,
                video=video,
                expected_ids=ids,
                record_kind=record_kind,
            )
        except ProtocolError as exc:
            for obj_id in ids:
                failures.append({"video": video, "obj_id": str(obj_id), "error": str(exc)})
        else:
            records.extend(video_records)
    return records, failures


def save_binary_prediction_asset(
    result_dir: str,
    *,
    video: str,
    obj_id: str,
    sampled_frame_indices: Sequence[int],
    masks: Any,
) -> dict[str, Any]:
    """Atomically persist a pickle-free binary ``.npy`` prediction stack."""

    import numpy as np

    array = np.asarray(masks)
    indices = list(sampled_frame_indices)
    if array.ndim != 3 or array.shape[0] != len(indices) or not indices:
        raise ProtocolError(
            f"{video}/{obj_id}: raw mask shape {array.shape!r} does not match "
            f"{len(indices)} sampled frames"
        )
    if not (
        np.issubdtype(array.dtype, np.bool_)
        or np.issubdtype(array.dtype, np.integer)
    ):
        raise ProtocolError(f"{video}/{obj_id}: raw masks must have boolean/integer dtype")
    if np.any((array != 0) & (array != 1)):
        raise ProtocolError(f"{video}/{obj_id}: raw masks must contain only 0/1 values")
    binary = array.astype(np.uint8, copy=False)

    asset_ref = prediction_asset_relpath(video, obj_id)
    path = resolve_prediction_asset(
        result_dir, asset_ref, video=video, obj_id=obj_id
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, binary, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    digest, _ = _hash_file_contents(path)
    return {
        "video": validate_safe_video_name(video),
        "obj_id": str(obj_id),
        "sampled_frame_indices": indices,
        "prediction_asset": asset_ref,
        "prediction_sha256": digest,
        "prediction_shape": list(map(int, binary.shape)),
    }


def load_binary_prediction_asset(
    result_dir: str,
    record: Mapping[str, Any],
    *,
    expected_frame_indices: Sequence[int],
    expected_spatial_shape: Sequence[int],
) -> Any:
    """Load and validate the actual raw masks referenced by a Level2 row."""

    import numpy as np

    video = record.get("video")
    obj_id = record.get("obj_id")
    expected_indices = list(expected_frame_indices)
    expected_hw = list(expected_spatial_shape)
    if (
        len(expected_hw) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
               for value in expected_hw)
    ):
        raise ProtocolError(f"invalid canonical spatial shape: {expected_spatial_shape!r}")
    if record.get("sampled_frame_indices") != expected_indices:
        raise ProtocolError(
            f"{video}/{obj_id}: cached sampled frames differ from the canonical full-timeline sample"
        )
    path = resolve_prediction_asset(
        result_dir,
        record.get("prediction_asset"),
        video=video,
        obj_id=obj_id,
    )
    if path.is_symlink() or not path.is_file():
        raise ProtocolError(f"{video}/{obj_id}: missing or symlinked prediction asset: {path}")
    digest, _ = _hash_file_contents(path)
    if digest != record.get("prediction_sha256"):
        raise ProtocolError(f"{video}/{obj_id}: prediction asset SHA-256 mismatch")
    try:
        with path.open("rb") as stream:
            array = np.load(stream, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ProtocolError(f"{video}/{obj_id}: cannot load safe prediction array: {exc}") from exc
    if not isinstance(array, np.ndarray) or array.ndim != 3:
        raise ProtocolError(f"{video}/{obj_id}: prediction array must have rank 3")
    if list(map(int, array.shape)) != record.get("prediction_shape"):
        raise ProtocolError(f"{video}/{obj_id}: prediction array shape differs from cache metadata")
    if array.shape[0] != len(expected_indices):
        raise ProtocolError(
            f"{video}/{obj_id}: prediction array has {array.shape[0]} frames; "
            f"expected exactly {len(expected_indices)}"
        )
    if list(map(int, array.shape[1:])) != expected_hw:
        raise ProtocolError(
            f"{video}/{obj_id}: prediction spatial shape {tuple(array.shape[1:])} "
            f"does not match canonical decoded video shape {tuple(expected_hw)}"
        )
    if not (
        np.issubdtype(array.dtype, np.bool_)
        or np.issubdtype(array.dtype, np.integer)
    ):
        raise ProtocolError(f"{video}/{obj_id}: prediction array must have boolean/integer dtype")
    if np.any((array != 0) & (array != 1)):
        raise ProtocolError(f"{video}/{obj_id}: prediction array must contain only 0/1 values")
    return array.astype(np.bool_, copy=False)
