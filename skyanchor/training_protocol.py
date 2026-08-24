"""Durable, fail-closed provenance for training inputs and model ancestry."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping

from skyanchor.checkpoint_contract import (
    CheckpointContractError, canonical_sha256, inspect_parameter_contract,
    validate_expected_components, validate_parameter_contract)
from skyanchor.eval.dronevideo_protocol import ProtocolError, fingerprint_path


TRAINING_PROTOCOL_FILE = "training_protocol.json"
CHECKPOINT_MANIFEST_FILE = "checkpoint_manifest.json"
MODEL_MANIFEST_FILE = "model_manifest.json"
SCHEMA_VERSION = 3
CHECKPOINT_MANIFEST_SCHEMA_VERSION = 2
MODEL_MANIFEST_SCHEMA_VERSION = 2
LOAD_RECIPE_SCHEMA_VERSION = 1
_GT_CONDITIONED_DATASETS = {
    "groundmore": "annotation_mask_frames_only",
    "revos": "tao_subset_first_to_last_gt_positive_crop",
    "videorefer_short_caption": "annotation_timestamp_candidate_pool",
    "videorefer_detailed_caption": "annotation_timestamp_candidate_pool",
    "videorefer_qa": "annotation_timestamp_candidate_pool",
    "videorefer_qa_mem": "annotation_timestamp_candidate_pool_and_gt_mask_prompt_frame",
    "videorefer_short_caption_ref": "annotation_timestamp_single_frame_candidate_pool",
}
_ANSWER_CONDITIONED_DATASETS = {
    "videorefer_qa_mem": "ground_truth_response_appended_to_localization_input",
    "inst_it_video_qa_raw_mem": "ground_truth_answer_appended_to_localization_input",
}
_GT_DERIVED_PROMPT_DATASETS = {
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


class TrainingProtocolError(ValueError):
    """Raised when a training protocol is ambiguous, unsafe, or incompatible."""


def _read_json_object(path: Path, *, description: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrainingProtocolError(
            f"failed to read {description} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TrainingProtocolError(f"{description} is not a JSON object: {path}")
    return value


def _protocol_candidates(source: Path) -> tuple[Path, ...]:
    anchor = source if source.is_dir() else source.parent
    candidates = [anchor / TRAINING_PROTOCOL_FILE, anchor.parent / TRAINING_PROTOCOL_FILE]
    return tuple(dict.fromkeys(candidate.resolve() for candidate in candidates))


def _project_checkpoint_reasons(source: Path) -> list[str]:
    """Identify local checkpoints produced by (or structurally tied to) SkyAnchor."""

    anchor = source if source.is_dir() else source.parent
    reasons: list[str] = []
    config_path = anchor / "config.json"
    if config_path.is_file():
        config = _read_json_object(config_path, description="model config")
        if config.get("model_type") in {"pixel_qwen2_vl", "pixel_qwen2_5_vl"}:
            reasons.append(f"model_type={config['model_type']}")
        for key in ("sam2_config", "sam2_hidden_tokens", "router_enable"):
            if key in config and config[key] is not None:
                reasons.append(f"config.{key}")
    for name in ("adapter_model.safetensors", "pytorch_model.safetensors"):
        if (anchor / name).is_file():
            reasons.append(name)
    return sorted(set(reasons))


def _load_source_protocols(source: Path) -> list[tuple[Path, dict[str, object]]]:
    found: list[tuple[Path, dict[str, object]]] = []
    for candidate in _protocol_candidates(source):
        if candidate.exists() and not candidate.is_file():
            raise TrainingProtocolError(
                f"model ancestry audit is not a regular file: {candidate}")
        if candidate.is_file():
            found.append((candidate, _load(candidate)))
    if len(found) > 1:
        first_identity = _identity(found[0][1])
        if any(_identity(record) != first_identity for _, record in found[1:]):
            raise TrainingProtocolError(
                "conflicting training protocol audits beside model source: "
                + ", ".join(str(path) for path, _ in found))
    return found


def _describe_model_source(role: str, value: str) -> dict[str, object]:
    if not isinstance(value, str) or not value.strip():
        raise TrainingProtocolError(f"{role} must be a non-empty path or identifier")
    requested = value.strip()
    source = Path(requested).expanduser()
    if not source.exists():
        return {
            "role": role,
            "requested": requested,
            "source_kind": "unresolved_identifier_or_missing_path",
            "ancestry_status": "UNVERIFIED",
            "reason": "source bytes and training ancestry cannot be inspected locally",
        }

    source = source.resolve()
    try:
        fingerprint = fingerprint_path(str(source))
    except ProtocolError as exc:
        raise TrainingProtocolError(
            f"cannot fingerprint model source {source}: {exc}") from exc
    if fingerprint.get("kind") == "directory" and fingerprint.get("file_count") == 0:
        raise TrainingProtocolError(f"model source directory is empty: {source}")

    prior = _load_source_protocols(source)
    project_reasons = _project_checkpoint_reasons(source)
    descriptor: dict[str, object] = {
        "role": role,
        "requested": requested,
        "resolved_path": str(source),
        "source_kind": fingerprint["kind"],
        "content_fingerprint": {
            key: fingerprint[key]
            for key in ("sha256", "file_count", "size_bytes")
        },
        "project_checkpoint_indicators": project_reasons,
    }
    if prior:
        audit_path, audit = prior[0]
        anchor = source if source.is_dir() else source.parent
        integrity: dict[str, object] | None = None
        if (anchor / CHECKPOINT_MANIFEST_FILE).is_file():
            manifest = validate_checkpoint_manifest(anchor)
            integrity = {
                "kind": "checkpoint_manifest",
                "path": str(anchor / CHECKPOINT_MANIFEST_FILE),
                "sha256": _sha256_file(anchor / CHECKPOINT_MANIFEST_FILE),
                "assets_sha256": manifest["assets_sha256"],
            }
        elif (anchor / MODEL_MANIFEST_FILE).is_file():
            manifest = validate_model_manifest(anchor)
            integrity = {
                "kind": "model_manifest",
                "path": str(anchor / MODEL_MANIFEST_FILE),
                "sha256": _sha256_file(anchor / MODEL_MANIFEST_FILE),
                "assets_sha256": manifest["assets_sha256"],
            }
        descriptor.update({
            "ancestry_status": (
                "UNVERIFIED" if integrity is None else
                ("VERIFIED_PROTOCOL_CHAIN" if audit["reportable"]
                 else "INHERITED_NONREPORTABLE_PROTOCOL_CHAIN")),
            "upstream_protocol": {
                "path": str(audit_path),
                "sha256": _sha256_file(audit_path),
                "reportable": audit["reportable"],
                "reporting_class": audit["reporting_class"],
            },
        })
        if integrity is None:
            descriptor["reason"] = (
                "a training audit exists but no checkpoint/model manifest binds it "
                "to the actual weight bytes")
        else:
            descriptor["integrity_manifest"] = integrity
    elif ((role == "sam2_checkpoint")
          or (role == "model_name_or_path" and not project_reasons and source.is_dir())):
        descriptor.update({
            "ancestry_status": "UNVERIFIED",
            "reason": (
                "exact local bytes are content-bound, but absence of project markers does "
                "not prove this is an authentic clean foundation model"),
        })
    else:
        descriptor.update({
            "ancestry_status": "UNVERIFIED",
            "reason": (
                "project/partial model source has no compatible inherited "
                f"{TRAINING_PROTOCOL_FILE}"),
        })
    return descriptor


def _config_dependencies(
        model_name_or_path: str, *,
        effective_config: Mapping[str, object] | None = None) -> list[tuple[str, str]]:
    """Return external assets actually dereferenced by the custom model loader."""

    source = Path(model_name_or_path).expanduser()
    if not source.is_dir():
        return []
    config_path = source / "config.json"
    if not config_path.is_file():
        return []
    config = _read_json_object(config_path, description="model config")
    if effective_config is not None:
        config = {
            **config,
            "base_model_path": effective_config.get("base_model_path"),
            "sam2_checkpoint": effective_config.get("sam2_checkpoint"),
        }
    has_overlay = any(
        (source / name).is_file()
        for name in ("adapter_model.safetensors", "pytorch_model.safetensors"))
    dependencies: list[tuple[str, str]] = []
    base_model_path = config.get("base_model_path")
    if has_overlay and isinstance(base_model_path, str) and base_model_path.strip():
        dependencies.append(("config.base_model_path", base_model_path))
    sam2_checkpoint = config.get("sam2_checkpoint")
    if has_overlay and isinstance(sam2_checkpoint, str) and sam2_checkpoint.strip():
        dependencies.append(("config.sam2_checkpoint", sam2_checkpoint))
    return dependencies


def build_model_ancestry(*, model_name_or_path: str,
                         partial_checkpoint: str | None,
                         sam2_checkpoint: str | None,
                         allow_unverified_model_ancestry: bool,
                         effective_config: Mapping[str, object] | None = None,
                         ) -> dict[str, object]:
    """Fingerprint every weight source and refuse silent checkpoint laundering."""

    if not isinstance(allow_unverified_model_ancestry, bool):
        raise TrainingProtocolError(
            "allow_unverified_model_ancestry must be an explicit boolean")
    sources = [_describe_model_source("model_name_or_path", model_name_or_path)]
    dependency_roles = []
    for role, dependency in _config_dependencies(
            model_name_or_path, effective_config=effective_config):
        sources.append(_describe_model_source(role, dependency))
        dependency_roles.append(role)
    if (sam2_checkpoint is not None
            and "config.sam2_checkpoint" not in dependency_roles):
        sources.append(_describe_model_source("sam2_checkpoint", sam2_checkpoint))
    if partial_checkpoint is not None:
        for index, raw in enumerate(partial_checkpoint.split(",")):
            value = raw.strip()
            if not value:
                raise TrainingProtocolError(
                    "partial_checkpoint contains an empty comma-separated component")
            sources.append(_describe_model_source(f"partial_checkpoint[{index}]", value))

    unverified = [
        str(source["role"]) for source in sources
        if source["ancestry_status"] == "UNVERIFIED"
    ]
    inherited_nonreportable = [
        str(source["role"]) for source in sources
        if source["ancestry_status"] == "INHERITED_NONREPORTABLE_PROTOCOL_CHAIN"
    ]
    if unverified and not allow_unverified_model_ancestry:
        raise TrainingProtocolError(
            "refusing unverified model ancestry for " + ", ".join(unverified)
            + ". Supply a local content-bound external foundation or a project "
              "checkpoint carrying a compatible training_protocol.json. "
              "--allow_unverified_model_ancestry True is debug-only and makes the "
              "entire descendant chain non-reportable.")
    return {
        "sources": sources,
        "allow_unverified_model_ancestry": allow_unverified_model_ancestry,
        "unverified_sources": unverified,
        "inherited_nonreportable_sources": inherited_nonreportable,
        "reportable": not unverified and not inherited_nonreportable,
        "validation": "CONTENT_BOUND_LOCAL_SOURCES_AND_INHERITED_PROTOCOL_AUDITS",
        "authenticity_scope": (
            "content fingerprints and copied audits detect accidental substitution; "
            "they are not signatures and do not prevent deliberate audit forgery"),
    }


def _recipe_digest(payload: Mapping[str, object]) -> str:
    return canonical_sha256(dict(payload))


def build_load_recipe(*, model_name_or_path: str, model_type: str,
                      model_ancestry: Mapping[str, object],
                      effective_config: Mapping[str, object],
                      partial_checkpoint: str | None,
                      loader_mode: str) -> dict[str, object]:
    """Bind the independently observed sources that constructed the live model.

    The recipe is derived from CLI/config state and the ancestry descriptors, never
    from checkpoint weight files.  It therefore supplies an independent expected
    source set for save, resume, and merge validation.
    """

    sources = model_ancestry.get("sources")
    if not isinstance(sources, list) or not sources:
        raise TrainingProtocolError("model ancestry has no source descriptors")
    by_role: dict[str, dict[str, object]] = {}
    for source in sources:
        if not isinstance(source, Mapping) or not isinstance(source.get("role"), str):
            raise TrainingProtocolError("model ancestry contains an invalid source")
        role = str(source["role"])
        if role in by_role:
            raise TrainingProtocolError(f"duplicate model ancestry role: {role}")
        by_role[role] = dict(source)
    if "model_name_or_path" not in by_role:
        raise TrainingProtocolError("model ancestry omits model_name_or_path")

    source_path = Path(model_name_or_path).expanduser()
    composite = source_path.is_dir() and any(
        (source_path / name).is_file()
        for name in ("adapter_model.safetensors", "pytorch_model.safetensors"))
    allowed_loader_modes = {
        "builder_composite", "builder_full", "direct_full"}
    if loader_mode not in allowed_loader_modes:
        raise TrainingProtocolError(f"unsupported loader mode: {loader_mode!r}")
    if composite != (loader_mode == "builder_composite"):
        raise TrainingProtocolError(
            "loader mode does not match whether model_name_or_path is composite")
    configured_base = effective_config.get("base_model_path")
    configured_sam2 = effective_config.get("sam2_checkpoint")
    if configured_base is not None and not isinstance(configured_base, str):
        raise TrainingProtocolError("effective base_model_path must be a string or null")
    if configured_sam2 is not None and not isinstance(configured_sam2, str):
        raise TrainingProtocolError("effective sam2_checkpoint must be a string or null")

    roles = ["model_name_or_path"]
    if composite:
        if (not isinstance(configured_base, str) or not configured_base.strip()
                or "config.base_model_path" not in by_role):
            raise TrainingProtocolError(
                "composite model loading requires a content-bound config.base_model_path")
        roles.append("config.base_model_path")
        if isinstance(configured_sam2, str) and configured_sam2.strip():
            if "config.sam2_checkpoint" not in by_role:
                raise TrainingProtocolError(
                    "composite SAM2 loading is absent from model ancestry")
            roles.append("config.sam2_checkpoint")
        sam2_role = (
            "config.sam2_checkpoint" if "config.sam2_checkpoint" in roles else None)
    else:
        sam2_role = None
        if (loader_mode == "direct_full"
                and isinstance(configured_sam2, str) and configured_sam2.strip()):
            if "sam2_checkpoint" not in by_role:
                raise TrainingProtocolError(
                    "effective SAM2 checkpoint is absent from model ancestry")
            roles.append("sam2_checkpoint")
            sam2_role = "sam2_checkpoint"

    partial_roles: list[str] = []
    if partial_checkpoint is not None:
        for index, raw in enumerate(partial_checkpoint.split(",")):
            if not raw.strip():
                raise TrainingProtocolError(
                    "partial_checkpoint contains an empty component")
            role = f"partial_checkpoint[{index}]"
            if role not in by_role:
                raise TrainingProtocolError(
                    f"partial checkpoint is absent from model ancestry: {role}")
            roles.append(role)
            partial_roles.append(role)

    payload: dict[str, object] = {
        "schema_version": LOAD_RECIPE_SCHEMA_VERSION,
        "kind": "skyanchor_model_load_recipe",
        "loader": (
            "skyanchor.train.train.direct_full"
            if loader_mode == "direct_full"
            else "skyanchor.model.builder.build_model"),
        "loader_mode": loader_mode,
        "mode": "composite_overlay" if composite else "full_pretrained",
        "model_type": model_type,
        "configured_values": {
            "model_name_or_path": model_name_or_path,
            "base_model_path": configured_base,
            "sam2_checkpoint": configured_sam2,
        },
        "source_roles": roles,
        "partial_source_roles": partial_roles,
        "sam2_source_role": sam2_role,
        "sources": [by_role[role] for role in roles],
    }
    return {**payload, "recipe_sha256": _recipe_digest(payload)}


def validate_load_recipe(recipe: Mapping[str, object]) -> dict[str, object]:
    required = {
        "schema_version", "kind", "loader", "loader_mode", "mode", "model_type",
        "configured_values", "source_roles", "partial_source_roles",
        "sam2_source_role", "sources", "recipe_sha256",
    }
    if (not isinstance(recipe, Mapping) or set(recipe) != required
            or recipe.get("schema_version") != LOAD_RECIPE_SCHEMA_VERSION
            or recipe.get("kind") != "skyanchor_model_load_recipe"
            or recipe.get("loader") not in {
                "skyanchor.model.builder.build_model",
                "skyanchor.train.train.direct_full"}
            or recipe.get("loader_mode") not in {
                "builder_composite", "builder_full", "direct_full"}
            or recipe.get("mode") not in {"composite_overlay", "full_pretrained"}
            or not isinstance(recipe.get("model_type"), str)
            or not recipe.get("model_type", "").strip()
            or not isinstance(recipe.get("recipe_sha256"), str)):
        raise TrainingProtocolError("unsupported or incomplete model load recipe")
    configured = recipe["configured_values"]
    roles = recipe["source_roles"]
    partial_roles = recipe["partial_source_roles"]
    sources = recipe["sources"]
    sam2_source_role = recipe["sam2_source_role"]
    if (not isinstance(configured, Mapping)
            or set(configured) != {
                "model_name_or_path", "base_model_path", "sam2_checkpoint"}
            or not isinstance(configured.get("model_name_or_path"), str)
            or not configured["model_name_or_path"]
            or any(value is not None and (
                not isinstance(value, str) or not value.strip())
                for value in (
                    configured["base_model_path"], configured["sam2_checkpoint"]))
            or not isinstance(roles, list) or not roles
            or any(not isinstance(role, str) or not role for role in roles)
            or len(set(roles)) != len(roles)
            or roles[0] != "model_name_or_path"
            or not isinstance(partial_roles, list)
            or any(not isinstance(role, str) or not role
                   for role in partial_roles)
            or any(role not in roles for role in partial_roles)
            or (sam2_source_role is not None
                and (not isinstance(sam2_source_role, str)
                     or sam2_source_role not in roles))
            or not isinstance(sources, list) or len(sources) != len(roles)):
        raise TrainingProtocolError("model load recipe structure is invalid")
    source_roles = []
    for source in sources:
        if (not isinstance(source, Mapping)
                or not isinstance(source.get("role"), str)):
            raise TrainingProtocolError("model load recipe source is invalid")
        source_roles.append(source["role"])
    if source_roles != roles:
        raise TrainingProtocolError("model load recipe source order/roles differ")
    if recipe["mode"] == "composite_overlay" and "config.base_model_path" not in roles:
        raise TrainingProtocolError("composite load recipe omits its base model")
    expected_mode = (
        "composite_overlay"
        if recipe["loader_mode"] == "builder_composite" else "full_pretrained")
    expected_loader = (
        "skyanchor.train.train.direct_full"
        if recipe["loader_mode"] == "direct_full"
        else "skyanchor.model.builder.build_model")
    if recipe["mode"] != expected_mode or recipe["loader"] != expected_loader:
        raise TrainingProtocolError("model load recipe loader semantics are inconsistent")
    loader_mode = recipe["loader_mode"]
    configured_sam2 = configured["sam2_checkpoint"]
    has_sam2 = isinstance(configured_sam2, str) and bool(configured_sam2.strip())
    expected_partials = [
        f"partial_checkpoint[{index}]" for index in range(len(partial_roles))]
    if partial_roles != expected_partials:
        raise TrainingProtocolError(
            "model load recipe partial roles must be contiguous and ordered")
    if loader_mode == "builder_composite":
        if (not isinstance(configured["base_model_path"], str)
                or not configured["base_model_path"].strip()
                or partial_roles):
            raise TrainingProtocolError(
                "builder_composite recipe requires a base and no CLI partial sources")
        expected_roles = ["model_name_or_path", "config.base_model_path"]
        expected_sam2_role = None
        if has_sam2:
            expected_roles.append("config.sam2_checkpoint")
            expected_sam2_role = "config.sam2_checkpoint"
    elif loader_mode == "builder_full":
        if partial_roles:
            raise TrainingProtocolError(
                "builder_full recipe cannot contain CLI partial sources")
        expected_roles = ["model_name_or_path"]
        expected_sam2_role = None
    else:
        if configured["base_model_path"] != configured["model_name_or_path"]:
            raise TrainingProtocolError(
                "direct_full base_model_path must equal model_name_or_path")
        expected_roles = ["model_name_or_path"]
        expected_sam2_role = None
        if has_sam2:
            expected_roles.append("sam2_checkpoint")
            expected_sam2_role = "sam2_checkpoint"
        expected_roles.extend(partial_roles)
    if roles != expected_roles or sam2_source_role != expected_sam2_role:
        raise TrainingProtocolError(
            "model load recipe source roles do not match loader semantics")
    payload = {key: recipe[key] for key in required - {"recipe_sha256"}}
    if recipe["recipe_sha256"] != _recipe_digest(payload):
        raise TrainingProtocolError("model load recipe digest mismatch")
    return dict(recipe)


def verify_load_recipe_sources(
        recipe: Mapping[str, object], *,
        effective_config: Mapping[str, object] | None = None) -> dict[str, str]:
    """Re-fingerprint every source and optionally compare the merge-time config."""

    validated = validate_load_recipe(recipe)
    if effective_config is not None:
        configured = validated["configured_values"]
        for key in ("base_model_path", "sam2_checkpoint"):
            if effective_config.get(key) != configured[key]:
                raise TrainingProtocolError(
                    f"merge-time config.{key} differs from the training load recipe")
    resolved: dict[str, str] = {}
    for source in validated["sources"]:
        role = str(source["role"])
        path_value = source.get("resolved_path")
        fingerprint = source.get("content_fingerprint")
        if not isinstance(path_value, str) or not isinstance(fingerprint, Mapping):
            raise TrainingProtocolError(
                f"load recipe source {role} is unresolved and cannot be merged")
        path = Path(path_value)
        if not path.exists():
            raise TrainingProtocolError(
                f"load recipe source no longer exists for {role}: {path}")
        try:
            actual = fingerprint_path(str(path))
        except ProtocolError as exc:
            raise TrainingProtocolError(
                f"cannot re-fingerprint load recipe source {role}: {exc}") from exc
        expected = {
            key: fingerprint.get(key)
            for key in ("sha256", "file_count", "size_bytes")
        }
        observed = {key: actual.get(key) for key in expected}
        if (source.get("source_kind") != actual.get("kind")
                or observed != expected):
            raise TrainingProtocolError(
                f"load recipe source bytes changed for {role}: {path}")
        resolved[role] = str(path.resolve())
    return resolved


def _validate_recipe_against_protocol(
        recipe: Mapping[str, object], protocol: Mapping[str, object]) -> None:
    """Prevent a manifest recipe from omitting/substituting training ancestry."""

    validated = validate_load_recipe(recipe)
    ancestry = protocol.get("model_ancestry")
    sources = ancestry.get("sources") if isinstance(ancestry, Mapping) else None
    if not isinstance(sources, list):
        raise TrainingProtocolError("training protocol model ancestry has no sources")
    if validated["sources"] != sources:
        raise TrainingProtocolError(
            "checkpoint load recipe sources differ from training protocol ancestry")


def _parse_datasets(expression: str) -> list[dict[str, object]]:
    if not isinstance(expression, str) or not expression.strip():
        raise TrainingProtocolError("--datasets must be a non-empty expression")
    components = []
    for raw in expression.split(","):
        item = raw.strip()
        if not item:
            raise TrainingProtocolError(f"invalid empty dataset in {expression!r}")
        parts = item.split(":")
        if len(parts) > 2 or not parts[0].strip():
            raise TrainingProtocolError(f"invalid dataset component: {item!r}")
        name = parts[0].strip()
        repeat = 1.0 if len(parts) == 1 else float(parts[1])
        if not math.isfinite(repeat) or repeat <= 0:
            raise TrainingProtocolError(
                f"dataset repeat must be finite and positive: {item!r}")
        components.append({"name": name, "repeat": repeat})
    return components


def build_training_protocol(*, datasets: str, sample_frames: str,
                            sample_type: str, sample_for_llm_only: bool,
                            dronevideo_oracle_positive_frames: bool,
                            allow_gt_positive_temporal_training: bool,
                            allow_answer_conditioned_training: bool,
                            allow_gt_derived_prompt_training: bool,
                            model_ancestry: Mapping[str, object],
                            base_model: str,
                            merge_adapter: bool) -> dict[str, object]:
    """Build and validate the protocol fields that can hide temporal oracles."""

    for name, value in {
            "sample_for_llm_only": sample_for_llm_only,
            "dronevideo_oracle_positive_frames": dronevideo_oracle_positive_frames,
            "allow_gt_positive_temporal_training": allow_gt_positive_temporal_training,
            "allow_answer_conditioned_training": allow_answer_conditioned_training,
            "allow_gt_derived_prompt_training": allow_gt_derived_prompt_training,
            "merge_adapter": merge_adapter,
    }.items():
        if not isinstance(value, bool):
            raise TrainingProtocolError(f"{name} must be an explicit boolean")

    components = _parse_datasets(datasets)
    names = [str(component["name"]) for component in components]
    if dronevideo_oracle_positive_frames and "dronevideo" not in names:
        raise TrainingProtocolError(
            "--dronevideo_oracle_positive_frames requires dronevideo in --datasets")

    conditioning = []
    if dronevideo_oracle_positive_frames:
        conditioning.append({
            "dataset": "dronevideo",
            "method": "gt_positive_timestamp_candidate_pool_and_untimestamped_level1",
            "category": "GT_POSITIVE_TEMPORAL_CONDITIONING",
        })
    gated = sorted(set(names).intersection(_GT_CONDITIONED_DATASETS))
    if gated and not allow_gt_positive_temporal_training:
        raise TrainingProtocolError(
            "training dataset(s) use GT-positive temporal conditioning: "
            f"{', '.join(gated)}. Pass --allow_gt_positive_temporal_training True "
            "only for a clearly labelled ablation; the choice is persisted in checkpoints.")
    conditioning.extend({
        "dataset": name,
        "method": _GT_CONDITIONED_DATASETS[name],
        "category": "GT_POSITIVE_TEMPORAL_CONDITIONING",
    } for name in gated)
    answer_gated = sorted(set(names).intersection(_ANSWER_CONDITIONED_DATASETS))
    if answer_gated and not allow_answer_conditioned_training:
        raise TrainingProtocolError(
            "training dataset(s) append the ground-truth answer to the model input: "
            f"{', '.join(answer_gated)}. Pass --allow_answer_conditioned_training True "
            "only for a labelled localization-with-answer oracle ablation.")
    conditioning.extend({
        "dataset": name,
        "method": _ANSWER_CONDITIONED_DATASETS[name],
        "category": "ANSWER_CONDITIONED_LOCALIZATION",
    } for name in answer_gated)
    prompt_gated = sorted(set(names).intersection(_GT_DERIVED_PROMPT_DATASETS))
    if prompt_gated and not allow_gt_derived_prompt_training:
        raise TrainingProtocolError(
            "training dataset(s) derive an input region/point/box prompt from the "
            f"ground-truth mask: {', '.join(prompt_gated)}. Pass "
            "--allow_gt_derived_prompt_training True only for a labelled "
            "oracle-prompt/component experiment.")
    conditioning.extend({
        "dataset": name,
        "method": _GT_DERIVED_PROMPT_DATASETS[name],
        "category": "GT_DERIVED_SPATIAL_PROMPT",
    } for name in prompt_gated)

    if not isinstance(model_ancestry, Mapping) or not isinstance(
            model_ancestry.get("reportable"), bool):
        raise TrainingProtocolError("model_ancestry must be a validated ancestry record")
    if not isinstance(base_model, str) or not base_model.strip():
        raise TrainingProtocolError("--base_model must be a non-empty model family")
    # The public code can bind declarations and local bytes, but it cannot
    # authenticate that caller-supplied annotations are the publisher's clean
    # train split. Never turn a self-authored sidecar into a no-leakage claim.
    restrictions = ["TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED"]
    if not model_ancestry["reportable"]:
        restrictions.append("UNVERIFIED_OR_INHERITED_MODEL_ANCESTRY")
    restrictions.extend(sorted({
        str(item.get("category", "GT_POSITIVE_TEMPORAL_CONDITIONING"))
        for item in conditioning
    }))
    reportable = not restrictions
    reporting_class = "NOT_REPORTABLE__" + "__".join(restrictions)

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "skyanchor_training_protocol",
        "datasets_expression": datasets,
        "datasets": components,
        "sampling": {
            "sample_frames": str(sample_frames),
            "sample_type": str(sample_type),
            "sample_for_llm_only": sample_for_llm_only,
        },
        "dronevideo_oracle_positive_frames": dronevideo_oracle_positive_frames,
        "allow_gt_positive_temporal_training": allow_gt_positive_temporal_training,
        "allow_answer_conditioned_training": allow_answer_conditioned_training,
        "allow_gt_derived_prompt_training": allow_gt_derived_prompt_training,
        "temporal_conditioning": conditioning,
        "model_loading": {
            "base_model": base_model.strip(),
            "merge_adapter": merge_adapter,
        },
        "model_ancestry": dict(model_ancestry),
        "training_data_provenance": {
            "scope": "CALLER_DECLARED_DATASET_MIX_AND_SAMPLING_ONLY",
            "annotation_and_media_content_bound": False,
            "publisher_split_authenticated": False,
            "limitation": (
                "This audit does not prove that local training assets match a publisher's "
                "canonical train split or exclude renamed/modified benchmark test content."),
        },
        "reportable": reportable,
        "reporting_restrictions": restrictions,
        "reporting_class": reporting_class,
    }


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _identity(record: Mapping[str, object]) -> dict[str, object]:
    required = {
        "schema_version", "kind", "datasets_expression", "datasets", "sampling",
        "dronevideo_oracle_positive_frames", "allow_gt_positive_temporal_training",
        "allow_answer_conditioned_training",
        "allow_gt_derived_prompt_training",
        "temporal_conditioning", "model_loading", "model_ancestry",
        "training_data_provenance",
        "reportable", "reporting_restrictions", "reporting_class",
    }
    if (record.get("schema_version") != SCHEMA_VERSION
            or record.get("kind") != "skyanchor_training_protocol"
            or not required.issubset(record)):
        raise TrainingProtocolError("unsupported or incomplete training protocol audit")
    for key in (
            "dronevideo_oracle_positive_frames",
            "allow_gt_positive_temporal_training",
            "allow_answer_conditioned_training",
            "allow_gt_derived_prompt_training", "reportable"):
        if not isinstance(record[key], bool):
            raise TrainingProtocolError(f"training protocol {key} must be boolean")
    datasets = record["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise TrainingProtocolError("training protocol datasets must be non-empty")
    names = []
    for component in datasets:
        if (not isinstance(component, Mapping)
                or not isinstance(component.get("name"), str)
                or not component["name"].strip()
                or isinstance(component.get("repeat"), bool)
                or not isinstance(component.get("repeat"), (int, float))
                or not math.isfinite(component["repeat"])
                or component["repeat"] <= 0):
            raise TrainingProtocolError(
                "training protocol contains an invalid dataset component")
        names.append(component["name"])
    conditioning = record["temporal_conditioning"]
    if not isinstance(conditioning, list):
        raise TrainingProtocolError("training protocol conditioning must be a list")
    actual_conditioning = []
    for item in conditioning:
        if (not isinstance(item, Mapping)
                or not all(isinstance(item.get(key), str) and item[key]
                           for key in ("dataset", "method", "category"))):
            raise TrainingProtocolError("training protocol conditioning entry is invalid")
        actual_conditioning.append(
            (item["dataset"], item["method"], item["category"]))
    expected_conditioning = []
    if record["dronevideo_oracle_positive_frames"]:
        if "dronevideo" not in names:
            raise TrainingProtocolError("DroneVideo oracle flag has no DroneVideo dataset")
        expected_conditioning.append((
            "dronevideo",
            "gt_positive_timestamp_candidate_pool_and_untimestamped_level1",
            "GT_POSITIVE_TEMPORAL_CONDITIONING"))
    temporal = sorted(set(names).intersection(_GT_CONDITIONED_DATASETS))
    answers = sorted(set(names).intersection(_ANSWER_CONDITIONED_DATASETS))
    prompts = sorted(set(names).intersection(_GT_DERIVED_PROMPT_DATASETS))
    if temporal and not record["allow_gt_positive_temporal_training"]:
        raise TrainingProtocolError("training audit omits temporal-conditioning opt-in")
    if answers and not record["allow_answer_conditioned_training"]:
        raise TrainingProtocolError("training audit omits answer-conditioning opt-in")
    if prompts and not record["allow_gt_derived_prompt_training"]:
        raise TrainingProtocolError("training audit omits GT-derived-prompt opt-in")
    expected_conditioning.extend(
        (name, _GT_CONDITIONED_DATASETS[name], "GT_POSITIVE_TEMPORAL_CONDITIONING")
        for name in temporal)
    expected_conditioning.extend(
        (name, _ANSWER_CONDITIONED_DATASETS[name], "ANSWER_CONDITIONED_LOCALIZATION")
        for name in answers)
    expected_conditioning.extend(
        (name, _GT_DERIVED_PROMPT_DATASETS[name], "GT_DERIVED_SPATIAL_PROMPT")
        for name in prompts)
    if sorted(actual_conditioning) != sorted(expected_conditioning):
        raise TrainingProtocolError(
            "training audit conditioning does not match its declared dataset mix")
    ancestry = record["model_ancestry"]
    data_provenance = record["training_data_provenance"]
    restrictions = record["reporting_restrictions"]
    if (not isinstance(ancestry, Mapping)
            or not isinstance(ancestry.get("reportable"), bool)
            or not isinstance(data_provenance, Mapping)
            or data_provenance.get("annotation_and_media_content_bound") is not False
            or data_provenance.get("publisher_split_authenticated") is not False
            or not isinstance(restrictions, list)
            or any(not isinstance(item, str) or not item for item in restrictions)):
        raise TrainingProtocolError("training protocol provenance/restrictions are invalid")
    expected_restrictions = [
        "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED"]
    if not ancestry["reportable"]:
        expected_restrictions.append("UNVERIFIED_OR_INHERITED_MODEL_ANCESTRY")
    expected_restrictions.extend(sorted({item[2] for item in expected_conditioning}))
    if restrictions != expected_restrictions or record["reportable"] is not False:
        raise TrainingProtocolError(
            "unsigned training protocol cannot claim reportability or omit restrictions")
    if record["reporting_class"] != "NOT_REPORTABLE__" + "__".join(restrictions):
        raise TrainingProtocolError(
            "training reporting class does not preserve every restriction")
    return {key: record[key] for key in sorted(required)}


def _load(path: Path) -> dict[str, object]:
    value = _read_json_object(path, description="training protocol audit")
    _identity(value)
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_assets(checkpoint: Path) -> list[dict[str, object]]:
    try:
        root = checkpoint.expanduser().resolve(strict=True)
    except OSError as exc:
        raise TrainingProtocolError(
            f"cannot resolve checkpoint directory {checkpoint}: {exc}") from exc
    if not root.is_dir():
        raise TrainingProtocolError(f"checkpoint is not a directory: {root}")
    assets = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        if relative == CHECKPOINT_MANIFEST_FILE:
            continue
        if path.is_symlink():
            raise TrainingProtocolError(
                f"checkpoint manifests refuse symlink assets: {path}")
        if path.is_file():
            assets.append({
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            })
    names = {str(asset["path"]) for asset in assets}
    if TRAINING_PROTOCOL_FILE not in names:
        raise TrainingProtocolError(
            f"checkpoint is missing {TRAINING_PROTOCOL_FILE}: {root}")
    if "trainer_state.json" not in names:
        raise TrainingProtocolError(f"checkpoint is missing trainer_state.json: {root}")
    return assets


def _model_assets(model_dir: Path) -> list[dict[str, object]]:
    try:
        root = model_dir.expanduser().resolve(strict=True)
    except OSError as exc:
        raise TrainingProtocolError(
            f"cannot resolve model directory {model_dir}: {exc}") from exc
    if not root.is_dir():
        raise TrainingProtocolError(f"model source is not a directory: {root}")
    assets = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        if relative == MODEL_MANIFEST_FILE:
            continue
        if path.is_symlink():
            raise TrainingProtocolError(f"model manifests refuse symlink assets: {path}")
        if path.is_file():
            assets.append({
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            })
    names = {str(asset["path"]) for asset in assets}
    if TRAINING_PROTOCOL_FILE not in names:
        raise TrainingProtocolError(
            f"derived SkyAnchor model is missing {TRAINING_PROTOCOL_FILE}: {root}")
    return assets


def validate_model_manifest(model_dir: str | os.PathLike[str]) -> dict[str, object]:
    root = Path(model_dir).expanduser().resolve()
    path = root / MODEL_MANIFEST_FILE
    if not path.is_file():
        raise TrainingProtocolError(
            f"derived model has no immutable {MODEL_MANIFEST_FILE}: {root}")
    record = _read_json_object(path, description="derived model manifest")
    required = {
        "schema_version", "kind", "derivation", "source_checkpoint", "merge",
        "final_state_contract", "assets", "assets_sha256", "signed",
        "authenticity_scope",
    }
    if (set(record) != required
            or record.get("schema_version") != MODEL_MANIFEST_SCHEMA_VERSION
            or record.get("kind") != "skyanchor_derived_model"
            or record.get("derivation") != "LORA_AND_NON_LORA_CHECKPOINT_MERGE"
            or not isinstance(record.get("assets"), list)
            or not isinstance(record.get("assets_sha256"), str)
            or record.get("signed") is not False
            or not isinstance(record.get("authenticity_scope"), str)):
        raise TrainingProtocolError(f"unsupported derived model manifest: {path}")
    assets = _model_assets(root)
    expected_sha = hashlib.sha256(
        _canonical_json(assets).encode("utf-8")).hexdigest()
    if record["assets"] != assets or record["assets_sha256"] != expected_sha:
        raise TrainingProtocolError(
            f"derived model assets differ from immutable manifest: {root}")
    try:
        actual_contract = inspect_parameter_contract(root, artifact_kind="derived_model")
        final_contract = validate_parameter_contract(
            record["final_state_contract"], artifact_kind="derived_model")
    except CheckpointContractError as exc:
        raise TrainingProtocolError(
            f"invalid derived model parameter contract: {exc}") from exc
    if final_contract != actual_contract:
        raise TrainingProtocolError(
            f"derived model tensor metadata differs from manifest: {root}")
    source = record["source_checkpoint"]
    merge = record["merge"]
    source_keys = {
        "path", "manifest_sha256", "assets_sha256",
        "parameter_contract_sha256", "load_recipe_sha256"}
    merge_keys = {
        "runtime", "runtime_sha256", "load_recipe", "load_recipe_sha256"}
    if (not isinstance(source, Mapping) or set(source) != source_keys
            or any(not isinstance(source.get(key), str) or not source[key]
                   for key in source_keys)
            or not isinstance(merge, Mapping) or set(merge) != merge_keys
            or not isinstance(merge.get("runtime"), Mapping)
            or not merge["runtime"]
            or not isinstance(merge.get("runtime_sha256"), str)
            or merge["runtime_sha256"] != canonical_sha256(dict(merge["runtime"]))):
        raise TrainingProtocolError("derived model source/merge record is invalid")
    recipe = validate_load_recipe(merge["load_recipe"])
    if (merge["load_recipe_sha256"] != recipe["recipe_sha256"]
            or source["load_recipe_sha256"] != recipe["recipe_sha256"]):
        raise TrainingProtocolError("derived model load recipe linkage is invalid")
    return record


def write_model_manifest(model_dir: str | os.PathLike[str], *,
                         source_checkpoint: str | os.PathLike[str],
                         load_recipe: Mapping[str, object],
                         merge_runtime: Mapping[str, object],
                         expected_final_state: Mapping[str, object],
                         ) -> dict[str, object]:
    root = Path(model_dir).expanduser().resolve()
    source = Path(source_checkpoint).expanduser().resolve()
    source_manifest = validate_checkpoint_manifest(source)
    model_protocol = _load(root / TRAINING_PROTOCOL_FILE)
    source_protocol = _load(source / TRAINING_PROTOCOL_FILE)
    if _identity(model_protocol) != _identity(source_protocol):
        raise TrainingProtocolError(
            "derived model training protocol does not exactly inherit its source checkpoint")
    recipe = validate_load_recipe(load_recipe)
    if recipe != source_manifest["load_recipe"]:
        raise TrainingProtocolError(
            "merge load recipe differs from its source checkpoint manifest")
    if not isinstance(merge_runtime, Mapping) or not merge_runtime:
        raise TrainingProtocolError("merge runtime fingerprint must be a non-empty object")
    runtime = dict(merge_runtime)
    try:
        final_contract = inspect_parameter_contract(root, artifact_kind="derived_model")
        validate_expected_components(final_contract, expected={
            "adapter": None,
            "partial": None,
            "full": expected_final_state,
        }, compare_values=True)
    except CheckpointContractError as exc:
        raise TrainingProtocolError(
            f"merged model differs from its live final state: {exc}") from exc
    assets = _model_assets(root)
    record: dict[str, object] = {
        "schema_version": MODEL_MANIFEST_SCHEMA_VERSION,
        "kind": "skyanchor_derived_model",
        "derivation": "LORA_AND_NON_LORA_CHECKPOINT_MERGE",
        "source_checkpoint": {
            "path": str(source),
            "manifest_sha256": _sha256_file(source / CHECKPOINT_MANIFEST_FILE),
            "assets_sha256": source_manifest["assets_sha256"],
            "parameter_contract_sha256": source_manifest[
                "parameter_contract"]["contract_sha256"],
            "load_recipe_sha256": recipe["recipe_sha256"],
        },
        "merge": {
            "runtime": runtime,
            "runtime_sha256": canonical_sha256(runtime),
            "load_recipe": recipe,
            "load_recipe_sha256": recipe["recipe_sha256"],
        },
        "final_state_contract": final_contract,
        "assets": assets,
        "assets_sha256": hashlib.sha256(
            _canonical_json(assets).encode("utf-8")).hexdigest(),
        "signed": False,
        "authenticity_scope": (
            "content-bound derivation record, not a publisher signature or proof of "
            "the source checkpoint's training history"),
    }
    destination = root / MODEL_MANIFEST_FILE
    if destination.exists():
        existing = validate_model_manifest(root)
        if existing != record:
            raise TrainingProtocolError(
                f"refusing to replace a different model manifest: {destination}")
        return existing
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            existing = validate_model_manifest(root)
            if existing != record:
                raise TrainingProtocolError(
                    f"concurrent model manifest differs: {destination}")
            return existing
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return record


def validate_checkpoint_manifest(
        checkpoint: str | os.PathLike[str]) -> dict[str, object]:
    """Verify the complete checkpoint tree against its immutable sidecar."""

    root = Path(checkpoint).expanduser().resolve()
    manifest_path = root / CHECKPOINT_MANIFEST_FILE
    if not manifest_path.is_file():
        raise TrainingProtocolError(
            f"refusing checkpoint without {CHECKPOINT_MANIFEST_FILE}: {root}")
    manifest = _read_json_object(
        manifest_path, description="checkpoint manifest")
    required = {
        "schema_version", "kind", "parameter_contract", "load_recipe",
        "load_recipe_sha256", "assets", "assets_sha256", "signed",
        "authenticity_scope",
    }
    if "resumed_from" in manifest:
        required.add("resumed_from")
    if (set(manifest) != required
            or manifest.get("schema_version") != CHECKPOINT_MANIFEST_SCHEMA_VERSION
            or manifest.get("kind") != "skyanchor_exact_checkpoint"
            or not isinstance(manifest.get("assets"), list)
            or not isinstance(manifest.get("assets_sha256"), str)
            or manifest.get("signed") is not False
            or not isinstance(manifest.get("authenticity_scope"), str)):
        raise TrainingProtocolError(f"unsupported checkpoint manifest: {manifest_path}")
    assets = _checkpoint_assets(root)
    if manifest["assets"] != assets or manifest["assets_sha256"] != hashlib.sha256(
            _canonical_json(assets).encode("utf-8")).hexdigest():
        raise TrainingProtocolError(
            f"checkpoint assets differ from immutable manifest: {root}")
    try:
        contracted = validate_parameter_contract(
            manifest["parameter_contract"], artifact_kind="checkpoint")
        actual = inspect_parameter_contract(root, artifact_kind="checkpoint")
    except CheckpointContractError as exc:
        raise TrainingProtocolError(f"invalid checkpoint parameter contract: {exc}") from exc
    if contracted != actual:
        raise TrainingProtocolError(
            f"checkpoint tensor metadata differs from immutable manifest: {root}")
    recipe = validate_load_recipe(manifest["load_recipe"])
    if manifest.get("load_recipe_sha256") != recipe["recipe_sha256"]:
        raise TrainingProtocolError("checkpoint load recipe linkage is invalid")
    _validate_recipe_against_protocol(recipe, _load(root / TRAINING_PROTOCOL_FILE))
    if "resumed_from" in manifest:
        resumed = manifest["resumed_from"]
        resumed_keys = {
            "path", "manifest_sha256", "assets_sha256",
            "parameter_contract_sha256", "load_recipe_sha256"}
        if (not isinstance(resumed, Mapping) or set(resumed) != resumed_keys
                or any(not isinstance(resumed.get(key), str) or not resumed[key]
                       for key in resumed_keys)):
            raise TrainingProtocolError("checkpoint resume linkage is invalid")
    return manifest


def write_checkpoint_manifest(
        checkpoint: str | os.PathLike[str], *,
        expected_components: Mapping[str, Mapping[str, object] | None],
        load_recipe: Mapping[str, object],
        parent_checkpoint: str | os.PathLike[str] | None = None) -> dict[str, object]:
    """Create a content-bound manifest after a trainer checkpoint is complete."""

    root = Path(checkpoint).expanduser().resolve()
    recipe = validate_load_recipe(load_recipe)
    _validate_recipe_against_protocol(recipe, _load(root / TRAINING_PROTOCOL_FILE))
    try:
        parameter_contract = inspect_parameter_contract(root, artifact_kind="checkpoint")
        validate_expected_components(
            parameter_contract, expected=expected_components,
            compare_values=True)
    except CheckpointContractError as exc:
        raise TrainingProtocolError(
            f"checkpoint weights differ from live model contract: {exc}") from exc
    assets = _checkpoint_assets(root)
    record: dict[str, object] = {
        "schema_version": CHECKPOINT_MANIFEST_SCHEMA_VERSION,
        "kind": "skyanchor_exact_checkpoint",
        "parameter_contract": parameter_contract,
        "load_recipe": recipe,
        "load_recipe_sha256": recipe["recipe_sha256"],
        "assets": assets,
        "assets_sha256": hashlib.sha256(
            _canonical_json(assets).encode("utf-8")).hexdigest(),
        "signed": False,
        "authenticity_scope": (
            "content-bound integrity record, not a publisher signature or proof of "
            "the checkpoint's training history"),
    }
    if parent_checkpoint is not None:
        parent = Path(parent_checkpoint).expanduser().resolve()
        parent_manifest = validate_checkpoint_manifest(parent)
        child_protocol = _load(root / TRAINING_PROTOCOL_FILE)
        parent_protocol = _load(parent / TRAINING_PROTOCOL_FILE)
        if _identity(child_protocol) != _identity(parent_protocol):
            raise TrainingProtocolError(
                "resumed checkpoint training protocol differs from its parent checkpoint")
        if parent_manifest["load_recipe"] != recipe:
            raise TrainingProtocolError(
                "resumed checkpoint load recipe differs from its parent checkpoint")
        parent_path = parent / CHECKPOINT_MANIFEST_FILE
        record["resumed_from"] = {
            "path": str(parent),
            "manifest_sha256": _sha256_file(parent_path),
            "assets_sha256": parent_manifest["assets_sha256"],
            "parameter_contract_sha256": parent_manifest[
                "parameter_contract"]["contract_sha256"],
            "load_recipe_sha256": parent_manifest["load_recipe_sha256"],
        }

    destination = root / CHECKPOINT_MANIFEST_FILE
    if destination.exists():
        existing = validate_checkpoint_manifest(root)
        expected = dict(record)
        if existing != expected:
            raise TrainingProtocolError(
                f"refusing to replace a different checkpoint manifest: {destination}")
        return existing
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            existing = validate_checkpoint_manifest(root)
            if existing != record:
                raise TrainingProtocolError(
                    f"concurrent checkpoint manifest differs: {destination}")
            return existing
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return record


def write_training_protocol(path: str | os.PathLike[str], record: Mapping[str, object], *,
                            resume_from_checkpoint: str | os.PathLike[str] | None = None,
                            write: bool = True) -> dict[str, object]:
    """Validate resume ancestry and atomically install an immutable audit."""

    current = dict(record)
    current_identity = _identity(current)
    if resume_from_checkpoint is not None:
        checkpoint = Path(resume_from_checkpoint).expanduser().resolve()
        checkpoint_manifest = validate_checkpoint_manifest(checkpoint)
        candidates = (
            checkpoint / TRAINING_PROTOCOL_FILE,
            checkpoint.parent / TRAINING_PROTOCOL_FILE,
        )
        found = [candidate for candidate in candidates if candidate.is_file()]
        if not found:
            raise TrainingProtocolError(
                "refusing checkpoint continuation without a prior training protocol audit: "
                f"{checkpoint}")
        for candidate in found:
            if _identity(_load(candidate)) != current_identity:
                raise TrainingProtocolError(
                    "resume checkpoint has a different or unverifiable training protocol: "
                    f"{candidate}")
        current["resumed_from"] = {
            "checkpoint": str(checkpoint),
            "audit_path": str(found[0].resolve()),
            "audit_sha256": _sha256_file(found[0]),
            "checkpoint_manifest_sha256": _sha256_file(
                checkpoint / CHECKPOINT_MANIFEST_FILE),
            "checkpoint_assets_sha256": checkpoint_manifest["assets_sha256"],
        }

    destination = Path(path)
    if destination.exists():
        existing = _load(destination)
        if _identity(existing) != current_identity:
            raise TrainingProtocolError(
                f"refusing to overwrite a different training protocol audit: {destination}")
        return existing
    if not write:
        return current

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(current, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            existing = _load(destination)
            if _identity(existing) != current_identity:
                raise TrainingProtocolError(
                    f"concurrent training protocol audit differs: {destination}")
            return existing
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return current
