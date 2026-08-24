import copy
import hashlib
import json
from pathlib import Path

import pytest
np = pytest.importorskip("numpy")
save_file = pytest.importorskip("safetensors.numpy").save_file

from skyanchor.checkpoint_contract import inspect_parameter_contract
from skyanchor.eval import dronevideo_protocol as protocol_module
from skyanchor.eval.dronevideo_protocol import (
    ProtocolError,
    effective_model_provenance,
    fingerprint_path,
)
from skyanchor.training_protocol import (build_model_ancestry,
                                          build_load_recipe,
                                          build_training_protocol)


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _write_weight(path, value=1.0, *, key="model.weight"):
    save_file({key: np.asarray([value], dtype=np.float32)}, str(path))


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _ensure_checkpoint_protocol_sources(model):
    protocol_path = model / "training_protocol.json"
    if not protocol_path.is_file():
        return
    record = json.loads(protocol_path.read_text(encoding="utf-8"))
    ancestry = record.get("model_ancestry")
    if (record.get("reportable") is not False
            or not isinstance(ancestry, dict)
            or ancestry.get("sources") != []):
        return
    expected_without_ancestry = {
        "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED",
        *{item["category"] for item in record["temporal_conditioning"]},
    }
    if not set(record["reporting_restrictions"]).issubset(
            expected_without_ancestry):
        return
    foundation = model.parent / f"{model.name}-training-foundation"
    foundation.mkdir(exist_ok=True)
    weight = foundation / "model.safetensors"
    if not weight.is_file():
        _write_weight(weight)
    ancestry["sources"] = [_source_descriptor("model_name_or_path", foundation)]
    ancestry["reportable"] = False
    ancestry["unverified_sources"] = ["model_name_or_path"]
    ancestry["inherited_nonreportable_sources"] = []
    restrictions = [
        "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED",
        "UNVERIFIED_OR_INHERITED_MODEL_ANCESTRY",
        *sorted({item["category"] for item in record["temporal_conditioning"]}),
    ]
    record["reporting_restrictions"] = restrictions
    record["reporting_class"] = "NOT_REPORTABLE__" + "__".join(restrictions)
    _write_json(protocol_path, record)


def _default_load_recipe(model):
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) \
        if config_path.is_file() else {}
    base = config.get("base_model_path")
    sam2 = config.get("sam2_checkpoint")
    protocol_sources = []
    protocol_path = model / "training_protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        ancestry = protocol.get("model_ancestry")
        if isinstance(ancestry, dict) and isinstance(ancestry.get("sources"), list):
            protocol_sources = ancestry["sources"]
    protocol_model_sources = [
        source for source in protocol_sources
        if isinstance(source, dict) and source.get("role") == "model_name_or_path"
    ]
    if isinstance(base, str) and Path(base).exists():
        model_source = _source_descriptor("model_name_or_path", Path(base))
        model_name_or_path = base
    elif len(protocol_model_sources) == 1:
        model_source = protocol_model_sources[0]
        model_name_or_path = str(
            model_source.get("requested") or model_source.get("resolved_path"))
    else:
        model_source = _source_descriptor("model_name_or_path", model)
        model_name_or_path = str(model)
    sources = [model_source]
    roles = ["model_name_or_path"]
    sam2_role = None
    if isinstance(sam2, str) and Path(sam2).is_file():
        sam2_role = "sam2_checkpoint"
        roles.append(sam2_role)
        sources.append(_source_descriptor(sam2_role, Path(sam2)))
    loader_mode = "direct_full" if sam2_role is not None else "builder_full"
    payload = {
        "schema_version": 1,
        "kind": "skyanchor_model_load_recipe",
        "loader": (
            "skyanchor.train.train.direct_full"
            if loader_mode == "direct_full"
            else "skyanchor.model.builder.build_model"
        ),
        "loader_mode": loader_mode,
        "mode": "full_pretrained",
        "model_type": "pixel_qwen2_5_vl",
        "configured_values": {
            "model_name_or_path": model_name_or_path,
            "base_model_path": base,
            "sam2_checkpoint": sam2,
        },
        "source_roles": roles,
        "partial_source_roles": [],
        "sam2_source_role": sam2_role,
        "sources": sources,
    }
    return {**payload, "recipe_sha256": _canonical_sha256(payload)}


def _bind_checkpoint(model, *, load_recipe=None, resumed_from=None):
    (model / "trainer_state.json").write_text("{}", encoding="utf-8")
    _ensure_checkpoint_protocol_sources(model)
    parameter_contract = inspect_parameter_contract(
        model, artifact_kind="checkpoint")
    recipe = load_recipe or _default_load_recipe(model)
    assets = []
    for path in sorted(model.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(model).as_posix()
        if relative == "checkpoint_manifest.json" or not path.is_file():
            continue
        raw = path.read_bytes()
        assets.append({
            "path": relative,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    record = {
        "schema_version": 2,
        "kind": "skyanchor_exact_checkpoint",
        "parameter_contract": parameter_contract,
        "load_recipe": recipe,
        "load_recipe_sha256": recipe["recipe_sha256"],
        "assets": assets,
        "assets_sha256": _canonical_sha256(assets),
        "signed": False,
        "authenticity_scope": "unsigned test fixture",
    }
    if resumed_from is not None:
        record["resumed_from"] = resumed_from
    _write_json(model / "checkpoint_manifest.json", record)


def _bind_derived_model(model, source_checkpoint):
    source_protocol = json.loads(
        (source_checkpoint / "training_protocol.json").read_text(encoding="utf-8"))
    _write_json(model / "training_protocol.json", source_protocol)
    final_state_contract = inspect_parameter_contract(
        model, artifact_kind="derived_model")
    assets = []
    for path in sorted(model.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(model).as_posix()
        if relative == "model_manifest.json" or not path.is_file():
            continue
        raw = path.read_bytes()
        assets.append({
            "path": relative,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    source_manifest = source_checkpoint / "checkpoint_manifest.json"
    source_record = json.loads(source_manifest.read_text(encoding="utf-8"))
    recipe = source_record["load_recipe"]
    runtime = {"implementation": "test merge"}
    _write_json(model / "model_manifest.json", {
        "schema_version": 2,
        "kind": "skyanchor_derived_model",
        "derivation": "LORA_AND_NON_LORA_CHECKPOINT_MERGE",
        "source_checkpoint": {
            "path": str(source_checkpoint),
            "manifest_sha256": fingerprint_path(str(source_manifest))["sha256"],
            "assets_sha256": source_record["assets_sha256"],
            "parameter_contract_sha256": source_record[
                "parameter_contract"]["contract_sha256"],
            "load_recipe_sha256": source_record["load_recipe_sha256"],
        },
        "merge": {
            "runtime": runtime,
            "runtime_sha256": _canonical_sha256(runtime),
            "load_recipe": recipe,
            "load_recipe_sha256": recipe["recipe_sha256"],
        },
        "final_state_contract": final_state_contract,
        "assets": assets,
        "assets_sha256": _canonical_sha256(assets),
        "signed": False,
        "authenticity_scope": "unsigned test fixture",
    })


def _standard_protocol(**extra):
    data_restriction = "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED"
    return {
        "schema_version": 3,
        "kind": "skyanchor_training_protocol",
        "datasets_expression": "dronevideo",
        "datasets": [{"name": "dronevideo", "repeat": 1.0}],
        "sampling": {
            "sample_frames": "8",
            "sample_type": "random",
            "sample_for_llm_only": False,
        },
        "dronevideo_oracle_positive_frames": False,
        "allow_gt_positive_temporal_training": False,
        "allow_answer_conditioned_training": False,
        "allow_gt_derived_prompt_training": False,
        "temporal_conditioning": [],
        "model_loading": {"base_model": "qwen2_5_vl", "merge_adapter": False},
        "model_ancestry": {
            "reportable": True,
            "sources": [],
            "unverified_sources": [],
            "inherited_nonreportable_sources": [],
        },
        "training_data_provenance": {
            "scope": "CALLER_DECLARED_DATASET_MIX_AND_SAMPLING_ONLY",
            "annotation_and_media_content_bound": False,
            "publisher_split_authenticated": False,
        },
        "reportable": False,
        "reporting_restrictions": [data_restriction],
        "reporting_class": "NOT_REPORTABLE__" + data_restriction,
        **extra,
    }


def _source_descriptor(role, path):
    fingerprint = fingerprint_path(str(path))
    return {
        "role": role,
        "requested": str(path),
        "resolved_path": str(path.resolve()),
        "source_kind": fingerprint["kind"],
        "content_fingerprint": {
            key: fingerprint[key]
            for key in ("sha256", "file_count", "size_bytes")
        },
        "project_checkpoint_indicators": [],
        "ancestry_status": "VERIFIED_PROTOCOL_CHAIN",
    }


def _composite_ancestry(base, sam2):
    return {
        "reportable": True,
        "sources": [
            _source_descriptor("model_name_or_path", base),
            _source_descriptor("sam2_checkpoint", sam2),
        ],
        "unverified_sources": [],
        "inherited_nonreportable_sources": [],
    }


def _composite_model(tmp_path, *, training_protocol=True):
    base = tmp_path / "base"
    base.mkdir()
    _write_weight(base / "model.safetensors", 1.0)
    sam2 = tmp_path / "sam2.pt"
    sam2.write_bytes(b"sam-v1")
    model = tmp_path / "checkpoint"
    model.mkdir()
    _write_weight(model / "adapter_model.safetensors", key="adapter.weight")
    _write_json(model / "config.json", {
        "base_model_path": str(base),
        "sam2_checkpoint": str(sam2),
    })
    if training_protocol:
        _write_json(model / "training_protocol.json", _standard_protocol(
            model_ancestry=_composite_ancestry(base, sam2)))
        _bind_checkpoint(model)
    return model, base, sam2


def test_effective_sha_binds_base_and_sam2_content(tmp_path):
    model, base, sam2 = _composite_model(tmp_path)
    direct_sha = fingerprint_path(str(model))["sha256"]
    first = effective_model_provenance(str(model))

    assert first["sha256"] != direct_sha
    assert first["load_plan"]["mode"] == "adapter_or_partial"
    assert first["load_plan"]["base_model"]["fingerprint"]["sha256"] == \
        fingerprint_path(str(base))["sha256"]
    assert first["load_plan"]["sam2_checkpoint"]["fingerprint"]["sha256"] == \
        fingerprint_path(str(sam2))["sha256"]
    assert first["load_plan"]["training_source_crosscheck"]["matched"] is True
    assert first["reportable"] is False
    assert "UNSIGNED_SELF_ATTESTED_MODEL_AND_TRAINING_PROVENANCE" in \
        first["restrictions"]

    _write_weight(base / "model.safetensors", 2.0)
    second = effective_model_provenance(str(model))
    assert second["sha256"] != first["sha256"]
    assert fingerprint_path(str(model))["sha256"] == direct_sha
    assert second["load_plan"]["source_verification"]["valid"] is False
    assert second["load_plan"]["training_source_crosscheck"]["matched"] is False
    assert "EFFECTIVE_BASE_MODEL_TRAINING_ANCESTRY_CONTENT_MISMATCH" in \
        second["restrictions"]

    sam2.write_bytes(b"sam-v2")
    third = effective_model_provenance(str(model))
    assert third["sha256"] != second["sha256"]
    assert "EFFECTIVE_SAM2_CHECKPOINT_TRAINING_ANCESTRY_CONTENT_MISMATCH" in \
        third["restrictions"]


def test_effective_sha_binds_runtime_model_source_and_environment(tmp_path, monkeypatch):
    model, _, _ = _composite_model(tmp_path)
    first = effective_model_provenance(str(model))
    runtime = first["runtime_implementation"]
    source_paths = {asset["path"] for asset in runtime["assets"]}

    assert first["schema_version"] == 2
    assert runtime["kind"] == "skyanchor_runtime_model_implementation"
    assert "skyanchor/model/builder.py" in source_paths
    assert "skyanchor/model/qwen2_5_vl.py" in source_paths
    assert "skyanchor/checkpoint_contract.py" in source_paths
    assert "skyanchor/training_protocol.py" in source_paths
    assert "sam2/sam2_video_predictor.py" in source_paths
    assert any(path.endswith(".yaml") for path in source_paths)
    assert "requirements.txt" in source_paths
    assert runtime["environment"]["distributions"]

    changed_runtime = copy.deepcopy(runtime)
    changed_runtime["sha256"] = "0" * 64
    monkeypatch.setattr(
        protocol_module,
        "_runtime_model_implementation_provenance",
        lambda: changed_runtime,
    )
    second = effective_model_provenance(str(model))
    assert second["sha256"] != first["sha256"]


def test_current_training_writer_source_descriptors_match_composite_load(tmp_path):
    model, base, sam2 = _composite_model(tmp_path)
    ancestry = build_model_ancestry(
        model_name_or_path=str(base),
        partial_checkpoint=None,
        sam2_checkpoint=str(sam2),
        allow_unverified_model_ancestry=True,
    )
    record = build_training_protocol(
        datasets="dronevideo",
        sample_frames="8",
        sample_type="random",
        sample_for_llm_only=False,
        dronevideo_oracle_positive_frames=False,
        allow_gt_positive_temporal_training=False,
        allow_answer_conditioned_training=False,
        allow_gt_derived_prompt_training=False,
        model_ancestry=ancestry,
        base_model="qwen2_5_vl",
        merge_adapter=False,
    )
    _write_json(model / "training_protocol.json", record)
    _bind_checkpoint(model)

    provenance = effective_model_provenance(str(model))
    assert provenance["load_plan"]["training_source_crosscheck"]["matched"] is True
    assert not any(restriction.startswith("EFFECTIVE_BASE_MODEL_")
                   or restriction.startswith("EFFECTIVE_SAM2_CHECKPOINT_")
                   for restriction in provenance["restrictions"])


def test_current_writer_composite_config_descriptors_match_effective_load(tmp_path):
    initial_scope = tmp_path / "initial-scope"
    initial_scope.mkdir()
    initial, base, sam2 = _composite_model(initial_scope)
    model = tmp_path / "checkpoint"
    model.mkdir()
    _write_weight(model / "adapter_model.safetensors", key="current.adapter")
    _write_json(model / "config.json", {
        "base_model_path": str(base),
        "sam2_checkpoint": str(sam2),
    })
    ancestry = build_model_ancestry(
        model_name_or_path=str(initial),
        partial_checkpoint=None,
        sam2_checkpoint=None,
        allow_unverified_model_ancestry=True,
        effective_config={
            "base_model_path": str(base),
            "sam2_checkpoint": str(sam2),
        },
    )
    roles = {source["role"] for source in ancestry["sources"]}
    assert "config.base_model_path" in roles
    assert "config.sam2_checkpoint" in roles
    record = build_training_protocol(
        datasets="dronevideo",
        sample_frames="8",
        sample_type="random",
        sample_for_llm_only=False,
        dronevideo_oracle_positive_frames=False,
        allow_gt_positive_temporal_training=False,
        allow_answer_conditioned_training=False,
        allow_gt_derived_prompt_training=False,
        model_ancestry=ancestry,
        base_model="qwen2_5_vl",
        merge_adapter=False,
    )
    _write_json(model / "training_protocol.json", record)
    recipe = build_load_recipe(
        model_name_or_path=str(initial),
        model_type="pixel_qwen2_5_vl",
        model_ancestry=ancestry,
        effective_config={
            "base_model_path": str(base),
            "sam2_checkpoint": str(sam2),
        },
        partial_checkpoint=None,
        loader_mode="builder_composite",
    )
    _bind_checkpoint(model, load_recipe=recipe)

    provenance = effective_model_provenance(str(model))
    crosscheck = provenance["load_plan"]["training_source_crosscheck"]
    assert crosscheck["matched"] is True
    assert provenance["load_plan"]["loader_mode"] == "builder_composite"
    assert provenance["load_plan"]["training_start_composite"][
        "fingerprint"]["sha256"] == fingerprint_path(str(initial))["sha256"]
    assert not any(restriction.startswith("EFFECTIVE_BASE_MODEL_")
                   or restriction.startswith("EFFECTIVE_SAM2_CHECKPOINT_")
                   for restriction in provenance["restrictions"])


def test_builder_full_recipe_does_not_fingerprint_unloaded_config_sam2(tmp_path):
    model, base, sam2 = _composite_model(tmp_path)
    ancestry = build_model_ancestry(
        model_name_or_path=str(base),
        partial_checkpoint=None,
        sam2_checkpoint=None,
        allow_unverified_model_ancestry=True,
    )
    record = build_training_protocol(
        datasets="dronevideo",
        sample_frames="8",
        sample_type="random",
        sample_for_llm_only=False,
        dronevideo_oracle_positive_frames=False,
        allow_gt_positive_temporal_training=False,
        allow_answer_conditioned_training=False,
        allow_gt_derived_prompt_training=False,
        model_ancestry=ancestry,
        base_model="qwen2_5_vl",
        merge_adapter=False,
    )
    _write_json(model / "training_protocol.json", record)
    recipe = build_load_recipe(
        model_name_or_path=str(base),
        model_type="pixel_qwen2_5_vl",
        model_ancestry=ancestry,
        effective_config={
            "base_model_path": str(base),
            "sam2_checkpoint": str(sam2),
        },
        partial_checkpoint=None,
        loader_mode="builder_full",
    )
    _bind_checkpoint(model, load_recipe=recipe)

    first = effective_model_provenance(str(model))
    assert first["load_plan"]["loader_mode"] == "builder_full"
    assert first["load_plan"]["sam2_checkpoint"] is None
    assert first["load_plan"]["configured_but_not_loaded"][
        "sam2_checkpoint"] == str(sam2)

    sam2.write_bytes(b"not actually dereferenced by builder_full")
    second = effective_model_provenance(str(model))
    assert second["sha256"] == first["sha256"]


@pytest.mark.parametrize(("asset", "mutation", "restriction"), [
    ("base", "missing", "EFFECTIVE_BASE_MODEL_TRAINING_ANCESTRY_DESCRIPTOR_MISSING"),
    ("base", "duplicate", "EFFECTIVE_BASE_MODEL_TRAINING_ANCESTRY_DESCRIPTOR_AMBIGUOUS"),
    ("base", "path", "EFFECTIVE_BASE_MODEL_TRAINING_ANCESTRY_PATH_MISMATCH"),
    ("base", "content", "EFFECTIVE_BASE_MODEL_TRAINING_ANCESTRY_CONTENT_MISMATCH"),
    ("sam2", "missing", "EFFECTIVE_SAM2_CHECKPOINT_TRAINING_ANCESTRY_DESCRIPTOR_MISSING"),
    ("sam2", "duplicate", "EFFECTIVE_SAM2_CHECKPOINT_TRAINING_ANCESTRY_DESCRIPTOR_AMBIGUOUS"),
    ("sam2", "path", "EFFECTIVE_SAM2_CHECKPOINT_TRAINING_ANCESTRY_PATH_MISMATCH"),
    ("sam2", "content", "EFFECTIVE_SAM2_CHECKPOINT_TRAINING_ANCESTRY_CONTENT_MISMATCH"),
])
def test_composite_effective_assets_must_match_unique_training_source_descriptor(
        tmp_path, asset, mutation, restriction):
    model, _, _ = _composite_model(tmp_path)
    protocol_path = model / "training_protocol.json"
    record = json.loads(protocol_path.read_text(encoding="utf-8"))
    sources = record["model_ancestry"]["sources"]
    target_role = "model_name_or_path" if asset == "base" else "sam2_checkpoint"
    index = next(i for i, source in enumerate(sources)
                 if source["role"] == target_role)

    if mutation == "missing":
        sources.pop(index)
    elif mutation == "duplicate":
        sources.append(copy.deepcopy(sources[index]))
    elif mutation == "path":
        sources[index]["resolved_path"] = str((tmp_path / "different-source").resolve())
    else:
        sources[index]["content_fingerprint"]["sha256"] = "0" * 64
    _write_json(protocol_path, record)
    _bind_checkpoint(model)

    provenance = effective_model_provenance(str(model))
    crosscheck = provenance["load_plan"]["training_source_crosscheck"]
    assert crosscheck["matched"] is False
    assert crosscheck["status"] == "MISMATCHED"
    assert restriction in crosscheck["restrictions"]
    assert restriction in provenance["restrictions"]
    assert provenance["reportable"] is False


def test_current_writer_schema_is_accepted_but_never_reportable(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    record = build_training_protocol(
        datasets="dronevideo",
        sample_frames="8",
        sample_type="random",
        sample_for_llm_only=False,
        dronevideo_oracle_positive_frames=False,
        allow_gt_positive_temporal_training=False,
        allow_answer_conditioned_training=False,
        allow_gt_derived_prompt_training=False,
        model_ancestry={
            "reportable": True,
            "sources": [],
            "unverified_sources": [],
            "inherited_nonreportable_sources": [],
        },
        base_model="qwen2_5_vl",
        merge_adapter=False,
    )
    _write_json(model / "training_protocol.json", record)
    _bind_checkpoint(model)
    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED" in \
        provenance["restrictions"]


def test_oracle_training_protocol_forces_nonreportable_and_preserves_reason(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    restriction = "GT_POSITIVE_TEMPORAL_CONDITIONING"
    _write_json(model / "training_protocol.json", _standard_protocol(
        dronevideo_oracle_positive_frames=True,
        temporal_conditioning=[{
            "dataset": "dronevideo",
            "method": "gt_positive_timestamp_candidate_pool_and_untimestamped_level1",
            "category": restriction,
        }],
        reportable=False,
        reporting_restrictions=[
            "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED",
            restriction,
            "PUBLISH_ONLY_AS_ORACLE_ABLATION",
        ],
        reporting_class=(
            "NOT_REPORTABLE__TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED"
            "__GT_POSITIVE_TEMPORAL_CONDITIONING"
            "__PUBLISH_ONLY_AS_ORACLE_ABLATION"),
    ))
    _bind_checkpoint(model)

    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert provenance["reporting_class"] == \
        "ORACLE_OR_GT_CONDITIONED_TRAINING_ANCESTRY"
    assert "PUBLISH_ONLY_AS_ORACLE_ABLATION" in provenance["restrictions"]
    assert "GT_CONDITIONED_TRAINING_ANCESTRY" in provenance["restrictions"]


def test_missing_training_protocol_and_exact_manifest_fails_closed(tmp_path):
    model, _, _ = _composite_model(tmp_path, training_protocol=False)
    with pytest.raises(ProtocolError, match="exactly one.*integrity manifest"):
        effective_model_provenance(str(model))


def test_resume_ancestor_must_remain_content_verifiable(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    ancestor_root = tmp_path / "checkpoint-1"
    ancestor_root.mkdir()
    _write_weight(ancestor_root / "model.safetensors")
    ancestor = ancestor_root / "training_protocol.json"
    _write_json(ancestor, _standard_protocol())
    _bind_checkpoint(ancestor_root)
    ancestor_sha = fingerprint_path(str(ancestor))["sha256"]
    ancestor_manifest = ancestor_root / "checkpoint_manifest.json"
    ancestor_manifest_record = json.loads(ancestor_manifest.read_text(encoding="utf-8"))
    _write_json(model / "training_protocol.json", _standard_protocol(resumed_from={
        "checkpoint": str(ancestor_root),
        "audit_path": str(ancestor),
        "audit_sha256": ancestor_sha,
        "checkpoint_manifest_sha256": fingerprint_path(str(ancestor_manifest))["sha256"],
        "checkpoint_assets_sha256": ancestor_manifest_record["assets_sha256"],
    }))
    _bind_checkpoint(model)

    verified = effective_model_provenance(str(model))
    assert verified["reportable"] is False
    assert len(verified["training_protocol"]["records"]) == 2
    assert not any("UNVERIFIED_TRAINING_RESUME" in item
                   for item in verified["restrictions"])

    ancestor.write_text("{}", encoding="utf-8")
    unverified = effective_model_provenance(str(model))
    assert unverified["reportable"] is False
    assert any("SHA256_MISMATCH" in item for item in unverified["restrictions"])


def test_full_checkpoint_does_not_resolve_unused_composite_paths(tmp_path):
    model = tmp_path / "full"
    model.mkdir()
    _write_weight(model / "model.safetensors")
    _write_json(model / "config.json", {
        "base_model_path": "does-not-exist",
        "sam2_checkpoint": "also-does-not-exist",
    })
    _write_json(model / "training_protocol.json", _standard_protocol())
    _bind_checkpoint(model)

    provenance = effective_model_provenance(str(model))
    assert provenance["load_plan"]["mode"] == "full_checkpoint"
    assert provenance["load_plan"]["base_model"] is None
    assert provenance["load_plan"]["sam2_checkpoint"] is None
    assert provenance["load_plan"]["training_source_crosscheck"] == {
        "applicable": False,
        "status": "NOT_APPLICABLE_FULL_CHECKPOINT",
        "matched": None,
        "protocol_paths": [],
        "protocol_errors": [],
        "checks": [],
        "restrictions": [],
    }
    assert provenance["reportable"] is False


def test_composite_checkpoint_rejects_unpinned_remote_or_missing_base(tmp_path):
    model = tmp_path / "checkpoint"
    model.mkdir()
    _write_weight(model / "pytorch_model.safetensors", key="partial.weight")
    _write_json(model / "config.json", {"base_model_path": "org/mutable-model"})
    _write_json(model / "training_protocol.json", _standard_protocol())
    with pytest.raises(ProtocolError, match="exactly one.*integrity manifest"):
        effective_model_provenance(str(model))


@pytest.mark.parametrize("forged", [
    {"reporting_class": "STANDARD_CONTENT_BOUND_TRAINING_PROTOCOL"},
    {
        "schema_version": 3,
        "kind": "skyanchor_training_protocol",
        "reporting_class": "STANDARD_CONTENT_BOUND_TRAINING_PROTOCOL",
        "reportable": True,
    },
])
def test_incomplete_standard_sidecar_cannot_bless_checkpoint(tmp_path, forged):
    model, _, _ = _composite_model(tmp_path)
    _write_json(model / "training_protocol.json", forged)
    _bind_checkpoint(model)
    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert any("UNVERIFIED_TRAINING_PROTOCOL" in item
               for item in provenance["restrictions"])


def test_complete_self_attested_standard_sidecar_cannot_bless_checkpoint(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    _write_json(model / "training_protocol.json", _standard_protocol(
        training_data_provenance={
            "scope": "CALLER_CLAIMED_PUBLISHER_DATA",
            "annotation_and_media_content_bound": True,
            "publisher_split_authenticated": True,
        },
        reportable=True,
        reporting_restrictions=[],
        reporting_class="STANDARD_CONTENT_BOUND_TRAINING_PROTOCOL",
    ))
    _bind_checkpoint(model)
    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert any("UNVERIFIED_TRAINING_PROTOCOL" in item
               for item in provenance["restrictions"])


def test_unverifiable_signed_claim_in_manifest_cannot_bless_checkpoint(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    manifest_path = model / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["signed"] = True
    _write_json(manifest_path, manifest)
    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert "UNVERIFIED_MODEL_WEIGHT_AUDIT_BINDING" in provenance["restrictions"]


def test_schema1_checkpoint_manifest_is_not_accepted_as_effective_load_plan(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    manifest_path = model / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    _write_json(manifest_path, manifest)

    with pytest.raises(ProtocolError, match="invalid exact model integrity manifest"):
        effective_model_provenance(str(model))


def test_manifest_tensor_contract_is_recomputed_from_actual_safetensors(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    manifest_path = model / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contract = manifest["parameter_contract"]
    adapter = contract["components"]["adapter"]
    adapter["tensors"][0]["shape"] = [2]
    adapter["tensors_sha256"] = _canonical_sha256(adapter["tensors"])
    contract["contract_sha256"] = _canonical_sha256({
        key: value for key, value in contract.items()
        if key != "contract_sha256"
    })
    _write_json(manifest_path, manifest)

    provenance = effective_model_provenance(str(model))
    assert provenance["load_plan"]["manifest_validation"]["valid"] is False
    assert "tensor metadata differs" in provenance[
        "load_plan"]["manifest_validation"]["detail"]
    assert "UNVERIFIED_MODEL_WEIGHT_AUDIT_BINDING" in provenance["restrictions"]


def test_arbitrary_parent_sidecar_cannot_bless_model(tmp_path):
    model, _, _ = _composite_model(tmp_path, training_protocol=False)
    _write_json(tmp_path / "training_protocol.json", _standard_protocol())
    with pytest.raises(ProtocolError, match="exactly one.*integrity manifest"):
        effective_model_provenance(str(model))


def test_checkpoint_parent_and_local_protocol_must_agree(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    checkpoint = tmp_path / "checkpoint-7"
    model.rename(checkpoint)
    _write_json(tmp_path / "training_protocol.json", _standard_protocol(
        datasets_expression="different",
        datasets=[{"name": "different", "repeat": 1.0}],
    ))
    provenance = effective_model_provenance(str(checkpoint))
    assert provenance["reportable"] is False
    assert "CONFLICTING_MODEL_AND_PARENT_TRAINING_PROTOCOLS" in \
        provenance["restrictions"]


def test_known_dataset_conditioning_cannot_be_omitted_from_complete_audit(tmp_path):
    model, _, _ = _composite_model(tmp_path)
    _write_json(model / "training_protocol.json", _standard_protocol(
        datasets_expression="groundmore",
        datasets=[{"name": "groundmore", "repeat": 1.0}],
        allow_gt_positive_temporal_training=True,
        # A forged audit tries to keep the list empty and the standard class.
        temporal_conditioning=[],
    ))
    _bind_checkpoint(model)
    provenance = effective_model_provenance(str(model))
    assert provenance["reportable"] is False
    assert any("UNVERIFIED_TRAINING_PROTOCOL" in item
               for item in provenance["restrictions"])


def test_derived_model_inherits_oracle_restriction_from_manifest_ancestor(tmp_path):
    source = tmp_path / "checkpoint-4"
    source.mkdir()
    _write_weight(source / "model.safetensors")
    oracle_restriction = "GT_POSITIVE_TEMPORAL_CONDITIONING"
    _write_json(source / "training_protocol.json", _standard_protocol(
        dronevideo_oracle_positive_frames=True,
        temporal_conditioning=[{
            "dataset": "dronevideo",
            "method": "gt_positive_timestamp_candidate_pool_and_untimestamped_level1",
            "category": oracle_restriction,
        }],
        reportable=False,
        reporting_restrictions=[
            "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED",
            oracle_restriction,
        ],
        reporting_class=(
            "NOT_REPORTABLE__TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED__"
            + oracle_restriction),
    ))
    _bind_checkpoint(source)

    derived = tmp_path / "derived"
    derived.mkdir()
    (derived / "config.json").write_text("{}", encoding="utf-8")
    _write_weight(derived / "model.safetensors")
    _write_json(derived / "training_protocol.json", _standard_protocol())
    _bind_derived_model(derived, source)

    provenance = effective_model_provenance(str(derived))
    assert provenance["reportable"] is False
    assert "GT_CONDITIONED_TRAINING_ANCESTRY" in provenance["restrictions"]
    assert any(record.get("role", "").startswith(
        "requested_model.manifest_ancestor")
        for record in provenance["training_protocol"]["records"])


def test_derived_source_parameter_contract_hash_must_match_ancestor(tmp_path):
    source = tmp_path / "checkpoint-9"
    source.mkdir()
    _write_weight(source / "model.safetensors")
    _write_json(source / "training_protocol.json", _standard_protocol())
    _bind_checkpoint(source)

    derived = tmp_path / "derived"
    derived.mkdir()
    _write_json(derived / "config.json", {})
    _write_weight(derived / "model.safetensors")
    _write_json(derived / "training_protocol.json", _standard_protocol())
    _bind_derived_model(derived, source)
    manifest_path = derived / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_checkpoint"]["parameter_contract_sha256"] = "0" * 64
    _write_json(manifest_path, manifest)

    provenance = effective_model_provenance(str(derived))
    assert provenance["reportable"] is False
    assert "UNVERIFIED_MODEL_WEIGHT_AUDIT_BINDING" in provenance["restrictions"]
    assert any("source ancestry does not match" in error["detail"]
               for error in provenance["training_protocol"]["integrity_errors"])
