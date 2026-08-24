import json

import pytest
torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file

from skyanchor.checkpoint_contract import canonical_sha256
from skyanchor.training_protocol import (TrainingProtocolError,
                                         build_model_ancestry,
                                         build_training_protocol,
                                         validate_checkpoint_manifest,
                                         validate_model_manifest,
                                         write_checkpoint_manifest,
                                         write_model_manifest,
                                         write_training_protocol)


_VERIFIED_ANCESTRY = {
    "reportable": True,
    "sources": [],
    "unverified_sources": [],
    "inherited_nonreportable_sources": [],
}


def _load_recipe():
    payload = {
        "schema_version": 1,
        "kind": "skyanchor_model_load_recipe",
        "loader": "skyanchor.model.builder.build_model",
        "loader_mode": "builder_full",
        "mode": "full_pretrained",
        "model_type": "pixel_qwen2_5_vl",
        "configured_values": {
            "model_name_or_path": "fixture-base",
            "base_model_path": None,
            "sam2_checkpoint": None,
        },
        "source_roles": ["model_name_or_path"],
        "partial_source_roles": [],
        "sam2_source_role": None,
        "sources": [{
            "role": "model_name_or_path",
            "requested": "fixture-base",
            "source_kind": "unresolved_identifier_or_missing_path",
            "ancestry_status": "UNVERIFIED",
        }],
    }
    return {**payload, "recipe_sha256": canonical_sha256(payload)}


def _build(datasets="dronevideo", *, drone_oracle=False, allow_gt=False,
           allow_answer=False, allow_prompt=False, ancestry=None):
    return build_training_protocol(
        datasets=datasets,
        sample_frames="8",
        sample_type="random",
        sample_for_llm_only=False,
        dronevideo_oracle_positive_frames=drone_oracle,
        allow_gt_positive_temporal_training=allow_gt,
        allow_answer_conditioned_training=allow_answer,
        allow_gt_derived_prompt_training=allow_prompt,
        model_ancestry=_VERIFIED_ANCESTRY if ancestry is None else ancestry,
        base_model="qwen2_5_vl",
        merge_adapter=False,
    )


def test_standard_drone_protocol_has_no_hidden_temporal_conditioning():
    record = _build()
    assert record["reporting_class"].startswith("NOT_REPORTABLE__")
    assert record["reportable"] is False
    assert "TRAIN_DATA_AND_PUBLISHER_SPLITS_NOT_INDEPENDENTLY_ATTESTED" in \
        record["reporting_restrictions"]
    assert record["temporal_conditioning"] == []


@pytest.mark.parametrize("dataset", ["groundmore", "revos", "dronevideo,groundmore:0.5"])
def test_gt_conditioned_adapters_require_explicit_authorization(dataset):
    with pytest.raises(TrainingProtocolError, match="GT-positive temporal conditioning"):
        _build(dataset)


def test_gt_conditioned_protocol_is_durably_labelled_and_resume_bound(tmp_path):
    oracle = _build("revos,groundmore:0.5", allow_gt=True)
    assert "GT_POSITIVE_TEMPORAL_CONDITIONING" in oracle["reporting_class"]
    assert {item["dataset"] for item in oracle["temporal_conditioning"]} == {
        "groundmore", "revos"}

    run_root = tmp_path / "run"
    audit = run_root / "training_protocol.json"
    write_training_protocol(audit, oracle)
    assert "GT_POSITIVE_TEMPORAL_CONDITIONING" in json.loads(
        audit.read_text(encoding="utf-8"))["reporting_class"]
    checkpoint = run_root / "checkpoint-10"
    checkpoint.mkdir()

    with pytest.raises(TrainingProtocolError, match="checkpoint_manifest"):
        write_training_protocol(
            tmp_path / "continued" / "training_protocol.json",
            _build("dronevideo"),
            resume_from_checkpoint=checkpoint,
        )


def test_drone_oracle_requires_drone_dataset_and_is_labelled():
    with pytest.raises(TrainingProtocolError, match="requires dronevideo"):
        _build("mevis", drone_oracle=True)
    record = _build("dronevideo", drone_oracle=True)
    assert "GT_POSITIVE_TEMPORAL_CONDITIONING" in record["reporting_class"]
    assert record["reportable"] is False
    assert record["temporal_conditioning"][0]["dataset"] == "dronevideo"


@pytest.mark.parametrize(
    "dataset", ["videorefer_qa_mem", "inst_it_video_qa_raw_mem"])
def test_answer_conditioned_adapters_require_opt_in_and_are_nonreportable(dataset):
    with pytest.raises(TrainingProtocolError, match="ground-truth answer"):
        _build(dataset, allow_gt=True)
    record = _build(
        dataset, allow_gt=True, allow_answer=True, allow_prompt=True)
    assert record["reportable"] is False
    assert "ANSWER_CONDITIONED_LOCALIZATION" in record["reporting_restrictions"]


@pytest.mark.parametrize(
    "dataset", ["videorefer_short_caption_ref", "inst_it_video_qa_raw"])
def test_gt_derived_input_prompts_require_explicit_component_opt_in(dataset):
    with pytest.raises(TrainingProtocolError, match="ground-truth mask"):
        _build(dataset, allow_gt=True)
    record = _build(dataset, allow_gt=True, allow_prompt=True)
    assert "GT_DERIVED_SPATIAL_PROMPT" in record["reporting_restrictions"]


def test_forged_audit_cannot_hide_dataset_conditioning(tmp_path):
    record = _build(
        "inst_it_video_qa_raw_mem", allow_answer=True, allow_prompt=True)
    record["temporal_conditioning"] = []
    with pytest.raises(TrainingProtocolError, match="conditioning does not match"):
        write_training_protocol(tmp_path / "training_protocol.json", record)


def test_unverified_local_model_is_refused_or_permanently_labelled(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type":"qwen2_5_vl"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"not-a-real-weight")
    with pytest.raises(TrainingProtocolError, match="unverified model ancestry"):
        build_model_ancestry(
            model_name_or_path=str(model), partial_checkpoint=None,
            sam2_checkpoint=None, allow_unverified_model_ancestry=False)
    ancestry = build_model_ancestry(
        model_name_or_path=str(model), partial_checkpoint=None,
        sam2_checkpoint=None, allow_unverified_model_ancestry=True)
    assert ancestry["reportable"] is False
    record = _build(ancestry=ancestry)
    assert record["reportable"] is False
    assert "UNVERIFIED_OR_INHERITED_MODEL_ANCESTRY" in record["reporting_class"]


def test_checkpoint_manifest_binds_resume_weight_bytes(tmp_path):
    protocol = _build()
    recipe = _load_recipe()
    protocol["model_ancestry"]["sources"] = recipe["sources"]
    checkpoint = tmp_path / "run" / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    write_training_protocol(checkpoint / "training_protocol.json", protocol)
    (checkpoint / "trainer_state.json").write_text(
        '{"global_step":10}', encoding="utf-8")
    weights = checkpoint / "model.safetensors"
    expected_full = {"weight": torch.ones(2)}
    save_file(expected_full, weights)
    write_checkpoint_manifest(
        checkpoint,
        expected_components={
            "adapter": None, "partial": None, "full": expected_full},
        load_recipe=recipe)
    validate_checkpoint_manifest(checkpoint)

    write_training_protocol(
        tmp_path / "continued" / "training_protocol.json", protocol,
        resume_from_checkpoint=checkpoint)
    weights.write_bytes(b"test-trained-replacement")
    with pytest.raises(TrainingProtocolError, match="differ from immutable manifest"):
        write_training_protocol(
            tmp_path / "tampered" / "training_protocol.json", protocol,
            resume_from_checkpoint=checkpoint)


def test_checkpoint_writer_rejects_artifact_derived_or_ancestry_mismatched_contract(
        tmp_path):
    recipe = _load_recipe()
    protocol = _build()
    protocol["model_ancestry"]["sources"] = recipe["sources"]
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    write_training_protocol(checkpoint / "training_protocol.json", protocol)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    actual = {"weight": torch.ones(2)}
    save_file(actual, checkpoint / "model.safetensors")

    with pytest.raises(TrainingProtocolError, match="live model contract"):
        write_checkpoint_manifest(
            checkpoint,
            expected_components={
                "adapter": None, "partial": None,
                "full": {"weight": torch.ones(3)}},
            load_recipe=recipe)

    with pytest.raises(TrainingProtocolError, match="live model contract"):
        write_checkpoint_manifest(
            checkpoint,
            expected_components={
                "adapter": None, "partial": None,
                "full": {"weight": torch.zeros(2)}},
            load_recipe=recipe)

    different = json.loads(json.dumps(recipe))
    different["sources"][0]["requested"] = "different-base"
    payload = {key: value for key, value in different.items()
               if key != "recipe_sha256"}
    different["recipe_sha256"] = canonical_sha256(payload)
    with pytest.raises(TrainingProtocolError, match="training protocol ancestry"):
        write_checkpoint_manifest(
            checkpoint,
            expected_components={
                "adapter": None, "partial": None, "full": actual},
            load_recipe=different)


def test_project_audit_without_weight_manifest_cannot_launder_source(tmp_path):
    model = tmp_path / "project-model"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type":"pixel_qwen2_5_vl","router_enable":true}',
        encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"arbitrary")
    write_training_protocol(model / "training_protocol.json", _build())
    with pytest.raises(TrainingProtocolError, match="unverified model ancestry"):
        build_model_ancestry(
            model_name_or_path=str(model), partial_checkpoint=None,
            sam2_checkpoint=None, allow_unverified_model_ancestry=False)


def test_derived_model_manifest_binds_weights_and_inherits_restrictions(tmp_path):
    protocol = _build()
    recipe = _load_recipe()
    protocol["model_ancestry"]["sources"] = recipe["sources"]
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    write_training_protocol(checkpoint / "training_protocol.json", protocol)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    expected_adapter = {"adapter.weight": torch.ones(2)}
    save_file(expected_adapter, checkpoint / "adapter_model.safetensors")
    write_checkpoint_manifest(
        checkpoint,
        expected_components={
            "adapter": expected_adapter, "partial": None, "full": None},
        load_recipe=recipe)

    model = tmp_path / "merged"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type":"pixel_qwen2_5_vl","router_enable":true}',
        encoding="utf-8")
    expected_full = {"model.weight": torch.ones(2)}
    save_file(expected_full, model / "model.safetensors")
    write_training_protocol(model / "training_protocol.json", protocol)
    write_model_manifest(
        model,
        source_checkpoint=checkpoint,
        load_recipe=recipe,
        merge_runtime={"effective_sha256": "fixture-runtime"},
        expected_final_state=expected_full)
    validate_model_manifest(model)

    ancestry = build_model_ancestry(
        model_name_or_path=str(model), partial_checkpoint=None,
        sam2_checkpoint=None, allow_unverified_model_ancestry=False)
    assert ancestry["reportable"] is False
    assert ancestry["inherited_nonreportable_sources"] == ["model_name_or_path"]
    (model / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(TrainingProtocolError, match="differ from immutable manifest"):
        validate_model_manifest(model)
