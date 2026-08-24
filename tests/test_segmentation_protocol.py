import json

import pytest

from skyanchor.eval.segmentation_protocol import (
    build_dataset_binding,
    build_inference_protocol,
    dataset_source_assets,
    initialize_inference_dir,
    segmentation_mask_relative_path,
    validate_inference_dir,
)
from skyanchor.eval.dronevideo_protocol import hash_json


def _record(tmp_path, model_content="model", pairs=(("v", "q"),)):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_text(model_content, encoding="utf-8")
    evaluator = tmp_path / "infer.py"
    evaluator.write_text("pass\n", encoding="utf-8")
    frame = tmp_path / "frame.jpg"
    if not frame.exists():
        frame.write_bytes(b"frame")
    annos = [{
        "vid": "v",
        "frames": [str(frame)],
        "samples": [{"qid": "q", "query": "object", "type": "query"}],
    }]
    binding = build_dataset_binding(annos=annos)
    return build_inference_protocol(
        model_path=str(model), dataset="demo", split="valid", sample_frames=8, num_shards=1,
        evaluator_path=str(evaluator), expected_pairs=pairs, dataset_binding=binding)


def _binding(record):
    return record["protocol"]["dataset_binding"]


def test_prediction_mask_path_is_stable_and_cannot_traverse():
    first = segmentation_mask_relative_path('../video', '../../query', '../../../frame.jpg')
    second = segmentation_mask_relative_path('../video', '../../query', 'frame')
    assert first == second
    assert first.startswith('segmentation_masks/')
    assert '..' not in first
    assert first.endswith('.png')


def test_protocol_round_trip_and_expected_ids(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    (result_dir / "failed_0.json").write_text("[]", encoding="utf-8")
    (result_dir / "inference_shard_0.json").write_text(json.dumps({
        "protocol_fingerprint": record["protocol_fingerprint"],
        "chunk": 1,
        "index": 0,
        "expected_pairs": [["v", "q"]],
        "processed_pairs": [["v", "q"]],
        "failed_pairs": [],
        "complete": True,
    }), encoding="utf-8")
    loaded = validate_inference_dir(
        str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
        dataset_binding=_binding(record))
    assert loaded["protocol_fingerprint"] == record["protocol_fingerprint"]


def test_rejects_incompatible_checkpoint_protocol(tmp_path):
    result_dir = tmp_path / "results"
    first = _record(tmp_path, "first")
    initialize_inference_dir(str(result_dir), first)
    second = _record(tmp_path, "second")
    with pytest.raises(RuntimeError, match="different checkpoint"):
        initialize_inference_dir(str(result_dir), second)


def test_legacy_directory_requires_explicit_override(tmp_path):
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    (result_dir / "old.png").write_bytes(b"old")
    record = _record(tmp_path)
    with pytest.raises(RuntimeError, match="unidentified outputs"):
        initialize_inference_dir(str(result_dir), record)

    installed = initialize_inference_dir(
        str(result_dir), record, allow_unverified_existing=True)
    assert installed["protocol"]["unverified_existing_outputs"] is True
    initialize_inference_dir(str(result_dir), record, allow_unverified_existing=True)
    with pytest.raises(RuntimeError, match="unidentified existing files"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
            dataset_binding=_binding(record))
    validate_inference_dir(
        str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
        dataset_binding=_binding(record),
        allow_unverified=True, require_complete_shards=False)


def test_rejects_tampered_protocol(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    path = result_dir / "inference_protocol.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["protocol"]["sample_frames"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="tampered"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
            dataset_binding=_binding(record))


def test_self_rehashed_protocol_cannot_upgrade_unsigned_output_to_reportable(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    path = result_dir / "inference_protocol.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["protocol"]["reportable"] = True
    payload["protocol"]["model"]["reportable"] = True
    payload["protocol_fingerprint"] = hash_json(payload["protocol"])
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="reportability"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid",
            expected_pairs=[("v", "q")], dataset_binding=_binding(record),
            require_complete_shards=False)


def test_self_rehashed_protocol_cannot_downgrade_effective_model_schema(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    path = result_dir / "inference_protocol.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["protocol"]["model"]["schema_version"] = 1
    payload["protocol"]["model"].pop("runtime_implementation")
    payload["protocol_fingerprint"] = hash_json(payload["protocol"])
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="effective model provenance"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid",
            expected_pairs=[("v", "q")], dataset_binding=_binding(record),
            require_complete_shards=False)


def test_rejects_changed_annotation_or_media_content(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    changed_annotation = dict(_binding(record), annotations_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="annotation/media/GT content"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
            dataset_binding=changed_annotation, require_complete_shards=False)

    (tmp_path / "frame.jpg").write_bytes(b"changed frame")
    changed_media = build_dataset_binding(annos=[{
        "vid": "v",
        "frames": [str(tmp_path / "frame.jpg")],
        "samples": [{"qid": "q", "query": "object", "type": "query"}],
    }])
    with pytest.raises(RuntimeError, match="annotation/media/GT content"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
            dataset_binding=changed_media, require_complete_shards=False)


def test_rejects_wrong_explicit_split(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    with pytest.raises(RuntimeError, match="split mismatch"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="test", expected_pairs=[("v", "q")],
            dataset_binding=_binding(record), require_complete_shards=False)


def test_rejects_protocol_from_different_helper_content(tmp_path):
    record = _record(tmp_path)
    result_dir = tmp_path / "results"
    initialize_inference_dir(str(result_dir), record)
    path = result_dir / "inference_protocol.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["protocol"]["protocol_helper"]["sha256"] = "0" * 64
    payload["protocol_fingerprint"] = hash_json(payload["protocol"])
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="helper content"):
        validate_inference_dir(
            str(result_dir), dataset="demo", split="valid", expected_pairs=[("v", "q")],
            dataset_binding=_binding(record), require_complete_shards=False)


def test_raw_gt_source_is_content_bound(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"frame")
    gt = tmp_path / "mask.json"
    gt.write_text('{"mask": 1}', encoding="utf-8")

    class DemoDataset:
        MASK_DICT_VALID = str(gt)

    annos = [{"vid": "v", "frames": [str(frame)], "samples": [{"qid": "q"}]}]
    sources = dataset_source_assets(DemoDataset, "demo", "valid", annos)
    before = build_dataset_binding(annos=annos, source_asset_paths=sources)
    gt.write_text('{"mask": 2}', encoding="utf-8")
    after = build_dataset_binding(annos=annos, source_asset_paths=sources)
    assert before["annotations_sha256"] == after["annotations_sha256"]
    assert before["assets_sha256"] != after["assets_sha256"]


def test_missing_referenced_media_is_rejected(tmp_path):
    annos = [{
        "vid": "v",
        "frames": [str(tmp_path / "missing.jpg")],
        "samples": [{"qid": "q"}],
    }]
    with pytest.raises(RuntimeError, match="missing source asset"):
        build_dataset_binding(annos=annos)
