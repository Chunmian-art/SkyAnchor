import json

import pytest

from skyanchor.eval.failure_protocol import (load_inference_failures,
                                              zero_failed_segmentation_records)


def _record(video="v1", qid="q1", error="boom"):
    return {"anno": {"vid": video, "samples": [{"qid": qid}]}, "err": error}


def test_loads_and_validates_expected_failure(tmp_path):
    (tmp_path / "failed_0.json").write_text(json.dumps([_record()]), encoding="utf-8")
    failures = load_inference_failures(str(tmp_path), expected_pairs=[("v1", "q1")])
    assert failures == {("v1", "q1"): "boom"}


def test_rejects_duplicate_failure_across_shards(tmp_path):
    payload = json.dumps([_record()])
    (tmp_path / "failed_0.json").write_text(payload, encoding="utf-8")
    (tmp_path / "failed_1.json").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate inference failure"):
        load_inference_failures(str(tmp_path))


def test_rejects_failure_outside_manifest(tmp_path):
    (tmp_path / "failed_0.json").write_text(json.dumps([_record()]), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the evaluation manifest"):
        load_inference_failures(str(tmp_path), expected_pairs=[("other", "q")])


def test_rejects_malformed_failure_manifest(tmp_path):
    (tmp_path / "failed_0.json").write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        load_inference_failures(str(tmp_path))


def test_refcoco_failure_overrides_stored_metrics_and_box_hit():
    records = [{
        "vid": "v1", "qid": "q1", "inter": 20, "union": 20,
        "iou": 1.0, "hit": True,
    }]
    fixed = zero_failed_segmentation_records(
        records, {("v1", "q1"): "generation failed"})
    assert fixed == [{
        "vid": "v1", "qid": "q1", "inter": 0, "union": 20,
        "iou": 0.0, "hit": False, "inference_failed": True,
        "inference_failure_reason": "generation failed",
    }]
    assert records[0]["iou"] == 1.0


def test_refcoco_failure_requires_a_corresponding_stored_record():
    with pytest.raises(ValueError, match="missing from stored segmentation records"):
        zero_failed_segmentation_records([], {("v1", "q1"): "failed"})
