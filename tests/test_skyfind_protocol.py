import pytest

from skyanchor.eval.skyfind_protocol import (prepare_skyfind_samples,
                                             recompute_skyfind_worker_result)


def test_flat_pair_manifest_is_preserved_and_labelled():
    raw = [
        {"fileName": "a.jpg", "bbox": [1, 2, 5, 8], "expression": "the car"},
        {"fileName": "b.jpg", "bbox": [0, 0, 4, 4], "expression": "the boat"},
    ]
    pairs, schema, rows = prepare_skyfind_samples(raw)
    assert schema == "flat_pairs"
    assert rows == 2
    assert [pair["_eval_index"] for pair in pairs] == [0, 1]
    assert [pair["expression"] for pair in pairs] == ["the car", "the boat"]


def test_nested_manifest_expands_annotation_expression_product_in_order():
    raw = [{"fileName": "a.jpg", "annotations": [
        {"bbox": [1, 2, 5, 8], "expressions": ["first", "second"]},
        {"bbox": [10, 20, 50, 80], "expressions": ["third"]},
    ]}]
    pairs, schema, rows = prepare_skyfind_samples(raw)
    assert schema == "nested_images"
    assert rows == 1
    assert [pair["expression"] for pair in pairs] == ["first", "second", "third"]
    assert [(pair["_annotation_index"], pair["_expression_index"]) for pair in pairs] == [
        (0, 0), (0, 1), (1, 0)]


def test_rejects_duplicate_query_pair():
    row = {"fileName": "a.jpg", "bbox": [1, 2, 5, 8], "expression": "same"}
    with pytest.raises(ValueError, match="duplicate SkyFind pair"):
        prepare_skyfind_samples([row, dict(row)])


@pytest.mark.parametrize("manifest", [
    [{"fileName": "a.jpg", "annotations": []}],
    [{"fileName": "a.jpg", "annotations": [{"bbox": [1, 2, 5, 8], "expressions": []}]}],
])
def test_rejects_nested_rows_without_annotations_or_expressions(manifest):
    with pytest.raises(ValueError, match="non-empty list"):
        prepare_skyfind_samples(manifest)


def test_rejects_mixed_flat_and_nested_rows():
    with pytest.raises(ValueError, match="mixed nested and flat"):
        prepare_skyfind_samples([
            {"fileName": "a.jpg", "bbox": [1, 2, 5, 8], "expression": "flat"},
            {"fileName": "b.jpg", "annotations": [
                {"bbox": [1, 2, 5, 8], "expressions": ["nested"]},
            ]},
        ])


def test_worker_can_return_only_raw_bbox_and_metrics_are_recomputed():
    sample = prepare_skyfind_samples([
        {"fileName": "a.jpg", "bbox": [0, 0, 10, 10], "expression": "car"}
    ])[0][0]
    raw = {
        "eval_id": sample["_eval_id"],
        "eval_index": sample["_eval_index"],
        "pred_bbox": [0, 0, 5, 10],
        "error": None,
    }
    result = recompute_skyfind_worker_result(
        sample, raw, image_width=20, image_height=20)
    assert result["iou"] == pytest.approx(0.5)
    assert result["correct_05"] is True


def test_worker_cannot_self_report_derived_metrics_or_out_of_bounds_box():
    sample = prepare_skyfind_samples([
        {"fileName": "a.jpg", "bbox": [0, 0, 10, 10], "expression": "car"}
    ])[0][0]
    raw = {
        "eval_id": sample["_eval_id"],
        "eval_index": sample["_eval_index"],
        "pred_bbox": [0, 0, 5, 10],
        "error": None,
        "iou": 1.0,
    }
    with pytest.raises(ValueError, match="prediction fields"):
        recompute_skyfind_worker_result(
            sample, raw, image_width=20, image_height=20)
    raw.pop("iou")
    raw["pred_bbox"] = [0, 0, 21, 10]
    with pytest.raises(ValueError, match="outside canonical image"):
        recompute_skyfind_worker_result(
            sample, raw, image_width=20, image_height=20)
