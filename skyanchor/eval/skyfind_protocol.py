"""Manifest normalization for the public SkyFind distributions."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence


WORKER_RESULT_FIELDS = frozenset({"eval_id", "eval_index", "pred_bbox", "error"})


def _bbox_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return 0.0 if union <= 0 else intersection / union


def recompute_skyfind_worker_result(
        sample: Mapping, worker_result: Mapping, *,
        image_width: int | None, image_height: int | None) -> dict:
    """Build all metrics from canonical GT and a prediction-only worker row."""

    if not isinstance(worker_result, Mapping):
        raise ValueError("SkyFind worker result must be an object")
    if set(worker_result) != WORKER_RESULT_FIELDS:
        raise ValueError(
            "SkyFind worker result may contain only prediction fields; found "
            f"{sorted(set(worker_result) - WORKER_RESULT_FIELDS)} extra and "
            f"{sorted(WORKER_RESULT_FIELDS - set(worker_result))} missing")
    if (worker_result["eval_id"] != sample["_eval_id"]
            or worker_result["eval_index"] != sample["_eval_index"]):
        raise ValueError("SkyFind worker identity does not match canonical sample")
    error = worker_result["error"]
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError("SkyFind worker error must be null or a non-empty string")
    pred_bbox = worker_result["pred_bbox"]
    if error is not None and pred_bbox is not None:
        raise ValueError("failed SkyFind worker row must not carry a prediction")
    if pred_bbox is not None:
        pred_bbox = _validate_bbox(pred_bbox, "worker prediction")
        if (isinstance(image_width, bool) or not isinstance(image_width, int)
                or isinstance(image_height, bool) or not isinstance(image_height, int)
                or image_width <= 0 or image_height <= 0):
            raise ValueError("canonical image dimensions are required for a prediction")
        x1, y1, x2, y2 = pred_bbox
        if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
            raise ValueError(
                f"worker prediction bbox {pred_bbox} is outside canonical image "
                f"bounds {image_width}x{image_height}")
    gt_bbox = _validate_bbox(sample["bbox"], "canonical sample")
    iou = 0.0 if pred_bbox is None else _bbox_iou(pred_bbox, gt_bbox)
    return {
        "eval_id": sample["_eval_id"],
        "eval_index": sample["_eval_index"],
        "fileName": sample["fileName"],
        "gt_bbox": gt_bbox,
        "pred_bbox": pred_bbox,
        "iou": iou,
        "correct_05": iou >= 0.5,
        "correct_025": iou >= 0.25,
        "error": error,
    }


def _validate_bbox(value: object, origin: str) -> list[float | int]:
    if (not isinstance(value, Sequence) or isinstance(value, (str, bytes))
            or len(value) != 4):
        raise ValueError(f"{origin} bbox must be a four-number [x1, y1, x2, y2] list")
    bbox = list(value)
    if any(isinstance(item, bool) or not isinstance(item, (int, float))
           or not math.isfinite(item) for item in bbox):
        raise ValueError(f"{origin} bbox contains a non-finite/non-numeric coordinate: {bbox!r}")
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"{origin} bbox is not a positive-area xyxy box: {bbox!r}")
    return bbox


def prepare_skyfind_samples(raw_manifest: object) -> tuple[list[dict], str, int]:
    """Normalize either public manifest layout into canonical REC pairs.

    Image-centric rows have ``fileName`` and ``annotations``; every
    annotation/expression combination becomes one evaluation pair.  The public
    flat distribution with one ``fileName``/``bbox``/``expression`` query per
    row is supported directly.  The detected schema is recorded in provenance.
    """

    if not isinstance(raw_manifest, list) or not raw_manifest:
        raise ValueError("SkyFind manifest must be a non-empty JSON list")
    if not all(isinstance(row, Mapping) for row in raw_manifest):
        raise ValueError("every SkyFind manifest row must be an object")

    nested_flags = ["annotations" in row for row in raw_manifest]
    if any(nested_flags) and not all(nested_flags):
        raise ValueError("mixed nested and flat SkyFind rows are not allowed")
    schema = "nested_images" if all(nested_flags) else "flat_pairs"

    pairs: list[dict] = []
    seen: dict[str, str] = {}

    def append_pair(file_name, bbox, expression, origin, source_indices):
        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError(f"{origin} fileName must be a non-empty string")
        bbox = _validate_bbox(bbox, origin)
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError(f"{origin} expression must be a non-empty string")
        expression = expression.strip()
        identity = {"fileName": file_name, "bbox": bbox, "expression": expression}
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if digest in seen:
            raise ValueError(f"duplicate SkyFind pair at {seen[digest]} and {origin}")
        seen[digest] = origin
        pair = dict(identity)
        pair.update(source_indices)
        pair["_eval_index"] = len(pairs)
        pair["_eval_id"] = f"{len(pairs)}:{digest[:16]}"
        pairs.append(pair)

    if schema == "nested_images":
        for image_index, row in enumerate(raw_manifest):
            annotations = row.get("annotations")
            if not isinstance(annotations, list) or not annotations:
                raise ValueError(f"row {image_index} annotations must be a non-empty list")
            for annotation_index, annotation in enumerate(annotations):
                origin = f"row {image_index} annotation {annotation_index}"
                if not isinstance(annotation, Mapping):
                    raise ValueError(f"{origin} must be an object")
                expressions = annotation.get("expressions")
                if not isinstance(expressions, list) or not expressions:
                    raise ValueError(f"{origin} expressions must be a non-empty list")
                for expression_index, expression in enumerate(expressions):
                    append_pair(
                        row.get("fileName"), annotation.get("bbox"), expression,
                        f"{origin} expression {expression_index}", {
                            "_image_index": image_index,
                            "_annotation_index": annotation_index,
                            "_expression_index": expression_index,
                        })
    else:
        for pair_index, row in enumerate(raw_manifest):
            append_pair(
                row.get("fileName"), row.get("bbox"), row.get("expression"),
                f"flat row {pair_index}", {"_flat_row_index": pair_index})

    if not pairs:
        raise ValueError("SkyFind manifest expands to zero expression pairs")
    return pairs, schema, len(raw_manifest)
