"""Strict helpers for inference-failure manifests emitted by ``infer_seg.py``."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping


FAILED_SHARD_RE = re.compile(r"^failed_\d+\.json$")


def load_inference_failures(
    prediction_root: str,
    *,
    expected_pairs: Iterable[tuple[object, object]] | None = None,
) -> dict[tuple[str, str], str]:
    """Load one failure reason for every failed ``(video, expression)`` pair.

    Duplicate, malformed, or out-of-manifest records are rejected.  Evaluators
    use the returned mapping to assign the *whole expression* fixed-zero
    metrics; the all-zero placeholder PNGs must not earn empty/empty credit.
    """

    if not os.path.isdir(prediction_root):
        raise FileNotFoundError(f"prediction directory does not exist: {prediction_root}")

    failures: dict[tuple[str, str], str] = {}
    origins: dict[tuple[str, str], str] = {}
    for filename in sorted(os.listdir(prediction_root)):
        if not FAILED_SHARD_RE.fullmatch(filename):
            continue
        path = os.path.join(prediction_root, filename)
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"failure manifest must contain a JSON list: {path}")

        for index, record in enumerate(payload):
            origin = f"{path}:{index}"
            try:
                if not isinstance(record, dict):
                    raise TypeError("record is not an object")
                anno = record["anno"]
                samples = anno["samples"]
                if not isinstance(samples, list) or len(samples) != 1:
                    raise ValueError("expected exactly one annotation sample")
                pair = (str(anno["vid"]), str(samples[0]["qid"]))
                reason = record.get("err", "inference failed")
                if not isinstance(reason, str):
                    reason = repr(reason)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid failure record at {origin}: {exc}") from exc

            if pair in failures:
                raise ValueError(
                    f"duplicate inference failure for {pair}: {origins[pair]} and {origin}")
            failures[pair] = reason
            origins[pair] = origin

    if expected_pairs is not None:
        expected = {(str(video), str(expression)) for video, expression in expected_pairs}
        unexpected = set(failures).difference(expected)
        if unexpected:
            raise ValueError(
                "failure manifests contain expressions outside the evaluation manifest: "
                f"{sorted(unexpected)[:10]}")

    return failures


def zero_failed_segmentation_records(
    records: Iterable[Mapping],
    failures: Mapping[tuple[str, str], str],
) -> list[dict]:
    """Apply the whole-sample fixed-zero rule to stored image metrics.

    This helper is retained for explicitly marked legacy/debug JSON records.
    Current RefCOCO evaluation saves prediction PNGs and recomputes metrics from
    canonical ground truth instead of using these stored metric fields.
    """

    normalized_failures = {
        (str(video), str(expression)): reason
        for (video, expression), reason in failures.items()
    }
    output = []
    observed = set()
    for source in records:
        record = dict(source)
        pair = (str(record.get("vid")), str(record.get("qid")))
        if pair in normalized_failures:
            observed.add(pair)
            record["inter"] = 0
            record["iou"] = 0.0
            if "hit" in record:
                record["hit"] = False
            record["inference_failed"] = True
            record["inference_failure_reason"] = str(normalized_failures[pair])
        else:
            record["inference_failed"] = False
        output.append(record)

    missing = set(normalized_failures).difference(observed)
    if missing:
        raise ValueError(
            "inference failures are missing from stored segmentation records: "
            f"{sorted(missing)[:10]}")
    return output
