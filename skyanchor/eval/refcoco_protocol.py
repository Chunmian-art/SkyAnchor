"""Stable output paths for canonical-mask RefCOCO evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path


def normalize_refcoco_id_records(records: object) -> list[dict[str, str]]:
    """Validate and normalize an independent ``vid``/``qid`` manifest.

    Dataset loaders and JSON manifests do not always agree on whether a query
    ID is numeric or textual.  The inference protocol treats both identifiers
    as strings, so normalize them at the trust boundary as well.  Reject extra
    or missing fields to keep the manifest's meaning unambiguous.
    """

    if (not isinstance(records, Sequence)
            or isinstance(records, (str, bytes, bytearray))):
        raise ValueError(
            'expected ID manifest must be a JSON list of {"vid": ..., "qid": ...} objects')

    normalized: list[dict[str, str]] = []
    seen: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != {"vid", "qid"}:
            raise ValueError(
                f'expected ID manifest record {index} must contain exactly vid and qid')
        pair = (str(record["vid"]), str(record["qid"]))
        if not pair[0] or not pair[1]:
            raise ValueError(f'expected ID manifest record {index} has an empty identifier')
        if pair in seen:
            raise ValueError(
                f'duplicate expected ID manifest identity at indices {seen[pair]} and {index}: '
                f'{pair!r}')
        seen[pair] = index
        normalized.append({"vid": pair[0], "qid": pair[1]})
    return normalized


def refcoco_mask_relative_path(video_id: object, query_id: object) -> str:
    payload = json.dumps(
        [str(video_id), str(query_id)], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return os.path.join("refcoco_masks", f"{digest}.png")


def refcoco_mask_path(prediction_root: str, video_id: object, query_id: object) -> str:
    return os.path.join(prediction_root, refcoco_mask_relative_path(video_id, query_id))


def prediction_box(mask):
    """Return the box of every foreground pixel, without component cleanup."""

    import numpy as np

    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    # Match the repository's half-open ``[x1, y1, x2, y2]`` box convention.
    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    ]


def load_refcoco_prediction_mask(prediction_root: str, video_id: object,
                                 query_id: object, expected_shape: Sequence[int]):
    """Read one exact, non-symlinked PNG and bind the bytes being scored."""

    import cv2
    import numpy as np

    shape = tuple(expected_shape)
    if (len(shape) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
                   for value in shape)):
        raise ValueError(f"invalid canonical RefCOCO frame shape: {expected_shape!r}")

    relative = refcoco_mask_relative_path(video_id, query_id)
    lexical_root = Path(prediction_root).expanduser()
    lexical = lexical_root.joinpath(*Path(relative).parts)
    cursor = lexical_root
    for part in Path(relative).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(
                f"symlinked RefCOCO prediction asset is not allowed: {cursor}")
    try:
        root = lexical_root.resolve(strict=True)
        resolved = lexical.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(
            f"missing or unsafe RefCOCO prediction asset: {lexical}") from exc
    if not resolved.is_file():
        raise ValueError(f"RefCOCO prediction asset is not a regular file: {resolved}")

    payload = resolved.read_bytes()
    raw = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"unreadable RefCOCO prediction mask: {resolved}")
    if raw.shape != shape:
        raise ValueError(
            f"RefCOCO prediction shape mismatch: expected {shape}, got {raw.shape}")
    descriptor = {
        "vid": str(video_id),
        "qid": str(query_id),
        "status": "scored_prediction",
        "relative_path": relative.replace(os.sep, "/"),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return raw > 0, descriptor


def summarize_refcoco_prediction_assets(records: Sequence[Mapping]) -> dict:
    """Fingerprint the exact canonical prediction/failure records that were scored."""

    normalized = sorted(
        (dict(record) for record in records),
        key=lambda record: (record.get("vid", ""), record.get("qid", "")),
    )
    canonical = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "record_count": len(normalized),
        "scored_prediction_count": sum(
            record.get("status") == "scored_prediction" for record in normalized),
        "fixed_zero_failure_count": sum(
            record.get("status") == "inference_failed_fixed_zero"
            for record in normalized),
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "records": normalized,
    }
