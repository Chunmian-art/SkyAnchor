"""Prediction-asset contract for independently scored PixelQA localization.

The inference JSON deliberately contains no authoritative localization score.
It points to one deterministic, atomically written NPZ per canonical sample;
the evaluator verifies and decodes that raw binary mask with pickle disabled.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from pathlib import Path
from typing import Mapping, Sequence


MASK_ENCODING = "npz_uint8_object_time_height_width_v1"


def _identity_digest(dataset: object, split: object, eval_index: object,
                     eval_id: object) -> str:
    payload = json.dumps(
        [str(dataset), str(split), int(eval_index), str(eval_id)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pixelqa_mask_relative_path(dataset: object, split: object, eval_index: object,
                               eval_id: object) -> str:
    """Return a fixed relative path that never contains user-controlled text."""
    digest = _identity_digest(dataset, split, eval_index, eval_id)
    return f"pixelqa_masks/{digest}.npz"


def pixelqa_mask_path(prediction_root: str, dataset: object, split: object,
                      eval_index: object, eval_id: object) -> str:
    return os.path.join(
        prediction_root,
        pixelqa_mask_relative_path(dataset, split, eval_index, eval_id),
    )


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_pixelqa_mask_asset(prediction_root: str, *, dataset: object, split: object,
                            eval_index: object, eval_id: object, masks) -> dict:
    """Atomically store one ``[object,time,height,width]`` binary prediction."""
    import numpy as np

    array = np.asarray(masks)
    if array.ndim != 4 or any(int(size) <= 0 for size in array.shape):
        raise ValueError(
            "PixelQA prediction masks must have non-empty [object,time,height,width] shape, "
            f"got {array.shape}")
    binary = np.ascontiguousarray(array > 0, dtype=np.uint8)

    relative = pixelqa_mask_relative_path(dataset, split, eval_index, eval_id)
    path = os.path.join(prediction_root, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(temporary, "xb") as stream:
            np.savez_compressed(stream, masks=binary)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    return {
        "prediction_mask_asset": relative,
        "prediction_mask_encoding": MASK_ENCODING,
        "prediction_mask_sha256": _sha256_file(path),
        "prediction_mask_shape": [int(size) for size in binary.shape],
    }


def _validate_shape(value: object, *, field: str) -> tuple[int, int, int, int]:
    if (not isinstance(value, Sequence) or isinstance(value, (str, bytes))
            or len(value) != 4
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0
                   for size in value)):
        raise ValueError(
            f"{field} must be four positive integers [object,time,height,width]")
    return tuple(value)


def load_pixelqa_mask_asset(prediction_root: str, record: Mapping,
                            *, expected_shape: Sequence[int],
                            return_descriptor: bool = False):
    """Load and validate a deterministic mask asset with ``allow_pickle=False``."""
    import numpy as np

    required = {
        "eval_dataset", "eval_split", "eval_index", "eval_id",
        "prediction_mask_asset", "prediction_mask_encoding",
        "prediction_mask_sha256", "prediction_mask_shape",
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(f"PixelQA record is missing mask-asset fields {sorted(missing)}")

    expected_relative = pixelqa_mask_relative_path(
        record["eval_dataset"], record["eval_split"], record["eval_index"],
        record["eval_id"])
    if record["prediction_mask_asset"] != expected_relative:
        raise ValueError(
            f"{record['eval_id']}: prediction mask path mismatch: expected "
            f"{expected_relative!r}, found {record['prediction_mask_asset']!r}")
    if record["prediction_mask_encoding"] != MASK_ENCODING:
        raise ValueError(
            f"{record['eval_id']}: unsupported prediction mask encoding "
            f"{record['prediction_mask_encoding']!r}")

    declared_shape = _validate_shape(
        record["prediction_mask_shape"], field="prediction_mask_shape")
    canonical_shape = _validate_shape(expected_shape, field="expected_shape")
    if declared_shape != canonical_shape:
        raise ValueError(
            f"{record['eval_id']}: declared mask shape {declared_shape} does not match "
            f"canonical shape {canonical_shape}")

    declared_sha = record["prediction_mask_sha256"]
    if (not isinstance(declared_sha, str) or len(declared_sha) != 64
            or any(char not in "0123456789abcdef" for char in declared_sha)):
        raise ValueError(f"{record['eval_id']}: invalid prediction_mask_sha256")

    root = Path(prediction_root).expanduser().resolve(strict=True)
    lexical_path = root / expected_relative
    current = root
    for component in Path(expected_relative).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError(
                f"{record['eval_id']}: prediction mask asset may not traverse symlinks")
    try:
        resolved = lexical_path.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(
            f"{record['eval_id']}: missing prediction mask asset {lexical_path}") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"{record['eval_id']}: prediction mask resolves outside the prediction root") from exc
    if not resolved.is_file():
        raise ValueError(f"{record['eval_id']}: prediction mask asset is not a regular file")
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        raise ValueError(
            f"{record['eval_id']}: cannot read prediction mask asset: {exc}") from exc
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != declared_sha:
        raise ValueError(
            f"{record['eval_id']}: prediction mask SHA256 mismatch: "
            f"declared {declared_sha}, found {actual_sha}")

    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if archive.files != ["masks"]:
                raise ValueError(
                    f"{record['eval_id']}: NPZ must contain exactly one 'masks' array")
            masks = archive["masks"]
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{record['eval_id']}: unreadable safe PixelQA mask NPZ: {exc}") from exc
    if masks.dtype != np.uint8:
        raise ValueError(
            f"{record['eval_id']}: prediction mask dtype must be uint8, got {masks.dtype}")
    if tuple(masks.shape) != canonical_shape:
        raise ValueError(
            f"{record['eval_id']}: stored mask shape {masks.shape} does not match "
            f"canonical shape {canonical_shape}")
    if not np.logical_or(masks == 0, masks == 1).all():
        raise ValueError(f"{record['eval_id']}: prediction mask must be binary 0/1")
    masks = masks.astype(bool, copy=False)
    if not return_descriptor:
        return masks
    return masks, {
        "eval_id": str(record["eval_id"]),
        "eval_index": int(record["eval_index"]),
        "relative_path": expected_relative,
        "size_bytes": len(raw),
        "sha256": actual_sha,
        "encoding": MASK_ENCODING,
        "shape": list(canonical_shape),
    }


def compute_volume_iou_dice(prediction, ground_truth, *, failed: bool = False):
    """Compute per-object volume scores; a declared inference failure is zero."""
    import numpy as np

    pred = np.asarray(prediction, dtype=bool)
    gt = np.asarray(ground_truth, dtype=bool)
    if pred.ndim != 4 or pred.shape != gt.shape or pred.shape[0] <= 0:
        raise ValueError(
            "PixelQA prediction and GT must share non-empty [object,time,height,width] shape")
    if not isinstance(failed, bool):
        raise ValueError("failed must be boolean")
    if failed:
        return [0.0] * pred.shape[0], [0.0] * pred.shape[0]

    ious, dices = [], []
    for object_prediction, object_gt in zip(pred, gt):
        intersection = int(np.logical_and(object_prediction, object_gt).sum())
        union = int(np.logical_or(object_prediction, object_gt).sum())
        denominator = int(object_prediction.sum()) + int(object_gt.sum())
        ious.append(0.0 if union == 0 else intersection / union)
        dices.append(0.0 if denominator == 0 else 2 * intersection / denominator)
    return ious, dices
