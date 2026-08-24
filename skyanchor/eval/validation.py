"""Fail-closed validation helpers for evaluation result aggregation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


CHOICE_LABEL_RE = re.compile(
    r'^\s*(?:the\s+best\s+option\s+is\s*)?\(?([a-z])\)?(?=\s|[.,:;!?]|$)',
    re.IGNORECASE,
)


PREDICTION_ONLY_FIELDS = frozenset({
    "response",
    "prediction",
    "pred",
    "output",
    "inter",
    "union",
    "iou",
    "hit",
})


def safe_divide(numerator: float, denominator: float, *, zero: float = 0.0) -> float:
    """Return a floating-point ratio without truncating non-integral values."""
    if denominator == 0:
        return float(zero)
    return float(numerator) / float(denominator)


def sha256_file(path: str) -> str:
    """Hash the bytes of an independently supplied file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_canonical_scoring_manifest(
    path: str,
    *,
    expected_count: int,
    expected_sha256: str,
    require_object_count: bool = False,
) -> tuple[list[Mapping[str, Any]], str]:
    """Load and validate an independently pinned scoring-record manifest.

    The manifest, rather than a prediction shard, owns every field that can
    change a multiple-choice score or task breakdown.  Its required schema is
    ``eval_index``, ``eval_id``, ``options``, ``ans``, and ``task``. PixelQA
    additionally requires ``object_count`` so a prediction cannot omit hard
    objects by editing its copied annotation payload.
    """
    if expected_count <= 0:
        raise ValueError("expected_count must be a positive integer")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("canonical scoring manifest SHA256 must be 64 hexadecimal characters")

    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(
            "canonical scoring manifest SHA256 mismatch: "
            f"expected {expected_sha256.lower()}, found {actual_sha256}"
        )
    try:
        with open(path, "r", encoding="utf-8") as stream:
            records = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"canonical scoring manifest is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(records, list):
        raise ValueError("canonical scoring manifest must be a JSON list")
    if len(records) != expected_count:
        raise ValueError(
            "canonical scoring manifest count mismatch: "
            f"expected {expected_count}, found {len(records)}"
        )

    required = {"eval_index", "eval_id", "options", "ans", "task"}
    if require_object_count:
        required.add("object_count")
    validated: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"canonical scoring record {position} is not an object")
        missing = required - record.keys()
        if missing:
            raise ValueError(
                f"canonical scoring record {position} is missing fields {sorted(missing)}"
            )
        eval_index = record["eval_index"]
        if isinstance(eval_index, bool) or not isinstance(eval_index, int):
            raise ValueError(f"canonical scoring record {position}: eval_index must be an integer")
        if eval_index in seen_indices:
            raise ValueError(f"duplicate canonical eval_index: {eval_index}")
        seen_indices.add(eval_index)
        eval_id = record["eval_id"]
        if not isinstance(eval_id, str) or not eval_id.strip():
            raise ValueError(f"canonical scoring record {position}: eval_id must be non-empty")
        if eval_id in seen_ids:
            raise ValueError(f"duplicate canonical eval_id: {eval_id!r}")
        seen_ids.add(eval_id)

        options = record["options"]
        if (
            not isinstance(options, list)
            or not options
            or any(not isinstance(option, str) or not option.strip() for option in options)
        ):
            raise ValueError(f"{eval_id}: canonical options must be a non-empty list of strings")
        answer = str(record["ans"]).strip().lower()
        allowed = {chr(ord("a") + index) for index in range(len(options))}
        if answer not in allowed:
            raise ValueError(f"{eval_id}: invalid canonical answer label {record['ans']!r}")
        task = record["task"]
        if isinstance(task, str):
            valid_task = bool(task.strip())
        else:
            valid_task = (
                isinstance(task, list)
                and bool(task)
                and all(isinstance(item, str) and item.strip() for item in task)
            )
        if not valid_task:
            raise ValueError(f"{eval_id}: canonical task must be a non-empty string or string list")
        if require_object_count:
            object_count = record["object_count"]
            if isinstance(object_count, bool) or not isinstance(object_count, int) or object_count <= 0:
                raise ValueError(f"{eval_id}: canonical object_count must be a positive integer")
        validated.append(record)

    if seen_indices != set(range(expected_count)):
        raise ValueError(
            f"canonical eval_index must uniquely and exactly cover 0..{expected_count - 1}"
        )
    return validated, actual_sha256


def canonical_scoring_map(records: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Index already-validated canonical records by evaluation ID."""
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        eval_id = record["eval_id"]
        if eval_id in result:
            raise ValueError(f"duplicate canonical eval_id: {eval_id!r}")
        result[eval_id] = record
    return result


def validate_prediction_ids_against_canonical(
    predictions: Iterable[Mapping[str, Any]],
    canonical_records: Iterable[Mapping[str, Any]],
    *,
    allow_partial: bool = False,
) -> list[str]:
    """Bind prediction IDs/indices exactly to an independent scoring manifest."""
    canonical = canonical_scoring_map(canonical_records)
    seen: set[str] = set()
    for position, prediction in enumerate(predictions):
        if not isinstance(prediction, Mapping):
            raise ValueError(f"prediction record {position} is not an object")
        eval_id = prediction.get("eval_id")
        if not isinstance(eval_id, str) or not eval_id.strip():
            raise ValueError(f"prediction record {position}: eval_id must be non-empty")
        if eval_id in seen:
            raise ValueError(f"duplicate prediction eval_id: {eval_id!r}")
        seen.add(eval_id)
        if eval_id not in canonical:
            raise ValueError(f"unexpected prediction eval_id: {eval_id!r}")
        eval_index = prediction.get("eval_index")
        if isinstance(eval_index, bool) or not isinstance(eval_index, int):
            raise ValueError(f"{eval_id}: prediction eval_index must be an integer")
        if eval_index != canonical[eval_id]["eval_index"]:
            raise ValueError(
                f"{eval_id}: prediction eval_index={eval_index!r} does not match canonical "
                f"eval_index={canonical[eval_id]['eval_index']!r}"
            )
    missing = sorted(set(canonical) - seen)
    if missing and not allow_partial:
        raise ValueError(f"incomplete prediction set: missing canonical eval_ids {missing[:10]}")
    return missing


def parse_choice_label(response: object, num_options: int) -> str | None:
    """Parse an explicit multiple-choice label without accepting word initials.

    For example, ``A``, ``(A)``, and ``The best option is (A)`` are accepted,
    while ``apple`` is not silently treated as choice A.
    """
    if num_options <= 0 or not isinstance(response, str) or not response.strip():
        return None
    match = CHOICE_LABEL_RE.match(response)
    if match is None:
        return None
    label = match.group(1).lower()
    allowed = {chr(ord('a') + index) for index in range(num_options)}
    return label if label in allowed else None


def canonical_record_id(
    record: Mapping[str, Any],
    identity_fields: Sequence[str] | None = None,
) -> str:
    """Build a deterministic identity for one prediction record.

    Explicit identity fields are preferred.  For legacy generic-evaluation
    outputs that do not carry an ID, the prediction-only fields are removed
    and the immutable annotation payload is fingerprinted instead.
    """
    if identity_fields:
        missing = [field for field in identity_fields if field not in record]
        if missing:
            raise ValueError(f"record is missing identity field(s): {', '.join(missing)}")
        identity: Any = {field: record[field] for field in identity_fields}
    else:
        identity = {key: value for key, value in record.items() if key not in PREDICTION_ONLY_FIELDS}
        if not identity:
            raise ValueError("record has no stable annotation fields from which to derive an identity")

    try:
        payload = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record identity is not JSON serializable: {exc}") from exc
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_unique_records(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_count: int,
    identity_fields: Sequence[str] | None = None,
) -> list[Mapping[str, Any]]:
    """Reject partial, duplicate, and malformed prediction collections."""
    if expected_count <= 0:
        raise ValueError("expected_count must be a positive integer")

    validated: list[Mapping[str, Any]] = []
    seen: dict[str, int] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"prediction record {index} is not an object")
        record_id = canonical_record_id(record, identity_fields)
        if record_id in seen:
            raise ValueError(
                f"duplicate prediction record at indices {seen[record_id]} and {index} "
                f"(identity={record_id[:12]})")
        seen[record_id] = index
        validated.append(record)

    if len(validated) != expected_count:
        raise ValueError(
            f"incomplete prediction set: expected {expected_count} unique records, "
            f"found {len(validated)}")
    return validated


def validate_exact_identity_membership(
    records: Iterable[Mapping[str, Any]],
    expected_records: Iterable[Mapping[str, Any]],
    *,
    identity_fields: Sequence[str],
) -> None:
    """Require predictions to match an independent identity manifest exactly.

    Only ``identity_fields`` participate in the comparison.  In particular,
    extra annotation or prediction fields cannot be used to turn a duplicate
    sample into a distinct one.
    """
    if not identity_fields:
        raise ValueError("identity_fields must contain at least one field")

    def _identity_map(items: Iterable[Mapping[str, Any]], label: str) -> dict[str, int]:
        identities: dict[str, int] = {}
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ValueError(f"{label} record {index} is not an object")
            identity = canonical_record_id(item, identity_fields)
            if identity in identities:
                raise ValueError(
                    f"duplicate {label} identity at indices {identities[identity]} and {index} "
                    f"(identity={identity[:12]})"
                )
            identities[identity] = index
        return identities

    actual = _identity_map(records, "prediction")
    expected = _identity_map(expected_records, "manifest")
    missing = set(expected) - set(actual)
    unexpected = set(actual) - set(expected)
    if missing or unexpected:
        raise RuntimeError(
            "prediction identities do not exactly match the independent manifest: "
            f"expected={len(expected)}, actual={len(actual)}, "
            f"missing={len(missing)} {sorted(identity[:12] for identity in missing)[:5]}, "
            f"unexpected={len(unexpected)} "
            f"{sorted(identity[:12] for identity in unexpected)[:5]}"
        )


def validate_protocolized_records(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_count: int,
    metadata_fields: Sequence[str],
    expected_metadata: Mapping[str, Any] | None = None,
) -> list[Mapping[str, Any]]:
    """Validate a self-describing canonical evaluation result collection.

    Protocolized output must cover the canonical integer indices exactly and
    carry one unique, non-empty evaluation ID per index.  Uniform protocol
    metadata prevents shards from different runs being combined.
    """
    if expected_count <= 0:
        raise ValueError("expected_count must be a positive integer")

    validated: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"prediction record {index} is not an object")
        validated.append(record)
    if len(validated) != expected_count:
        raise ValueError(
            f"incomplete prediction set: expected {expected_count} records, "
            f"found {len(validated)}"
        )

    expected_metadata = expected_metadata or {}
    required_fields = tuple(dict.fromkeys(
        (*metadata_fields, *expected_metadata.keys(), "eval_id", "eval_index", "eval_total")
    ))
    for field in required_fields:
        missing = [index for index, record in enumerate(validated) if field not in record]
        if missing:
            raise ValueError(
                f"protocolized predictions require metadata field {field!r} on every sample; "
                f"missing at indices {missing[:5]}"
            )

    for field in metadata_fields:
        try:
            values = {
                json.dumps(record[field], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                for record in validated
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(f"protocol metadata {field!r} is not JSON serializable: {exc}") from exc
        if len(values) != 1:
            raise ValueError(f"mixed prediction metadata for {field!r}")

    for field, expected_value in expected_metadata.items():
        mismatched = [
            index for index, record in enumerate(validated)
            if record[field] != expected_value
        ]
        if mismatched:
            raise ValueError(
                f"embedded {field} does not match the independently supplied value; "
                f"mismatch at indices {mismatched[:5]}"
            )

    totals = [record["eval_total"] for record in validated]
    if any(isinstance(total, bool) or not isinstance(total, int) for total in totals):
        raise ValueError("eval_total must be an integer on every protocolized sample")
    if any(total != expected_count for total in totals):
        raise ValueError(
            f"embedded eval_total values must all equal --expected-count={expected_count}"
        )

    indices = [record["eval_index"] for record in validated]
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise ValueError("eval_index must be an integer on every protocolized sample")
    if len(set(indices)) != len(indices) or set(indices) != set(range(expected_count)):
        raise ValueError(
            f"eval_index must uniquely and exactly cover 0..{expected_count - 1}"
        )

    eval_ids = [record["eval_id"] for record in validated]
    if any(not isinstance(eval_id, str) or not eval_id.strip() for eval_id in eval_ids):
        raise ValueError("eval_id must be a non-empty string on every protocolized sample")
    if len(set(eval_ids)) != len(eval_ids):
        raise ValueError("eval_id must be unique across all protocolized samples")

    return validated


def validate_expected_keys(expected: Iterable[Any], actual: Iterable[Any]) -> None:
    """Require an evaluator to return exactly one result for every expected key."""
    expected_list = list(expected)
    actual_list = list(actual)
    expected_set = set(expected_list)
    actual_set = set(actual_list)
    if len(expected_set) != len(expected_list):
        raise ValueError("the evaluation manifest itself contains duplicate keys")
    if len(actual_set) != len(actual_list):
        raise ValueError("the evaluator returned duplicate result keys")

    missing = expected_set - actual_set
    unexpected = actual_set - expected_set
    if missing or unexpected:
        missing_preview = sorted(map(str, missing))[:5]
        unexpected_preview = sorted(map(str, unexpected))[:5]
        raise RuntimeError(
            "incomplete evaluation results: "
            f"expected={len(expected_set)}, actual={len(actual_set)}, "
            f"missing={len(missing)} {missing_preview}, "
            f"unexpected={len(unexpected)} {unexpected_preview}")


def validate_segmentation_metric_record(
    record: Mapping[str, Any],
    *,
    require_nonempty_union: bool = False,
) -> None:
    """Validate the metric fields emitted by ``infer_seg.py``."""
    for field in ("inter", "union", "iou"):
        if field not in record:
            raise ValueError(f"prediction record is missing metric field: {field}")
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"metric {field!r} must be a finite number, got {value!r}")

    inter, union, iou = record["inter"], record["union"], record["iou"]
    if inter < 0 or union < 0 or inter > union:
        raise ValueError(f"invalid intersection/union pair: inter={inter}, union={union}")
    if not 0 <= iou <= 1:
        raise ValueError(f"IoU must be in [0, 1], got {iou}")
    expected_iou = 1.0 if union == 0 else inter / union
    if not math.isclose(iou, expected_iou, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"IoU is inconsistent with intersection/union: "
            f"iou={iou}, expected={expected_iou}, inter={inter}, union={union}"
        )
    if require_nonempty_union and union == 0:
        raise ValueError("canonical segmentation targets require a strictly positive union")
    if "hit" in record and not isinstance(record["hit"], bool):
        raise ValueError(f"hit must be boolean when present, got {record['hit']!r}")


def validate_pixelqa_prediction_record(
    record: Mapping[str, Any],
    canonical_record: Mapping[str, Any],
) -> bool:
    """Validate one single-frame spatial-oracle PixelQA output record.

    The answer and option count come only from an independent canonical
    scoring record. Localization scores are intentionally absent from this
    contract: the evaluator validates the deterministic raw-mask asset and
    recomputes IoU/Dice against the canonical dataset. The returned boolean is
    recomputed from the raw response; prediction-embedded ``options``, ``ans``,
    and ``qa_correct`` never control the aggregate score.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"PixelQA prediction must be an object, got {type(record).__name__}")
    self_reported_metrics = {
        "volume_iou_values", "volume_dice_values", "sample_volume_iou",
        "sample_volume_dice",
    } & record.keys()
    if self_reported_metrics:
        raise ValueError(
            "PixelQA self-reported localization metrics are not accepted; provide the "
            f"raw deterministic mask asset instead (found {sorted(self_reported_metrics)})")

    required = {
        "eval_id",
        "eval_index",
        "eval_total",
        "eval_dataset",
        "eval_split",
        "eval_dataset_binding_sha256",
        "eval_mask_protocol_sha256",
        "eval_sampling_gt_protocol_sha256",
        "eval_protocol",
        "eval_temporal_sampling",
        "eval_prompt_type",
        "eval_seed",
        "eval_model_path",
        "eval_model_sha256",
        "eval_model_reporting_class",
        "eval_model_reportable",
        "eval_model_restrictions",
        "eval_reportable",
        "eval_reporting_restrictions",
        "eval_testset_sha256",
        "eval_media_sha256",
        "eval_evaluator_sha256",
        "eval_sample_frames",
        "eval_sampled_frame_indices",
        "eval_prompt_frame_index",
        "eval_frame_size",
        "response",
        "localization_failed",
        "sample_failed",
        "prediction_mask_asset",
        "prediction_mask_encoding",
        "prediction_mask_sha256",
        "prediction_mask_shape",
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(f"prediction is missing integrity fields {sorted(missing)}")

    eval_id = record["eval_id"]
    if canonical_record.get("eval_id") != eval_id:
        raise ValueError(
            f"{eval_id}: canonical scoring record ID mismatch: {canonical_record.get('eval_id')!r}"
        )
    if not isinstance(record["localization_failed"], bool):
        raise ValueError(
            f"{eval_id}: localization_failed must be boolean, "
            f"got {record['localization_failed']!r}"
        )
    if not isinstance(record["sample_failed"], bool):
        raise ValueError(
            f"{eval_id}: sample_failed must be boolean, got {record['sample_failed']!r}")
    if record["localization_failed"] and not record["sample_failed"]:
        raise ValueError(f"{eval_id}: a localization failure must fail the whole sample")
    object_count = canonical_record.get("object_count")
    if isinstance(object_count, bool) or not isinstance(object_count, int) or object_count <= 0:
        raise ValueError(f"{eval_id}: canonical object_count must be a positive integer")

    prediction_shape = record["prediction_mask_shape"]
    if (not isinstance(prediction_shape, list) or len(prediction_shape) != 4
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0
                   for size in prediction_shape)):
        raise ValueError(
            f"{eval_id}: prediction_mask_shape must be four positive integers")
    if prediction_shape[0] != object_count:
        raise ValueError(
            f"{eval_id}: prediction mask contains {prediction_shape[0]} objects, "
            f"canonical object_count is {object_count}")
    sampled_frames = record["eval_sampled_frame_indices"]
    if (not isinstance(sampled_frames, list) or not sampled_frames
            or any(isinstance(frame, bool) or not isinstance(frame, int) or frame < 0
                   for frame in sampled_frames)
            or sampled_frames != sorted(set(sampled_frames))):
        raise ValueError(
            f"{eval_id}: sampled full-timeline frame indices must be unique sorted non-negative integers")
    if prediction_shape[1] != len(sampled_frames):
        raise ValueError(
            f"{eval_id}: mask time dimension does not match sampled frame count")
    prompt_frame = record["eval_prompt_frame_index"]
    if (isinstance(prompt_frame, bool) or not isinstance(prompt_frame, int)
            or prompt_frame not in sampled_frames):
        raise ValueError(
            f"{eval_id}: prompt frame must be an integer included in sampled full-timeline frames")
    frame_size = record["eval_frame_size"]
    if (not isinstance(frame_size, list) or len(frame_size) != 2
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0
                   for size in frame_size)
            or prediction_shape[2:] != frame_size):
        raise ValueError(
            f"{eval_id}: eval_frame_size must match prediction mask height/width")
    for field in ("eval_dataset_binding_sha256", "eval_mask_protocol_sha256",
                  "eval_sampling_gt_protocol_sha256", "prediction_mask_sha256"):
        value = record[field]
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError(f"{eval_id}: {field} must be 64 lowercase hexadecimal characters")

    options = canonical_record.get("options")
    if not isinstance(options, list) or not options:
        raise ValueError(f"{eval_id}: canonical options must be a non-empty list")
    response = record["response"]
    if not isinstance(response, str):
        raise ValueError(f"{eval_id}: response must be a string, got {type(response).__name__}")
    answer = str(canonical_record.get("ans")).strip().lower()
    allowed_answers = {chr(ord("a") + index) for index in range(len(options))}
    if answer not in allowed_answers:
        raise ValueError(f"{eval_id}: invalid canonical answer label {canonical_record.get('ans')!r}")

    recomputed_choice = parse_choice_label(response, len(options))
    recomputed_correct = recomputed_choice == answer
    expected_sample_failed = record["localization_failed"] or recomputed_choice is None
    if record["sample_failed"] != expected_sample_failed:
        raise ValueError(
            f"{eval_id}: sample_failed={record['sample_failed']!r} disagrees with "
            "localization failure / strict response parsing")
    if "qa_correct" in record and record["qa_correct"] != recomputed_correct:
        raise ValueError(
            f"{eval_id}: qa_correct={record['qa_correct']!r} disagrees with "
            f"strictly parsed response choice {recomputed_choice!r} and canonical answer {answer!r}"
        )
    if "qa_choice" in record and record["qa_choice"] != recomputed_choice:
        raise ValueError(
            f"{eval_id}: qa_choice={record['qa_choice']!r} disagrees with "
            f"strictly parsed response choice {recomputed_choice!r}"
        )
    return recomputed_correct
