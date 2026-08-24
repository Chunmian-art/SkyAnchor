"""Run-level provenance contract for generic segmentation inference outputs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from skyanchor.eval.dronevideo_protocol import (
    EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION,
    atomic_write_json,
    effective_model_provenance,
    fingerprint_path,
    fingerprint_paths,
    hash_json,
)


PROTOCOL_FILE = "inference_protocol.json"
SCHEMA_VERSION = 4
UNSIGNED_PROTOCOL_RESTRICTION = "UNSIGNED_SELF_ATTESTED_SEGMENTATION_INFERENCE_PROTOCOL"


_EVALUATION_EXTRA_ASSETS = {
    # ReVOS uses this additional GT foreground volume for A/R scoring. It is
    # not represented in the ordinary DATASETS annotation objects.
    "revos": ("data/revos/mask_dict_foreground.json",),
}


def _canonical_frame_id(value: object) -> str:
    """Return the basename/stem shared by inference and benchmark metadata."""

    raw = str(value).strip().replace("\\", "/")
    name = raw.rsplit("/", 1)[-1]
    frame_id = os.path.splitext(name)[0]
    if not frame_id or frame_id in {".", ".."}:
        raise ValueError(f"invalid segmentation frame identifier: {value!r}")
    return frame_id


def segmentation_mask_relative_path(video_id: object, query_id: object,
                                    frame_id: object) -> str:
    """Map benchmark-controlled identifiers to a traversal-safe PNG path."""

    digest = hash_json([
        str(video_id),
        str(query_id),
        _canonical_frame_id(frame_id),
    ])
    return os.path.join("segmentation_masks", f"{digest}.png")


def segmentation_mask_path(prediction_root: str, video_id: object,
                           query_id: object, frame_id: object) -> str:
    return os.path.join(
        prediction_root,
        segmentation_mask_relative_path(video_id, query_id, frame_id),
    )


def load_segmentation_prediction_mask(
        prediction_root: str,
        video_id: object,
        query_id: object,
        frame_id: object,
        expected_shape: tuple[int, int]) -> tuple[Any, dict[str, Any]]:
    """Load one canonical prediction PNG and fail closed on any bad asset.

    A completed inference shard is only an ID-level claim: files can still be
    removed, replaced, or linked elsewhere afterwards.  Evaluators therefore
    reopen every deterministic mask path and validate it against the canonical
    source-frame dimensions before computing any metric.
    """

    try:
        expected_h, expected_w = (int(value) for value in expected_shape)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid canonical mask shape: {expected_shape!r}") from exc
    if expected_h <= 0 or expected_w <= 0:
        raise ValueError(f"invalid canonical mask shape: {expected_shape!r}")

    path = segmentation_mask_path(
        prediction_root, video_id, query_id, frame_id)
    root_real = os.path.realpath(os.path.abspath(prediction_root))
    path_real = os.path.realpath(os.path.abspath(path))
    try:
        contained = os.path.commonpath((root_real, path_real)) == root_real
    except ValueError:
        contained = False
    if not contained:
        raise ValueError(f"prediction path escapes its output root: {path}")

    # isfile() follows links, so reject links explicitly before opening.  The
    # deterministic mask directory is rejected as a link as well, preventing a
    # whole run from silently resolving its nominal PNGs outside the run root.
    mask_dir = os.path.dirname(path)
    if os.path.islink(mask_dir) or os.path.islink(path):
        raise ValueError(f"prediction PNG must not be a symlink: {path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing prediction PNG: {path}")

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"could not safely open prediction PNG {path}: {exc}") from exc
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"prediction PNG is not a regular file: {path}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            payload = handle.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)

    if not payload:
        raise ValueError(f"empty prediction PNG: {path}")
    # Keep protocol creation/validation importable in the lightweight CI
    # environment.  Pixel dependencies are needed only when an evaluator
    # explicitly validates prediction assets.
    import cv2
    import numpy as np

    mask = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"unreadable prediction PNG: {path}")
    if mask.shape != (expected_h, expected_w):
        raise ValueError(
            f"prediction shape mismatch for {path}: expected "
            f"{(expected_h, expected_w)}, got {mask.shape}")
    relative_path = segmentation_mask_relative_path(
        video_id, query_id, frame_id)
    return mask, {
        "relative_path": relative_path,
        "frame_id": _canonical_frame_id(frame_id),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "shape": [expected_h, expected_w],
    }


def load_complete_segmentation_predictions(
        prediction_root: str,
        video_id: object,
        query_id: object,
        frame_ids: Iterable[object],
        expected_shapes: Iterable[tuple[int, int]]) -> tuple[Any, dict[str, Any]]:
    """Load the full canonical mask sequence or raise for the expression.

    Missing frames are deliberately not represented by implicit empty masks:
    that convention rewards an incomplete submission whenever the target is
    absent.  Callers catch this error at expression scope and assign all of the
    expression's metrics a fixed zero.
    """

    frames = list(frame_ids)
    shapes = list(expected_shapes)
    if not frames:
        raise ValueError(f"empty canonical frame list for {video_id}/{query_id}")
    if len(frames) != len(shapes):
        raise ValueError(
            f"canonical frame/shape count mismatch for {video_id}/{query_id}: "
            f"{len(frames)} frames versus {len(shapes)} shapes")
    relative_paths = [
        segmentation_mask_relative_path(video_id, query_id, frame_id)
        for frame_id in frames
    ]
    if len(relative_paths) != len(set(relative_paths)):
        raise ValueError(
            f"duplicate canonical prediction paths for {video_id}/{query_id}")
    import numpy as np

    loaded = [
        load_segmentation_prediction_mask(
            prediction_root, video_id, query_id, frame_id, expected_shape)
        for frame_id, expected_shape in zip(frames, shapes)
    ]
    masks = [item[0] for item in loaded]
    assets = [item[1] for item in loaded]
    try:
        volume = np.stack(masks, axis=0)
    except ValueError as exc:
        raise ValueError(
            f"canonical frame dimensions vary within {video_id}/{query_id}; "
            "video metrics require a rectangular mask volume") from exc
    return volume, {
        "schema_version": 1,
        "prediction_assets_signed": False,
        "mask_count": len(assets),
        "assets_sha256": hash_json(assets),
        "assets": assets,
    }


def summarize_segmentation_prediction_assets(
        expected_pairs: Iterable[tuple[object, object]],
        manifests: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, Any]:
    """Return a deterministic unsigned content snapshot for scored assets."""

    expected = [(str(video), str(query)) for video, query in expected_pairs]
    expected_set = set(expected)
    extra = set(manifests) - expected_set
    if extra:
        raise ValueError(f"prediction asset manifests contain unexpected expressions: {sorted(extra)!r}")

    rows = []
    expression_rows = []
    mask_count = 0
    for pair in expected:
        if pair not in manifests:
            continue
        manifest = manifests[pair]
        assets = manifest.get("assets") if isinstance(manifest, Mapping) else None
        if (not isinstance(manifest, Mapping)
                or manifest.get("schema_version") != 1
                or manifest.get("prediction_assets_signed") is not False
                or not isinstance(assets, list)
                or manifest.get("mask_count") != len(assets)
                or manifest.get("assets_sha256") != hash_json(assets)):
            raise ValueError(f"invalid prediction asset manifest for {pair}")
        for asset in assets:
            if (not isinstance(asset, Mapping)
                    or not isinstance(asset.get("relative_path"), str)
                    or not isinstance(asset.get("frame_id"), str)
                    or not isinstance(asset.get("size_bytes"), int)
                    or asset.get("size_bytes", 0) <= 0
                    or not isinstance(asset.get("sha256"), str)
                    or len(asset["sha256"]) != 64
                    or not isinstance(asset.get("shape"), list)
                    or len(asset["shape"]) != 2):
                raise ValueError(f"invalid prediction asset entry for {pair}: {asset!r}")
        row = {
            "video": pair[0],
            "query": pair[1],
            "assets": assets,
        }
        rows.append(row)
        expression_rows.append({
            "video": pair[0],
            "query": pair[1],
            "mask_count": len(assets),
            "assets_sha256": manifest["assets_sha256"],
        })
        mask_count += len(assets)
    return {
        "prediction_assets_signed": False,
        "scope": "successfully rescored expressions; fixed-zero expressions have no trusted asset claim",
        "expression_count": len(rows),
        "mask_count": mask_count,
        "assets_sha256": hash_json(rows),
        "expressions": expression_rows,
    }


def _stable_value(value: Any) -> Any:
    """Convert loaded annotation objects to a deterministic JSON value."""
    if isinstance(value, Mapping):
        return {str(key): _stable_value(item) for key, item in sorted(
            value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_stable_value(item) for item in value]
    if isinstance(value, bytes):
        import hashlib
        return {
            "__type__": "bytes",
            "size_bytes": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return _stable_value(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        return _stable_value(value.tolist())
    raise TypeError(
        f"unsupported annotation value in segmentation protocol: {type(value).__name__}")


def _walk_path_values(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_path_values(item)


def _referenced_asset_paths(annos: Iterable[Mapping]) -> list[str]:
    """Extract media and external-mask paths from DATASETS annotations."""
    paths: list[str] = []
    for anno in annos:
        for key in ("frames", "image", "images", "image_path", "video", "video_path"):
            if key in anno:
                paths.extend(_walk_path_values(anno[key]))
        for sample in anno.get("samples", []):
            if sample.get("mask_type") in ("image", "sav"):
                paths.extend(_walk_path_values(sample.get("masks")))
    return paths


def dataset_source_assets(dataset_cls: object, dataset: str, split: str,
                          annos: Iterable[Mapping]) -> list[str]:
    """Resolve the raw annotation/GT files that define a loaded split.

    DATASETS loaders expose their source files as class constants. Binding the
    selected constant in addition to the normalized loaded annotations catches
    semantically ignored but evaluator-consumed fields (for example ReVOS
    ``type_id`` and its foreground-mask volume).
    """
    split_key = str(split).lower()
    if split_key in ("train", "training"):
        suffixes = ("TRAIN", "")
    elif split_key == "valid_u":
        suffixes = ("VALID_U", "VALID", "")
    else:
        suffixes = ("VALID", "TEST", "VAL", "")

    paths: list[str] = []
    for prefix in ("META_DICT", "MASK_DICT", "ANNO_FILE"):
        for suffix in suffixes:
            name = f"{prefix}_{suffix}" if suffix else prefix
            value = getattr(dataset_cls, name, None)
            if isinstance(value, (str, os.PathLike)):
                paths.append(os.fspath(value))
                break

    paths.extend(_EVALUATION_EXTRA_ASSETS.get(str(dataset), ()))

    # GroundMoRe selects 20 frames from the complete ordered image directory.
    # Hashing those per-video directories binds both the source content and the
    # file population that determines uniform sampling.
    if str(dataset) == "groundmore":
        for anno in annos:
            frames = [path for path in anno.get("frames", []) if isinstance(path, str)]
            if frames:
                image_dir = Path(frames[0]).expanduser().resolve().parent
                paths.extend((str(image_dir), str(image_dir.parent / "masks")))
    return paths


def _compact_paths(paths: Iterable[str]) -> list[str]:
    """Deduplicate paths and omit children already covered by a bound directory."""
    resolved = sorted({str(Path(path).expanduser().resolve()) for path in paths})
    directories = [Path(path) for path in resolved if Path(path).is_dir()]
    compact: list[str] = []
    for path in resolved:
        candidate = Path(path)
        if any(candidate != parent and parent in candidate.parents for parent in directories):
            continue
        compact.append(path)
    return compact


def build_dataset_binding(*, annos: Iterable[Mapping], source_asset_paths=()) -> dict[str, Any]:
    """Content-bind loaded annotations and every referenced media/GT asset."""
    annos = list(annos)
    normalized_annos = _stable_value(annos)
    asset_paths = _compact_paths([
        *_referenced_asset_paths(annos),
        *[os.fspath(path) for path in source_asset_paths],
    ])
    if not asset_paths:
        raise ValueError("segmentation dataset binding contains no media/GT assets")
    assets = fingerprint_paths(asset_paths)
    return {
        "schema_version": 1,
        "annotation_count": len(annos),
        "annotations_sha256": hash_json(normalized_annos),
        "assets_sha256": assets["sha256"],
        "asset_count": assets["asset_count"],
        "asset_size_bytes": assets["size_bytes"],
        "missing_asset_count": assets["missing_count"],
    }


def _validate_dataset_binding(binding: Mapping) -> None:
    required_hashes = ("annotations_sha256", "assets_sha256")
    if (not isinstance(binding, Mapping)
            or binding.get("schema_version") != 1
            or not isinstance(binding.get("annotation_count"), int)
            or binding.get("annotation_count", 0) <= 0
            or not isinstance(binding.get("asset_count"), int)
            or binding.get("asset_count", 0) <= 0
            or binding.get("missing_asset_count") != 0
            or any(not isinstance(binding.get(key), str) or len(binding[key]) != 64
                   for key in required_hashes)):
        raise ValueError("invalid or incomplete segmentation dataset content binding")


def normalize_expected_pairs(pairs: Iterable[tuple[object, object]]) -> list[list[str]]:
    normalized = [[str(video), str(expression)] for video, expression in pairs]
    keys = [tuple(pair) for pair in normalized]
    if not keys:
        raise ValueError("segmentation inference manifest is empty")
    if len(keys) != len(set(keys)):
        raise ValueError("segmentation inference manifest contains duplicate (vid, qid) pairs")
    return normalized


def build_inference_protocol(*, model_path, dataset, split, sample_frames, num_shards,
                             evaluator_path, expected_pairs, dataset_binding):
    expected = normalize_expected_pairs(expected_pairs)
    _validate_dataset_binding(dataset_binding)
    if int(num_shards) <= 0:
        raise ValueError('num_shards must be positive')
    model = effective_model_provenance(model_path)
    restrictions = sorted(set([
        *model["restrictions"],
        UNSIGNED_PROTOCOL_RESTRICTION,
    ]))
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "kind": "skyanchor_segmentation_inference",
        "model": model,
        "dataset": str(dataset),
        "split": str(split),
        "sample_frames": int(sample_frames),
        "num_shards": int(num_shards),
        "inference_evaluator": fingerprint_path(evaluator_path),
        "protocol_helper": fingerprint_path(__file__),
        "dataset_binding": json.loads(json.dumps(dataset_binding)),
        "expected": {
            "count": len(expected),
            "ids_sha256": hash_json(expected),
            "pairs": expected,
        },
        "unverified_existing_outputs": False,
        "reportable": False,
        "reporting_class": model["reporting_class"],
        "reporting_restrictions": restrictions,
        "provenance_signed": False,
    }
    return {"protocol": protocol, "protocol_fingerprint": hash_json(protocol)}


def initialize_inference_dir(result_dir: str, record: Mapping, *, allow_unverified_existing=False):
    """Install or verify the output contract before any shard writes predictions."""
    existed = os.path.isdir(result_dir)
    existing_entries = sorted(os.listdir(result_dir)) if existed else []
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, PROTOCOL_FILE)

    if not os.path.isfile(path):
        material = [name for name in existing_entries if name != PROTOCOL_FILE]
        value = json.loads(json.dumps(record))
        if material:
            if not allow_unverified_existing:
                raise RuntimeError(
                    f"unidentified outputs already exist in {result_dir}: {material[:10]}. "
                    "Use a fresh directory; --allow-unverified-output-dir is debug-only.")
            value["protocol"]["unverified_existing_outputs"] = True
            value["protocol"]["reportable"] = False
            value["protocol"]["reporting_restrictions"] = sorted(set([
                *value["protocol"].get("reporting_restrictions", []),
                "UNVERIFIED_EXISTING_PREDICTION_OUTPUTS",
            ]))
            value["protocol_fingerprint"] = hash_json(value["protocol"])
        atomic_write_json(path, value)
        return value

    try:
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"unreadable segmentation inference protocol {path}: {exc}") from exc
    compatible_fingerprints = {record.get("protocol_fingerprint")}
    if allow_unverified_existing:
        unverified = json.loads(json.dumps(record))
        unverified["protocol"]["unverified_existing_outputs"] = True
        unverified["protocol"]["reportable"] = False
        unverified["protocol"]["reporting_restrictions"] = sorted(set([
            *unverified["protocol"].get("reporting_restrictions", []),
            "UNVERIFIED_EXISTING_PREDICTION_OUTPUTS",
        ]))
        unverified["protocol_fingerprint"] = hash_json(unverified["protocol"])
        compatible_fingerprints.add(unverified["protocol_fingerprint"])
    if existing.get("protocol_fingerprint") not in compatible_fingerprints:
        raise RuntimeError(
            "segmentation output directory belongs to a different checkpoint/dataset/split/"
            "sampling/evaluator protocol; use a fresh output directory")
    if (existing.get("protocol", {}).get("unverified_existing_outputs")
            and not allow_unverified_existing):
        raise RuntimeError(
            "segmentation output directory contains unidentified legacy files; "
            "use a fresh directory or repeat the debug-only --allow-unverified-output-dir")
    return existing


def validate_inference_dir(result_dir: str, *, dataset: str, split: str, expected_pairs,
                           dataset_binding, allow_unverified=False,
                           require_complete_shards=True):
    """Validate an evaluator is consuming one complete, compatible inference run."""
    expected = normalize_expected_pairs(expected_pairs)
    path = os.path.join(result_dir, PROTOCOL_FILE)
    if not os.path.isfile(path):
        if allow_unverified:
            return None
        raise RuntimeError(
            f"missing {PROTOCOL_FILE} in {result_dir}; legacy outputs require --allow-unverified")
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    protocol = record.get("protocol")
    if not isinstance(protocol, dict) or record.get("protocol_fingerprint") != hash_json(protocol):
        raise RuntimeError(f"invalid or tampered inference protocol: {path}")
    if protocol.get("schema_version") != SCHEMA_VERSION or protocol.get("kind") != \
            "skyanchor_segmentation_inference":
        if allow_unverified:
            return None
        raise RuntimeError(f"unsupported segmentation inference protocol: {path}")
    embedded_model = protocol.get("model")
    if (not isinstance(embedded_model, dict)
            or embedded_model.get("kind") != "effective_model_provenance"
            or embedded_model.get("schema_version")
            != EFFECTIVE_MODEL_PROVENANCE_SCHEMA_VERSION
            or not isinstance(embedded_model.get("runtime_implementation"), dict)
            or embedded_model["runtime_implementation"].get("kind")
            != "skyanchor_runtime_model_implementation"):
        raise RuntimeError("inference protocol lacks effective model provenance")
    expected_restrictions = sorted(set([
        *embedded_model.get("restrictions", []),
        UNSIGNED_PROTOCOL_RESTRICTION,
        *(["UNVERIFIED_EXISTING_PREDICTION_OUTPUTS"]
          if protocol.get("unverified_existing_outputs") else []),
    ]))
    if (protocol.get("reportable") is not False
            or protocol.get("provenance_signed") is not False
            or embedded_model.get("reportable") is not False
            or protocol.get("reporting_class") != embedded_model.get("reporting_class")
            or protocol.get("reporting_restrictions") != expected_restrictions):
        raise RuntimeError(
            "inference protocol has inconsistent model reportability/restrictions")
    if protocol.get("dataset") != dataset:
        raise RuntimeError(
            f"inference protocol dataset mismatch: expected {dataset!r}, "
            f"found {protocol.get('dataset')!r}")
    embedded_helper = protocol.get("protocol_helper")
    current_helper = fingerprint_path(__file__)
    if (not isinstance(embedded_helper, dict)
            or embedded_helper.get("sha256") != current_helper.get("sha256")):
        raise RuntimeError(
            "inference protocol helper content does not match the current verifier; "
            "rerun inference with this source tree")
    if protocol.get("split") != str(split):
        raise RuntimeError(
            f"inference protocol split mismatch: expected {str(split)!r}, "
            f"found {protocol.get('split')!r}")
    embedded_binding = protocol.get("dataset_binding")
    if not isinstance(embedded_binding, dict):
        if allow_unverified:
            return None
        raise RuntimeError("inference protocol is missing its dataset content binding")
    try:
        _validate_dataset_binding(embedded_binding)
        _validate_dataset_binding(dataset_binding)
    except ValueError as exc:
        raise RuntimeError(f"invalid segmentation dataset content binding: {exc}") from exc
    if hash_json(embedded_binding) != hash_json(dataset_binding):
        raise RuntimeError(
            "inference protocol annotation/media/GT content does not match the current dataset split")
    embedded = protocol.get("expected", {})
    if (embedded.get("count") != len(expected)
            or embedded.get("ids_sha256") != hash_json(expected)
            or embedded.get("pairs") != expected):
        raise RuntimeError("inference protocol expected IDs do not match the evaluation manifest")
    if protocol.get("unverified_existing_outputs") and not allow_unverified:
        raise RuntimeError(
            "inference directory was initialized over unidentified existing files; "
            "use a clean run or explicitly pass --allow-unverified")
    if require_complete_shards:
        _validate_complete_shards(result_dir, record, expected)
    return record


def _validate_complete_shards(result_dir: str, record: Mapping, expected: list[list[str]]) -> None:
    """Require every declared inference shard to finish its exact ID partition."""
    protocol = record["protocol"]
    num_shards = protocol.get("num_shards")
    if not isinstance(num_shards, int) or num_shards <= 0:
        raise RuntimeError("inference protocol has an invalid num_shards value")

    shard_re = re.compile(r"^inference_shard_(\d+)\.json$")
    failure_re = re.compile(r"^failed_(\d+)\.json$")
    observed_shards = {int(match.group(1)) for name in os.listdir(result_dir)
                       if (match := shard_re.fullmatch(name))}
    observed_failures = {int(match.group(1)) for name in os.listdir(result_dir)
                         if (match := failure_re.fullmatch(name))}
    required = set(range(num_shards))
    if observed_shards != required or observed_failures != required:
        raise RuntimeError(
            "incomplete or stale inference shard manifests: "
            f"required={sorted(required)}, shard_manifests={sorted(observed_shards)}, "
            f"failure_manifests={sorted(observed_failures)}")

    declared_failed: list[tuple[str, str]] = []
    for index in range(num_shards):
        path = os.path.join(result_dir, f"inference_shard_{index}.json")
        with open(path, encoding="utf-8") as handle:
            shard = json.load(handle)
        shard_expected = expected[index::num_shards]
        if (shard.get("protocol_fingerprint") != record["protocol_fingerprint"]
                or shard.get("chunk") != num_shards
                or shard.get("index") != index
                or shard.get("expected_pairs") != shard_expected
                or shard.get("processed_pairs") != shard_expected
                or shard.get("complete") is not True):
            raise RuntimeError(f"incomplete or incompatible inference shard manifest: {path}")
        failed = shard.get("failed_pairs")
        if not isinstance(failed, list):
            raise RuntimeError(f"invalid failed_pairs in inference shard manifest: {path}")
        for pair in failed:
            if not isinstance(pair, list) or len(pair) != 2:
                raise RuntimeError(f"invalid failed pair in inference shard manifest: {path}: {pair!r}")
            declared_failed.append((str(pair[0]), str(pair[1])))

    from skyanchor.eval.failure_protocol import load_inference_failures
    actual_failed = load_inference_failures(result_dir, expected_pairs=map(tuple, expected))
    if len(declared_failed) != len(set(declared_failed)) or set(declared_failed) != set(actual_failed):
        raise RuntimeError(
            "inference shard failed_pairs do not match the atomic failed_<rank>.json manifests")
