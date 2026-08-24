import hashlib

import pytest

np = pytest.importorskip("numpy")

from skyanchor.eval.pixelqa_protocol import (MASK_ENCODING,
                                             compute_volume_iou_dice,
                                             load_pixelqa_mask_asset,
                                             pixelqa_mask_relative_path,
                                             save_pixelqa_mask_asset)


def _record(metadata):
    return {
        "eval_dataset": "videorefer_bench_q",
        "eval_split": "test",
        "eval_index": 7,
        "eval_id": "videorefer_bench_q:7",
        **metadata,
    }


def test_pixelqa_mask_asset_round_trip_is_binary_atomic_and_deterministic(tmp_path):
    raw = np.array(
        [[[[0, 2], [-1, 0]], [[3, 0], [0, 1]]]], dtype=np.int16)
    metadata = save_pixelqa_mask_asset(
        str(tmp_path),
        dataset="videorefer_bench_q",
        split="test",
        eval_index=7,
        eval_id="videorefer_bench_q:7",
        masks=raw,
    )
    expected_relative = pixelqa_mask_relative_path(
        "videorefer_bench_q", "test", 7, "videorefer_bench_q:7")
    assert metadata["prediction_mask_asset"] == expected_relative
    assert metadata["prediction_mask_encoding"] == MASK_ENCODING
    assert metadata["prediction_mask_shape"] == [1, 2, 2, 2]
    assert not list(tmp_path.rglob("*.tmp.*"))

    loaded = load_pixelqa_mask_asset(
        str(tmp_path), _record(metadata), expected_shape=(1, 2, 2, 2))
    assert loaded.dtype == np.bool_
    assert loaded.tolist() == [[[[False, True], [False, False]],
                                [[True, False], [False, True]]]]


def test_pixelqa_mask_asset_rejects_path_forgery_and_content_tampering(tmp_path):
    metadata = save_pixelqa_mask_asset(
        str(tmp_path), dataset="videorefer_bench_q", split="test",
        eval_index=7, eval_id="videorefer_bench_q:7",
        masks=np.zeros((1, 2, 2, 2), dtype=np.uint8))

    forged = _record(dict(metadata, prediction_mask_asset="../outside.npz"))
    with pytest.raises(ValueError, match="path mismatch"):
        load_pixelqa_mask_asset(str(tmp_path), forged, expected_shape=(1, 2, 2, 2))

    asset = tmp_path / metadata["prediction_mask_asset"]
    with asset.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_pixelqa_mask_asset(
            str(tmp_path), _record(metadata), expected_shape=(1, 2, 2, 2))


def test_pixelqa_mask_asset_rejects_pickle_and_symlink_escape(tmp_path):
    relative = pixelqa_mask_relative_path(
        "videorefer_bench_q", "test", 7, "videorefer_bench_q:7")
    asset = tmp_path / relative
    asset.parent.mkdir(parents=True)
    with asset.open("wb") as stream:
        np.savez_compressed(stream, masks=np.array([[object()]], dtype=object))
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    metadata = {
        "prediction_mask_asset": relative,
        "prediction_mask_encoding": MASK_ENCODING,
        "prediction_mask_sha256": digest,
        "prediction_mask_shape": [1, 2, 2, 2],
    }
    with pytest.raises(ValueError, match="unreadable safe PixelQA mask NPZ"):
        load_pixelqa_mask_asset(
            str(tmp_path), _record(metadata), expected_shape=(1, 2, 2, 2))

    asset.unlink()
    outside = tmp_path.parent / (tmp_path.name + "-outside.npz")
    with outside.open("wb") as stream:
        np.savez_compressed(stream, masks=np.zeros((1, 2, 2, 2), dtype=np.uint8))
    asset.symlink_to(outside)
    metadata["prediction_mask_sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="symlink|outside the prediction root"):
        load_pixelqa_mask_asset(
            str(tmp_path), _record(metadata), expected_shape=(1, 2, 2, 2))
    outside.unlink()


def test_pixelqa_volume_metrics_are_recomputed_and_failures_are_fixed_zero():
    gt = np.array([[[[1, 1], [0, 0]]], [[[1, 0], [0, 0]]]], dtype=bool)
    pred = np.array([[[[1, 0], [1, 0]]], [[[1, 0], [0, 0]]]], dtype=bool)
    ious, dices = compute_volume_iou_dice(pred, gt)
    assert ious == pytest.approx([1 / 3, 1.0])
    assert dices == pytest.approx([0.5, 1.0])

    failed_ious, failed_dices = compute_volume_iou_dice(pred, gt, failed=True)
    assert failed_ious == [0.0, 0.0]
    assert failed_dices == [0.0, 0.0]
