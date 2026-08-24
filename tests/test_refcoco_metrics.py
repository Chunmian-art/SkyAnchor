import pytest


np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("pycocotools")

from skyanchor.eval.refcoco_protocol import (load_refcoco_prediction_mask,
                                             prediction_box,
                                             refcoco_mask_path,
                                             summarize_refcoco_prediction_assets)


def test_prediction_bbox_keeps_all_foreground_pixels():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    mask[1, 30] = 1

    # A distant one-pixel false positive must expand the scored box; evaluator-
    # side connected-component filtering would silently hide that model error.
    assert prediction_box(mask) == [10.0, 1.0, 31.0, 20.0]


def test_prediction_mask_loader_binds_exact_bytes_and_rejects_symlink(tmp_path):
    import cv2

    path = refcoco_mask_path(str(tmp_path), "video", "query")
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True)
    mask = np.zeros((8, 9), dtype=np.uint8)
    mask[2:5, 3:7] = 255
    assert cv2.imwrite(str(path), mask)

    loaded, descriptor = load_refcoco_prediction_mask(
        str(tmp_path), "video", "query", (8, 9))
    assert loaded.sum() == 12
    snapshot = summarize_refcoco_prediction_assets([descriptor])
    assert snapshot["record_count"] == 1
    assert snapshot["scored_prediction_count"] == 1
    assert len(snapshot["sha256"]) == 64

    target = tmp_path / "target.png"
    path.replace(target)
    path.symlink_to(target)
    with pytest.raises(ValueError, match="symlinked"):
        load_refcoco_prediction_mask(
            str(tmp_path), "video", "query", (8, 9))
