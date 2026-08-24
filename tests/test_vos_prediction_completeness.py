import hashlib
import queue

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("pycocotools")

from skyanchor.eval import eval_seg
from skyanchor.eval.segmentation_protocol import (
    load_complete_segmentation_predictions,
    load_segmentation_prediction_mask,
    segmentation_mask_path,
    segmentation_mask_relative_path,
    summarize_segmentation_prediction_assets,
)


def _write_mask(root, video, query_id, frame, mask):
    path = segmentation_mask_path(str(root), video, query_id, frame)
    path_obj = root / segmentation_mask_relative_path(video, query_id, frame)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    assert path == str(path_obj)
    assert cv2.imwrite(path, np.asarray(mask, dtype=np.uint8))
    return path_obj


def test_complete_prediction_loader_reads_and_fingerprints_every_canonical_png(tmp_path):
    frames = ['00000.jpg', '00001.jpg', '00002.jpg']
    paths = []
    for index, frame in enumerate(frames):
        paths.append(_write_mask(
            tmp_path, 'video', 'query', frame, np.full((4, 5), index)))

    masks, manifest = load_complete_segmentation_predictions(
        str(tmp_path), 'video', 'query', frames, [(4, 5)] * len(frames))
    assert masks.shape == (3, 4, 5)
    assert [int(mask[0, 0]) for mask in masks] == [0, 1, 2]
    assert manifest['prediction_assets_signed'] is False
    assert manifest['mask_count'] == len(frames)
    for frame, path, asset in zip(frames, paths, manifest['assets']):
        assert asset['relative_path'] == segmentation_mask_relative_path(
            'video', 'query', frame)
        payload = path.read_bytes()
        assert asset['size_bytes'] == len(payload)
        assert asset['sha256'] == hashlib.sha256(payload).hexdigest()
        assert asset['shape'] == [4, 5]

    snapshot = summarize_segmentation_prediction_assets(
        [('video', 'query')], {('video', 'query'): manifest})
    assert snapshot['prediction_assets_signed'] is False
    assert snapshot['expression_count'] == 1
    assert snapshot['mask_count'] == len(frames)
    assert len(snapshot['assets_sha256']) == 64


@pytest.mark.parametrize('missing_index', [1, 2])
def test_eval_seg_missing_gt_empty_middle_or_last_frame_zeros_expression(
        tmp_path, monkeypatch, missing_index):
    """Deleting an absence-frame PNG must not earn empty/empty J/F credit."""

    frames = ['00000.jpg', '00001.jpg', '00002.jpg']
    monkeypatch.setattr(eval_seg, 'exp_dict', {
        'video': {
            'frames': frames,
            'expressions': {'query': {'anno_id': ['0']}},
        },
    }, raising=False)
    # Every canonical GT frame is target-absent.  The historical evaluator
    # silently substituted an empty prediction for a missing middle/last PNG
    # and therefore awarded perfect empty/empty metrics for that frame.
    monkeypatch.setattr(
        eval_seg, 'mask_dict', {'0': [None, None, None]}, raising=False)
    for index, frame in enumerate(frames):
        if index != missing_index:
            _write_mask(tmp_path, 'video', 'query', frame, np.zeros((4, 5)))

    tasks = queue.Queue()
    tasks.put(('video', 'query'))
    tasks.put(None)
    output, errors, assets = {}, {}, {}
    eval_seg.eval_queue(
        tasks,
        0,
        output,
        errors,
        assets,
        str(tmp_path),
        {},
        {('video', 'query'): [(4, 5)] * len(frames)},
    )

    assert output[('video', 'query')] == [0.0, 0.0]
    assert 'missing prediction PNG' in errors[('video', 'query')]
    assert ('video', 'query') not in assets


def test_prediction_loader_rejects_symlinked_png(tmp_path):
    target = tmp_path / 'outside.png'
    assert cv2.imwrite(str(target), np.zeros((4, 5), dtype=np.uint8))
    path = tmp_path / segmentation_mask_relative_path('video', 'query', 'frame')
    path.parent.mkdir(parents=True)
    path.symlink_to(target)

    with pytest.raises(ValueError, match='must not be a symlink'):
        load_segmentation_prediction_mask(
            str(tmp_path), 'video', 'query', 'frame', (4, 5))


def test_prediction_loader_rejects_unreadable_png(tmp_path):
    path = tmp_path / segmentation_mask_relative_path('video', 'query', 'frame')
    path.parent.mkdir(parents=True)
    path.write_bytes(b'not a PNG')

    with pytest.raises(ValueError, match='unreadable prediction PNG'):
        load_segmentation_prediction_mask(
            str(tmp_path), 'video', 'query', 'frame', (4, 5))


def test_prediction_loader_rejects_wrong_canonical_shape(tmp_path):
    _write_mask(tmp_path, 'video', 'query', 'frame', np.zeros((3, 5)))

    with pytest.raises(ValueError, match='prediction shape mismatch'):
        load_segmentation_prediction_mask(
            str(tmp_path), 'video', 'query', 'frame', (4, 5))
