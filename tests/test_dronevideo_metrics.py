import json
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("pycocotools")
pytest.importorskip("skimage")

from eval import eval_dronevideo as level2_eval
from eval import eval_dronevideo_level1 as level1_eval
from eval.eval_dronevideo import (
    compute_boundary_f,
    eval_one_prediction,
    validate_prediction_frame_count,
)
from eval.eval_dronevideo_level1 import (
    build_query_name_conditioned_question,
    normalize_answer,
    remove_supplied_target_phrase,
)
from skyanchor.eval.dronevideo_protocol import ProtocolError
from skyanchor.eval.eval_seg import f_measure


def test_dronevideo_boundary_f_is_the_shared_davis_implementation():
    gt = np.zeros((32, 32), dtype=np.uint8)
    pred = np.zeros_like(gt)
    gt[8:20, 9:21] = 1
    pred[9:21, 10:22] = 1

    assert compute_boundary_f(pred, gt) == pytest.approx(f_measure(pred, gt, bound_th=0.008))


def test_missing_prediction_frame_is_scored_instead_of_dropped():
    gt_mask = np.zeros((8, 8), dtype=np.uint8)
    gt_mask[2:6, 2:6] = 1
    item = {
        "obj_data": {
            1: {
                "video_height": 8,
                "video_width": 8,
                "masks": {"mask": gt_mask},
            }
        },
        "eval_frames": [0, 1],
        "video_size": (8, 8),
    }

    def decode(mask):
        return mask

    # Only one output is returned for two expected sampled frames. The second
    # frame must still contribute an all-zero prediction to the denominator.
    scores = eval_one_prediction(
        torch.zeros((1, 8, 8), dtype=torch.bool),
        item,
        inds=[0, 1],
        rle_decode=decode,
    )
    assert scores[4] == 1  # one positive frame contributes to headline J/F
    assert scores[6] == 1  # the absent frame contributes to FP diagnostics


def test_constant_empty_predictor_cannot_score_from_absence_frames():
    gt_mask = np.zeros((8, 8), dtype=np.uint8)
    gt_mask[2:6, 2:6] = 1
    item = {
        "obj_data": {
            1: {
                "video_height": 8,
                "video_width": 8,
                "masks": {"mask": gt_mask},
            }
        },
        "eval_frames": list(range(16)),
        "video_size": (8, 8),
    }

    scores = eval_one_prediction(
        torch.zeros((16, 8, 8), dtype=torch.bool),
        item,
        inds=list(range(16)),
        rle_decode=lambda mask: mask,
    )
    assert scores[0] == 0  # J is scored on the positive frame, not 15 empty frames
    assert scores[1] == 0  # F likewise cannot receive 15 empty-empty rewards
    assert scores[4] == 1
    assert scores[6] == 15


def test_false_positive_on_absent_frame_penalizes_headline_metrics():
    gt_mask = np.zeros((8, 8), dtype=np.uint8)
    gt_mask[2:6, 2:6] = 1
    item = {
        "obj_data": {
            1: {
                "video_height": 8,
                "video_width": 8,
                "masks": {"mask": gt_mask},
            }
        },
        "eval_frames": [0, 1],
        "video_size": (8, 8),
    }
    predictions = torch.zeros((2, 8, 8), dtype=torch.bool)
    predictions[0, 2:6, 2:6] = True  # perfect positive-frame prediction
    predictions[1] = True  # invalid full-frame prediction while target is absent

    scores = eval_one_prediction(
        predictions,
        item,
        inds=[0, 1],
        rle_decode=lambda mask: mask,
    )
    assert scores[0] == pytest.approx(0.5)
    assert scores[1] == pytest.approx(0.5)
    assert scores[4] == 1
    assert scores[6] == 1
    assert scores[7] == 1


def test_segmentation_frame_count_rejects_missing_and_extra():
    assert validate_prediction_frame_count(8, 8) == 0
    with pytest.raises(ProtocolError, match="missing_seg_frames"):
        validate_prediction_frame_count(6, 8)
    with pytest.raises(ProtocolError, match="extra_seg_frames"):
        validate_prediction_frame_count(9, 8)


def test_level1_plain_response_is_not_rewritten_as_segmentation_target():
    answer = "The <ref>car</ref> is red and rectangular."
    assert normalize_answer(answer) == answer


def test_level1_resolves_empty_ref_and_removes_category_from_headline_text():
    question = build_query_name_conditioned_question(
        "What are the attributes of <ref></ref>?", "red car"
    )
    assert question == "What are the attributes of red car?"
    assert '<ref>' not in question
    assert remove_supplied_target_phrase("The red car is glossy and rectangular.", "red car") == (
        "is glossy and rectangular."
    )
    assert remove_supplied_target_phrase("red car", "red car") == ""


def test_level2_missing_assets_fail_closed_with_fixed_denominator(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"checkpoint")
    testset = tmp_path / "testset.json"
    testset.write_text(json.dumps([{
        "vid": "missing-video",
        "data_type": "seg_video",
        "video_path": "missing-video.mp4",
        "samples": [{
            "qid": "7",
            "query": "car",
            "conversations": [[
                {"from": "human", "value": "Segment the car."},
                {"from": "gpt", "value": "car"},
            ]],
        }],
    }]))
    result_dir = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "eval_dronevideo.py",
        "--model", str(model),
        "--gpus", "0",
        "--testset", str(testset),
        "--vid-root", str(tmp_path / "videos"),
        "--pkl-root", str(tmp_path / "masks"),
        "--result-dir", str(result_dir),
    ])

    with pytest.raises(ProtocolError, match="Fail-closed evaluation"):
        level2_eval.main()

    summary = json.loads((result_dir / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["official"] is False
    assert summary["denominator_objects"] == 1
    assert summary["coverage"] == 0
    assert summary["J"] == 0


def test_task_specific_manifest_types_are_fail_closed(tmp_path):
    base_entry = {
        "vid": "v",
        "video_path": "v.mp4",
        "samples": [{
            "qid": "1",
            "query": "car",
            "conversations": [[
                {"from": "human", "value": "Describe <ref></ref>."},
                {"from": "gpt", "value": "answer"},
            ]],
        }],
    }
    manifest = tmp_path / "manifest.json"

    manifest.write_text(json.dumps([dict(base_entry, data_type="ref_video")]))
    with pytest.raises(ProtocolError, match="Level2 requires data_type='seg_video'"):
        level2_eval.collect_eval_samples(str(manifest), str(tmp_path), str(tmp_path))

    manifest.write_text(json.dumps([dict(base_entry, data_type="seg_video")]))
    with pytest.raises(ProtocolError, match="Level1 requires data_type='ref_video'"):
        level1_eval.collect_level1_samples(str(manifest), str(tmp_path))

    manifest.write_text(json.dumps([base_entry]))
    with pytest.raises(ProtocolError, match="missing data_type"):
        level2_eval.collect_eval_samples(str(manifest), str(tmp_path), str(tmp_path))
    assert level2_eval.collect_eval_samples(
        str(manifest), str(tmp_path), str(tmp_path), allow_missing_data_type=True
    )
