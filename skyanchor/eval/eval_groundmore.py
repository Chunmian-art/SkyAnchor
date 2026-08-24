# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import traceback
import warnings

import cv2
import nncore
import numpy as np
from PIL import Image

from skyanchor.dataset.hybrid import DATASETS
from skyanchor.eval.dronevideo_protocol import fingerprint_path
from skyanchor.eval.failure_protocol import load_inference_failures
from skyanchor.eval.segmentation_protocol import (
    build_dataset_binding,
    dataset_source_assets,
    load_complete_segmentation_predictions,
    summarize_segmentation_prediction_assets,
    validate_inference_dir,
)
from skyanchor.eval.validation import validate_expected_keys

NUM_WOEKERS = 128

warnings.filterwarnings("ignore", category=RuntimeWarning)


def db_statistics(per_frame_values):
    """ Compute mean,recall and decay from per-frame evaluation.
    Arguments:
        per_frame_values (ndarray): per-frame evaluation

    Returns:
        M,O,D (float,float,float):
            return evaluation statistics: mean,recall,decay.
    """

    # strip off nan values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        M = np.nanmean(per_frame_values)
        O = np.nanmean(per_frame_values > 0.5)

    N_bins = 4
    ids = np.round(np.linspace(1, len(per_frame_values), N_bins + 1) + 1e-10) - 1
    ids = ids.astype(np.uint8)

    D_bins = [per_frame_values[ids[i]:ids[i + 1] + 1] for i in range(0, 4)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        D = np.nanmean(D_bins[0]) - np.nanmean(D_bins[3])

    return M, O, D


def db_eval_iou(annotation, segmentation, void_pixels=None):
    """ Compute region similarity as the Jaccard Index.
    Arguments:
        annotation   (ndarray): binary annotation   map.
        segmentation (ndarray): binary segmentation map.
        void_pixels  (ndarray): optional mask with void pixels

    Return:
        jaccard (float): region similarity
    """
    assert annotation.shape == segmentation.shape, \
        f'Annotation({annotation.shape}) and segmentation:{segmentation.shape} dimensions do not match.'
    annotation = annotation.astype(bool)
    segmentation = segmentation.astype(bool)

    if void_pixels is not None:
        assert annotation.shape == void_pixels.shape, \
            f'Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.'
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(segmentation)

    # Intersection between all sets
    inters = np.sum((segmentation & annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    union = np.sum((segmentation | annotation) & np.logical_not(void_pixels), axis=(-2, -1))

    j = inters / union
    if j.ndim == 0:
        j = 1 if np.isclose(union, 0) else j
    else:
        j[np.isclose(union, 0)] = 1
    return j


def db_eval_boundary(annotation, segmentation, void_pixels=None, bound_th=0.008):
    assert annotation.shape == segmentation.shape
    if void_pixels is not None:
        assert annotation.shape == void_pixels.shape
    if annotation.ndim == 3:
        n_frames = annotation.shape[0]
        f_res = np.zeros(n_frames)
        for frame_id in range(n_frames):
            void_pixels_frame = None if void_pixels is None else void_pixels[
                frame_id,
                :,
                :,
            ]
            f_res[frame_id] = f_measure(
                segmentation[
                    frame_id,
                    :,
                    :,
                ], annotation[frame_id, :, :], void_pixels_frame, bound_th=bound_th)
    elif annotation.ndim == 2:
        f_res = f_measure(segmentation, annotation, void_pixels, bound_th=bound_th)
    else:
        raise ValueError(f'db_eval_boundary does not support tensors with {annotation.ndim} dimensions')
    return f_res


def f_measure(foreground_mask, gt_mask, void_pixels=None, bound_th=0.008):
    """
    Compute mean,recall and decay from per-frame evaluation.
    Calculates precision/recall for boundaries between foreground_mask and
    gt_mask using morphological operators to speed it up.

    Arguments:
        foreground_mask (ndarray): binary segmentation image.
        gt_mask         (ndarray): binary annotated image.
        void_pixels     (ndarray): optional mask with void pixels

    Returns:
        F (float): boundaries F-measure
    """
    assert np.atleast_3d(foreground_mask).shape[2] == 1
    if void_pixels is not None:
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(foreground_mask).astype(bool)

    bound_pix = bound_th if bound_th >= 1 else \
        np.ceil(bound_th * np.linalg.norm(foreground_mask.shape))

    # Get the pixel boundaries of both masks
    fg_boundary = _seg2bmap(foreground_mask * np.logical_not(void_pixels))
    gt_boundary = _seg2bmap(gt_mask * np.logical_not(void_pixels))

    from skimage.morphology import disk

    # fg_dil = binary_dilation(fg_boundary, disk(bound_pix))
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))
    # gt_dil = binary_dilation(gt_boundary, disk(bound_pix))
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))

    # Get the intersection
    gt_match = gt_boundary * fg_dil
    fg_match = fg_boundary * gt_dil

    # Area of the intersection
    n_fg = np.sum(fg_boundary)
    n_gt = np.sum(gt_boundary)

    # % Compute precision and recall
    if n_fg == 0 and n_gt > 0:
        precision = 1
        recall = 0
    elif n_fg > 0 and n_gt == 0:
        precision = 0
        recall = 1
    elif n_fg == 0 and n_gt == 0:
        precision = 1
        recall = 1
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)

    # Compute F measure
    if precision + recall == 0:
        F = 0
    else:
        F = 2 * precision * recall / (precision + recall)

    return F


def _seg2bmap(seg, width=None, height=None):
    """
    From a segmentation, compute a binary boundary map with 1 pixel wide
    boundaries.  The boundary pixels are offset by 1/2 pixel towards the
    origin from the actual segment boundary.
    Arguments:
        seg     : Segments labeled from 1..k.
        width	  :	Width of desired bmap  <= seg.shape[1]
        height  :	Height of desired bmap <= seg.shape[0]
    Returns:
        bmap (ndarray):	Binary boundary map.
     David Martin <dmartin@eecs.berkeley.edu>
     January 2003
    """

    seg = seg.astype(bool)
    seg[seg > 0] = 1

    assert np.atleast_3d(seg).shape[2] == 1

    width = seg.shape[1] if width is None else width
    height = seg.shape[0] if height is None else height

    h, w = seg.shape[:2]

    ar1 = float(width) / float(height)
    ar2 = float(w) / float(h)

    assert not (width > w | height > h | abs(ar1 - ar2) >
                0.01), "Can" "t convert %dx%d seg to %dx%d bmap." % (w, h, width, height)

    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)

    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]

    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0

    if w == width and h == height:
        bmap = b
    else:
        bmap = np.zeros((height, width))
        for x in range(w):
            for y in range(h):
                if b[y, x]:
                    j = 1 + math.floor((y - 1) + height / h)
                    i = 1 + math.floor((x - 1) + width / h)
                    bmap[j, i] = 1

    return bmap


def time_str_to_seconds(time_str):
    """Converts a time string to seconds."""
    parts = time_str.split(":")
    parts = [int(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def parse_obj_ids(value):
    """Parse the benchmark's comma-separated single- or multi-object IDs."""
    try:
        obj_ids = [int(item.strip()) for item in str(value).split(',') if item.strip()]
    except ValueError as exc:
        raise ValueError(f'invalid GroundMoRe obj_id value: {value!r}') from exc
    if not obj_ids or len(obj_ids) != len(set(obj_ids)):
        raise ValueError(f'obj_id must contain unique integer IDs: {value!r}')
    return obj_ids


def eval_queue(q, rank, out_dict, error_dict, asset_dict, pred_path, video_root,
               failed_pairs):
    while True:
        task = q.get()
        if task is None:
            break
        video, exp_idx, exp_id = task

        expressions = metadata[video]["questions"]
        expression_list = list(expressions.keys())
        pair = (str(video), str(exp_id))
        q_type = expressions[exp_id].get("q_type", "unknown")
        try:
            if expression_list[exp_idx] != exp_id:
                raise ValueError(
                    f'expression index/key mismatch: index {exp_idx} resolves to '
                    f'{expression_list[exp_idx]!r}, queued {exp_id!r}')
            if pair in failed_pairs:
                raise RuntimeError(f'inference failure: {failed_pairs[pair]}')

            clip_start = video[-9:].split("_")[0][:2] + ":" + video[-9:].split("_")[0][2:]
            obj_ids = parse_obj_ids(expressions[exp_id]["obj_id"])
            start = expressions[exp_id]["action_start"]
            end = expressions[exp_id]["action_end"]
            action_start = (time_str_to_seconds(start) - time_str_to_seconds(clip_start)) * 6
            action_end = (time_str_to_seconds(end) - time_str_to_seconds(clip_start)) * 6 - 1

            frame_dir = os.path.join(video_root, video, "images")
            if not os.path.isdir(frame_dir):
                raise FileNotFoundError(f'missing frame directory: {frame_dir}')
            raw_frames = nncore.ls(frame_dir, ext='jpg')
            raw_frames.sort(key=lambda p: int(re.sub(r'^\D*', '', nncore.pure_name(p))))
            if not raw_frames:
                raise FileNotFoundError(f'no JPG frames found: {frame_dir}')
            has_frm = nncore.pure_name(raw_frames[0]).startswith('frame_')
            sample_indices = np.linspace(0, len(raw_frames) - 1, num=20, dtype=int)
            if len(sample_indices) != 20:
                raise RuntimeError('canonical GroundMoRe sampling did not produce 20 frames')

            canonical_shapes = []
            for index in sample_indices:
                source_frame_path = raw_frames[index]
                if (not os.path.isabs(source_frame_path)
                        and not os.path.exists(source_frame_path)):
                    source_frame_path = os.path.join(frame_dir, source_frame_path)
                source_frame = cv2.imread(source_frame_path, cv2.IMREAD_COLOR)
                if source_frame is None:
                    raise FileNotFoundError(
                        f'canonical source frame is unreadable: {source_frame_path}')
                canonical_shapes.append(tuple(int(value) for value in source_frame.shape[:2]))
            if len(set(canonical_shapes)) != 1:
                raise ValueError(
                    f'canonical frame dimensions vary for {video}/{exp_id}; '
                    'video metrics require a rectangular volume')
            origin_h, origin_w = canonical_shapes[0]
            mask_ids = [
                "frame_" + str(index).zfill(6) + ".png"
                if has_frm else str(index).zfill(7) + ".png"
                for index in sample_indices
            ]
            all_pred_masks, prediction_assets = load_complete_segmentation_predictions(
                pred_path, video, exp_id, mask_ids, canonical_shapes)
            all_pred_masks = (all_pred_masks > 0).astype(np.uint8)

            mask_dir = os.path.join(video_root, video, "masks")
            gt_masks_list = []
            for index, mask_id in zip(sample_indices, mask_ids):
                if action_start <= index <= action_end:
                    mask_path = os.path.join(mask_dir, mask_id)
                    if os.path.exists(mask_path):
                        raw_mask = np.array(Image.open(mask_path).convert('P'))
                        if raw_mask.shape != (origin_h, origin_w):
                            raise ValueError(
                                f'ground-truth shape mismatch for {mask_path}: '
                                f'expected {(origin_h, origin_w)}, got {raw_mask.shape}')
                    else:
                        # The publisher's protocol treats unannotated sampled
                        # frames inside the action interval as target-absent.
                        raw_mask = np.zeros((origin_h, origin_w), dtype=np.int32)
                    gt_mask = np.isin(raw_mask, obj_ids).astype(np.float32)
                else:
                    gt_mask = np.zeros((origin_h, origin_w), dtype=np.float32)
                gt_masks_list.append(gt_mask)
            gt_masks = np.stack(gt_masks_list, axis=0)

            j_metric = db_eval_iou(gt_masks, all_pred_masks)
            f_metric = db_eval_boundary(gt_masks, all_pred_masks)
            [JM, _, _] = db_statistics(j_metric)
            [FM, _, _] = db_statistics(f_metric)
            if not np.isfinite(JM) or not np.isfinite(FM):
                raise ValueError(f'non-finite GroundMoRe metrics: J={JM}, F={FM}')
            out_dict[pair] = [float(JM), float(FM), q_type]
            asset_dict[pair] = prediction_assets
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            print(f'error: {video}/{exp_id}: {reason}\n{traceback.format_exc()}')
            out_dict[pair] = [0.0, 0.0, q_type]
            error_dict[pair] = reason


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pred_path')
    parser.add_argument(
        '--split', required=True,
        help='Exact DATASETS split used by infer_seg.py; reportable GroundMoRe uses valid.')
    parser.add_argument(
        '--allow-unverified', action='store_true',
        help='Debug only: evaluate legacy outputs without a verified inference_protocol.json.')
    args = parser.parse_args()
    if args.split != 'valid' and not args.allow_unverified:
        raise RuntimeError(
            'eval_groundmore.py scores the valid/test sources; reportable evaluation requires '
            '--split valid. Other split labels are debug-only and require --allow-unverified.')

    # load data
    video_root = "data/groundmore/annotations"
    meta_file = "data/groundmore/test_v2.json"

    with open(meta_file, "r") as f:
        metadata = json.load(f)["videos"]

    video_list = list(metadata.keys())

    queue = mp.Queue()

    shared_metadata = mp.Manager().dict(metadata)
    output_dict = mp.Manager().dict()
    error_dict = mp.Manager().dict()
    asset_dict = mp.Manager().dict()

    expected_pairs = []
    for video in video_list:
        expressions = metadata[video]["questions"]
        expression_list = list(expressions.keys())
        num_expressions = len(expression_list)
        for exp_idx in range(num_expressions):
            exp_id = expression_list[exp_idx]
            pair = (str(video), str(exp_id))
            expected_pairs.append(pair)
            queue.put((video, exp_idx, exp_id))

    protocol_annos = DATASETS.get('groundmore').load_annos(split=args.split)
    dataset_binding = build_dataset_binding(
        annos=protocol_annos,
        source_asset_paths=dataset_source_assets(
            DATASETS.get('groundmore'), 'groundmore', args.split, protocol_annos))
    inference_protocol = validate_inference_dir(
        args.pred_path,
        dataset='groundmore',
        split=args.split,
        expected_pairs=expected_pairs,
        dataset_binding=dataset_binding,
        allow_unverified=args.allow_unverified,
        require_complete_shards=not args.allow_unverified)
    inference_contract = None if inference_protocol is None else inference_protocol['protocol']
    reporting_restrictions = (
        ['UNVERIFIED_SEGMENTATION_INFERENCE_PROTOCOL']
        if inference_contract is None else list(inference_contract['reporting_restrictions']))
    reportable = (
        not args.allow_unverified
        and inference_contract is not None
        and inference_contract['reportable'] is True)
    failed_pairs = load_inference_failures(args.pred_path, expected_pairs=expected_pairs)

    processes = []
    worker_count = min(NUM_WOEKERS, max(1, len(expected_pairs)))
    for _ in range(worker_count):
        queue.put(None)
    for rank in range(worker_count):
        p = mp.Process(
            target=eval_queue,
            args=(queue, rank, output_dict, error_dict, asset_dict,
                  args.pred_path, video_root, failed_pairs))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    bad_workers = [(rank, process.exitcode) for rank, process in enumerate(processes)
                   if process.exitcode != 0]
    if bad_workers:
        raise RuntimeError(f'GroundMoRe evaluator worker failures: {bad_workers}')
    validate_expected_keys(expected_pairs, output_dict.keys())
    print(len(expected_pairs))

    J_list = [output_dict[x][0] for x in expected_pairs]
    F_list = [output_dict[x][1] for x in expected_pairs]

    causal_J_list = [output_dict[x][0] for x in expected_pairs if output_dict[x][2] == "Causal"]
    causal_F_list = [output_dict[x][1] for x in expected_pairs if output_dict[x][2] == "Causal"]

    sequential_J_list = [output_dict[x][0] for x in expected_pairs if output_dict[x][2] == "Sequential"]
    sequential_F_list = [output_dict[x][1] for x in expected_pairs if output_dict[x][2] == "Sequential"]

    counterfactual_J_list = [output_dict[x][0] for x in expected_pairs if output_dict[x][2] == "Counterfactual"]
    counterfactual_F_list = [output_dict[x][1] for x in expected_pairs if output_dict[x][2] == "Counterfactual"]

    descriptive_J_list = [output_dict[x][0] for x in expected_pairs if output_dict[x][2] == "Descriptive"]
    descriptive_F_list = [output_dict[x][1] for x in expected_pairs if output_dict[x][2] == "Descriptive"]

    final_J = np.mean(J_list)
    final_F = np.mean(F_list)
    final_JF = (final_J + final_F) / 2

    final_causal_J = np.mean(causal_J_list)
    final_causal_F = np.mean(causal_F_list)
    final_sequential_J = np.mean(sequential_J_list)
    final_sequential_F = np.mean(sequential_F_list)
    final_counterfactual_J = np.mean(counterfactual_J_list)
    final_counterfactual_F = np.mean(counterfactual_F_list)
    final_descriptive_J = np.mean(descriptive_J_list)
    final_descriptive_F = np.mean(descriptive_F_list)

    final_causal_JF = (final_causal_J + final_causal_F) / 2
    final_sequential_JF = (final_sequential_J + final_sequential_F) / 2
    final_counterfactual_JF = (final_counterfactual_J + final_counterfactual_F) / 2
    final_descriptive_JF = (final_descriptive_J + final_descriptive_F) / 2

    print(f"Final J (Jaccard Index): {final_J:.4f}")
    print(f"Final F (F-measure): {final_F:.4f}")
    print(f"Final JF (Average of J and F): {final_JF:.4f}\n")

    print(f"Final Causal J: {final_causal_J:.4f}")
    print(f"Final Causal F: {final_causal_F:.4f}")
    print(f"Final Causal JF (Average of Causal J and F): {final_causal_JF:.4f}\n")

    print(f"Final Sequential J: {final_sequential_J:.4f}")
    print(f"Final Sequential F: {final_sequential_F:.4f}")
    print(f"Final Sequential JF (Average of Sequential J and F): {final_sequential_JF:.4f}\n")

    print(f"Final Counterfactual J: {final_counterfactual_J:.4f}")
    print(f"Final Counterfactual F: {final_counterfactual_F:.4f}")
    print(f"Final Counterfactual JF (Average of Counterfactual J and F): {final_counterfactual_JF:.4f}\n")

    print(f"Final Descriptive J: {final_descriptive_J:.4f}")
    print(f"Final Descriptive F: {final_descriptive_F:.4f}")
    print(f"Final Descriptive JF (Average of Descriptive J and F): {final_descriptive_JF:.4f}")

    results = {
        'protocol': {
            'integrity_status': (
                'UNVERIFIED_DEBUG_NOT_REPORTABLE' if args.allow_unverified
                else 'CONTENT_BOUND_RAW_PREDICTIONS_UNSIGNED_COMPLETE_NOT_OFFICIAL'),
            'prediction_artifacts_signed': False,
            'evaluation_evaluator': fingerprint_path(__file__),
            'official': False,
            'reportable': reportable,
            'reporting_class': (
                'UNVERIFIED_SEGMENTATION_INFERENCE_PROTOCOL'
                if inference_contract is None else inference_contract['reporting_class']),
            'reporting_restrictions': reporting_restrictions,
            'reproducibility_scope': (
                'protocol/content-bound recomputation only; not authenticity proof'),
            'dataset': 'groundmore',
            'split': args.split,
            'expected_expressions': len(expected_pairs),
            'inference_failures_scored_as_zero': len(failed_pairs),
            'fixed_zero_expressions': len(error_dict),
            'failure_rule': (
                'an inference failure or any missing/symlinked/unreadable/wrong-shape '
                'canonical prediction PNG makes the whole expression receive J=F=0'),
            'multi_object_rule': 'comma-separated obj_id values are unioned before J/F scoring',
            'errors': {f'{video}/{expression}': error_dict[(video, expression)]
                       for video, expression in expected_pairs if (video, expression) in error_dict},
            'prediction_asset_snapshot': summarize_segmentation_prediction_assets(
                expected_pairs, dict(asset_dict)),
            'inference_protocol_fingerprint': None if inference_protocol is None else
            inference_protocol['protocol_fingerprint'],
        },
        'final_J': final_J,
        'final_F': final_F,
        'final_JF': final_JF,
        'final_causal_J': final_causal_J,
        'final_causal_F': final_causal_F,
        'final_causal_JF': final_causal_JF,
        'final_sequential_J': final_sequential_J,
        'final_sequential_F': final_sequential_F,
        'final_sequential_JF': final_sequential_JF,
        'final_counterfactual_J': final_counterfactual_J,
        'final_counterfactual_F': final_counterfactual_F,
        'final_counterfactual_JF': final_counterfactual_JF,
        'final_descriptive_J': final_descriptive_J,
        'final_descriptive_F': final_descriptive_F,
        'final_descriptive_JF': final_descriptive_JF,
    }

    output_path = os.path.join(args.pred_path, 'groundmore.json')
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
