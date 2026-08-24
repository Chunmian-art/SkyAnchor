# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import traceback
import time
import warnings

import cv2
import numpy as np
from pycocotools import mask as cocomask

from skyanchor.eval.dronevideo_protocol import fingerprint_path
from skyanchor.eval.failure_protocol import load_inference_failures
from skyanchor.eval.segmentation_protocol import (
    build_dataset_binding,
    dataset_source_assets,
    load_complete_segmentation_predictions,
    segmentation_mask_relative_path,
    summarize_segmentation_prediction_assets,
    validate_inference_dir,
)
from skyanchor.eval.validation import validate_expected_keys

NUM_WOEKERS = 128

warnings.filterwarnings('ignore', category=RuntimeWarning)


def build_canonical_frame_shapes(annos, benchmark_expressions):
    """Bind every evaluator frame ID to its canonical source-image dimensions."""

    shape_manifest = {}
    source_shape_cache = {}
    for anno in annos:
        if len(anno.get('samples', [])) != 1:
            raise ValueError('segmentation evaluation annotations must contain one sample')
        sample = anno['samples'][0]
        pair = (str(anno['vid']), str(sample['qid']))
        if pair in shape_manifest:
            raise ValueError(f'duplicate canonical segmentation expression: {pair}')
        try:
            evaluator_frames = benchmark_expressions[pair[0]]['frames']
        except KeyError as exc:
            raise ValueError(f'canonical expression is absent from evaluator metadata: {pair}') from exc
        source_frames = list(anno.get('frames', []))
        evaluator_paths = [
            segmentation_mask_relative_path(pair[0], pair[1], frame)
            for frame in evaluator_frames
        ]
        source_paths = [
            segmentation_mask_relative_path(pair[0], pair[1], frame)
            for frame in source_frames
        ]
        if evaluator_paths != source_paths:
            raise ValueError(
                f'canonical frame IDs/order disagree for {pair}: '
                f'{len(evaluator_paths)} evaluator frames versus {len(source_paths)} source frames')
        if len(source_paths) != len(set(source_paths)):
            raise ValueError(f'duplicate canonical frame IDs for {pair}')

        shapes = []
        for frame_path in source_frames:
            normalized_path = os.path.abspath(os.fspath(frame_path))
            if normalized_path not in source_shape_cache:
                source = cv2.imread(normalized_path, cv2.IMREAD_COLOR)
                if source is None:
                    raise ValueError(f'canonical source frame is unreadable: {frame_path}')
                source_shape_cache[normalized_path] = tuple(
                    int(value) for value in source.shape[:2])
            shapes.append(source_shape_cache[normalized_path])
        if not shapes:
            raise ValueError(f'canonical frame list is empty for {pair}')
        if len(set(shapes)) != 1:
            raise ValueError(
                f'canonical frame dimensions vary for {pair}; video metrics require a rectangular volume')
        shape_manifest[pair] = shapes
    return shape_manifest


def db_eval_iou(annotation, segmentation, void_pixels=None):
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
    assert np.atleast_3d(foreground_mask).shape[2] == 1
    if void_pixels is not None:
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(foreground_mask).astype(bool)

    bound_pix = bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(foreground_mask.shape))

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
    seg = seg.astype(bool)
    seg[seg > 0] = 1

    assert np.atleast_3d(seg).shape[2] == 1

    width = seg.shape[1] if width is None else width
    height = seg.shape[0] if height is None else height

    h, w = seg.shape[:2]

    ar1 = float(width) / float(height)
    ar2 = float(w) / float(h)

    assert not (width > w | height > h | abs(ar1 - ar2) >
                0.01), "Can't convert %dx%d seg to %dx%d bmap." % (w, h, width, height)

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


def eval_queue(q, rank, out_dict, error_dict, asset_dict, pred_path, failed_pairs,
               canonical_frame_shapes):
    while True:
        task = q.get()
        if task is None:
            break

        vid_name, exp = task

        exp_key = (vid_name, exp)
        exp_name = f'{vid_name}/{exp}'
        try:
            if exp_key in failed_pairs:
                reason = f'inference failure: {failed_pairs[exp_key]}'
                print(f'{exp_name} {reason}; assigning fixed zero metrics')
                out_dict[exp_key] = [0.0, 0.0]
                error_dict[exp_key] = reason
                continue

            vid = exp_dict[vid_name]
            expected_shapes = canonical_frame_shapes.get(exp_key)
            if expected_shapes is None:
                raise ValueError(f'missing canonical frame-shape manifest for {exp_name}')
            vid_len = len(vid['frames'])
            if len(expected_shapes) != vid_len:
                raise ValueError(
                    f'canonical frame-shape count mismatch for {exp_name}: '
                    f'expected {vid_len}, got {len(expected_shapes)}')
            h, w = expected_shapes[0]
            gt_masks = np.zeros((vid_len, h, w), dtype=np.uint8)
            pred_masks, prediction_assets = load_complete_segmentation_predictions(
                pred_path, vid_name, exp, vid['frames'], expected_shapes)
            pred_masks = (pred_masks > 0).astype(np.uint8)

            anno_ids = vid['expressions'][exp]['anno_id']

            for frame_idx, frame_name in enumerate(vid['frames']):
                for anno_id in anno_ids:
                    mask_rle = mask_dict[str(anno_id)][frame_idx]
                    if mask_rle:
                        decoded = cocomask.decode(mask_rle)
                        if decoded.shape != (h, w):
                            raise ValueError(
                                f'ground-truth shape mismatch for {vid_name}/{exp}/{frame_name}: '
                                f'expected {(h, w)}, got {decoded.shape}')
                        gt_masks[frame_idx] |= decoded.astype(bool)

            j = db_eval_iou(gt_masks, pred_masks).mean()
            f = db_eval_boundary(gt_masks, pred_masks).mean()
            out_dict[exp_key] = [j, f]
            asset_dict[exp_key] = prediction_assets
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            print(f'error: {exp_name}: {reason}\n{traceback.format_exc()}')
            out_dict[exp_key] = [0.0, 0.0]
            error_dict[exp_key] = reason


def get_meta_exp(exp_path):
    with open(str(exp_path), 'r') as f:
        subset_expressions_by_video = json.load(f)['videos']
    videos = sorted(list(subset_expressions_by_video.keys()))

    anno_count = 0  # serve as anno_id
    for vid in videos:
        vid_data = subset_expressions_by_video[vid]
        exp_id_list = sorted(list(vid_data['expressions'].keys()))
        for exp_id in exp_id_list:
            subset_expressions_by_video[vid]['expressions'][exp_id]['anno_id'] = [anno_count]
            anno_count += 1

    return subset_expressions_by_video


if __name__ == '__main__':
    # Keep metric helpers importable in lightweight environments; the registry
    # and its training dependencies are needed only by the CLI protocol check.
    from skyanchor.dataset.hybrid import DATASETS

    parser = argparse.ArgumentParser()
    parser.add_argument('dataset')
    parser.add_argument('pred_path')
    parser.add_argument(
        '--split', required=True,
        help='Exact DATASETS split used by infer_seg.py (for example valid_u or valid).')
    parser.add_argument(
        '--allow-unverified', action='store_true',
        help='Debug only: evaluate legacy outputs without a verified inference_protocol.json.')
    args = parser.parse_args()

    queue = mp.Queue()

    if args.dataset == 'mevis':
        exp_dict = json.load(open('data/mevis/valid_u/meta_expressions.json'))['videos']
        mask_dict = json.load(open('data/mevis/valid_u/mask_dict.json'))
    elif args.dataset == 'ref_sav':
        exp_dict = json.load(open('data/ref_sav/valid/meta_expressions_valid.json'))['videos']
        mask_dict = json.load(open('data/ref_sav/valid/mask_dict.json'))
    elif args.dataset == 'ref_davis17':
        exp_dict = get_meta_exp('data/ref_davis17/meta_expressions/valid/meta_expressions.json')
        mask_dict = pickle.load(open('data/ref_davis17/valid/mask_dict.pkl', 'rb'))
    elif args.dataset == 'revos':
        exp_dict = json.load(open('data/revos/meta_expressions_valid_.json'))['videos']
        mask_dict = json.load(open('data/revos/mask_dict.json'))
    elif args.dataset == 'groundmore':
        raise RuntimeError(
            'GroundMoRe is intentionally disabled in eval_seg.py because this generic evaluator cannot '
            'recover the benchmark-defined object ID, action interval, and canonical 20-frame set safely. '
            'Use `python -m skyanchor.eval.eval_groundmore <pred_path> --split valid` instead; missing predictions are '
            'then evaluated on the annotation-defined frame set rather than selecting frames from outputs.')
    else:
        raise KeyError(f'unknown dataset: {args.dataset}')

    evaluator_splits = {
        'mevis': 'valid_u',
        'ref_sav': 'valid',
        'ref_davis17': 'valid',
        'revos': 'valid',
    }
    required_split = evaluator_splits[args.dataset]
    if args.split != required_split and not args.allow_unverified:
        raise RuntimeError(
            f'eval_seg.py scores the {args.dataset!r} {required_split!r} sources; '
            f'got --split {args.split!r}. Noncanonical source combinations are debug-only '
            'and require --allow-unverified.')

    eval_fn = eval_queue
    task_keys = [(v, e) for v, d in exp_dict.items() for e in d['expressions']]
    protocol_annos = DATASETS.get(args.dataset).load_annos(split=args.split)
    canonical_frame_shapes = build_canonical_frame_shapes(protocol_annos, exp_dict)
    if set(canonical_frame_shapes) != set(task_keys):
        raise RuntimeError(
            'DATASETS canonical (video, expression) membership does not match evaluator metadata')
    dataset_binding = build_dataset_binding(
        annos=protocol_annos,
        source_asset_paths=dataset_source_assets(
            DATASETS.get(args.dataset), args.dataset, args.split, protocol_annos))
    inference_protocol = validate_inference_dir(
        args.pred_path,
        dataset=args.dataset,
        split=args.split,
        expected_pairs=task_keys,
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
    failed_pairs = load_inference_failures(args.pred_path, expected_pairs=task_keys)

    shared_exp_dict = mp.Manager().dict(exp_dict)
    shared_mask_dict = mp.Manager().dict(mask_dict) if mask_dict else mp.Manager().dict({})
    output_dict = mp.Manager().dict()
    error_dict = mp.Manager().dict()
    asset_dict = mp.Manager().dict()

    for task in task_keys:
        queue.put(task)

    for _ in range(NUM_WOEKERS):
        queue.put(None)

    start_time = time.time()
    processes = []
    for rank in range(NUM_WOEKERS):
        p = mp.Process(
            target=eval_fn,
            args=(queue, rank, output_dict, error_dict, asset_dict,
                  args.pred_path, failed_pairs,
                  canonical_frame_shapes))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    validate_expected_keys(task_keys, output_dict.keys())

    j = [output_dict[x][0] for x in task_keys]
    f = [output_dict[x][1] for x in task_keys]

    output_path = os.path.join(args.pred_path, f'{args.dataset}.json')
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
            'dataset': args.dataset,
            'split': args.split,
            'expected_expressions': len(task_keys),
            'inference_failures_scored_as_zero': len(failed_pairs),
            'fixed_zero_expressions': len(error_dict),
            'failure_rule': (
                'an inference failure or any missing/symlinked/unreadable/wrong-shape '
                'canonical prediction PNG makes the whole expression receive J=F=0'),
            'errors': {f'{video}/{expression}': error_dict[(video, expression)]
                       for video, expression in task_keys if (video, expression) in error_dict},
            'prediction_asset_snapshot': summarize_segmentation_prediction_assets(
                task_keys, dict(asset_dict)),
            'inference_protocol_fingerprint': None if inference_protocol is None else
            inference_protocol['protocol_fingerprint'],
        },
        'J': round(100 * float(np.mean(j)), 2),
        'F': round(100 * float(np.mean(f)), 2),
        'J&F': round(100 * float((np.mean(j) + np.mean(f)) / 2), 2)
    }
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))

    end_time = time.time()
    total_time = end_time - start_time
    print('time: %.4f s' % (total_time))
