# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import hashlib
import json
import os
import re

import nncore
import numpy as np
from PIL import Image

from skyanchor.dataset.hybrid import DATASETS
from skyanchor.dataset.utils import process_masks
from skyanchor.eval.dronevideo_protocol import fingerprint_path
from skyanchor.eval.failure_protocol import load_inference_failures
from skyanchor.eval.refcoco_protocol import (load_refcoco_prediction_mask,
                                             normalize_refcoco_id_records,
                                             prediction_box as _prediction_box,
                                             refcoco_mask_relative_path,
                                             summarize_refcoco_prediction_assets)
from skyanchor.eval.segmentation_protocol import (build_dataset_binding,
                                                  dataset_source_assets,
                                                  validate_inference_dir)
from skyanchor.eval.validation import (safe_divide, validate_exact_identity_membership,
                                       validate_unique_records)


OUTPUT_RE = re.compile(r'^output(?:_\d+)?\.json$')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pred_path')
    parser.add_argument(
        '--dataset',
        required=True,
        choices=('refcoco', 'refcoco+', 'refcocog', 'reason_seg'),
        help='Exact DATASETS registry name used by infer_seg.py.')
    parser.add_argument(
        '--split', required=True,
        help='Exact split used by infer_seg.py (for example val, testA, or testB).')
    parser.add_argument(
        '--expected-count',
        type=int,
        required=True,
        help='Exact number of unique samples in the evaluated split (required to reject partial shards).')
    parser.add_argument(
        '--expected-ids-json',
        required=True,
        help='Independent JSON list containing the exact canonical vid/qid identities.')
    parser.add_argument(
        '--expected-ids-sha256',
        help='Optional independently obtained SHA256 of --expected-ids-json.')
    args = parser.parse_args()
    if args.expected_count <= 0:
        parser.error('--expected-count must be positive')
    if args.expected_ids_sha256:
        value = args.expected_ids_sha256.lower()
        if len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            parser.error('--expected-ids-sha256 must be exactly 64 hexadecimal characters')
        args.expected_ids_sha256 = value
    return args


def load_expected_id_manifest(path, expected_count, expected_sha256=None):
    with open(path, 'rb') as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f'expected ID manifest SHA256 mismatch: expected {expected_sha256}, found {digest}')
    try:
        records = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'expected ID manifest is not valid UTF-8 JSON: {path}') from exc
    records = normalize_refcoco_id_records(records)
    if len(records) != expected_count:
        raise ValueError(
            f'expected ID manifest count mismatch: --expected-count={expected_count}, '
            f'manifest={len(records)}')
    return records, digest


def load_prediction_records(pred_path, expected_count, expected_ids):
    pred_paths = nncore.ls(pred_path, ext='json', join_path=True)
    pred_paths = sorted(path for path in pred_paths if OUTPUT_RE.fullmatch(os.path.basename(path)))
    if not pred_paths:
        raise FileNotFoundError(f'no output.json/output_<rank>.json prediction shards found in {pred_path}')

    records = []
    for path in pred_paths:
        shard = nncore.load(path)
        if not isinstance(shard, list):
            raise ValueError(f'prediction shard must contain a list: {path}')
        records.extend(shard)

    records = validate_unique_records(
        records, expected_count=expected_count, identity_fields=('vid', 'qid'))
    validate_exact_identity_membership(
        records, expected_ids, identity_fields=('vid', 'qid'))
    for record in records:
        expected_relative = refcoco_mask_relative_path(record['vid'], record['qid'])
        if record.get('prediction_mask') != expected_relative:
            raise ValueError(
                f"prediction mask path mismatch for {(record['vid'], record['qid'])}: "
                f"expected {expected_relative!r}, found {record.get('prediction_mask')!r}")
    return pred_paths, records


def _box_iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return 0.0 if union <= 0 else intersection / union


def recompute_metrics(pred_path, canonical_annos, failures):
    """Decode canonical GT and prediction PNGs; never trust stored metrics."""

    metrics = []
    prediction_assets = []
    for anno in canonical_annos:
        if len(anno.get('samples', [])) != 1 or len(anno.get('frames', [])) != 1:
            raise ValueError(f"RefCOCO evaluation expects one sample/frame per annotation: {anno!r}")
        sample = anno['samples'][0]
        pair = (str(anno['vid']), str(sample['qid']))
        with Image.open(anno['frames'][0]) as image:
            width, height = image.size
        frame_size = (height, width)
        decoded = process_masks(sample, frame_size, [0])
        if len(decoded) != 1 or len(decoded[0]) != 1:
            raise ValueError(f"canonical target {pair} does not decode to one object/frame")
        raw_gt = decoded[0][0].detach().cpu().numpy()
        keep = raw_gt != -1
        gt = raw_gt > 0
        gt_pixels = int((gt & keep).sum())
        if gt_pixels <= 0:
            raise ValueError(f"canonical RefCOCO target is empty for {pair}")

        if pair in failures:
            pred = np.zeros(frame_size, dtype=bool)
            prediction_assets.append({
                'vid': pair[0],
                'qid': pair[1],
                'status': 'inference_failed_fixed_zero',
            })
        else:
            pred, asset = load_refcoco_prediction_mask(
                pred_path, pair[0], pair[1], frame_size)
            prediction_assets.append(asset)

        intersection = int((gt & pred & keep).sum())
        union = int(((gt | pred) & keep).sum())
        iou = safe_divide(intersection, union, zero=0.0)
        metric = {
            'vid': pair[0], 'qid': pair[1], 'inter': intersection,
            'union': union, 'iou': iou, 'inference_failed': pair in failures,
        }
        if sample.get('boxes'):
            gt_box = sample['boxes'][0][0]
            pred_box = _prediction_box(pred)
            metric['hit'] = pred_box is not None and _box_iou(pred_box, gt_box) >= 0.5
        metrics.append(metric)
    return metrics, prediction_assets


if __name__ == '__main__':
    args = parse_args()

    assert nncore.is_dir(args.pred_path)

    log_file = nncore.join(args.pred_path, 'metrics.log')
    nncore.set_default_logger(logger='eval', fmt=None, log_file=log_file)

    expected_ids, expected_ids_sha256 = load_expected_id_manifest(
        args.expected_ids_json, args.expected_count, args.expected_ids_sha256)
    canonical_annos = DATASETS.get(args.dataset).load_annos(split=args.split)
    canonical_ids = [
        {'vid': str(anno['vid']), 'qid': str(anno['samples'][0]['qid'])}
        for anno in canonical_annos
    ]
    validate_exact_identity_membership(
        canonical_ids, expected_ids, identity_fields=('vid', 'qid'))
    expected_pairs = [(record['vid'], record['qid']) for record in canonical_ids]
    dataset_binding = build_dataset_binding(
        annos=canonical_annos,
        source_asset_paths=dataset_source_assets(
            DATASETS.get(args.dataset), args.dataset, args.split, canonical_annos))
    inference_protocol = validate_inference_dir(
        args.pred_path,
        dataset=args.dataset,
        split=args.split,
        expected_pairs=expected_pairs,
        dataset_binding=dataset_binding,
        allow_unverified=False,
        require_complete_shards=True)
    inference_contract = inference_protocol['protocol']
    reportable = inference_contract['reportable'] is True
    reporting_restrictions = list(inference_contract['reporting_restrictions'])
    failures = load_inference_failures(args.pred_path, expected_pairs=expected_pairs)
    pred_paths, _ = load_prediction_records(
        args.pred_path, args.expected_count, expected_ids)
    preds, prediction_assets = recompute_metrics(
        args.pred_path, canonical_annos, failures)
    prediction_asset_snapshot = summarize_refcoco_prediction_assets(
        prediction_assets)
    nncore.log(f'Total number of files: {len(pred_paths)}\n')
    nncore.log(
        'Evaluation integrity status: '
        'CANONICAL_GT_RECOMPUTED_RAW_PREDICTIONS_UNSIGNED_COMPLETE_NOT_OFFICIAL')
    nncore.log(f'Expected ID manifest: {os.path.realpath(args.expected_ids_json)}')
    nncore.log(f'Expected ID manifest SHA256: {expected_ids_sha256}\n')
    nncore.log(f'Inference protocol fingerprint: {inference_protocol["protocol_fingerprint"]}')
    nncore.log(f'Inference failures scored as zero: {len(failures)}\n')
    nncore.log(f'Prediction asset snapshot SHA256: {prediction_asset_snapshot["sha256"]}')
    nncore.log('Prediction artifacts signed: false (content snapshot is not an authenticity proof)\n')
    nncore.log('Metric source: RECOMPUTED_FROM_CANONICAL_GT_AND_PREDICTION_PNGS\n')

    cum_inter = sum(p['inter'] for p in preds)
    cum_union = sum(p['union'] for p in preds)
    ciou = safe_divide(cum_inter, cum_union, zero=0.0)
    giou = safe_divide(sum(p['iou'] for p in preds), len(preds))

    box_acc = safe_divide(sum(1 if p.get('hit') else 0 for p in preds), len(preds))

    nncore.log(f'Cum Inter: {cum_inter}')
    nncore.log(f'Cum Union: {cum_union}')
    nncore.log(f'CIoU: {ciou * 100:.5f}')
    nncore.log(f'GIoU: {giou * 100:.5f}')
    nncore.log(f'BBox Acc: {box_acc * 100:.5f}')

    with open(os.path.join(args.pred_path, 'refcoco_metrics.json'), 'w', encoding='utf-8') as handle:
        json.dump({
            'integrity_status': (
                'CANONICAL_GT_RECOMPUTED_RAW_PREDICTIONS_UNSIGNED_'
                'COMPLETE_NOT_OFFICIAL'),
            'official': False,
            'reportable': reportable,
            'reporting_class': inference_contract['reporting_class'],
            'reporting_restrictions': reporting_restrictions,
            'prediction_artifacts_signed': False,
            'evaluation_evaluator': fingerprint_path(__file__),
            'reproducibility_scope': (
                'protocol/content-bound recomputation only; not an authenticity proof'),
            'prediction_asset_snapshot': prediction_asset_snapshot,
            'dataset': args.dataset,
            'split': args.split,
            'expected_ids_sha256': expected_ids_sha256,
            'inference_protocol_fingerprint': inference_protocol['protocol_fingerprint'],
            'inference_failures_scored_as_zero': len(failures),
            'CIoU': ciou,
            'GIoU': giou,
            'BBoxAcc': box_acc,
            'records': preds,
        }, handle, indent=2, sort_keys=True)
