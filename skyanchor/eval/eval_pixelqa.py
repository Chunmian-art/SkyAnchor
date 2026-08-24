# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import os
import re

import nncore
import numpy as np

from skyanchor.dataset import utils as dataset_utils
from skyanchor.dataset.hybrid import DATASETS
from skyanchor.eval import frame_sampling, pixelqa_protocol
from skyanchor.eval.dronevideo_protocol import (atomic_write_json,
                                                effective_model_provenance,
                                                fingerprint_path, hash_json)
from skyanchor.eval.segmentation_protocol import build_dataset_binding
from skyanchor.eval.validation import (canonical_scoring_map,
                                       load_canonical_scoring_manifest,
                                       parse_choice_label,
                                       validate_pixelqa_prediction_record,
                                       validate_prediction_ids_against_canonical)
from skyanchor.utils import io as io_utils


OUTPUT_RE = re.compile(r'^output(?:_\d+)?\.json$')
ORACLE_PROTOCOL = 'single_frame_spatial_oracle_teacher_forced_localization_full_timeline'
TEMPORAL_SAMPLING = 'uniform_full_decoded_timeline_with_required_prompt_frame_v1'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pred_path')
    parser.add_argument('--dataset', default='videorefer_bench_q', choices=('videorefer_bench_q',),
                        help='Canonical DATASETS registry entry reloaded for GT scoring.')
    parser.add_argument('--split', default='test', choices=('test',),
                        help='Canonical dataset split reloaded for GT scoring.')
    parser.add_argument('--expected-count', type=int, required=True,
                        help='Independent canonical split size; prediction-embedded totals are not trusted.')
    parser.add_argument('--testset-json', required=True,
                        help='Canonical annotation JSON that the evaluator opens and hashes.')
    parser.add_argument('--model-path', required=True,
                        help='Local checkpoint directory whose effective builder load graph is fingerprinted.')
    parser.add_argument('--canonical-records-json', required=True,
                        help='Independent scoring manifest with eval_id/options/ans/task/object_count.')
    parser.add_argument('--canonical-records-sha256', required=True,
                        help='Independent SHA256 pin for --canonical-records-json.')
    parser.add_argument('--expected-testset-sha256',
                        help='Optional publisher-provided pin for the bytes read from --testset-json.')
    parser.add_argument('--expected-model-sha256',
                        help='Optional pin for the effective aggregate model SHA256 (wrapper/base/SAM2/ancestry).')
    parser.add_argument(
        '--allow-partial',
        action='store_true',
        help='Allow an incomplete debug run. Partial results are labelled and must not be reported as full-set metrics.')
    parser.add_argument('--num-threads', type=int, default=0,
                        help='Video decoder threads used only to verify canonical sampled frames and dimensions.')
    parser.add_argument('--sample-frames', type=int, default=16,
                        help='Independently expected full-timeline sample count (default: 16).')
    args = parser.parse_args()
    if args.expected_count <= 0:
        parser.error('--expected-count must be positive')
    if args.sample_frames < 2:
        parser.error('--sample-frames must be at least 2 for video evaluation')
    for name in ('canonical_records_sha256', 'expected_testset_sha256',
                 'expected_model_sha256'):
        value = getattr(args, name)
        if value is None:
            continue
        value = value.lower()
        if len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            parser.error(f'--{name.replace("_", "-")} must be exactly 64 hexadecimal characters')
        setattr(args, name, value)
    return args


def validate_canonical_pixelqa_dataset(annos, canonical_records, *, dataset):
    """Bind the scoring manifest to the independently loaded canonical GT."""
    if len(annos) != len(canonical_records):
        raise ValueError(
            f'canonical dataset/scoring-manifest count mismatch: {len(annos)} vs '
            f'{len(canonical_records)}')
    scoring_by_id = canonical_scoring_map(canonical_records)
    canonical_annos = {}
    for index, anno in enumerate(annos):
        eval_id = f'{dataset}:{index}'
        scoring = scoring_by_id.get(eval_id)
        if scoring is None:
            raise ValueError(f'canonical scoring manifest is missing dataset sample {eval_id!r}')
        expected = {
            'eval_index': index,
            'options': anno['options'],
            'ans': str(anno['ans']).strip().lower(),
            'task': anno['task'],
            'object_count': len(anno['masks']),
        }
        for field, value in expected.items():
            candidate = scoring[field]
            if field == 'ans':
                candidate = str(candidate).strip().lower()
            if candidate != value:
                raise ValueError(
                    f'{eval_id}: canonical scoring field {field!r} does not match '
                    f'the loaded canonical dataset: {candidate!r} vs {value!r}')
        canonical_annos[eval_id] = anno
    if set(scoring_by_id) != set(canonical_annos):
        extra = sorted(set(scoring_by_id) - set(canonical_annos))
        raise ValueError(f'canonical scoring manifest contains non-dataset IDs: {extra[:5]}')
    return canonical_annos


def recompute_localization_metrics(pred_path, preds, canonical_annos, *, sample_frames,
                                   num_threads=0):
    """Recompute per-object volume IoU/Dice from raw masks and canonical GT."""
    results, prediction_assets = [], []
    for pred in preds:
        eval_id = pred['eval_id']
        anno = canonical_annos[eval_id]
        frames, _, sampled_frames = io_utils.load_frames_with_required_index(
            anno['video_path'],
            anno['frame_idx'],
            sample_frames=sample_frames,
            sample_for_llm_only=False,
            num_threads=num_threads,
        )
        sampled_frames = [int(index) for index in sampled_frames]
        frame_size = [int(frames.shape[1]), int(frames.shape[2])]
        if pred['eval_sampled_frame_indices'] != sampled_frames:
            raise ValueError(
                f'{eval_id}: serialized sampled frames do not match canonical full-timeline '
                f'sampling: {pred["eval_sampled_frame_indices"]!r} vs {sampled_frames!r}')
        if pred['eval_prompt_frame_index'] != int(anno['frame_idx']):
            raise ValueError(
                f'{eval_id}: serialized prompt frame does not match canonical annotation')
        if pred['eval_frame_size'] != frame_size:
            raise ValueError(
                f'{eval_id}: serialized frame size does not match decoded canonical media: '
                f'{pred["eval_frame_size"]!r} vs {frame_size!r}')

        aligned = frame_sampling.align_object_masks_to_frames(
            anno['all_frame_inds'], anno['masks'], sampled_frames)
        decoded = dataset_utils.process_masks(
            dict(mask_type='rle', masks=aligned), tuple(frame_size),
            list(range(len(sampled_frames))))
        gt = np.stack([
            np.stack([mask.detach().cpu().numpy() > 0 for mask in object_masks])
            for object_masks in decoded
        ])
        expected_shape = (
            len(anno['masks']), len(sampled_frames), frame_size[0], frame_size[1])
        if tuple(gt.shape) != expected_shape:
            raise ValueError(
                f'{eval_id}: canonical GT shape mismatch: expected {expected_shape}, got {gt.shape}')
        if any(not object_gt.any() for object_gt in gt):
            raise ValueError(
                f'{eval_id}: canonical object has no positive GT pixel in the fixed sample')

        raw_prediction, prediction_asset = pixelqa_protocol.load_pixelqa_mask_asset(
            pred_path, pred, expected_shape=expected_shape, return_descriptor=True)
        prediction_assets.append(prediction_asset)
        derived_localization_failed = any(
            not object_prediction.any() for object_prediction in raw_prediction)
        if pred['localization_failed'] != derived_localization_failed:
            raise ValueError(
                f'{eval_id}: localization_failed does not match the raw prediction mask')
        qa_stage_failed = parse_choice_label(
            pred['response'], len(anno['options'])) is None
        derived_sample_failed = derived_localization_failed or qa_stage_failed
        if pred['sample_failed'] != derived_sample_failed:
            raise ValueError(
                f'{eval_id}: sample_failed does not match raw localization/QA artifacts')
        object_ious, object_dices = pixelqa_protocol.compute_volume_iou_dice(
            raw_prediction, gt, failed=derived_sample_failed)
        results.append({
            'eval_id': eval_id,
            'eval_index': pred['eval_index'],
            'localization_failed': pred['localization_failed'],
            'sample_failed': derived_sample_failed,
            'sampled_frame_indices': sampled_frames,
            'volume_iou_values': object_ious,
            'volume_dice_values': object_dices,
            'sample_volume_iou': sum(object_ious) / len(object_ious),
            'sample_volume_dice': sum(object_dices) / len(object_dices),
        })
    prediction_assets.sort(key=lambda item: item['eval_index'])
    return results, prediction_assets


if __name__ == '__main__':
    args = parse_args()

    assert nncore.is_dir(args.pred_path)

    log_file = nncore.join(args.pred_path, 'metrics_oracle_localization_component.log')
    nncore.set_default_logger(logger='eval', fmt=None, log_file=log_file)

    pred_paths = sorted(nncore.ls(args.pred_path, ext='json', join_path=True))
    pred_paths = [p for p in pred_paths if OUTPUT_RE.fullmatch(os.path.basename(p))]
    nncore.log(f'Total number of files: {len(pred_paths)}\n')
    if not pred_paths:
        raise RuntimeError(f'No output JSON files found in {args.pred_path}')

    preds = []
    for path in pred_paths:
        shard = nncore.load(path)
        if not isinstance(shard, list):
            raise RuntimeError(f'Prediction shard must contain a JSON list: {path}')
        preds.extend(shard)
    if not preds:
        raise RuntimeError('Prediction files contain no samples')

    testset_fingerprint = fingerprint_path(args.testset_json)
    if testset_fingerprint['kind'] != 'file':
        raise RuntimeError('--testset-json must name a regular file')
    model_fingerprint = effective_model_provenance(args.model_path)
    if (args.expected_testset_sha256
            and testset_fingerprint['sha256'] != args.expected_testset_sha256):
        raise RuntimeError(
            f'Testset SHA256 mismatch: expected {args.expected_testset_sha256}, '
            f"found {testset_fingerprint['sha256']}")
    if (args.expected_model_sha256
            and model_fingerprint['sha256'] != args.expected_model_sha256):
        raise RuntimeError(
            f'Model SHA256 mismatch: expected {args.expected_model_sha256}, '
            f"found {model_fingerprint['sha256']}")

    dataset_cls = DATASETS.get(args.dataset)
    configured_testset_fingerprint = fingerprint_path(dataset_cls.ANNO_PATH)
    if configured_testset_fingerprint['sha256'] != testset_fingerprint['sha256']:
        raise RuntimeError(
            '--testset-json content does not match the annotation source loaded by the '
            f'{args.dataset!r} dataset registry entry')
    annos = dataset_cls.load_annos(split=args.split)
    if len(annos) != args.expected_count:
        raise RuntimeError(
            f'Canonical DATASETS split contains {len(annos)} samples, expected '
            f'{args.expected_count}')
    dataset_binding = build_dataset_binding(
        annos=annos, source_asset_paths=(dataset_cls.ANNO_PATH,))
    dataset_binding_sha256 = hash_json(dataset_binding)
    mask_protocol_sha256 = fingerprint_path(pixelqa_protocol.__file__)['sha256']
    sampling_gt_protocol_sha256 = hash_json({
        'frame_sampling': fingerprint_path(frame_sampling.__file__)['sha256'],
        'frame_loader': fingerprint_path(io_utils.__file__)['sha256'],
        'gt_decoder': fingerprint_path(dataset_utils.__file__)['sha256'],
    })
    inference_evaluator_sha256 = fingerprint_path(
        os.path.join(os.path.dirname(__file__), 'infer_pixelqa.py'))['sha256']
    try:
        canonical_records, canonical_manifest_sha256 = load_canonical_scoring_manifest(
            args.canonical_records_json,
            expected_count=args.expected_count,
            expected_sha256=args.canonical_records_sha256,
            require_object_count=True,
        )
        missing = validate_prediction_ids_against_canonical(
            preds, canonical_records, allow_partial=args.allow_partial)
        canonical_annos = validate_canonical_pixelqa_dataset(
            annos, canonical_records, dataset=args.dataset)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    canonical_by_id = canonical_scoring_map(canonical_records)

    expected_totals = {p['eval_total'] for p in preds}
    datasets = {p['eval_dataset'] for p in preds}
    splits = {p['eval_split'] for p in preds}
    dataset_binding_hashes = {p['eval_dataset_binding_sha256'] for p in preds}
    mask_protocol_hashes = {p['eval_mask_protocol_sha256'] for p in preds}
    sampling_gt_protocol_hashes = {
        p['eval_sampling_gt_protocol_sha256'] for p in preds}
    protocols = {p['eval_protocol'] for p in preds}
    temporal_sampling_modes = {p['eval_temporal_sampling'] for p in preds}
    prompt_types = {p['eval_prompt_type'] for p in preds}
    seeds = {p['eval_seed'] for p in preds}
    model_paths = {p['eval_model_path'] for p in preds}
    model_hashes = {p['eval_model_sha256'] for p in preds}
    model_reporting_classes = {p['eval_model_reporting_class'] for p in preds}
    model_reportables = {p['eval_model_reportable'] for p in preds}
    model_restriction_hashes = {hash_json(p['eval_model_restrictions']) for p in preds}
    eval_reportables = {p['eval_reportable'] for p in preds}
    eval_restriction_hashes = {hash_json(p['eval_reporting_restrictions']) for p in preds}
    testset_hashes = {p['eval_testset_sha256'] for p in preds}
    media_hashes = {p['eval_media_sha256'] for p in preds}
    evaluator_hashes = {p['eval_evaluator_sha256'] for p in preds}
    sample_frame_counts = {p['eval_sample_frames'] for p in preds}
    metadata_sets = (
        expected_totals, datasets, splits, dataset_binding_hashes, mask_protocol_hashes,
        sampling_gt_protocol_hashes, protocols, temporal_sampling_modes,
        prompt_types, seeds, model_paths,
        model_hashes, model_reporting_classes, model_reportables,
        model_restriction_hashes, eval_reportables, eval_restriction_hashes,
        testset_hashes, media_hashes, evaluator_hashes,
        sample_frame_counts)
    if any(len(values) != 1 for values in metadata_sets):
        raise RuntimeError(
            'Mixed evaluation metadata: '
            f'totals={expected_totals}, datasets={datasets}, splits={splits}, '
            f'dataset_bindings={dataset_binding_hashes}, mask_protocols={mask_protocol_hashes}, '
            f'sampling_gt_protocols={sampling_gt_protocol_hashes}, '
            f'protocols={protocols}, temporal_sampling={temporal_sampling_modes}, '
            f'prompt_types={prompt_types}, '
            f'seeds={seeds}, model_paths={model_paths}, model_hashes={model_hashes}, '
            f'model_reporting_classes={model_reporting_classes}, '
            f'model_reportables={model_reportables}, '
            f'testset_hashes={testset_hashes}, media_hashes={media_hashes}, '
            f'evaluator_hashes={evaluator_hashes}, '
            f'sample_frames={sample_frame_counts}')
    embedded_total = expected_totals.pop()
    if embedded_total != args.expected_count:
        raise RuntimeError(
            f'Embedded eval_total={embedded_total} does not match independent --expected-count={args.expected_count}')
    expected_total = args.expected_count
    dataset = datasets.pop()
    split = splits.pop()
    embedded_dataset_binding_sha256 = dataset_binding_hashes.pop()
    embedded_mask_protocol_sha256 = mask_protocol_hashes.pop()
    embedded_sampling_gt_protocol_sha256 = sampling_gt_protocol_hashes.pop()
    protocol = protocols.pop()
    temporal_sampling = temporal_sampling_modes.pop()
    prompt_type = prompt_types.pop()
    seed = seeds.pop()
    model_path = model_paths.pop()
    model_sha256 = model_hashes.pop()
    model_reporting_class = model_reporting_classes.pop()
    model_reportable = model_reportables.pop()
    testset_sha256 = testset_hashes.pop()
    media_sha256 = media_hashes.pop()
    evaluator_sha256 = evaluator_hashes.pop()
    sample_frames = sample_frame_counts.pop()
    if dataset != args.dataset or split != args.split:
        raise RuntimeError(
            f'Prediction dataset/split {dataset!r}/{split!r} does not match '
            f'{args.dataset!r}/{args.split!r}')
    if embedded_dataset_binding_sha256 != dataset_binding_sha256:
        raise RuntimeError(
            'Prediction dataset content binding does not match canonical annotations, '
            'media, and GT reloaded by the evaluator')
    if embedded_mask_protocol_sha256 != mask_protocol_sha256:
        raise RuntimeError(
            'Prediction mask-asset protocol helper does not match the evaluator helper')
    if embedded_sampling_gt_protocol_sha256 != sampling_gt_protocol_sha256:
        raise RuntimeError(
            'Prediction full-timeline sampling/GT-decoder protocol does not match the '
            'evaluator implementation')
    if protocol != f'{ORACLE_PROTOCOL}:{prompt_type}':
        raise RuntimeError(
            f'Invalid PixelQA oracle protocol/prompt pairing: {protocol!r} / {prompt_type!r}')
    if temporal_sampling != TEMPORAL_SAMPLING:
        raise RuntimeError(
            f'Invalid PixelQA temporal sampling protocol: {temporal_sampling!r}')
    if sample_frames != args.sample_frames:
        raise RuntimeError(
            f'Prediction sample_frames={sample_frames} does not match independently expected '
            f'--sample-frames={args.sample_frames}')
    if model_sha256 != model_fingerprint['sha256']:
        raise RuntimeError(
            'Prediction-embedded model SHA256 does not match the checkpoint fingerprinted '
            f"by the evaluator: expected {model_fingerprint['sha256']}, found {model_sha256}")
    if (model_reporting_class != model_fingerprint['reporting_class']
            or model_reportable is not model_fingerprint['reportable']
            or any(p['eval_model_restrictions'] != model_fingerprint['restrictions']
                   for p in preds)):
        raise RuntimeError(
            'Prediction-embedded model training reportability does not match the effective '
            'model provenance recomputed by the evaluator')
    if any(p['eval_reportable'] is not False for p in preds):
        raise RuntimeError('PixelQA spatial-oracle predictions must declare eval_reportable=false')
    required_eval_restrictions = sorted(set([
        *model_fingerprint['restrictions'],
        'SPATIAL_ORACLE_TEACHER_FORCED_LOCALIZATION',
    ]))
    if any(p['eval_reporting_restrictions'] != required_eval_restrictions for p in preds):
        raise RuntimeError(
            'PixelQA prediction reporting restrictions do not preserve the model ancestry '
            'and spatial-oracle restriction')
    if testset_sha256 != testset_fingerprint['sha256']:
        raise RuntimeError(
            'Prediction-embedded testset SHA256 does not match the annotation file opened '
            f"by the evaluator: expected {testset_fingerprint['sha256']}, found {testset_sha256}")
    if evaluator_sha256 != inference_evaluator_sha256:
        raise RuntimeError(
            'Prediction-embedded inference-code SHA256 does not match infer_pixelqa.py opened '
            f'by the evaluator: expected {inference_evaluator_sha256}, found {evaluator_sha256}')
    partial = bool(missing)

    qa_correct_values = []
    for pred in preds:
        try:
            recomputed_correct = validate_pixelqa_prediction_record(
                pred, canonical_by_id[pred['eval_id']])
            qa_correct_values.append(
                recomputed_correct and not pred['sample_failed'])
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

    try:
        localization_results, prediction_assets = recompute_localization_metrics(
            args.pred_path,
            preds,
            canonical_annos,
            sample_frames=args.sample_frames,
            num_threads=args.num_threads,
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(str(exc)) from exc
    sample_volume_ious = [result['sample_volume_iou'] for result in localization_results]
    sample_volume_dices = [result['sample_volume_dice'] for result in localization_results]

    # Canonical sample denominator: omitted partial-debug samples contribute
    # zero rather than disappearing from the average.
    avg_volume_iou = sum(sample_volume_ious) / expected_total
    avg_volume_dice = sum(sample_volume_dices) / expected_total
    returned_localization_failures = sum(bool(p['localization_failed']) for p in preds)
    localization_failures = returned_localization_failures + len(missing)
    returned_sample_failures = sum(bool(p['sample_failed']) for p in preds)
    sample_failures = returned_sample_failures + len(missing)
    oracle_conditioned_qa_accuracy = sum(qa_correct_values) / expected_total
    prediction_asset_snapshot = {
        'schema_version': 1,
        'kind': 'pixelqa_raw_npz_prediction_snapshot',
        'expected_count': expected_total,
        'asset_count': len(prediction_assets),
        'complete': len(prediction_assets) == expected_total,
        'sha256': hash_json(prediction_assets),
        'assets': prediction_assets,
    }

    integrity_status = (
        'SPATIAL_ORACLE_RAW_MASK_RECOMPUTED_PARTIAL_DEBUG_NOT_COMPLETE'
        if partial else
        'SPATIAL_ORACLE_RAW_MASK_RECOMPUTED_COMPLETE_NOT_OFFICIAL'
    )
    atomic_write_json(
        nncore.join(args.pred_path, 'pixelqa_metrics_recomputed.json'),
        {
            'integrity_status': integrity_status,
            'official': False,
            'reportable': False,
            'prediction_artifacts_signed': False,
            'reproducibility_scope': (
                'content-bound raw NPZ snapshot and canonical recomputation; '
                'not an authenticity proof'),
            'reporting_restrictions': required_eval_restrictions,
            'effective_model_provenance': model_fingerprint,
            'evaluation_evaluator': fingerprint_path(__file__),
            'dataset': args.dataset,
            'split': args.split,
            'dataset_binding_sha256': dataset_binding_sha256,
            'sampling_gt_protocol_sha256': sampling_gt_protocol_sha256,
            'temporal_sampling': temporal_sampling,
            'expected_count': expected_total,
            'returned_count': len(preds),
            'missing_eval_ids': missing,
            'prediction_asset_snapshot': prediction_asset_snapshot,
            'aggregates': {
                'mean_sample_volume_iou': avg_volume_iou,
                'mean_sample_volume_dice': avg_volume_dice,
                'oracle_conditioned_qa_accuracy': oracle_conditioned_qa_accuracy,
                'localization_failures_or_missing': localization_failures,
                'whole_sample_failures_or_missing': sample_failures,
            },
            'metrics': localization_results,
        },
    )
    nncore.log(f'Evaluation integrity status: {integrity_status}')
    if partial:
        nncore.log(
            'WARNING: PARTIAL DEBUG RESULT. Missing canonical samples are zero-scored, '
            'but this result must not be reported as a complete benchmark result.')
    nncore.log(
        f'Protocol: {protocol} (single-frame spatial oracle + teacher forcing; '
        'not end-to-end/zero-shot)')
    nncore.log(
        f'Temporal sampling: {temporal_sampling} (no GT-positive timestamp candidate pool)')
    nncore.log(f'Model path (opened by evaluator): {model_fingerprint["path"]}')
    nncore.log(f'Model SHA256 (fingerprinted by evaluator): {model_fingerprint["sha256"]}')
    nncore.log(f'Testset path (opened by evaluator): {testset_fingerprint["path"]}')
    nncore.log(f'Testset SHA256 (hashed by evaluator): {testset_fingerprint["sha256"]}')
    nncore.log(f'Canonical scoring manifest: {os.path.realpath(args.canonical_records_json)}')
    nncore.log(f'Canonical scoring manifest SHA256: {canonical_manifest_sha256}')
    nncore.log(f'Canonical dataset content binding SHA256: {dataset_binding_sha256}')
    nncore.log(f'Raw mask protocol helper SHA256: {mask_protocol_sha256}')
    nncore.log(f'Sampling/GT decoder protocol SHA256: {sampling_gt_protocol_sha256}')
    nncore.log(f'Prediction media / evaluator SHA256: {media_sha256} / {evaluator_sha256}')
    nncore.log(f'Sampled frames: {sample_frames}')
    nncore.log(f'Prompt type / seed: {prompt_type} / {seed}')
    nncore.log(f'Coverage: {len(preds)}/{expected_total} (partial={partial})')
    nncore.log(f'Localization failures/missing: {localization_failures}/{expected_total}')
    nncore.log(f'Whole-sample failures/missing (fixed zero): {sample_failures}/{expected_total}')
    nncore.log(f'Recomputed mean sample Volume IoU (full denominator): {avg_volume_iou * 100:.5f}')
    nncore.log(f'Recomputed mean sample Volume Dice (full denominator): {avg_volume_dice * 100:.5f}')
    nncore.log(f'Oracle-conditioned QA accuracy (full denominator): {oracle_conditioned_qa_accuracy * 100:.5f}')
