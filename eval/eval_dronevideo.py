#!/usr/bin/env python
# DroneVideo Level2 (referring segmentation) evaluation with multi-GPU parallel inference.
#
# The testset JSON is the single source of truth: the videos, the queries and the
# object ids (qid -> key in the SAM mask pkl) are all read from it, so adding or
# removing samples there is what controls what gets evaluated.
#
# Each completed video saves a protocol-bound JSON envelope. Resume accepts a
# cache only when checkpoint/testset/config fingerprints and all expected IDs
# match exactly. Atomic writes are safe for multiple workers/machines.

import argparse
import json
import logging
import os
import pickle
import sys
import time
from multiprocessing import Process, Queue
from queue import Empty

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from skyanchor.eval.dronevideo_protocol import (
    LEVEL2_RAW_KIND,
    ProtocolError,
    aggregate_raw_video_payloads,
    atomic_write_json,
    build_protocol,
    effective_model_provenance,
    expected_ids_by_video,
    find_completed_raw_videos,
    fingerprint_path,
    fingerprint_paths,
    initialize_protocol_dir,
    load_binary_prediction_asset,
    load_raw_video_payload,
    make_raw_video_payload,
    rows_with_failures_as_zero,
    save_binary_prediction_asset,
    video_result_path,
)
from skyanchor.eval.eval_seg import f_measure as davis_boundary_f


METRIC_BOUNDS = {metric: (0.0, 1.0) for metric in ("iou", "f", "acc", "rob")}


def setup_logging(log_file=None, level=logging.INFO):
    """Setup logging to both console and optional file."""
    fmt = '%(asctime)s [%(levelname)s] %(message)s'
    datefmt = '%Y-%m-%d %H:%M:%S'
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode='a'))
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)


def compute_mask_iou(pred_mask, gt_mask):
    inter = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    return inter / union if union > 0 else 0.0


def compute_boundary_f(pred_mask, gt_mask, bound_th=0.008):
    """Use the repository's shared disk-dilation DAVIS boundary scorer."""
    return float(davis_boundary_f(pred_mask, gt_mask, bound_th=bound_th))


def compute_accuracy(pred_mask, gt_mask):
    """Per-pixel accuracy (R2VOS-style)."""
    return float(np.mean(pred_mask == gt_mask))


def compute_robustness(pred_mask, gt_mask, foreground_mask):
    """Robustness: penalizes false positives relative to foreground area (R2VOS-style)."""
    neg = ((1 - gt_mask) * pred_mask).sum()
    pos = foreground_mask.sum()
    return float(max(1 - neg / (pos + 1e-6), 0.0))


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def collect_eval_samples(testset_path, vid_root, pkl_root, max_videos=0, start_video=0,
                         allow_missing_data_type=False):
    """Build per-video evaluation samples directly from the testset JSON.

    The testset is the single source of truth: every sample to be evaluated must
    appear in it. Each testset entry looks like::

        {"vid": ..., "video_path": "xxx.mp4", "samples": [
            {"qid": "251933", "query": "cyclist",
             "conversations": [[{"from": "human", ...}, {"from": "gpt", ...}]]}]}

    ``qid`` is the object id used to index the SAM mask pkl. Multiple entries may
    share the same ``vid``; they are merged so each video is loaded once.
    """
    with open(testset_path) as f:
        testset = json.load(f)

    by_video = {}
    for entry_index, entry in enumerate(testset):
        data_type = entry.get('data_type')
        if data_type is None and not allow_missing_data_type:
            raise ProtocolError(
                f"Testset entry {entry_index} is missing data_type; Level2 requires data_type='seg_video'"
            )
        if data_type is not None and data_type != 'seg_video':
            raise ProtocolError(
                f"Testset entry {entry_index} has data_type={data_type!r}; "
                "Level2 requires data_type='seg_video'"
            )
        video_name = entry['vid']
        video_file = entry.get('video_path')
        bucket = by_video.setdefault(video_name, {'video_file': video_file, 'items': []})
        if video_file and bucket['video_file'] and video_file != bucket['video_file']:
            raise ProtocolError(
                f"Conflicting video_path values for {video_name}: "
                f"{bucket['video_file']!r} and {video_file!r}"
            )
        if video_file and not bucket['video_file']:
            bucket['video_file'] = video_file
        for s in entry['samples']:
            conv = s['conversations'][0]
            bucket['items'].append({
                'obj_id': str(s['qid']),
                'ref': s.get('query', ''),
                'question': conv[0]['value'],
                'gt_answer': conv[1]['value'] if len(conv) > 1 else '',
            })

    samples = []
    selected_names = sorted(by_video)[start_video:]
    if max_videos > 0:
        selected_names = selected_names[:max_videos]
    for video_name in selected_names:
        bucket = by_video[video_name]
        video_file = bucket['video_file'] or (video_name + '.mp4')
        video_path = os.path.join(vid_root, video_file)
        pkl_path = os.path.join(pkl_root, video_name + '.pkl')
        samples.append({
            'video_name': video_name,
            'video_path': video_path,
            'pkl_path': pkl_path,
            'items': bucket['items'],
        })

    return samples


def eval_one_prediction(pred_masks, item, inds, rle_decode, pkl_data=None):
    obj_data = item['obj_data']
    eval_frames = item['eval_frames']
    frame_ious = []
    frame_fs = []
    frame_accs = []
    frame_robustness = []
    absence_fp_rates = []
    positive_frames = 0
    absence_false_positive_frames = 0

    for frame_0idx in eval_frames:
        pkl_frame = frame_0idx + 1
        frame_data = obj_data.get(pkl_frame)
        vid_h, vid_w = item['video_size']
        if frame_data is not None:
            vid_h = frame_data['video_height']
            vid_w = frame_data['video_width']

        gt_mask = np.zeros((vid_h, vid_w), dtype=np.uint8)
        if frame_data is not None:
            for rle in frame_data['masks'].values():
                gt_mask |= rle_decode(rle)

        try:
            pred_frame_idx = inds.index(frame_0idx)
        except ValueError:
            pred_frame_idx = -1

        if pred_frame_idx < 0 or pred_frame_idx >= pred_masks.shape[0]:
            pred_np = np.zeros((vid_h, vid_w), dtype=np.uint8)
        else:
            pred_mask_frame = pred_masks[pred_frame_idx]
            pred_resized = torch.nn.functional.interpolate(
                pred_mask_frame.unsqueeze(0).unsqueeze(0).float(),
                size=(vid_h, vid_w),
                mode='bilinear',
                align_corners=False
            )[0, 0] > 0
            pred_np = pred_resized.numpy().astype(np.uint8)
        # Positive frames are scored normally. Correct empty/empty frames earn
        # no free headline credit; false positives on absent frames score zero.
        if frame_data is not None and gt_mask.any():
            positive_frames += 1
            frame_ious.append(compute_mask_iou(pred_np, gt_mask))
            frame_fs.append(compute_boundary_f(pred_np, gt_mask))
            frame_accs.append(compute_accuracy(pred_np, gt_mask))

            # Robustness: build foreground mask from all objects in this frame.
            if pkl_data is not None:
                foreground_mask = np.zeros((vid_h, vid_w), dtype=np.uint8)
                for oid, odata in pkl_data.items():
                    if pkl_frame in odata:
                        for rle in odata[pkl_frame]['masks'].values():
                            foreground_mask |= rle_decode(rle)
                frame_robustness.append(compute_robustness(pred_np, gt_mask, foreground_mask))
        else:
            absence_fp_rate = float(pred_np.mean())
            absence_fp_rates.append(absence_fp_rate)
            if pred_np.any():
                # Correct empty/empty frames earn no headline credit, but an
                # explicit false positive on a target-absence frame must not be
                # invisible to headline J/F/A/R. Count that frame as zero.
                absence_false_positive_frames += 1
                frame_ious.append(0.0)
                frame_fs.append(0.0)
                frame_accs.append(0.0)
                frame_robustness.append(0.0)

    mean_j = float(np.mean(frame_ious)) if frame_ious else 0.0
    mean_f = float(np.mean(frame_fs)) if frame_fs else 0.0
    mean_a = float(np.mean(frame_accs)) if frame_accs else 0.0
    mean_r = float(np.mean(frame_robustness)) if frame_robustness else 0.0
    return (
        mean_j,
        mean_f,
        mean_a,
        mean_r,
        positive_frames,
        float(sum(absence_fp_rates)),
        len(absence_fp_rates),
        absence_false_positive_frames,
    )


def save_video_result(result_dir, video_name, results, protocol_fingerprint, expected_ids):
    """Validate and atomically save one complete raw-prediction envelope."""
    payload = make_raw_video_payload(
        protocol_fingerprint=protocol_fingerprint,
        video=video_name,
        expected_ids=expected_ids,
        results=results,
        record_kind=LEVEL2_RAW_KIND,
    )
    atomic_write_json(video_result_path(result_dir, video_name), payload)


def compute_sample_frames(vlen, base_frames, max_frames):
    """Compute number of frames to sample based on video length.

    - Short videos (<=base_frames): use all frames
    - Medium videos: use base_frames
    - Long videos (>300 frames): scale up, capped at max_frames
    """
    if vlen <= base_frames:
        return vlen
    # Scale: 1 frame per 30 frames of video, at least base_frames, at most max_frames
    scaled = max(base_frames, vlen // 30)
    return min(scaled, max_frames)


def validate_prediction_frame_count(predicted_frames, expected_frames):
    """Require exactly one prediction mask for every uniform sampled frame."""
    if predicted_frames < 0 or expected_frames < 0:
        raise ProtocolError('prediction and expected frame counts must be non-negative')
    if predicted_frames != expected_frames:
        relation = 'missing' if predicted_frames < expected_frames else 'extra'
        raise ProtocolError(
            f'{relation}_seg_frames: predicted={predicted_frames}, expected={expected_frames}'
        )
    return 0


def compute_uniform_frame_indices(vlen, base_frames, max_frames):
    """Reproduce the full-timeline sampling contract from decoded length."""

    if vlen <= 0:
        raise ProtocolError(f'video has no decodable frames: vlen={vlen}')
    actual_sample_frames = compute_sample_frames(vlen, base_frames, max_frames)
    if vlen > actual_sample_frames:
        return np.arange(
            0,
            vlen,
            (vlen - 1) / (actual_sample_frames - 1),
        )[:actual_sample_frames].round().astype(int).tolist()
    return list(range(vlen))


def _decoded_video_contract(video_path, base_frames, max_frames):
    import decord

    vr = decord.VideoReader(video_path, num_threads=1)
    vlen = len(vr)
    indices = compute_uniform_frame_indices(vlen, base_frames, max_frames)
    first_shape = tuple(map(int, vr[0].shape[:2]))
    if len(first_shape) != 2 or min(first_shape) <= 0:
        raise ProtocolError(f'invalid decoded video shape for {video_path}: {first_shape!r}')
    return indices, first_shape


def validate_level2_resume_assets(
    result_dir,
    samples,
    completed_videos,
    expected,
    protocol_fingerprint,
    base_frames,
    max_frames,
):
    """Accept resume only when every raw mask asset is present and canonical."""

    sample_by_video = {sample['video_name']: sample for sample in samples}
    invalid = {}
    for video in sorted(completed_videos):
        sample = sample_by_video[video]
        try:
            indices, video_size = _decoded_video_contract(
                sample['video_path'], base_frames, max_frames
            )
            records = load_raw_video_payload(
                video_result_path(result_dir, video),
                protocol_fingerprint=protocol_fingerprint,
                video=video,
                expected_ids=expected[video],
                record_kind=LEVEL2_RAW_KIND,
            )
            for record in records:
                load_binary_prediction_asset(
                    result_dir,
                    record,
                    expected_frame_indices=indices,
                    expected_spatial_shape=video_size,
                )
        except Exception as exc:
            invalid[video] = f'invalid raw prediction cache: {exc}'
    completed_videos.difference_update(invalid)
    return invalid


def recompute_level2_rows(
    raw_records,
    samples,
    result_dir,
    base_frames,
    max_frames,
):
    """Recompute every derived metric from canonical PKL/video plus raw masks."""

    from pycocotools.mask import decode as rle_decode

    canonical = {}
    for sample in samples:
        for item in sample['items']:
            key = (sample['video_name'], item['obj_id'])
            if key in canonical:
                raise ProtocolError(f'duplicate canonical Level2 identity: {key!r}')
            canonical[key] = item
    raw_by_video = {}
    for record in raw_records:
        key = (record['video'], record['obj_id'])
        if key not in canonical:
            raise ProtocolError(f'Level2 cache identity is not in canonical testset: {key!r}')
        raw_by_video.setdefault(record['video'], {})[record['obj_id']] = record

    rows = []
    for sample in samples:
        video = sample['video_name']
        records = raw_by_video.get(video)
        if records is None:
            continue  # aggregate_raw_video_payloads already emitted failures.
        try:
            indices, video_size = _decoded_video_contract(
                sample['video_path'], base_frames, max_frames
            )
            with open(sample['pkl_path'], 'rb') as stream:
                pkl_data = pickle.load(stream)
        except Exception as exc:
            rows.extend({
                'video': video,
                'obj_id': item['obj_id'],
                'error': f'canonical_asset_load_failed: {exc}',
            } for item in sample['items'])
            continue

        for item in sample['items']:
            obj_id = item['obj_id']
            raw = records[obj_id]
            if 'error' in raw:
                rows.append(dict(raw))
                continue
            if obj_id not in pkl_data:
                rows.append({'video': video, 'obj_id': obj_id, 'error': 'obj_not_in_pkl'})
                continue
            try:
                prediction = load_binary_prediction_asset(
                    result_dir,
                    raw,
                    expected_frame_indices=indices,
                    expected_spatial_shape=video_size,
                )
                obj_data = pkl_data[obj_id]
                eval_item = {
                    'obj_data': obj_data,
                    'eval_frames': indices,
                    'video_size': video_size,
                }
                scores = eval_one_prediction(
                    torch.from_numpy(prediction),
                    eval_item,
                    indices,
                    rle_decode,
                    pkl_data,
                )
                mean_iou, mean_f, mean_a, mean_r = scores[:4]
                n_positive, absence_fp_sum, n_absent, n_absent_false_positive = scores[4:]
                if n_positive == 0:
                    raise ProtocolError('no_nonempty_positive_gt_mask_in_uniform_sample')
                rows.append({
                    'video': video,
                    'obj_id': obj_id,
                    'ref': item['ref'],
                    'iou': mean_iou,
                    'f': mean_f,
                    'jf': (mean_iou + mean_f) / 2,
                    'acc': mean_a,
                    'rob': mean_r,
                    'n_frames': len(indices),
                    'n_positive_frames': n_positive,
                    'n_absent_frames': n_absent,
                    'n_absent_false_positive_frames': n_absent_false_positive,
                    'absence_fp_rate_sum': absence_fp_sum,
                })
            except Exception as exc:
                rows.append({
                    'video': video,
                    'obj_id': obj_id,
                    'error': f'metric_recompute_failed: {exc}',
                })
    return rows


def run_inference_on_gpu(gpu_id, model_path, samples, sample_frames, max_sample_frames, batch_size,
                         result_queue, completed_videos, result_dir, protocol_fingerprint,
                         expected):
    import decord

    from skyanchor.dataset.utils import process_vision_info
    from skyanchor.model.builder import build_model
    from skyanchor.utils.io import load_video
    from skyanchor.utils.transforms import get_sam2_transform

    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)

    logger = logging.getLogger(f'GPU{gpu_id}')

    logger.info(f"Loading model from {model_path} on {device}...")
    model, processor = build_model(model_path, attn_implementation='sdpa', device=device)
    processor.tokenizer.padding_side = 'left'
    sam2_transform = get_sam2_transform(model.config.sam2_image_size)
    logger.info(f"Model loaded. Processing {len(samples)} videos, batch_size={batch_size}...")

    total_objects = sum(len(s['items']) for s in samples)
    processed_objects = 0
    skipped_videos = 0
    all_results = []

    for vid_idx, sample in enumerate(samples):
        video_name = sample['video_name']
        video_path = sample['video_path']
        objects = sample['items']

        # Skip already completed videos (check again in case another process finished it)
        if video_name in completed_videos:
            skipped_videos += 1
            processed_objects += len(objects)
            continue

        logger.info(f"Video {vid_idx + 1}/{len(samples)}: {video_name} ({len(objects)} objects)")

        video_results = []
        try:
            # Determine actual sample frames based on video length
            decord.bridge.set_bridge('torch')
            vr = decord.VideoReader(video_path, num_threads=1)
            vlen = len(vr)
            actual_sample_frames = compute_sample_frames(vlen, sample_frames, max_sample_frames)

            frames, images = load_video(video_path, sample_frames=actual_sample_frames)
            frame_size = frames.shape[1:3]
            transformed_frames = sam2_transform(frames).to(model.sam2.dtype)

            inds = compute_uniform_frame_indices(vlen, sample_frames, max_sample_frames)

            valid_items = []
            for obj in objects:
                processed_objects += 1
                valid_items.append({
                    'obj_id': obj['obj_id'],
                    'question': obj['question'],
                })

            obj_batches = list(chunks(valid_items, batch_size))
            for batch_idx, batch_items in enumerate(obj_batches):
                logger.info(f"  {video_name}: batch {batch_idx + 1}/{len(obj_batches)} ({len(batch_items)} objects)")
                messages_batch = []
                for item in batch_items:
                    query = item['question']
                    messages_batch.append([{
                        'role': 'user',
                        'content': [{
                            'type': 'video',
                            'video': images,
                            'min_pixels': 128 * 28 * 28,
                            'max_pixels': 256 * 28 * 28,
                        }, {
                            'type': 'text',
                            'text': query
                        }]
                    }])

                texts = [processor.apply_chat_template(m, add_generation_prompt=True) for m in messages_batch]
                imgs, videos, kwargs = process_vision_info(messages_batch, return_video_kwargs=True)
                data = processor(text=texts, images=imgs, videos=videos, return_tensors='pt', padding=True, **kwargs)
                data['frames'] = [transformed_frames for _ in batch_items]
                data['frame_size'] = [frame_size for _ in batch_items]

                with torch.no_grad():
                    model.generate(
                        **data.to(device),
                        do_sample=False,
                        temperature=None,
                        top_k=None,
                        top_p=None,
                        repetition_penalty=None,
                        max_new_tokens=512)

                if not hasattr(model, 'seg') or len(model.seg) == 0:
                    for item in batch_items:
                        video_results.append({
                            'video': video_name,
                            'obj_id': item['obj_id'],
                            'error': 'no_seg_output',
                        })
                    continue

                if len(model.seg) != len(batch_items):
                    logger.error(f"Video {video_name} got {len(model.seg)} seg outputs for {len(batch_items)} queries")
                    for item in batch_items:
                        video_results.append({
                            'video': video_name,
                            'obj_id': item['obj_id'],
                            'error': f"seg_output_count_mismatch:{len(model.seg)}",
                        })
                    continue

                for item_idx, item in enumerate(batch_items):
                    pred_masks = model.seg[item_idx]
                    if pred_masks.dim() == 4:
                        pred_masks = pred_masks[0]
                    if pred_masks.dim() != 3:
                        video_results.append({
                            'video': video_name,
                            'obj_id': item['obj_id'],
                            'error': f"invalid_seg_shape:{tuple(pred_masks.shape)}",
                        })
                        continue
                    try:
                        validate_prediction_frame_count(int(pred_masks.shape[0]), len(inds))
                        binary_masks = torch.nn.functional.interpolate(
                            (pred_masks > 0).unsqueeze(1).float(),
                            size=tuple(map(int, frame_size)),
                            mode='bilinear',
                            align_corners=False,
                        )[:, 0] > 0
                        raw_record = save_binary_prediction_asset(
                            result_dir,
                            video=video_name,
                            obj_id=item['obj_id'],
                            sampled_frame_indices=inds,
                            masks=binary_masks.detach().cpu().numpy(),
                        )
                    except ProtocolError as exc:
                        video_results.append({
                            'video': video_name,
                            'obj_id': item['obj_id'],
                            'error': str(exc),
                        })
                        continue
                    video_results.append(raw_record)

        except Exception as e:
            logger.error(f"Error on video {video_name}: {e}")
            # Fail the whole video atomically. Do not retain earlier rows from a
            # partially processed video, which would duplicate expected IDs.
            video_results = []
            for obj in objects:
                video_results.append({
                    'video': video_name,
                    'obj_id': obj['obj_id'],
                    'error': str(e),
                })

        # Save this video's results as individual file
        save_video_result(
            result_dir,
            video_name,
            video_results,
            protocol_fingerprint,
            expected[video_name],
        )
        completed_videos.add(video_name)
        all_results.extend(video_results)

        if (vid_idx + 1) % 10 == 0:
            logger.info(
                f"{vid_idx + 1}/{len(samples)} videos, "
                f"{processed_objects}/{total_objects} raw mask predictions/errors persisted"
            )

    if skipped_videos:
        logger.info(f"Skipped {skipped_videos} already-completed videos")
    logger.info(f"Finished. {len(all_results)} results from this GPU.")
    result_queue.put((gpu_id, all_results))


def main():
    dataset_root = os.environ.get('DRONEVIDEO_ROOT', 'data/dronevideo')
    parser = argparse.ArgumentParser(description='DroneVideo Evaluation (Multi-GPU)')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--gpus', type=str, required=True, help='GPU IDs, e.g., "0,1,2,3"')
    parser.add_argument('--testset', type=str, required=True,
                        help='Path to testset JSON (single source of truth for samples/GT)')
    parser.add_argument('--vid-root', type=str, default=os.path.join(dataset_root, 'pexels.com_new'))
    parser.add_argument('--pkl-root', type=str, default=os.path.join(dataset_root, 'sam3-batch-save-seg'))
    parser.add_argument('--sample-frames', type=int, default=8, help='Frames to sample per video (base value, scales with video length)')
    parser.add_argument('--max-sample-frames', type=int, default=16, help='Max frames to sample regardless of video length')
    parser.add_argument('--batch-size', type=int, default=1, help='Object/query batch size per GPU for the same video')
    parser.add_argument('--start-video', type=int, default=0, help='Start index in sorted video list')
    parser.add_argument('--max-videos', type=int, default=0, help='Max videos to evaluate from start-video (0=all)')
    parser.add_argument('--result-dir', type=str, default='outputs/eval/dronevideo',
                        help='Directory to save per-video result JSON files')
    parser.add_argument('--log-file', type=str, default=None, help='Path to log file')
    parser.add_argument(
        '--allow-partial', action='store_true',
        help='Debug only: permit subset/incomplete runs. Metrics still use the full selected denominator.',
    )
    parser.add_argument(
        '--overwrite-incompatible-cache', action='store_true',
        help='Replace an incompatible protocol manifest and recompute mismatched per-video caches.',
    )
    parser.add_argument(
        '--expected-testset-sha256', dest='expected_testset_sha256',
        default=None,
        help=(
            'Externally obtained expected testset SHA-256. A match pins the manifest for reproducibility; '
            'it does not make a custom manifest official.'
        ),
    )
    parser.add_argument(
        '--allow-legacy-missing-data-type', action='store_true',
        help="Debug only: accept entries with no data_type; explicit non-'seg_video' values are always rejected.",
    )
    args = parser.parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file)
    logger = logging.getLogger('main')

    if args.start_video < 0 or args.max_videos < 0:
        parser.error('--start-video and --max-videos must be non-negative')
    if args.sample_frames < 2 or args.max_sample_frames < 2:
        parser.error('--sample-frames/--max-sample-frames must be >=2 for deterministic uniform sampling')
    if args.max_sample_frames < args.sample_frames:
        parser.error('--max-sample-frames must be greater than or equal to --sample-frames')
    if args.batch_size != 1:
        parser.error(
            '--batch-size must be 1: segmentation outputs are token-flattened and cannot be '
            'safely assigned across queries when a query emits zero or multiple SEG tokens'
        )
    partial_reasons = []
    if args.start_video:
        partial_reasons.append(f'start_video={args.start_video}')
    if args.max_videos:
        partial_reasons.append(f'max_videos={args.max_videos}')
    if args.allow_legacy_missing_data_type:
        partial_reasons.append('legacy_missing_data_type_allowed')
    if partial_reasons and not args.allow_partial:
        parser.error('debug subset/legacy manifest options require --allow-partial')

    logger.info(f"Testset: {args.testset}")
    gpu_ids = [int(g.strip()) for g in args.gpus.split(',')]
    if not gpu_ids:
        parser.error('--gpus must contain at least one GPU ID')
    num_gpus = len(gpu_ids)

    logger.info(f"Using {num_gpus} GPUs: {gpu_ids}")
    logger.info("Collecting evaluation samples...")
    all_testset_samples = collect_eval_samples(
        args.testset,
        args.vid_root,
        args.pkl_root,
        allow_missing_data_type=args.allow_legacy_missing_data_type,
    )
    all_testset_expected = expected_ids_by_video(all_testset_samples)
    samples = all_testset_samples[args.start_video:]
    if args.max_videos > 0:
        samples = samples[:args.max_videos]
    expected = expected_ids_by_video(samples)
    total_objects = sum(len(ids) for ids in expected.values())
    full_testset_objects = sum(len(ids) for ids in all_testset_expected.values())

    logger.info('Hashing checkpoint, testset, selected media/GT, and evaluator for cache isolation...')
    testset_fingerprint = fingerprint_path(args.testset)
    manifest_pinned = False
    if args.expected_testset_sha256 is not None:
        expected_sha = args.expected_testset_sha256.lower()
        if len(expected_sha) != 64 or any(char not in '0123456789abcdef' for char in expected_sha):
            parser.error('--expected-testset-sha256 must be exactly 64 hexadecimal characters')
        if testset_fingerprint['sha256'] != expected_sha:
            raise ProtocolError(
                f"Canonical testset hash mismatch: expected {expected_sha}, "
                f"found {testset_fingerprint['sha256']}"
            )
        manifest_pinned = True
    video_assets = fingerprint_paths(
        [sample['video_path'] for sample in samples], allow_missing=True
    )
    ground_truth_assets = fingerprint_paths(
        [sample['pkl_path'] for sample in samples], allow_missing=True
    )
    protocol_record = build_protocol(
        task='dronevideo_level2_segmentation',
        model_fingerprint=effective_model_provenance(args.model),
        testset_fingerprint=testset_fingerprint,
        evaluator_fingerprint={
            'script': fingerprint_path(__file__),
            'protocol_helper': fingerprint_path(os.path.join(REPO_ROOT, 'skyanchor/eval/dronevideo_protocol.py')),
            'shared_boundary_metric': fingerprint_path(os.path.join(REPO_ROOT, 'skyanchor/eval/eval_seg.py')),
        },
        config={
            'vid_root': str(os.path.realpath(args.vid_root)),
            'pkl_root': str(os.path.realpath(args.pkl_root)),
            'sample_frames': args.sample_frames,
            'max_sample_frames': args.max_sample_frames,
            'batch_size': args.batch_size,
            'start_video': args.start_video,
            'max_videos': args.max_videos,
            'frame_protocol': (
                'fixed_uniform_sample;positive_gt_frames_scored_normally;'
                'target_absence_with_nonempty_prediction_scores_zero;'
                'empty_empty_frames_excluded_without_credit'
            ),
            'zero_positive_sample_policy': 'score_zero_and_fail_closed',
            'prediction_frame_count_policy': 'exact_uniform_frame_count_required;missing_or_extra_is_error',
            'cache_contract': (
                'raw_binary_prediction_masks_only;all_metrics_recomputed_from_current_canonical_assets'
            ),
            'boundary_f': 'skyanchor.eval.eval_seg.f_measure(bound_th=0.008)',
            'generation': {'do_sample': False, 'max_new_tokens': 512},
            'video_assets': video_assets,
            'ground_truth_assets': ground_truth_assets,
            'expected_testset_sha256': args.expected_testset_sha256,
            'manifest_pinned': manifest_pinned,
            'allow_legacy_missing_data_type': args.allow_legacy_missing_data_type,
            'failure_scoring': 'zero_and_fail_closed',
        },
        expected=expected,
        partial_reasons=partial_reasons,
    )
    protocol_fingerprint = protocol_record['protocol_fingerprint']
    result_dir = args.result_dir
    initialize_protocol_dir(
        result_dir,
        protocol_record,
        overwrite_incompatible=args.overwrite_incompatible_cache,
    )

    completed_videos, invalid_caches = find_completed_raw_videos(
        result_dir,
        expected=expected,
        protocol_fingerprint=protocol_fingerprint,
        record_kind=LEVEL2_RAW_KIND,
    )
    invalid_caches.update(validate_level2_resume_assets(
        result_dir,
        samples,
        completed_videos,
        expected,
        protocol_fingerprint,
        args.sample_frames,
        args.max_sample_frames,
    ))
    for video, reason in sorted(invalid_caches.items()):
        logger.warning(f'Ignoring invalid/failed cache for {video}: {reason}')

    # Missing source assets are represented as explicit error rows. They can
    # never disappear from the denominator or leave a stale success cache active.
    missing_assets = []
    for sample in samples:
        missing = []
        if not os.path.isfile(sample['video_path']):
            missing.append(sample['video_path'])
        if not os.path.isfile(sample['pkl_path']):
            missing.append(sample['pkl_path'])
        if not missing:
            continue
        missing_assets.append({'video': sample['video_name'], 'paths': missing})
        error = 'missing_source_asset: ' + ', '.join(missing)
        rows = [
            {'video': sample['video_name'], 'obj_id': item['obj_id'], 'error': error}
            for item in sample['items']
        ]
        save_video_result(
            result_dir, sample['video_name'], rows, protocol_fingerprint, expected[sample['video_name']]
        )
        completed_videos.discard(sample['video_name'])

    missing_asset_videos = {item['video'] for item in missing_assets}

    # Filter out already completed videos
    pending_samples = [
        s for s in samples
        if s['video_name'] not in completed_videos and s['video_name'] not in missing_asset_videos
    ]
    pending_objects = sum(len(s['items']) for s in pending_samples)
    logger.info(f"Total videos: {len(samples)}, Already done: {len(samples) - len(pending_samples)}, Pending: {len(pending_samples)}")
    logger.info(f"Total objects: {total_objects}, Pending objects: {pending_objects}")

    new_results = []
    elapsed = 0.0
    worker_exit_codes = {}

    if not pending_samples:
        logger.info("All videos already evaluated, reporting from cached results.")
    else:
        # Distribute pending samples across GPUs. Empty chunks do not load a model.
        chunks_per_gpu = [[] for _ in range(min(num_gpus, len(pending_samples)))]
        for i, sample in enumerate(pending_samples):
            chunks_per_gpu[i % len(chunks_per_gpu)].append(sample)

        for i, chunk in enumerate(chunks_per_gpu):
            n_obj = sum(len(s['items']) for s in chunk)
            logger.info(f"  GPU {gpu_ids[i]}: {len(chunk)} videos, {n_obj} objects")

        result_queue = Queue()
        processes = []
        start_time = time.time()

        active_gpu_ids = gpu_ids[:len(chunks_per_gpu)]
        for i, gpu_id in enumerate(active_gpu_ids):
            p = Process(
                target=run_inference_on_gpu,
                args=(gpu_id, args.model, chunks_per_gpu[i], args.sample_frames, args.max_sample_frames,
                      args.batch_size, result_queue, completed_videos, result_dir,
                      protocol_fingerprint, expected)
            )
            p.start()
            processes.append(p)

        all_new_results = {}
        while len(all_new_results) < len(active_gpu_ids):
            try:
                gpu_id, results = result_queue.get(timeout=5)
                all_new_results[gpu_id] = results
            except Empty:
                crashed = [p for p in processes if p.exitcode not in (None, 0)]
                all_exited = all(p.exitcode is not None for p in processes)
                if not crashed and not all_exited:
                    continue
                logger.error(
                    'One or more inference workers exited without returning results: %s',
                    [(p.pid, p.exitcode) for p in processes],
                )
                for p in processes:
                    if p.is_alive():
                        p.terminate()
                break

        for p in processes:
            p.join()
        worker_exit_codes = {
            str(gpu_id): process.exitcode
            for gpu_id, process in zip(active_gpu_ids, processes)
        }

        elapsed = time.time() - start_time
        for gpu_id in active_gpu_ids:
            new_results.extend(all_new_results.get(gpu_id, []))

    # Aggregate against the exact expected set. Missing, corrupt, duplicate and
    # explicit-error rows all score zero and make a strict run fail.
    raw_cached_results, cache_failures = aggregate_raw_video_payloads(
        result_dir,
        expected=expected,
        protocol_fingerprint=protocol_fingerprint,
        record_kind=LEVEL2_RAW_KIND,
    )
    recomputed_results = recompute_level2_rows(
        raw_cached_results,
        samples,
        result_dir,
        args.sample_frames,
        args.max_sample_frames,
    )
    valid_results = [r for r in recomputed_results if 'error' not in r]
    explicit_errors = [r for r in recomputed_results if 'error' in r]
    error_results = explicit_errors + cache_failures
    scoring_rows = rows_with_failures_as_zero(recomputed_results, cache_failures, METRIC_BOUNDS)
    zero_positive_objects = sum(
        r.get('n_positive_frames') == 0
        or 'no_nonempty_positive_gt_mask' in str(r.get('error', ''))
        for r in recomputed_results
    )
    positive_frame_slots = sum(int(r.get('n_positive_frames', 0)) for r in recomputed_results)
    absent_frame_slots = sum(int(r.get('n_absent_frames', 0)) for r in recomputed_results)
    absence_diagnostic_frames = sum(int(r.get('n_absent_frames', 0)) for r in valid_results)
    absence_false_positive_frames = sum(
        int(r.get('n_absent_false_positive_frames', 0)) for r in valid_results)
    absence_fp_rate_sum = sum(float(r.get('absence_fp_rate_sum', 0.0)) for r in valid_results)
    mean_absence_fp_rate = (
        absence_fp_rate_sum / absence_diagnostic_frames if absence_diagnostic_frames else None
    )

    if scoring_rows:
        ious = [r.get('iou', 0.0) for r in scoring_rows]
        fs = [r.get('f', 0.0) for r in scoring_rows]
        accs = [r.get('acc', 0.0) for r in scoring_rows]
        robs = [r.get('rob', 0.0) for r in scoring_rows]
        mean_iou = np.mean(ious) * 100
        mean_f = np.mean(fs) * 100
        mean_jf = (mean_iou + mean_f) / 2
        mean_acc = np.mean(accs) * 100
        mean_rob = np.mean(robs) * 100
        jiou_05 = sum(1 for x in ious if x >= 0.5) / len(ious) * 100
        jiou_025 = sum(1 for x in ious if x >= 0.25) / len(ious) * 100
    else:
        mean_iou = mean_f = mean_jf = mean_acc = mean_rob = jiou_05 = jiou_025 = 0.0

    logger.info("=" * 60)
    logger.info("DroneVideo Level2 Segmentation Results")
    logger.info("=" * 60)
    logger.info(f"Model:   {args.model}")
    logger.info(f"Testset: {args.testset}")
    logger.info(f"Protocol: {protocol_fingerprint}")
    logger.info(f"Videos: {len(samples)}, Expected objects: {total_objects}, Returned rows: {len(raw_cached_results)}")
    logger.info(f"  New this run: {len(new_results)}")
    logger.info(f"Successful: {len(valid_results)}, Failed/missing: {len(error_results)}, "
                f"Coverage: {len(valid_results) / total_objects:.2%}")
    logger.info(
        f"Sampled frame coverage: positive={positive_frame_slots}, absent={absent_frame_slots}, "
        f"absent-with-false-positive={absence_false_positive_frames}, "
        f"zero-positive objects={zero_positive_objects}"
    )
    if mean_absence_fp_rate is not None:
        logger.info(f"Absence-frame false-positive pixel rate: {mean_absence_fp_rate:.6%}")
    logger.info(f"Time (this run): {elapsed:.1f}s")
    logger.info("-" * 60)
    logger.info(f"J (mIoU):  {mean_iou:.2f}%")
    logger.info(f"F:         {mean_f:.2f}%")
    logger.info(f"J&F:       {mean_jf:.2f}%")
    logger.info(f"A (Acc):   {mean_acc:.2f}%")
    logger.info(f"R (Rob):   {mean_rob:.2f}%")
    logger.info(f"J@0.5:     {jiou_05:.2f}%")
    logger.info(f"J@0.25:    {jiou_025:.2f}%")
    logger.info("=" * 60)

    error_counts = {}
    if error_results:
        from collections import Counter
        error_counts = dict(Counter(r.get('error', 'unknown') for r in error_results))
        logger.info("Error breakdown:")
        for err, cnt in sorted(error_counts.items(), key=lambda x: -x[1]):
            logger.info(f"  {err}: {cnt}")

    worker_failures = sum(code != 0 for code in worker_exit_codes.values())
    has_failures = bool(error_results) or bool(worker_failures)
    if partial_reasons or (has_failures and args.allow_partial):
        status = 'partial'
    elif has_failures:
        status = 'failed'
    else:
        status = 'complete'
    reporting_restrictions = sorted(set([
        *protocol_record['protocol']['reporting_restrictions'],
        *([] if manifest_pinned else ['UNPINNED_CANONICAL_TESTSET']),
        *([] if status == 'complete' else ['INCOMPLETE_EVALUATION']),
    ]))
    reportable = (
        protocol_record['protocol']['reportable'] is True
        and manifest_pinned
        and status == 'complete')
    summary = {
        'status': status,
        'protocol_complete': status == 'complete',
        'official': False,
        'reportable': reportable,
        'reporting_class': protocol_record['protocol']['reporting_class'],
        'reporting_restrictions': reporting_restrictions,
        'official_reason': (
            'no trusted canonical DroneVideo testset hash registry is bundled; compare the recorded '
            'manifest hash with the benchmark publisher independently'
        ),
        'manifest_pinned': manifest_pinned,
        'reproducible': status == 'complete' and manifest_pinned,
        'reproducibility_scope': (
            'protocol-bound recomputation only; raw prediction artifacts are not authenticity proofs'
        ),
        'prediction_artifacts_signed': False,
        'partial': status == 'partial',
        'partial_reasons': partial_reasons + (['incomplete_results'] if has_failures and args.allow_partial else []),
        'protocol_fingerprint': protocol_fingerprint,
        'protocol': protocol_record['protocol'],
        'model': args.model,
        'testset': args.testset,
        'videos': len(samples),
        'testset_total_videos': len(all_testset_samples),
        'testset_objects': total_objects,
        'testset_total_objects': full_testset_objects,
        'selected_fraction': total_objects / full_testset_objects,
        'returned_rows': len(raw_cached_results),
        'denominator_objects': len(scoring_rows),
        'coverage': len(valid_results) / total_objects,
        'valid': len(valid_results),
        'errors': len(error_results),
        'missing_assets': missing_assets,
        'sampled_frame_coverage': {
            'positive_frame_slots': positive_frame_slots,
            'absent_frame_slots': absent_frame_slots,
            'zero_positive_objects': zero_positive_objects,
            'absence_diagnostic_frames': absence_diagnostic_frames,
            'absence_false_positive_frames_scored_zero': absence_false_positive_frames,
            'absence_false_positive_pixel_rate': mean_absence_fp_rate,
        },
        'error_breakdown': error_counts,
        'J': mean_iou,
        'F': mean_f,
        'JF': mean_jf,
        'Acc': mean_acc,
        'Rob': mean_rob,
        'J@0.5': jiou_05,
        'J@0.25': jiou_025,
        'elapsed_seconds_this_run': elapsed,
        'execution': {
            'gpus': gpu_ids,
            'result_dir': str(os.path.realpath(result_dir)),
            'allow_partial': args.allow_partial,
            'overwrite_incompatible_cache': args.overwrite_incompatible_cache,
            'resumed_videos': len(completed_videos),
            'new_rows_this_run': len(new_results),
            'invalid_cache_reasons': invalid_caches,
            'worker_exit_codes': worker_exit_codes,
            'worker_failures': worker_failures,
        },
    }
    atomic_write_json(os.path.join(result_dir, 'summary.json'), summary)

    if status == 'failed':
        raise ProtocolError(
            f"Fail-closed evaluation: {len(error_results)} of {total_objects} expected objects "
            f"were missing/failed and {worker_failures} workers failed. See summary.json; "
            "use --allow-partial only for debugging."
        )


if __name__ == '__main__':
    main()
