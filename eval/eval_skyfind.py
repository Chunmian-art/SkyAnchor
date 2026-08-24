#!/usr/bin/env python
# SkyFind Test evaluation script with multi-GPU parallel inference
# Complete reproducible usage requires --expected-count and
# --expected-testset-sha256 pinned independently from the benchmark release;
# unsigned local provenance is still not official/reportable.

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Process, Queue
from queue import Empty

import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from skyanchor.eval.dronevideo_protocol import (effective_model_provenance,
                                                fingerprint_path,
                                                fingerprint_paths, hash_json)
from skyanchor.eval.skyfind_protocol import (prepare_skyfind_samples,
                                             recompute_skyfind_worker_result)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def mask_to_bbox(mask):
    """Convert binary mask to bounding box [x1, y1, x2, y2]."""
    if mask.sum() == 0:
        return None
    rows = torch.where(mask.any(dim=1))[0]
    cols = torch.where(mask.any(dim=0))[0]
    y1, y2 = rows[0].item(), rows[-1].item() + 1
    x1, x2 = cols[0].item(), cols[-1].item() + 1
    return [x1, y1, x2, y2]


def run_inference_on_gpu(gpu_id, model_path, samples, image_root):
    """Run inference on a single GPU."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    import re
    import torch
    from skyanchor.constants import SEG_TOKEN
    from skyanchor.dataset.utils import process_vision_info
    from skyanchor.model.builder import build_model
    from skyanchor.utils.transforms import get_sam2_transform

    print(f"[GPU {gpu_id}] Loading model from {model_path}...")
    model, processor = build_model(model_path, attn_implementation='sdpa')
    sam2_transform = get_sam2_transform(model.config.sam2_image_size)
    device = next(model.parameters()).device
    print(f"[GPU {gpu_id}] Model loaded. Processing {len(samples)} samples...")

    from tqdm import tqdm
    results = []
    for i, sample in enumerate(tqdm(samples, desc=f"GPU {gpu_id}", position=gpu_id)):
        try:
            img_path = os.path.join(image_root, sample['fileName'])
            img = Image.open(img_path).convert('RGB')
            img_w, img_h = img.size
            expression = sample['expression']

            # Build prompt
            query = f"Can you segment the {expression.strip().rstrip('.')} in this image?"

            messages = [{
                'role': 'user',
                'content': [{
                    'type': 'image',
                    'image': img,
                }, {
                    'type': 'text',
                    'text': query
                }]
            }]

            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

            data = processor(text=[text], images=images, videos=videos, return_tensors='pt', **kwargs)

            # Prepare frames for SAM2
            img_tensor = torch.from_numpy(np.array(img)).unsqueeze(0)  # (1, H, W, 3)
            data['frames'] = [sam2_transform(img_tensor).to(model.sam2.dtype)]
            data['frame_size'] = [(img_h, img_w)]

            with torch.no_grad():
                output_ids = model.generate(
                    **data.to(device),
                    do_sample=False,
                    temperature=None,
                    top_k=None,
                    top_p=None,
                    repetition_penalty=None,
                    max_new_tokens=512)

            # Extract mask
            pred_bbox = None
            if hasattr(model, 'seg') and len(model.seg) > 0:
                mask = model.seg[0]  # (1, N_frames, H, W)
                if mask.dim() == 4:
                    mask = mask[0, 0]
                elif mask.dim() == 3:
                    mask = mask[0]
                # Resize mask to original image size
                mask = torch.nn.functional.interpolate(
                    mask.unsqueeze(0).unsqueeze(0).float(),
                    size=(img_h, img_w),
                    mode='bilinear',
                    align_corners=False
                )[0, 0] > 0
                pred_bbox = mask_to_bbox(mask)

            results.append({
                'eval_id': sample['_eval_id'],
                'eval_index': sample['_eval_index'],
                'pred_bbox': pred_bbox,
                'error': None,
            })

        except Exception as e:
            print(f"[GPU {gpu_id}] Error on {sample['fileName']}: {e}")
            results.append({
                'eval_id': sample['_eval_id'],
                'eval_index': sample['_eval_index'],
                'pred_bbox': None,
                'error': f'{type(e).__name__}: {e}',
            })

    print(f"[GPU {gpu_id}] Finished. {len(results)} samples processed.")
    return results


def worker_entry(worker_id, gpu_id, model_path, samples, image_root, result_queue):
    """Always report worker-level failures, including model-load/OOM errors."""
    try:
        results = run_inference_on_gpu(gpu_id, model_path, samples, image_root)
        result_queue.put({
            'worker_id': worker_id,
            'gpu_id': gpu_id,
            'results': results,
            'error': None,
        })
    except BaseException as exc:
        result_queue.put({
            'worker_id': worker_id,
            'gpu_id': gpu_id,
            'results': [],
            'error': f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}',
        })


def main():
    dataset_root = os.environ.get('SKYFIND_ROOT', 'data/SkyFind')
    parser = argparse.ArgumentParser(description='SkyFind Test Evaluation (Multi-GPU)')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--gpus', type=str, required=True, help='GPU IDs, e.g., "0,1,2,3"')
    parser.add_argument(
        '--test-json',
        '--val-json',
        dest='test_json',
        type=str,
        default=os.path.join(dataset_root, 'Test.json'),
        help='Test annotation JSON. --val-json is retained as a deprecated alias.')
    parser.add_argument('--image-root', type=str, default=os.path.join(dataset_root, 'images'))
    parser.add_argument('--output', type=str, default=None, help='Output result JSON path')
    parser.add_argument('--num-samples', type=int, default=None, help='Limit number of samples (for quick test)')
    parser.add_argument('--num-workers-per-gpu', type=int, default=1, help='Number of model instances per GPU')
    parser.add_argument('--expected-count', type=int, default=None,
                        help='Pinned canonical query-pair count after deterministic manifest expansion.')
    parser.add_argument('--expected-testset-sha256', type=str, default=None,
                        help='Pinned SHA256 of canonical Test.json for a complete reproducible run.')
    parser.add_argument('--allow-unverified-testset', action='store_true',
                        help='Debug only: run without a pinned count/hash; output is marked partial/unverified.')
    parser.add_argument('--allow-partial', action='store_true',
                        help='Debug only: permit subsets or per-sample failures; output is marked partial.')
    args = parser.parse_args()

    # Parse GPU IDs
    gpu_ids = [int(g.strip()) for g in args.gpus.split(',')]
    num_gpus = len(gpu_ids)
    num_workers_per_gpu = args.num_workers_per_gpu
    if not gpu_ids or num_workers_per_gpu <= 0:
        raise ValueError('At least one GPU and a positive --num-workers-per-gpu are required')
    configured_workers = num_gpus * num_workers_per_gpu
    print(f"Using {num_gpus} GPUs: {gpu_ids}, {num_workers_per_gpu} workers per GPU, "
          f"{configured_workers} configured workers")

    # Attach IDs before sharding so missing or duplicate worker outputs cannot
    # silently change the metric denominator.
    with open(args.test_json) as f:
        raw_manifest = json.load(f)
    testset_sha256 = sha256_file(args.test_json)
    test_data, manifest_schema, manifest_rows = prepare_skyfind_samples(raw_manifest)
    full_total = len(test_data)
    pin_values = (args.expected_count, args.expected_testset_sha256)
    if (pin_values[0] is None) != (pin_values[1] is None):
        parser.error('--expected-count and --expected-testset-sha256 must be supplied together')
    manifest_pinned = all(value is not None for value in pin_values)
    if not manifest_pinned and not args.allow_unverified_testset:
        parser.error(
            'A complete SkyFind run requires --expected-count and --expected-testset-sha256. '
            'Use --allow-unverified-testset only for explicitly labelled debugging.')
    if manifest_pinned:
        if args.expected_count <= 0:
            parser.error('--expected-count must be positive')
        if full_total != args.expected_count:
            raise ValueError(f'Test manifest count mismatch: expected {args.expected_count}, found {full_total}')
        if testset_sha256.lower() != args.expected_testset_sha256.lower():
            raise ValueError(
                f'Test manifest SHA256 mismatch: expected {args.expected_testset_sha256.lower()}, '
                f'found {testset_sha256}')
    if args.num_samples is not None:
        if args.num_samples <= 0:
            raise ValueError('--num-samples must be positive')
        if not args.allow_partial:
            parser.error('--num-samples is a debug subset option and requires --allow-partial')
        test_data = test_data[:args.num_samples]
    partial_reasons = []
    if not manifest_pinned:
        partial_reasons.append('unverified_test_manifest')
    if len(test_data) != full_total:
        partial_reasons.append(f'num_samples={len(test_data)}')
    partial = bool(partial_reasons)
    print(
        f"Manifest schema: {manifest_schema}; raw rows: {manifest_rows}; "
        f"expanded query pairs: {full_total}")
    print(f"Selected test query pairs: {len(test_data)}/{full_total} (partial={partial})")

    total_workers = min(configured_workers, len(test_data))
    print(f'Launching {total_workers} active worker(s); empty workers are omitted.')

    # Split data across all workers
    chunks = [[] for _ in range(total_workers)]
    for i, sample in enumerate(test_data):
        chunks[i % total_workers].append(sample)

    for i in range(total_workers):
        gpu_id = gpu_ids[i // num_workers_per_gpu]
        worker_idx = i % num_workers_per_gpu
        print(f"  GPU {gpu_id} worker {worker_idx}: {len(chunks[i])} samples")

    # Launch processes
    result_queue = Queue()
    processes = []
    start_time = time.time()
    print('Hashing model checkpoint, selected images, and evaluator for result provenance...')
    model_fingerprint = effective_model_provenance(args.model)
    image_fingerprint = fingerprint_paths(
        [os.path.join(args.image_root, sample['fileName']) for sample in test_data],
        allow_missing=args.allow_partial)
    evaluator_fingerprint = fingerprint_path(__file__)
    protocol_fingerprint = hash_json({
        'model_sha256': model_fingerprint['sha256'],
        'testset_sha256': testset_sha256,
        'manifest_schema': manifest_schema,
        'manifest_rows': manifest_rows,
        'selected_images_sha256': image_fingerprint['sha256'],
        'evaluator_sha256': evaluator_fingerprint['sha256'],
        'selected_eval_ids': [sample['_eval_id'] for sample in test_data],
        'bbox_metric': 'xyxy_iou_from_binary_mask_bbox',
        'thresholds': [0.25, 0.5],
    })

    for i in range(total_workers):
        gpu_id = gpu_ids[i // num_workers_per_gpu]
        p = Process(
            target=worker_entry,
            args=(i, gpu_id, args.model, chunks[i], args.image_root, result_queue)
        )
        p.start()
        processes.append(p)

    # Collect results
    all_results = []
    worker_messages = {}
    while len(worker_messages) < total_workers:
        try:
            message = result_queue.get(timeout=5)
        except Empty:
            crashed = [
                (index, process.exitcode) for index, process in enumerate(processes)
                if process.exitcode not in (None, 0)
            ]
            if crashed:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    process.join()
                raise RuntimeError(f'SkyFind worker process exited without a result: {crashed}')
            if all(process.exitcode is not None for process in processes):
                missing_workers = sorted(set(range(total_workers)) - set(worker_messages))
                raise RuntimeError(f'SkyFind workers exited without queue results: {missing_workers}')
            continue
        worker_id = message['worker_id']
        if worker_id in worker_messages:
            raise RuntimeError(f'Duplicate completion message from worker {worker_id}')
        worker_messages[worker_id] = message

    worker_errors = {
        worker_id: message['error'] for worker_id, message in worker_messages.items()
        if message['error'] is not None
    }
    for worker_id in sorted(worker_messages):
        all_results.extend(worker_messages[worker_id]['results'])

    for p in processes:
        p.join()
    bad_exitcodes = [(index, process.exitcode) for index, process in enumerate(processes) if process.exitcode != 0]
    if bad_exitcodes:
        raise RuntimeError(f'SkyFind worker exit failures: {bad_exitcodes}')
    if worker_errors:
        raise RuntimeError(f'SkyFind worker failure(s): {worker_errors}')

    elapsed = time.time() - start_time

    # Compute metrics
    merged_results = sorted(all_results, key=lambda item: item['eval_index'])
    expected_ids = [sample['_eval_id'] for sample in test_data]
    result_ids = [result['eval_id'] for result in merged_results]
    if len(result_ids) != len(set(result_ids)):
        raise RuntimeError('Duplicate evaluation IDs returned by workers')
    if set(result_ids) != set(expected_ids) or len(result_ids) != len(expected_ids):
        missing = sorted(set(expected_ids) - set(result_ids))
        unexpected = sorted(set(result_ids) - set(expected_ids))
        raise RuntimeError(
            f'Incomplete worker output: expected={len(expected_ids)}, got={len(result_ids)}, '
            f'missing={missing[:5]}, unexpected={unexpected[:5]}')

    canonical_by_id = {sample['_eval_id']: sample for sample in test_data}
    recomputed_results = []
    for raw_result in merged_results:
        sample = canonical_by_id[raw_result['eval_id']]
        image_path = os.path.join(args.image_root, sample['fileName'])
        image_width = image_height = None
        if raw_result['pred_bbox'] is not None:
            with Image.open(image_path) as image:
                image_width, image_height = image.size
        recomputed_results.append(recompute_skyfind_worker_result(
            sample,
            raw_result,
            image_width=image_width,
            image_height=image_height,
        ))
    merged_results = recomputed_results

    total = len(merged_results)
    acc_05 = sum(r['correct_05'] for r in merged_results) / total * 100
    acc_025 = sum(r['correct_025'] for r in merged_results) / total * 100
    mean_iou = sum(r['iou'] for r in merged_results) / total * 100
    no_pred = sum(1 for r in merged_results if r['pred_bbox'] is None)
    failures = sum(1 for r in merged_results if r['error'] is not None)
    if failures:
        if not args.allow_partial:
            run_status = 'failed'
        else:
            run_status = 'partial'
            partial_reasons.append(f'sample_failures={failures}')
            partial = True
    else:
        run_status = 'partial' if partial else 'complete'
    reporting_restrictions = sorted(set([
        *model_fingerprint['restrictions'],
        *([] if manifest_pinned else ['UNPINNED_CANONICAL_TESTSET']),
        *([] if run_status == 'complete' else ['INCOMPLETE_EVALUATION']),
    ]))
    reportable = (
        model_fingerprint['reportable'] is True
        and manifest_pinned
        and run_status == 'complete')

    print("\n" + "=" * 60)
    print(f"SkyFind Test Evaluation Results")
    print(f"=" * 60)
    print(f"Model: {args.model}")
    print(f"Samples: {total}")
    print(f"Time: {elapsed:.1f}s ({total/elapsed:.2f} samples/s)")
    print(f"No prediction: {no_pred}/{total} ({no_pred/total*100:.1f}%)")
    print(f"Failures (scored as zero): {failures}/{total}")
    print(f"-" * 60)
    print(f"Acc@0.5:  {acc_05:.2f}%")
    print(f"Acc@0.25: {acc_025:.2f}%")
    print(f"Mean IoU: {mean_iou:.2f}%")
    print(f"=" * 60)

    # Save results
    output_path = args.output
    if output_path is None:
        model_name = os.path.basename(args.model.rstrip('/'))
        suffix = f'_partial-{total}' if partial else ''
        output_path = os.path.join('outputs', 'eval', f'skyfind_test_{model_name}{suffix}.json')

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    summary = {
        'status': run_status,
        'protocol_complete': run_status == 'complete',
        'reproducible_full_manifest_run': run_status == 'complete',
        'official': False,
        'reportable': reportable,
        'prediction_artifacts_signed': False,
        'reproducibility_scope': (
            'content-bound model, test manifest, selected images, evaluator, and '
            'sample IDs with primary-process metric recomputation; the runtime '
            'environment and hardware are not attested'
        ),
        'authenticity_scope': (
            'unsigned local prediction and summary artifacts; content fingerprints '
            'detect changes but do not prove that the claimed model produced them'
        ),
        'reporting_class': model_fingerprint['reporting_class'],
        'reporting_restrictions': reporting_restrictions,
        'official_note': 'This repository does not embed the upstream canonical hash; verify the pinned hash '
                         'against the benchmark release before calling a result official.',
        'model': args.model,
        'model_path_resolved': os.path.realpath(args.model),
        'model_fingerprint': model_fingerprint,
        'protocol_fingerprint': protocol_fingerprint,
        'evaluator_fingerprint': evaluator_fingerprint,
        'selected_image_fingerprint': image_fingerprint,
        'test_json': os.path.realpath(args.test_json),
        'testset_sha256': testset_sha256,
        'expected_testset_sha256': args.expected_testset_sha256,
        'expected_count': args.expected_count,
        'manifest_pinned': manifest_pinned,
        'manifest_schema': manifest_schema,
        'manifest_rows': manifest_rows,
        'full_total': full_total,
        'total': total,
        'partial': partial,
        'partial_reasons': partial_reasons,
        'num_samples_requested': args.num_samples,
        'gpus': gpu_ids,
        'num_workers_per_gpu': num_workers_per_gpu,
        'acc_05': acc_05,
        'acc_025': acc_025,
        'mean_iou': mean_iou,
        'no_pred': no_pred,
        'failures': failures,
        'time_seconds': elapsed,
        'results': merged_results,
    }
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    if run_status == 'failed':
        raise RuntimeError(
            f'Fail-closed SkyFind evaluation: {failures} sample(s) failed. '
            'They were scored as zero in the saved summary; use --allow-partial only for debugging.')


if __name__ == '__main__':
    main()
