# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import copy
import io
import os

import imageio.v3 as iio
import nncore
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from skyanchor.dataset.hybrid import DATASETS
from skyanchor.dataset.utils import process_vision_info
from skyanchor.eval.dronevideo_protocol import atomic_write_json
from skyanchor.eval.refcoco_protocol import (refcoco_mask_path,
                                             refcoco_mask_relative_path)
from skyanchor.eval.segmentation_protocol import (
    build_dataset_binding,
    build_inference_protocol,
    dataset_source_assets,
    initialize_inference_dir,
    load_segmentation_prediction_mask,
    segmentation_mask_path,
)
from skyanchor.model.builder import build_model
from skyanchor.utils.io import load_frames
from skyanchor.utils.transforms import get_sam2_transform
from skyanchor.utils.visualizer import Visualizer, random_color


def collate(batch):
    return batch[0]


class EvalDataset(Dataset):

    def __init__(self, annos, sam2_transform, sample_frames):
        super().__init__()
        self.annos = annos
        self.sam2_transform = sam2_transform
        self.sample_frames = sample_frames

    def __len__(self):
        return len(self.annos)

    def __getitem__(self, idx):
        anno = copy.deepcopy(self.annos[idx])

        frames, paths, _ = load_frames(anno['frames'], sample_frames=self.sample_frames, sample_for_llm_only=True)
        frame_size = frames.shape[1:3]

        assert len(anno['samples']) == 1
        sample = anno['samples'][0]

        if sample['type'] == 'query':
            media = 'image' if 'image' in anno['data_type'] else 'video'
            query = sample['query'].strip('.')
            query = query[0].lower() + query[1:]
            for key in ('the ', 'an ', 'a '):
                if query.startswith(key):
                    query = query[len(key):]
            question = f'Please segment the {query} in this {media}.'
        elif sample['type'] == 'sentence':
            question = f"{sample['query']} Please provide the segmentation mask."
        elif sample['type'] == 'explanatory':
            question = f"{sample['query']} Please provide the segmentation mask and explain why."
        elif sample['type'] == 'question':
            question = f"{sample['query']} Please answer the question and provide the segmentation mask."
        elif sample['type'] == 'description':
            question = f"Please segment the object according to the description: {sample['query']}"
        else:
            raise KeyError(f'unknown sample type: {sample}')

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': paths,
                'min_pixels': 128 * 28 * 28,
                'max_pixels': 256 * 28 * 28 * int(self.sample_frames / len(paths))
            }, {
                'type': 'text',
                'text': question
            }]
        }]

        text = processor.apply_chat_template(messages, add_generation_prompt=True)

        images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

        data = processor(text=[text], images=images, videos=videos, return_tensors='pt', **kwargs)

        data['frames'] = [self.sam2_transform(frames)]
        data['frame_size'] = [frame_size]

        data['question'] = question
        data['raw_frames'] = frames
        data['anno'] = copy.deepcopy(self.annos[idx])

        return data


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--seg_pred_path', required=True)
    parser.add_argument('--vis_pred_path')
    parser.add_argument('--image_size', type=int)
    parser.add_argument('--sample_frames', type=int, default=16)
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--dump', type=int, default=-1)
    parser.add_argument(
        '--allow-unverified-output-dir',
        action='store_true',
        help='Debug only: initialize a protocol over pre-existing unidentified outputs.')
    args = parser.parse_args()
    if args.chunk <= 0 or not 0 <= args.index < args.chunk:
        parser.error('--chunk must be positive and --index must satisfy 0 <= index < chunk')
    if args.dump > 0 and not args.vis_pred_path:
        parser.error('--vis_pred_path is required when --dump is enabled')
    return args


if __name__ == '__main__':
    args = parse_args()

    annos = DATASETS.get(args.dataset).load_annos(split=args.split)
    expected_pairs = [(str(anno['vid']), str(anno['samples'][0]['qid'])) for anno in annos]
    dataset_binding = build_dataset_binding(
        annos=annos,
        source_asset_paths=dataset_source_assets(
            DATASETS.get(args.dataset), args.dataset, args.split, annos))
    protocol_record = build_inference_protocol(
        model_path=args.model_path,
        dataset=args.dataset,
        split=args.split,
        sample_frames=args.sample_frames,
        num_shards=args.chunk,
        evaluator_path=__file__,
        expected_pairs=expected_pairs,
        dataset_binding=dataset_binding)
    installed_protocol = initialize_inference_dir(
        args.seg_pred_path,
        protocol_record,
        allow_unverified_existing=args.allow_unverified_output_dir)

    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]
    shard_expected_pairs = [(str(anno['vid']), str(anno['samples'][0]['qid'])) for anno in annos]

    model, processor = build_model(args.model_path, image_size=args.image_size, device=args.device, dtype=args.dtype)
    device = next(model.parameters()).device

    sam2_transform = get_sam2_transform(model.config.sam2_image_size)

    dataset = EvalDataset(annos, sam2_transform, args.sample_frames)
    data_loader = DataLoader(dataset, collate_fn=collate, num_workers=args.workers)

    collected, failed, processed_pairs = [], [], []
    for i, data in enumerate(nncore.ProgressBar(data_loader)):
        anno, question, frames = data.pop('anno'), data.pop('question'), data.pop('raw_frames')

        sample, frame_size = anno['samples'][0], data['frame_size'][0]

        data = data.to(device)
        data['frames'] = [data['frames'][0].to(model.sam2.dtype)]

        try:
            output_ids = model.generate(
                **data,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=None,
                max_new_tokens=512)

            assert data.input_ids.size(0) == output_ids.size(0) == 1
            output_ids = output_ids[0, data.input_ids.size(1):]

            if output_ids[-1] == processor.tokenizer.eos_token_id:
                output_ids = output_ids[:-1]

            response = processor.decode(output_ids, clean_up_tokenization_spaces=False)

            assert len(model.seg) >= 1, (len(model.seg), response, output_ids)

            if args.verbose:
                print()
                print(frames.size())
                print(question)
                print(response)
                print(len(model.seg))
                print()
        except Exception as e:
            print(f'\nInference failed ({i} of rank {args.index}/{args.chunk}): {anno} ({e})')
            print(getattr(model, 'seg', 'not found'))
            model.seg = [torch.zeros(1, len(anno['frames']), *frame_size)]
            # Persist only the stable identity. Full annotations may contain
            # binary RLE payloads and are unnecessary for fixed-zero scoring.
            failed.append(dict(
                anno=dict(vid=str(anno['vid']), samples=[dict(qid=str(sample['qid']))]),
                err=str(e)))

        assert model.seg[0].size(0) == 1
        assert model.seg[0].size(1) == frames.size(0) == len(anno['frames'])

        if any(
                key in args.dataset
                for key in ('revos', 'mevis', 'ref_youtube_vos', 'ref_davis17', 'ref_sav', 'groundmore')):
            out = model.seg[0][0].to(torch.uint8)
            out[out > 0] = 255
            out = out.numpy()
            for frm_idx in range(model.seg[0].size(1)):
                path = segmentation_mask_path(
                    args.seg_pred_path, anno['vid'], sample['qid'],
                    anno['frames'][frm_idx])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                nncore.imwrite(out[frm_idx], path)
                # A shard is not allowed to claim this expression as processed
                # unless every deterministic PNG was actually written,
                # decodes, and retains the canonical source dimensions.
                load_segmentation_prediction_mask(
                    args.seg_pred_path,
                    anno['vid'],
                    sample['qid'],
                    anno['frames'][frm_idx],
                    tuple(int(value) for value in frame_size),
                )
        elif any(key in args.dataset for key in ('refcoco', 'refcoco+', 'refcocog', 'reason_seg')):
            pred = model.seg[0][0][0].bool().to(torch.uint8).numpy() * 255
            if pred.shape != tuple(frame_size):
                raise ValueError(
                    f"prediction shape mismatch for {(anno['vid'], sample['qid'])}: "
                    f"expected {tuple(frame_size)}, got {pred.shape}")
            relative_mask = refcoco_mask_relative_path(anno['vid'], sample['qid'])
            mask_path = refcoco_mask_path(args.seg_pred_path, anno['vid'], sample['qid'])
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            iio.imwrite(mask_path, pred)
            collected.append(dict(
                vid=str(anno['vid']),
                qid=str(sample['qid']),
                prediction_mask=relative_mask))
        else:
            raise KeyError(f'unknown dataset: {args.dataset}')

        processed_pairs.append((str(anno['vid']), str(sample['qid'])))

        if args.dump > 0 and i % args.dump == 0:
            # Qualitative samples are selected only by the deterministic dump
            # interval. Ground-truth scores must never select which examples are
            # shown.
            jf_str = ''

            colors = [random_color(rgb=True, maximum=1) for _ in range(model.seg[0].size(0))]

            sample_inds = np.linspace(0, frames.size(0) - 1, 6, dtype=int)

            gifs, jpgs = [], []
            for frm_idx in range(frames.size(0)):
                vis = Visualizer(frames[frm_idx].numpy())

                for obj_idx in range(model.seg[0].size(0)):
                    fig = vis.draw_binary_mask_with_number(
                        model.seg[0][obj_idx, frm_idx].bool().numpy(), color=colors[obj_idx], alpha=0.3)

                buffer = io.BytesIO()
                fig.save(buffer)
                buffer.seek(0)
                gif = iio.imread(buffer)
                gifs.append(gif)

                if frm_idx in sample_inds:
                    buffer = io.BytesIO()
                    fig.save(buffer)
                    buffer.seek(0)
                    jpg = Image.open(buffer).convert('RGB')
                    jpgs.append(jpg)
                    buffer.close()

            nncore.mkdir(args.vis_pred_path)

            name = f"{args.index}_{i}_{anno['vid'].replace('/', '_')}"

            # 1: gif video with masks
            iio.imwrite(nncore.join(args.vis_pred_path, f'{name}{jf_str}.gif'), gifs, duration=100, loop=0)

            ws, hs = zip(*(jpg.size for jpg in jpgs))
            img = Image.new('RGB', (sum(ws), max(hs)), color=(255, 255, 255))

            offset = 0
            for jpg in jpgs:
                img.paste(jpg, (offset, 0))
                offset += jpg.width

            # 2: jpg video with masks
            img.save(nncore.join(args.vis_pred_path, f'{name}{jf_str}.jpg'))

    if len(failed) > 0:
        print(f'Number of failed samples (rank {args.index}/{args.chunk}): {len(failed)}')
    # Always overwrite this shard's failure sentinel, including with [], so a
    # successful rerun cannot inherit stale failures from an earlier attempt.
    atomic_write_json(
        nncore.join(args.seg_pred_path, f'failed_{args.index}.json'), failed)
    atomic_write_json(
        nncore.join(args.seg_pred_path, f'inference_shard_{args.index}.json'), {
            'protocol_fingerprint': installed_protocol['protocol_fingerprint'],
            'chunk': args.chunk,
            'index': args.index,
            'expected_pairs': [list(pair) for pair in shard_expected_pairs],
            'processed_pairs': [list(pair) for pair in processed_pairs],
            'failed_pairs': [[str(record['anno']['vid']), str(record['anno']['samples'][0]['qid'])]
                             for record in failed],
            'complete': processed_pairs == shard_expected_pairs,
        })

    if any(key in args.dataset for key in ('refcoco', 'refcoco+', 'refcocog', 'reason_seg')):
        nncore.dump(collected, nncore.join(args.seg_pred_path, f'output_{args.index}.json'))
