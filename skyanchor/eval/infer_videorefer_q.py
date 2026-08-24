# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import copy
import io
import os
import re

import imageio.v3 as iio
import matplotlib.pyplot as plt
import nncore
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as T
from PIL import Image

from skyanchor.constants import MEM_TOKEN
from skyanchor.dataset.hybrid import DATASETS
from skyanchor.dataset.utils import process_masks, process_vision_info
from skyanchor.eval.dronevideo_protocol import (effective_model_provenance,
                                                fingerprint_path,
                                                fingerprint_paths)
from skyanchor.eval.frame_sampling import align_object_masks_to_frames
from skyanchor.model.builder import build_model
from skyanchor.utils.io import load_frames_with_required_index
from skyanchor.utils.transforms import get_sam2_transform


def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap('tab10')
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset')
    parser.add_argument('--split')
    parser.add_argument('--model_path')
    parser.add_argument('--res_pred_path')
    parser.add_argument('--vis_pred_path')
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        '--single-frame-mode',
        '--single_frame_mode',
        dest='prompt_mode',
        action='store_const',
        const='single_frame',
        help='Use only the annotated region at the specified prompt frame (default).')
    prompt_group.add_argument(
        '--full-trajectory-prompt',
        dest='prompt_mode',
        action='store_const',
        const='full_trajectory',
        help='Explicit oracle protocol: provide annotated regions at every sampled timestamp.')
    parser.set_defaults(prompt_mode='single_frame')
    parser.add_argument('--image_size', type=int)
    parser.add_argument('--sample_frames', type=int, default=16)
    parser.add_argument('--num_threads', type=int, default=0)
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dump', type=int, default=-1)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    if args.chunk <= 0 or args.index < 0 or args.index >= args.chunk:
        raise SystemExit(f'Invalid shard selection: chunk={args.chunk}, index={args.index}')
    if args.sample_frames < 2:
        raise SystemExit('--sample_frames must be at least 2 for video evaluation')

    if args.prompt_mode == 'full_trajectory':
        print('[PROTOCOL WARNING] Full-trajectory annotated regions are being provided to the model. '
              'Do not report this run as single-frame or end-to-end grounding.')

    if args.chunk > 1:
        pred_path = nncore.join(args.res_pred_path, f'output_{args.index}.json')
    else:
        pred_path = nncore.join(args.res_pred_path, 'output.json')

    print(f'Dataset: {args.dataset}({args.split}) Chunk: {args.chunk} Index: {args.index} Output Path: {pred_path}')

    model_fingerprint = effective_model_provenance(args.model_path)
    evaluator_fingerprint = fingerprint_path(__file__)
    model, processor = build_model(args.model_path, image_size=args.image_size, device=args.device)
    device = next(model.parameters()).device

    sam2_transform = get_sam2_transform(model.config.sam2_image_size)

    dataset_cls = DATASETS.get(args.dataset)
    dataset_fingerprint = fingerprint_path(dataset_cls.ANNO_PATH)
    annos = dataset_cls.load_annos(split=args.split)
    media_fingerprint = fingerprint_paths(anno['video_path'] for anno in annos)
    eval_total = len(annos)
    for eval_idx, anno in enumerate(annos):
        anno['eval_id'] = f'{args.dataset}:{args.split}:{eval_idx}'
        anno['eval_index'] = eval_idx
        anno['eval_total'] = eval_total
        anno['eval_model_path'] = os.path.realpath(args.model_path)
        anno['eval_model_sha256'] = model_fingerprint['sha256']
        anno['eval_model_reporting_class'] = model_fingerprint['reporting_class']
        anno['eval_model_reportable'] = model_fingerprint['reportable']
        anno['eval_model_restrictions'] = model_fingerprint['restrictions']
        anno['eval_testset_sha256'] = dataset_fingerprint['sha256']
        anno['eval_media_sha256'] = media_fingerprint['sha256']
        anno['eval_evaluator_sha256'] = evaluator_fingerprint['sha256']
        anno['eval_sample_frames'] = args.sample_frames
    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]

    dumps = []
    for i in nncore.ProgressBar(range(len(annos))):
        anno = copy.deepcopy(annos[i])
        dump = copy.deepcopy(annos[i])

        question, ans = anno['question'], anno['ans']

        sparse_masks = anno['single_frame_masks'] if args.prompt_mode == 'single_frame' else anno['masks']
        dump['eval_protocol'] = (
            'videorefer_full_timeline_single_frame_region_prompt'
            if args.prompt_mode == 'single_frame'
            else 'videorefer_full_timeline_full_trajectory_region_prompt_oracle')
        dump['eval_reportable'] = (
            model_fingerprint['reportable'] and args.prompt_mode != 'full_trajectory')
        dump['eval_reporting_restrictions'] = sorted(set([
            *model_fingerprint['restrictions'],
            *(['FULL_TRAJECTORY_GT_REGION_ORACLE']
              if args.prompt_mode == 'full_trajectory' else []),
        ]))

        print()
        print(anno['video_path'])
        print(len(anno['all_frame_inds']), anno['frame_idx'], anno['all_frame_inds'])
        print(question)

        frames, paths, inds = load_frames_with_required_index(
            anno['video_path'],
            anno['frame_idx'],
            sample_frames=args.sample_frames,
            sample_for_llm_only=False,
            num_threads=args.num_threads)

        frame_size = frames.shape[1:3]

        # all samples should be videos
        assert len(paths) > 1

        assert anno['frame_idx'] in anno['all_frame_inds'], (anno['frame_idx'], anno['all_frame_inds'])
        prompt_frame_idx = inds.index(anno['frame_idx'])
        masks = align_object_masks_to_frames(anno['all_frame_inds'], sparse_masks, inds)

        label_mask = process_masks(
            dict(mask_type='rle', masks=masks), frame_size, list(range(len(inds))))
        label_mask = torch.stack([torch.stack(o) for o in label_mask]).transpose(0, 1)
        assert label_mask.shape[2:] == frame_size
        cache_mask = label_mask.clone()
        refer_mask = label_mask.clone()
        label_mask = T.resize(label_mask, (model.config.sam2_image_size, model.config.sam2_image_size))
        label_mask = label_mask > 0

        # ensure refer mask has the correct number of frames
        num_objs = refer_mask.size(1)
        if refer_mask.size(0) % 2 != 0:
            refer_mask = torch.cat((refer_mask, refer_mask[-1, None]))
        refer_mask = refer_mask.flatten(1)
        refer_mask = F.max_pool1d(refer_mask.transpose(-1, -2), kernel_size=2, stride=2).transpose(-1, -2)
        refer_mask = refer_mask.view(-1, num_objs, *frame_size)

        prompt = question

        vids = []
        empty_object_ids = []
        for obj_idx in range(num_objs):
            if not refer_mask[:, obj_idx].any():
                empty_object_ids.append(obj_idx)
            tids = (refer_mask[:, obj_idx].any(dim=(-1, -2)).nonzero()[:, 0] * 2 + 1).tolist()
            vids.append(tids)
        if empty_object_ids:
            raise RuntimeError(
                f'Annotated input regions are empty for object indices {empty_object_ids}; '
                'refusing an unconditioned fallback.')

        prefix = f'Here is a video with {len(paths)} frames denoted as <1> to <{len(paths)}>. The highlighted regions are as follows:\n'

        matches = re.findall(r'<object\d+><region>', prompt)
        assert len(matches) == len(vids) > 0, prompt
        for match, tids in zip(matches, vids):
            # '<object0><region>' -> '0' '<object0>'
            oid, obj = match[7:-9], match[:-8]
            assert oid == str(int(oid)), match
            prefix += f'[{oid}]: ' + ' '.join([f'<{tid}>-<{tid + 1}> ' + MEM_TOKEN for tid in tids]) + '\n'
            prompt = prompt.replace(match, f'[{oid}]').replace(obj, f'[{oid}]')

        assert '<region>' not in prompt and '<object' not in prompt, prompt

        prompt = prefix + prompt
        print(prompt)
        print(ans)

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': paths,
                'num_threads': args.num_threads,
                'min_pixels': 100 * 28 * 28,
                'max_pixels': 144 * 28 * 28 * int(args.sample_frames / len(paths))
            }, {
                'type': 'text',
                'text': prompt
            }]
        }]

        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        text += 'The best option is ('

        images, videos = process_vision_info(messages)

        data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
        data = data.to(device)

        # spatial patch size set to 14, spatial merge size set to 2
        refer_mask = T.resize(refer_mask, (data['video_grid_thw'][0][1] * 14, data['video_grid_thw'][0][2] * 14))
        refer_mask = F.max_pool2d(refer_mask, kernel_size=28, stride=28)
        refer_mask = refer_mask > 0

        empty_after_pooling = (~refer_mask.any(dim=(0, 2, 3))).nonzero()[:, 0].tolist()
        if empty_after_pooling:
            raise RuntimeError(
                f'Annotated input regions vanished after visual token pooling for object indices '
                f'{empty_after_pooling}; refusing an unconditioned fallback.')

        assert refer_mask.size(0) == data['video_grid_thw'][0][0]
        assert refer_mask.size(2) == data['video_grid_thw'][0][1] // 2
        assert refer_mask.size(3) == data['video_grid_thw'][0][2] // 2

        data['refer_mask'] = [refer_mask.to(device)]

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
        print(response)

        dump['response'] = response
        dump['eval_sampled_frame_indices'] = inds
        dump['eval_prompt_frame_index'] = anno['frame_idx']

        # This is the annotated input region, not a model prediction. It is used
        # only for optional protocol visualization below.
        input_region_mask = cache_mask.transpose(0, 1)
        assert input_region_mask.size(1) == len(inds)

        if args.dump > 0 and i % args.dump == 0:
            nncore.mkdir(args.vis_pred_path)

            gif_path = nncore.join(
                args.vis_pred_path,
                f"{args.index}_{i}_{anno['vid'].replace('/', '_')}_input_region.gif")

            imgs = []
            for idx in range(len(inds)):
                buffer = io.BytesIO()
                plt.figure()
                plt.title(f"[ANNOTATED INPUT REGION] Response: ({response}")
                plt.imshow(Image.fromarray(frames[idx].numpy()))
                for obj_id in range(input_region_mask.size(0)):
                    show_mask(input_region_mask[obj_id, idx], plt.gca(), obj_id=obj_id)
                plt.xticks([])
                plt.yticks([])
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(buffer, format='jpg')
                plt.close()
                buffer.seek(0)
                imgs.append(iio.imread(buffer))

            iio.imwrite(gif_path, imgs, duration=100, loop=0)

        dumps.append(dump)

    nncore.dump(dumps, pred_path)
