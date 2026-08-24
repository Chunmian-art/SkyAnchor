# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import copy
import io
import os
import random
import re

import imageio.v3 as iio
import matplotlib.pyplot as plt
import nncore
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as T
from matplotlib.patches import Rectangle
from PIL import Image

from sam2.modeling.sam2_utils import get_next_point, sample_box_points
from skyanchor.constants import MEM_TOKEN
from skyanchor.dataset import utils as dataset_utils
from skyanchor.dataset.hybrid import DATASETS
from skyanchor.eval import frame_sampling, pixelqa_protocol
from skyanchor.eval.dronevideo_protocol import (atomic_write_json,
                                                effective_model_provenance,
                                                fingerprint_path,
                                                fingerprint_paths, hash_json)
from skyanchor.eval.segmentation_protocol import build_dataset_binding
from skyanchor.eval.validation import parse_choice_label
from skyanchor.model.builder import build_model
from skyanchor.utils import io as io_utils
from skyanchor.utils.transforms import get_sam2_transform
from skyanchor.utils.visualizer import Visualizer, random_color

SEG_MEMORY_PROMPTS = [
    '{} Please localize the relevant objects with IDs.',
    '{} Segment all the relevant target(s) with ID(s) in the video.',
    '{} Can you segment the target object(s) with ID(s) in the video?',
    'Please segment the mentioned objects with IDs in the question: {}',
    'Find and track the relevant objects with IDs in the query: {}',
    "Given the query '{}', please provide segmentation masks for the relevant objects with IDs.",
]


ORACLE_PROTOCOL = 'single_frame_spatial_oracle_teacher_forced_localization_full_timeline'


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
    parser.add_argument('--prompt_type')
    parser.add_argument('--dataset', default='videorefer_bench_q', choices=('videorefer_bench_q',))
    parser.add_argument('--split', default='test', choices=('test',))
    parser.add_argument('--model_path')
    parser.add_argument('--res_pred_path')
    parser.add_argument('--vis_pred_path')
    parser.add_argument('--image_size', type=int)
    parser.add_argument('--sample_frames', type=int, default=16)
    parser.add_argument('--num_threads', type=int, default=0)
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dump', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=0, help='Seed used by the mixed point/box protocol.')
    parser.add_argument(
        '--allow-oracle-localization',
        action='store_true',
        help='Required acknowledgement: this component protocol uses a GT-derived point/box at one '
        'prompt frame and a teacher-forced localization response. Frames still come from the full '
        'decoded timeline. It is not end-to-end or zero-shot evaluation.')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    assert args.prompt_type in ('point', 'box', 'mix')
    if args.chunk <= 0 or args.index < 0 or args.index >= args.chunk:
        raise SystemExit(f'Invalid shard selection: chunk={args.chunk}, index={args.index}')
    if args.sample_frames < 2:
        raise SystemExit('--sample_frames must be at least 2 for video evaluation')
    if not args.allow_oracle_localization:
        raise SystemExit('Refusing to run an oracle component protocol without --allow-oracle-localization. '
                         'This evaluator must not be reported as end-to-end or zero-shot PixelQA.')
    random.seed(args.seed)

    if args.chunk > 1:
        pred_path = nncore.join(args.res_pred_path, f'output_{args.index}.json')
    else:
        pred_path = nncore.join(args.res_pred_path, 'output.json')

    print(f'Chunk: {args.chunk} Index: {args.index} Output Path: {pred_path}')

    model_fingerprint = effective_model_provenance(args.model_path)
    evaluator_fingerprint = fingerprint_path(__file__)
    print(f"Model fingerprint SHA256: {model_fingerprint['sha256']}")

    model, processor = build_model(args.model_path, image_size=args.image_size, device=args.device)
    device = next(model.parameters()).device

    sam2_transform = get_sam2_transform(model.config.sam2_image_size)

    dataset_cls = DATASETS.get(args.dataset)
    dataset_fingerprint = fingerprint_path(dataset_cls.ANNO_PATH)
    print(f"Testset SHA256: {dataset_fingerprint['sha256']}")
    annos = dataset_cls.load_annos(split=args.split)
    media_fingerprint = fingerprint_paths(anno['video_path'] for anno in annos)
    print(f"Selected media SHA256: {media_fingerprint['sha256']}")
    dataset_binding = build_dataset_binding(
        annos=annos, source_asset_paths=(dataset_cls.ANNO_PATH,))
    dataset_binding_sha256 = hash_json(dataset_binding)
    mask_protocol_sha256 = fingerprint_path(pixelqa_protocol.__file__)['sha256']
    sampling_gt_protocol_sha256 = hash_json({
        'frame_sampling': fingerprint_path(frame_sampling.__file__)['sha256'],
        'frame_loader': fingerprint_path(io_utils.__file__)['sha256'],
        'gt_decoder': fingerprint_path(dataset_utils.__file__)['sha256'],
    })
    eval_total = len(annos)
    for eval_idx, anno in enumerate(annos):
        anno['eval_id'] = f'{args.dataset}:{eval_idx}'
        anno['eval_index'] = eval_idx
        anno['eval_total'] = eval_total
        anno['eval_dataset'] = args.dataset
        anno['eval_split'] = args.split
        anno['eval_dataset_binding_sha256'] = dataset_binding_sha256
        anno['eval_mask_protocol_sha256'] = mask_protocol_sha256
        anno['eval_sampling_gt_protocol_sha256'] = sampling_gt_protocol_sha256
        anno['eval_temporal_sampling'] = (
            'uniform_full_decoded_timeline_with_required_prompt_frame_v1')
        anno['eval_protocol'] = f'{ORACLE_PROTOCOL}:{args.prompt_type}'
        anno['eval_prompt_type'] = args.prompt_type
        anno['eval_seed'] = args.seed
        anno['eval_model_path'] = os.path.realpath(args.model_path)
        anno['eval_model_sha256'] = model_fingerprint['sha256']
        anno['eval_model_reporting_class'] = model_fingerprint['reporting_class']
        anno['eval_model_reportable'] = model_fingerprint['reportable']
        anno['eval_model_restrictions'] = model_fingerprint['restrictions']
        anno['eval_reportable'] = False
        anno['eval_reporting_restrictions'] = sorted(set([
            *model_fingerprint['restrictions'],
            'SPATIAL_ORACLE_TEACHER_FORCED_LOCALIZATION',
        ]))
        anno['eval_testset_sha256'] = dataset_fingerprint['sha256']
        anno['eval_media_sha256'] = media_fingerprint['sha256']
        anno['eval_evaluator_sha256'] = evaluator_fingerprint['sha256']
        anno['eval_sample_frames'] = args.sample_frames
    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]

    for i, anno in enumerate(annos):
        assert '{}' in anno['data_type']
        annos[i]['data_type'] = anno['data_type'].format(args.prompt_type)

    dumps = []
    for i in nncore.ProgressBar(range(len(annos))):
        anno = copy.deepcopy(annos[i])
        dump = copy.deepcopy(annos[i])

        frames, paths, inds = io_utils.load_frames_with_required_index(
            anno['video_path'],
            anno['frame_idx'],
            sample_frames=args.sample_frames,
            sample_for_llm_only=False,
            num_threads=args.num_threads)

        frame_size = frames.shape[1:3]

        assert anno['frame_idx'] in anno['all_frame_inds'], (anno['frame_idx'], anno['all_frame_inds'])
        prompt_frame_idx = inds.index(anno['frame_idx'])

        question = SEG_MEMORY_PROMPTS[0].format(anno['mem_question'] + '.')
        response = anno['mem_response']

        object_ids = re.findall(r'\[(\d+)\]', response)

        print()
        print(anno['video_path'])
        print(question)
        print(response)

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': paths,
                'num_threads': args.num_threads,
                'min_pixels': 128 * 28 * 28,
                'max_pixels': 256 * 28 * 28 * int(args.sample_frames / len(paths))
            }, {
                'type': 'text',
                'text': question
            }]
        }, {
            'role': 'assistant',
            'content': response
        }]

        aligned_masks = frame_sampling.align_object_masks_to_frames(
            anno['all_frame_inds'], anno['masks'], inds)
        masks = dataset_utils.process_masks(
            dict(mask_type='rle', masks=aligned_masks), frame_size,
            list(range(len(inds))))
        label_mask = [masks]

        # label_mask: num_turns * num_turn_obj * num_sampled_frames * height * width
        label_mask = torch.stack([torch.stack(o) for t in label_mask for o in t]).transpose(0, 1)
        assert label_mask.shape[2:] == frame_size
        label_mask = T.resize(label_mask, (model.config.sam2_image_size, model.config.sam2_image_size))
        label_mask = label_mask > 0

        # Bind mixed prompting to the sample identity so shard count/order cannot
        # change which samples receive points versus boxes.
        sample_rng = random.Random(f"{args.seed}:{anno['eval_id']}")
        if 'point' in anno['data_type']:
            data_types = ['point'] * label_mask.size(1)
        elif 'box' in anno['data_type']:
            data_types = ['box'] * label_mask.size(1)
        elif label_mask.size(1) == 1:
            data_types = [sample_rng.choice(['point', 'box'])]
        else:
            point_inds = sample_rng.sample(list(range(label_mask.size(1))), round(label_mask.size(1) / 2))
            data_types = ['point' if idx in point_inds else 'box' for idx in range(label_mask.size(1))]

        point_coords, point_labels, point_frames = [], [], []
        for obj_idx in range(label_mask.size(1)):
            area = label_mask[prompt_frame_idx, None, obj_idx, None]
            point_frames.append(prompt_frame_idx)

            if 'point' in data_types[obj_idx]:
                obj_point_coords, obj_point_labels = get_next_point(area, None, 'center', positive_only=True)
                assert (obj_point_labels == 1).all(), obj_point_labels
            elif 'box' in data_types[obj_idx]:
                obj_point_coords, obj_point_labels = sample_box_points(area, noise=-1)
                assert ((obj_point_labels == 2) + (obj_point_labels == 3)).all(), obj_point_labels
            else:
                raise ValueError(f"unknown data type: {data_types[obj_idx]}")

            point_coords.append(obj_point_coords)
            point_labels.append(obj_point_labels)

        point_frames = [torch.LongTensor(point_frames)]

        # assuming one object has only one point or box
        # point_coords: num_objs * num_points * 2
        # point_labels: num_objs * num_points (0: pos 1: neg 2: top left 3: bottom right)
        # point_frames: num_video (1) * num_obj_per_video

        text = processor.apply_chat_template(messages)

        images, videos = dataset_utils.process_vision_info(messages)

        data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
        data = data.to(device)

        data['frames'] = [sam2_transform(frames).to(dtype=model.sam2.dtype, device=device)]
        data['frame_size'] = [frame_size]
        data['point_coords'] = [[p.to(device) for p in point_coords]]
        data['point_labels'] = [[p.to(device) for p in point_labels]]
        data['point_frames'] = [[p.to(device) for p in point_frames]]

        with torch.inference_mode():
            model(**data)

        assert model.seg[0].size(0) == 1
        assert model.seg[0].size(1) == frames.size(0)

        predicted_region_mask = torch.cat(model.seg[:len(object_ids)]).transpose(0, 1).float().detach().cpu()

        # ====================================================================

        question, ans = anno['question'], anno['ans']

        print(len(anno['all_frame_inds']), anno['frame_idx'], anno['all_frame_inds'])
        print(question)

        frames, paths, inds = io_utils.load_frames_with_required_index(
            anno['video_path'],
            anno['frame_idx'],
            sample_frames=args.sample_frames,
            sample_for_llm_only=False,
            num_threads=args.num_threads)

        frame_size = frames.shape[1:3]

        # all samples should be videos
        assert len(paths) > 1

        assert predicted_region_mask.shape[2:] == frame_size
        cache_mask = predicted_region_mask.clone()
        refer_mask = predicted_region_mask.clone()

        # Store the raw localization prediction once, before any QA-specific
        # pooling. The aggregator independently reloads canonical GT and
        # computes localization metrics from this deterministic binary asset.
        out_mask = cache_mask.transpose(0, 1)
        assert out_mask.size(1) == len(inds)
        dump['eval_sampled_frame_indices'] = [int(index) for index in inds]
        dump['eval_prompt_frame_index'] = int(anno['frame_idx'])
        dump['eval_frame_size'] = [int(frame_size[0]), int(frame_size[1])]
        dump.update(pixelqa_protocol.save_pixelqa_mask_asset(
            args.res_pred_path,
            dataset=args.dataset,
            split=args.split,
            eval_index=anno['eval_index'],
            eval_id=anno['eval_id'],
            masks=out_mask.numpy(),
        ))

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
            if (refer_mask[:, obj_idx] == 0).all():
                empty_object_ids.append(obj_idx)
            tids = (refer_mask[:, obj_idx].any(dim=(-1, -2)).nonzero()[:, 0] * 2 + 1).tolist()
            vids.append(tids)

        if empty_object_ids:
            # A missing localization is a failed sample. Never replace it with a
            # full-frame region or let the QA stage bypass localization.
            dump['response'] = ''
            dump['qa_choice'] = None
            dump['qa_correct'] = False
            dump['localization_failed'] = True
            dump['sample_failed'] = True
            dump['sample_failure_reason'] = 'empty_before_visual_token_pooling'
            dump['localization_failure_reason'] = 'empty_before_visual_token_pooling'
            dump['empty_object_ids'] = empty_object_ids
            dumps.append(dump)
            print(f'[FAILED] Empty localization for object indices {empty_object_ids}; QA generation skipped.')
            continue

        prefix = f'Here is a video with {len(paths)} frames denoted as <1> to <{len(paths)}>. The highlighted regions are as follows:\n'

        matches = re.findall(r'<object\d+><region>', prompt)
        assert len(matches) == len(vids) > 0, prompt
        for j, (match, tids) in enumerate(zip(matches, vids)):
            # '<object0><region>' -> '0' '<object0>'
            oid, obj = match[7:-9], match[:-8]
            assert oid == str(int(oid)), match
            assert oid == object_ids[j], (oid, object_ids, j)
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
                'min_pixels': 128 * 28 * 28,
                'max_pixels': 256 * 28 * 28 * int(args.sample_frames / len(paths))
            }, {
                'type': 'text',
                'text': prompt
            }]
        }]

        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        text += 'The best option is ('

        images, videos = dataset_utils.process_vision_info(messages)

        data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
        data = data.to(device)

        # spatial patch size set to 14, spatial merge size set to 2
        refer_mask = T.resize(refer_mask, (data['video_grid_thw'][0][1] * 14, data['video_grid_thw'][0][2] * 14))
        refer_mask = F.max_pool2d(refer_mask, kernel_size=28, stride=28)
        refer_mask = refer_mask > 0

        empty_after_pooling = (~refer_mask.any(dim=(0, 2, 3))).nonzero()[:, 0].tolist()
        if empty_after_pooling:
            dump['response'] = ''
            dump['qa_choice'] = None
            dump['qa_correct'] = False
            # The raw localization exists, but it cannot condition QA after
            # token pooling. This is a whole-sample failure, not a fabricated
            # raw-localization failure.
            dump['localization_failed'] = False
            dump['sample_failed'] = True
            dump['sample_failure_reason'] = 'empty_after_visual_token_pooling'
            dump['localization_failure_reason'] = None
            dump['empty_object_ids'] = empty_after_pooling
            dumps.append(dump)
            print(f'[FAILED] Localization vanished after visual token pooling for object indices '
                  f'{empty_after_pooling}; QA generation skipped.')
            continue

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
        dump['qa_choice'] = parse_choice_label(response, len(anno['options']))
        dump['qa_correct'] = dump['qa_choice'] == str(ans).strip().lower()
        dump['localization_failed'] = False
        dump['localization_failure_reason'] = None
        dump['sample_failed'] = dump['qa_choice'] is None
        dump['sample_failure_reason'] = (
            'invalid_or_empty_qa_response' if dump['sample_failed'] else None)

        if args.dump > 0 and i % args.dump == 0:
            nncore.mkdir(args.vis_pred_path)
            jpg_path = nncore.join(
                args.vis_pred_path,
                f"{args.index}_{i}_{anno['vid'].replace('/', '_')}_oracle_gt_prompt.jpg")

            for obj_id in range(out_mask.size(0)):
                point_coords[obj_id][:, :,
                                     0] = point_coords[obj_id][:, :, 0] / model.config.sam2_image_size * frame_size[1]
                point_coords[obj_id][:, :,
                                     1] = point_coords[obj_id][:, :, 1] / model.config.sam2_image_size * frame_size[0]

            plt.figure()
            plt.title('[ORACLE GT-DERIVED PROMPT]\n' +
                      ' '.join(question.replace('<region>', '').split('\n')[:-1]).replace(' Options:', '\n'))
            plt.imshow(Image.fromarray(frames[prompt_frame_idx].numpy()))
            cmap = plt.get_cmap('tab10')
            for obj_id in range(out_mask.size(0)):
                if (point_labels[obj_id] == 1).all():
                    plt.plot(
                        point_coords[obj_id][0, 0, 0],
                        point_coords[obj_id][0, 0, 1],
                        marker='*',
                        color=cmap(obj_id),
                        markersize=15)
                else:
                    rect = Rectangle((point_coords[obj_id][0, 0, 0], point_coords[obj_id][0, 0, 1]),
                                     point_coords[obj_id][0, 1, 0] - point_coords[obj_id][0, 0, 0],
                                     point_coords[obj_id][0, 1, 1] - point_coords[obj_id][0, 0, 1],
                                     linewidth=2,
                                     edgecolor=cmap(obj_id),
                                     facecolor='none')
                    plt.gca().add_patch(rect)
            plt.xticks([])
            plt.yticks([])
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(jpg_path)
            plt.close()

            colors = [random_color(rgb=True, maximum=1) for _ in range(out_mask.size(0))]

            visualizer = Visualizer(frames[prompt_frame_idx].numpy())
            for obj_id in range(out_mask.size(0)):
                if (point_labels[obj_id] == 1).all():
                    visualizer.output.ax.plot(
                        point_coords[obj_id][0, 0, 0],
                        point_coords[obj_id][0, 0, 1],
                        marker='*',
                        color=colors[obj_id],
                        markersize=40)
                else:
                    rect = Rectangle((point_coords[obj_id][0, 0, 0], point_coords[obj_id][0, 0, 1]),
                                     point_coords[obj_id][0, 1, 0] - point_coords[obj_id][0, 0, 0],
                                     point_coords[obj_id][0, 1, 1] - point_coords[obj_id][0, 0, 1],
                                     linewidth=5,
                                     edgecolor=colors[obj_id],
                                     facecolor='none')
                    visualizer.output.ax.add_patch(rect)

            visualizer.output.save(
                nncore.join(
                    args.vis_pred_path,
                    f"{args.index}_{i}_{anno['vid'].replace('/', '_')}_oracle_gt_prompt_detail.jpg"))

            figs, imgs = [], []
            for idx in range(len(inds)):
                buffer = io.BytesIO()
                visualizer = Visualizer(frames[idx].numpy())
                for obj_id in range(out_mask.size(0)):
                    fig = visualizer.draw_binary_mask_with_number(
                        out_mask[obj_id, idx].bool().numpy(), color=colors[obj_id], alpha=0.3, anno_mode=['Mask'])
                figs.append(fig)
                fig.save(buffer)
                buffer.seek(0)
                imgs.append(iio.imread(buffer))

            iio.imwrite(
                nncore.join(
                    args.vis_pred_path,
                    f"{args.index}_{i}_{anno['vid'].replace('/', '_')}_"
                    "spatial_oracle_raw_prediction.gif"),
                imgs,
                duration=100,
                loop=0)

            fig_inds = np.linspace(0, len(figs) - 1, 6, dtype=int)
            images = []
            for fig_idx in fig_inds:
                buffer = io.BytesIO()
                figs[fig_idx].save(buffer)
                buffer.seek(0)
                img = Image.open(buffer)
                images.append(img.convert('RGB'))
                buffer.close()

            widths, heights = zip(*(img.size for img in images))
            total_width = sum(widths)
            max_height = max(heights)

            new_img = Image.new('RGB', (total_width, max_height), color=(255, 255, 255))

            x_offset = 0
            for img in images:
                new_img.paste(img, (x_offset, 0))
                x_offset += img.width

            new_img.save(
                nncore.join(
                    args.vis_pred_path,
                    f"{args.index}_{i}_{anno['vid'].replace('/', '_')}_"
                    "spatial_oracle_raw_prediction.jpg"))

            nncore.dump(f'protocol={ORACLE_PROTOCOL}\n{question}\n{ans}\n{response}\n{fig_inds}\n{prompt_frame_idx}',
                        nncore.join(args.vis_pred_path, f"{args.index}_{i}_{anno['vid'].replace('/', '_')}.txt"))

        dumps.append(dump)

    atomic_write_json(pred_path, dumps)
