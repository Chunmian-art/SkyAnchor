# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import nncore
import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file, load_model
from transformers import AutoConfig, AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration

# Register SkyAnchor's custom AutoConfig/AutoModel/AutoProcessor classes before
# resolving any public checkpoint through the Transformers auto registries.
import skyanchor.model.qwen2_5_vl  # noqa: F401
from skyanchor.checkpoint_contract import (
    CheckpointContractError, validate_component_against_state,
    validate_component_expected_state, validate_state_dict_against_state)
from skyanchor.training_protocol import (CHECKPOINT_MANIFEST_FILE,
                                          MODEL_MANIFEST_FILE,
                                          validate_checkpoint_manifest,
                                          validate_model_manifest,
                                          verify_load_recipe_sources)
from skyanchor.utils.env import get_auto_device


def _check_initialized(model, *, stage):
    meta_names = [
        name for name, parameter in model.named_parameters()
        if parameter.device == torch.device('meta')
    ]
    if meta_names:
        raise RuntimeError(
            f'{stage} left uninitialized meta parameters. Refusing torch.empty '
            f'placeholders. First parameters: {meta_names[:10]}')


def _apply_overlay(model, overlay_path, manifest, *, is_trainable, merge_adapter):
    components = manifest['parameter_contract']['components']
    adapter = components['adapter']
    partial = components['partial']

    if adapter['present']:
        print(f'Loading adapter from {overlay_path}...')
        embed_tokens = model.get_input_embeddings()
        model = PeftModel.from_pretrained(
            model,
            overlay_path,
            is_trainable=is_trainable,
            low_cpu_mem_usage=True,
            torch_device=str(embed_tokens.weight.device))
        try:
            validate_component_expected_state(
                adapter, get_peft_model_state_dict(model))
        except CheckpointContractError as exc:
            raise RuntimeError(
                f'adapter parameter coverage differs from the live PEFT model: {exc}') from exc

    if partial['present']:
        partial_path = nncore.join(overlay_path, 'pytorch_model.safetensors')
        try:
            validate_component_against_state(
                partial, model.state_dict())
        except CheckpointContractError as exc:
            raise RuntimeError(
                f'partial parameter coverage is incompatible with the live model: {exc}') from exc
        _, unexpected = load_model(
            model, partial_path, strict=False, device=str(model.device))
        if unexpected:
            raise RuntimeError(
                f'Partial checkpoint contains unexpected parameters: {unexpected}')

    _check_initialized(model, stage='composite checkpoint loading')
    if merge_adapter and adapter['present']:
        print('Merging adapter and unloading...')
        model = model.merge_and_unload()
        model._hf_peft_config_loaded = False
    return model


def build_model(model_path,
                config=None,
                image_size=None,
                is_trainable=False,
                merge_adapter=False,
                attn_implementation='flash_attention_2',
                device='auto',
                dtype='bfloat16'):
    adapter_path = nncore.join(model_path, 'adapter_model.safetensors')
    partial_path = nncore.join(model_path, 'pytorch_model.safetensors')
    is_composite = nncore.is_file(adapter_path) or nncore.is_file(partial_path)
    manifest = None
    if is_composite:
        # Validate all bytes/tensor headers before any checkpoint-controlled
        # processor/config is instantiated.
        manifest = validate_checkpoint_manifest(model_path)
    elif nncore.is_file(nncore.join(model_path, CHECKPOINT_MANIFEST_FILE)):
        validate_checkpoint_manifest(model_path)
    elif nncore.is_file(nncore.join(model_path, MODEL_MANIFEST_FILE)):
        validate_model_manifest(model_path)

    # set do_resize to false to avoid duplicated resizing
    # https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True, do_resize=False)

    config = config or AutoConfig.from_pretrained(model_path)
    config.sam2_inference_mode = not is_trainable

    # override sam2 image size
    if image_size is not None:
        config.sam2_image_size = image_size

    if is_composite:
        recipe = manifest['load_recipe']
        resolved = verify_load_recipe_sources(
            recipe,
            effective_config={
                'base_model_path': getattr(config, 'base_model_path', None),
                'sam2_checkpoint': getattr(config, 'sam2_checkpoint', None),
            })
        start_path = resolved['model_name_or_path']
        loader_mode = recipe['loader_mode']
        if loader_mode == 'builder_composite':
            base_path = resolved['config.base_model_path']
        else:
            base_path = start_path
        print(f'Loading audited training start from {base_path}...')
        model = AutoModel.from_pretrained(
            base_path,
            config=config,
            low_cpu_mem_usage=True,
            ignore_mismatched_sizes=False,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
            device_map='auto' if device == 'all' else None)

        _check_initialized(model, stage='audited training-start loading')

        sam2_role = recipe['sam2_source_role']
        if sam2_role is not None:
            configured_sam2 = model.config.sam2_checkpoint
            model.config.sam2_checkpoint = resolved[sam2_role]
            try:
                model.load_sam2_weights()
            finally:
                # Preserve the exact effective config value bound by the recipe;
                # the resolved path is only a verified dereference target.
                model.config.sam2_checkpoint = configured_sam2

        if loader_mode == 'direct_full' and hasattr(model, 'init_parameters'):
            model.init_parameters()

        if loader_mode == 'builder_composite':
            initial_manifest = validate_checkpoint_manifest(start_path)
            model = _apply_overlay(
                model, start_path, initial_manifest,
                is_trainable=False, merge_adapter=True)

        for role in recipe['partial_source_roles']:
            source = resolved[role]
            source_path = source if nncore.is_file(source) else nncore.join(
                source, 'pytorch_model.safetensors')
            if not nncore.is_file(source_path):
                raise FileNotFoundError(
                    f'audited partial source has no pytorch_model.safetensors: {source}')
            state_dict = load_file(source_path)
            try:
                validate_state_dict_against_state(
                    state_dict, model.state_dict())
            except CheckpointContractError as exc:
                raise RuntimeError(
                    f'audited initial partial source is incompatible: {exc}') from exc
            _, unexpected = model.load_state_dict(state_dict, strict=False)
            if unexpected:
                raise RuntimeError(
                    f'audited initial partial source has unexpected keys: {unexpected}')

        embed_tokens = model.get_input_embeddings()
        size = (embed_tokens.num_embeddings, embed_tokens.embedding_dim)
        if embed_tokens.weight.size() != size:
            raise RuntimeError(
                f'Embedding shape mismatch {embed_tokens.weight.size()} != {size}; '
                'refusing an uninitialized replacement')

        size = (model.lm_head.out_features, model.lm_head.in_features)
        if model.lm_head.weight.size() != size:
            raise RuntimeError(
                f'LM-head shape mismatch {model.lm_head.weight.size()} != {size}; '
                'refusing an uninitialized replacement')

        # Match the full-model branch: the reconstruction is a frozen training
        # start.  A current PEFT adapter is re-enabled by is_trainable below and
        # train.py explicitly re-enables requested non-LoRA tuning modules.
        model.requires_grad_(False)
        model = _apply_overlay(
            model, model_path, manifest,
            is_trainable=is_trainable,
            merge_adapter=(not is_trainable or merge_adapter))
    else:
        print(f'Loading full model from {model_path}...')

        if config.model_type == 'qwen2_5_vl':
            model_cls = Qwen2_5_VLForConditionalGeneration
        else:
            model_cls = AutoModel

        model = model_cls.from_pretrained(
            model_path,
            config=config,
            low_cpu_mem_usage=True,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
            device_map='auto' if device == 'all' else None)

        model.requires_grad_(False)

    if not is_trainable and device != 'all':
        device = get_auto_device() if device == 'auto' else device
        model = model.to(device).eval()

    return model, processor
