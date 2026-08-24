#!/usr/bin/env python
"""
将 checkpoint（LoRA adapter + non-LoRA 参数）组装成完整模型。

用法:
    python merge_checkpoint.py \
        --checkpoint work_dirs/router/checkpoint-19000 \
        --output work_dirs/merged/skyanchor-3b

组装过程:
    1. 校验 checkpoint tensor contract 与训练 load recipe
    2. 从已绑定的实际训练起点重放 base/SAM2/initial partial
    3. 精确加载并合并当前 LoRA adapter 与 non-LoRA 参数
    4. 保存完整模型及最终 tensor/runtime/recipe manifest
"""

import argparse
import importlib.metadata
import os
import shutil
import sys

# The merge runtime inventory binds any pre-existing bytecode.  Prevent imports
# during this process from creating new cache artifacts between the two source
# snapshots.
sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from skyanchor.checkpoint_contract import (  # noqa: E402
    CheckpointContractError, build_local_runtime_source_inventory,
    canonical_sha256, remap_state_dict_keys, strip_peft_base_prefix,
    validate_component_against_state)


def parse_args():
    parser = argparse.ArgumentParser(description='Merge checkpoint into a full model')
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                        help='Path to the checkpoint directory (e.g., checkpoint-19000)')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Path to save the merged full model')
    parser.add_argument('--dtype', type=str, default='bfloat16',
                        choices=['bfloat16', 'float16', 'float32'],
                        help='Model dtype (default: bfloat16)')
    return parser.parse_args()


def _merge_runtime_fingerprint(*, dtype_name):
    repo_root = os.path.dirname(os.path.realpath(__file__))
    try:
        files = build_local_runtime_source_inventory(
            repo_root, entrypoint=os.path.basename(__file__))
    except CheckpointContractError as exc:
        raise RuntimeError(f'cannot bind merge runtime sources: {exc}') from exc
    distributions = []
    for package in (
            'accelerate', 'hydra-core', 'nncore', 'peft', 'safetensors',
            'torch', 'torchvision', 'transformers'):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = 'NOT_INSTALLED'
        distributions.append({'distribution': package, 'version': version})
    payload = {
        'schema_version': 2,
        'kind': 'skyanchor_merge_runtime',
        'options': {
            'dtype': dtype_name,
            'attention_implementation': 'sdpa',
            'device': 'cpu',
        },
        'environment': {
            'python_implementation': sys.implementation.name,
            'python_version': '.'.join(
                str(value) for value in sys.version_info[:3]),
            'distributions': distributions,
        },
        'files': files,
    }
    return {**payload, 'effective_sha256': canonical_sha256(payload)}


def _final_key(key):
    if key.startswith('model.language_model.'):
        return 'model.' + key[len('model.language_model.'):]
    if key.startswith('model.visual.'):
        return 'visual.' + key[len('model.visual.'):]
    return key


def main():
    args = parse_args()

    # Snapshot before any checkpoint/model loading, then require the same bytes
    # again before issuing the derived-model manifest.  This closes the common
    # "modify for merge, restore before attestation" provenance window.
    merge_runtime = _merge_runtime_fingerprint(dtype_name=args.dtype)

    # Import project model code only after the source snapshot.  In particular,
    # registration imports Hydra/SAM2 modules whose import-time bytes are part
    # of the merge attestation.
    import torch
    from transformers import AutoConfig
    import skyanchor.model.qwen2_5_vl  # noqa: F401
    from skyanchor.model.builder import build_model
    from skyanchor.training_protocol import (
        TRAINING_PROTOCOL_FILE, validate_checkpoint_manifest,
        verify_load_recipe_sources, write_model_manifest)
    if _merge_runtime_fingerprint(dtype_name=args.dtype) != merge_runtime:
        raise RuntimeError(
            'local model/SAM2 runtime sources or dependencies changed while '
            'importing merge code; refusing to load a checkpoint')

    ckpt_dir = args.checkpoint
    output_dir = args.output
    dtype = getattr(torch, args.dtype)

    manifest = validate_checkpoint_manifest(ckpt_dir)
    if os.path.exists(output_dir):
        raise FileExistsError(
            f'Output path must not already exist; refusing to mix artifacts: {output_dir}')

    adapter_path = os.path.join(ckpt_dir, 'adapter_model.safetensors')
    partial_path = os.path.join(ckpt_dir, 'pytorch_model.safetensors')
    config_path = os.path.join(ckpt_dir, 'config.json')

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f'config.json not found in {ckpt_dir}')
    components = manifest['parameter_contract']['components']
    if components['full']['present'] or not (
            components['adapter']['present'] or components['partial']['present']):
        raise RuntimeError(
            'SkyAnchor merge requires a contracted adapter/partial overlay checkpoint')
    if (components['adapter']['present']
            and not os.path.isfile(os.path.join(ckpt_dir, 'adapter_config.json'))):
        raise FileNotFoundError('adapter_config.json is required with the LoRA adapter')

    # Step 1: Load config and determine base model
    print('=' * 60)
    print('Step 1: Loading config')
    print('=' * 60)
    config = AutoConfig.from_pretrained(ckpt_dir)
    verify_load_recipe_sources(
        manifest['load_recipe'],
        effective_config={
            'base_model_path': getattr(config, 'base_model_path', None),
            'sam2_checkpoint': getattr(config, 'sam2_checkpoint', None),
        })
    print(f"  Audited start: {manifest['load_recipe']['configured_values']['model_name_or_path']}")
    print(f'  Model type: {config.model_type}')
    print(f'  Has LoRA adapter: {os.path.isfile(adapter_path)}')
    print(f'  Has non-LoRA params: {os.path.isfile(partial_path)}')

    # Step 2: Replay the audited initialization and exact overlay contracts.
    print()
    print('=' * 60)
    print('Step 2: Replaying audited model construction')
    print('=' * 60)
    model, processor = build_model(
        ckpt_dir,
        config=config,
        is_trainable=False,
        merge_adapter=True,
        attn_implementation='sdpa',
        dtype=dtype,
        device='cpu')

    if components['partial']['present']:
        try:
            validate_component_against_state(
                components['partial'], model.state_dict(),
                key_transform=strip_peft_base_prefix)
        except CheckpointContractError as exc:
            raise RuntimeError(
                f'merged partial coverage/prefix mapping is invalid: {exc}') from exc

    # Fix embedding sizes
    embed_tokens = model.get_input_embeddings()
    size = (embed_tokens.num_embeddings, embed_tokens.embedding_dim)
    if embed_tokens.weight.size() != size:
        raise RuntimeError(
            f'Embedding shape mismatch {embed_tokens.weight.size()} != {size}; '
            'refusing uninitialized replacement')

    size = (model.lm_head.out_features, model.lm_head.in_features)
    if model.lm_head.weight.size() != size:
        raise RuntimeError(
            f'LM head shape mismatch {model.lm_head.weight.size()} != {size}; '
            'refusing uninitialized replacement')

    print('  Audited model construction complete')

    # Step 5: Save full model
    print()
    print('=' * 60)
    print('Step 5: Saving full model')
    print('=' * 60)
    os.makedirs(output_dir, exist_ok=True)

    # Use manual state_dict saving instead of save_pretrained to avoid
    # key mapping issues (save_pretrained can corrupt some weights during
    # the internal key remapping process)
    print('  Building state_dict...')
    state_dict = model.state_dict()
    invalid = [name for name, tensor in state_dict.items()
               if tensor.device.type == 'meta' or not torch.isfinite(tensor).all()]
    if invalid:
        raise RuntimeError(
            f'Refusing to save meta/non-finite merged parameters: {invalid[:10]}')

    # Remap keys: model.language_model.X -> model.X, model.visual.X -> visual.X
    # to match the project's Qwen2.5-VL checkpoint format
    # A tied lm_head may be omitted only after proving it really shares the input
    # embedding storage.  Untied heads are part of the final full-state contract.
    skip_lm_head = bool(getattr(config, 'tie_word_embeddings', False))
    if skip_lm_head:
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        if input_embeddings is None or output_embeddings is None:
            raise RuntimeError(
                'config claims tied embeddings but the model does not expose both '
                'input and output embeddings; refusing to omit lm_head')
        input_weight = input_embeddings.weight
        output_weight = output_embeddings.weight
        if (input_weight.shape != output_weight.shape
                or input_weight.dtype != output_weight.dtype
                or input_weight.device != output_weight.device
                or input_weight.data_ptr() != output_weight.data_ptr()
                or input_weight.storage_offset() != output_weight.storage_offset()):
            raise RuntimeError(
                'config claims tied embeddings but lm_head does not share input '
                'embedding storage; refusing to omit it')
    state_to_save = {
        key: value for key, value in state_dict.items()
        if not (skip_lm_head and _final_key(key) == 'lm_head.weight')
    }
    try:
        remapped = remap_state_dict_keys(
            state_to_save, key_transform=_final_key)
    except CheckpointContractError as exc:
        raise RuntimeError(f'final state key remap is ambiguous: {exc}') from exc

    print(f'  Saving {len(remapped)} parameters...')
    from safetensors.torch import save_file
    # Split into shards
    shard_size = 4 * 1024 * 1024 * 1024  # 4GB
    shards = []
    current_shard = {}
    current_size = 0
    for k, v in remapped.items():
        param_size = v.numel() * v.element_size()
        if current_size + param_size > shard_size and current_shard:
            shards.append(current_shard)
            current_shard = {}
            current_size = 0
        current_shard[k] = v
        current_size += param_size
    if current_shard:
        shards.append(current_shard)

    if len(shards) == 1:
        save_path = os.path.join(output_dir, 'model.safetensors')
        save_file(shards[0], save_path)
    else:
        import json
        weight_map = {}
        for i, shard in enumerate(shards):
            shard_name = f'model-{i+1:05d}-of-{len(shards):05d}.safetensors'
            save_file(shard, os.path.join(output_dir, shard_name))
            for k in shard:
                weight_map[k] = shard_name
        index = {'metadata': {'total_size': sum(v.numel() * v.element_size() for v in remapped.values())},
                 'weight_map': weight_map}
        with open(os.path.join(output_dir, 'model.safetensors.index.json'), 'w') as f:
            json.dump(index, f, indent=2)

    # Save processor/tokenizer
    print('  Saving processor...')
    processor.save_pretrained(output_dir)

    # Save config
    print('  Saving config...')
    config.save_pretrained(output_dir)

    # Copy extra files that might be needed
    for extra_file in ['video_preprocessor_config.json', 'training_args.bin']:
        src = os.path.join(ckpt_dir, extra_file)
        if os.path.isfile(src):
            shutil.copy2(src, output_dir)

    for audit_file in [TRAINING_PROTOCOL_FILE, 'dronevideo_split_audit.json']:
        src = os.path.join(ckpt_dir, audit_file)
        if os.path.isfile(src):
            shutil.copy2(src, output_dir)
    final_merge_runtime = _merge_runtime_fingerprint(dtype_name=args.dtype)
    if final_merge_runtime != merge_runtime:
        raise RuntimeError(
            'local model/SAM2 runtime sources or dependencies changed during '
            'merge; refusing to issue a model manifest')
    write_model_manifest(
        output_dir,
        source_checkpoint=ckpt_dir,
        load_recipe=manifest['load_recipe'],
        merge_runtime=merge_runtime,
        expected_final_state=remapped)

    print()
    print('=' * 60)
    print(f'Done! Full model saved to: {output_dir}')
    print('=' * 60)

    # Print output contents
    files = sorted(os.listdir(output_dir))
    total_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in files)
    print(f'\nOutput files ({total_size / 1024**3:.2f} GB):')
    for f in files:
        fsize = os.path.getsize(os.path.join(output_dir, f))
        if fsize > 1024 * 1024:
            print(f'  {f}  ({fsize / 1024**2:.1f} MB)')
        else:
            print(f'  {f}  ({fsize / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
