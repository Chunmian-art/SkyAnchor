# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import filecmp
import logging
import shutil
import warnings

import nncore
import torch
from deepspeed import zero
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_model, save_file
from torch.utils.data import Sampler
from transformers import Trainer, TrainerCallback
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from skyanchor.checkpoint_contract import (
    CheckpointContractError, component_expectation_from_state_dict,
    validate_component_against_state, validate_expected_components)
from skyanchor.training_protocol import (TrainingProtocolError,
                                          validate_checkpoint_manifest,
                                          validate_load_recipe,
                                          write_checkpoint_manifest)


def gather(param):
    if hasattr(param, 'ds_id'):
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def gather_lora_params(model, bias):
    assert bias in ('lora_only', 'all', 'none')

    if bias == 'lora_only':
        state_dict, maybe_lora_bias, lora_bias_names = dict(), dict(), set()
        for n, p in model.named_parameters():
            if 'modules_to_save' in n:
                state_dict[n] = p
            elif 'lora_' in n:
                state_dict[n] = p
                bias_name = n.split('lora_')[0] + 'bias'
                lora_bias_names.add(bias_name)
            elif 'bias' in n:
                maybe_lora_bias[n] = p
        for n, p in maybe_lora_bias.items():
            if n in lora_bias_names:
                state_dict[n] = p
    else:
        keys = ['lora_', 'modules_to_save', 'bias'] if bias == 'all' else ['lora_', 'modules_to_save']
        state_dict = {n: p for n, p in model.named_parameters() if any(k in n for k in keys)}

    state_dict = {n: gather(p) for n, p in state_dict.items()}
    return state_dict


def gather_non_lora_params(model, *, adapter_parameter_names=()):
    """Gather trainable parameters not represented by the PEFT adapter component."""

    excluded = set(adapter_parameter_names)
    state_dict = {
        n: p for n, p in model.named_parameters()
        if p.requires_grad and n not in excluded
    }
    state_dict = {n: gather(p) for n, p in state_dict.items()}
    return state_dict


def live_checkpoint_components(model):
    """Derive the expected component sets from the live model, not saved files."""

    if not isinstance(model, PeftModel):
        return {
            'adapter': None,
            'partial': None,
            'full': model.state_dict(),
        }, set()

    # keep_vars preserves object identity, letting us distinguish the exact raw
    # parameters selected by PEFT (including bias/modules_to_save/embeddings)
    # without guessing from substrings such as ``lora_``.
    raw_state = model.state_dict(keep_vars=True)
    adapter = get_peft_model_state_dict(model, state_dict=raw_state)
    if not adapter:
        raise RuntimeError(
            'live PEFT model exposes zero adapter tensors; refusing an empty contract')
    selected_tensor_ids = {id(tensor) for tensor in adapter.values()}
    adapter_parameter_names = {
        name for name, parameter in model.named_parameters()
        if id(parameter) in selected_tensor_ids
    }
    partial = {
        name: parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in adapter_parameter_names
    }
    return {
        'adapter': adapter,
        'partial': partial or None,
        'full': None,
    }, adapter_parameter_names


class GroupSampler(Sampler):

    def __init__(self, data_types, group_size, seed):
        self.data_types = data_types
        self.group_size = group_size
        self.seed = seed

    def __len__(self):
        return len(self.data_types)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # avoid using dict or set here as they are not deterministic
        unique_types, groups = [], []
        for i, t in enumerate(self.data_types):
            if t not in unique_types:
                unique_types.append(t)
                groups.append([])
            groups[unique_types.index(t)].append(i)

        group_batches = []
        for group in groups:
            inds = [group[i] for i in torch.randperm(len(group), generator=g)]
            batches = [inds[i:i + self.group_size] for i in range(0, len(inds), self.group_size)]

            if len(batches[-1]) < self.group_size:
                batches = batches[:-1]

            group_batches += batches

        perm_group_batches = [group_batches[i] for i in torch.randperm(len(group_batches), generator=g)]
        inds = [i for batch in perm_group_batches for i in batch]

        return iter(inds)

    def set_epoch(self, epoch):
        self.epoch = epoch


class ChunkStoppingCallback(TrainerCallback):

    def __init__(self, trainer, chunk_steps):
        self.trainer = trainer
        self.chunk_steps = chunk_steps
        self.start_step = None

    def on_step_end(self, args, state, control, **kwargs):
        if self.start_step is None:
            self.start_step = state.global_step - 1

        if state.global_step - self.start_step >= self.chunk_steps:
            control.should_training_stop = True
            self.trainer.finished = False

        return control


class CustomTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.args.chunk_steps > 0:
            self.add_callback(ChunkStoppingCallback(self, self.args.chunk_steps))

        self.debug_logger = self._build_debug_logger()
        self.debug_logger.debug('Custom Trainer Initialized')
        self.skyanchor_load_recipe = None

    def _build_debug_logger(self):
        nncore.mkdir(self.args.output_dir)
        file_path = nncore.join(self.args.output_dir, f'debug.{self.accelerator.local_process_index}.log')
        formatter = logging.Formatter(fmt='[%(asctime)s]: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        handler = logging.FileHandler(file_path, mode='a', delay=True)
        handler.setFormatter(formatter)

        logger = logging.getLogger(f'debug.{self.accelerator.local_process_index}')
        logger.setLevel(logging.DEBUG)
        logger.handlers = [handler]
        logger.propagate = False

        return logger

    def _get_train_sampler(self, *args, **kwargs):
        if self.args.group_by_data_type:
            return GroupSampler(self.train_dataset.data_types, self.args.train_batch_size * self.args.world_size,
                                self.args.seed)
        else:
            return super()._get_train_sampler(*args, **kwargs)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if model is None:
            model = self.model

        manifest = validate_checkpoint_manifest(resume_from_checkpoint)
        if self.skyanchor_load_recipe is None:
            raise TrainingProtocolError(
                'trainer has no independently constructed model load recipe')
        recipe = validate_load_recipe(self.skyanchor_load_recipe)
        if manifest['load_recipe'] != recipe:
            raise TrainingProtocolError(
                'resume checkpoint load recipe differs from the live training setup')
        expected, _ = live_checkpoint_components(model)
        try:
            validate_expected_components(
                manifest['parameter_contract'], expected=expected)
        except CheckpointContractError as exc:
            raise TrainingProtocolError(
                f'resume checkpoint parameter coverage differs from the live model: {exc}') from exc
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        partial_path = nncore.join(resume_from_checkpoint, 'pytorch_model.safetensors')
        if nncore.is_file(partial_path):
            try:
                validate_component_against_state(
                    manifest['parameter_contract']['components']['partial'],
                    model.state_dict())
            except CheckpointContractError as exc:
                raise RuntimeError(
                    f'resume partial checkpoint is incompatible with the live model: {exc}') from exc
            _, unexpected = load_model(
                model, partial_path, strict=False, device=model.device)
            if unexpected:
                raise RuntimeError(
                    'resume partial checkpoint contains unexpected parameters: '
                    f'{unexpected}')

    def create_optimizer(self):
        if self.optimizer is None:
            grad_ps = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

            decay_ps = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
            decay_ps = [n for n in decay_ps if 'bias' not in n]

            if self.args.sam2_lr is not None:
                assert self.args.sam2_enc_lr is None and self.args.sam2_dec_lr is None
                self.args.sam2_enc_lr = self.args.sam2_lr
                self.args.sam2_dec_lr = self.args.sam2_lr

            if self.args.lora_lr is None:
                self.args.lora_lr = self.args.learning_rate

            if self.args.sam2_enc_lr is None:
                self.args.sam2_enc_lr = self.args.learning_rate

            if self.args.sam2_dec_lr is None:
                self.args.sam2_dec_lr = self.args.learning_rate

            router_lr = getattr(self.args, 'router_lr', None)
            if router_lr is None:
                router_lr = self.args.learning_rate

            lora_ps = [n for n, _ in grad_ps if 'lora' in n]
            sam2_enc_ps = [n for n, _ in grad_ps if 'sam2' in n and 'image_encoder' in n]
            sam2_dec_ps = [n for n, _ in grad_ps if 'sam2' in n and 'image_encoder' not in n]
            router_ps = [n for n, _ in grad_ps if 'token_router' in n]

            special_ps = lora_ps + sam2_enc_ps + sam2_dec_ps + router_ps
            assert len(special_ps) == len(set(special_ps))

            groups = [{
                'params': [p for n, p in grad_ps if (n in decay_ps and n not in special_ps)],
                'weight_decay': self.args.weight_decay
            }, {
                'params': [p for n, p in grad_ps if (n not in decay_ps and n not in special_ps)],
                'weight_decay': 0.0
            }, {
                'params': [p for n, p in grad_ps if (n in decay_ps and n in lora_ps)],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.lora_lr
            }, {
                'params': [p for n, p in grad_ps if (n not in decay_ps and n in lora_ps)],
                'weight_decay': 0.0,
                'lr': self.args.lora_lr
            }, {
                'params': [p for n, p in grad_ps if (n in decay_ps and n in sam2_enc_ps)],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.sam2_enc_lr
            }, {
                'params': [p for n, p in grad_ps if (n not in decay_ps and n in sam2_enc_ps)],
                'weight_decay': 0.0,
                'lr': self.args.sam2_enc_lr
            }, {
                'params': [p for n, p in grad_ps if (n in decay_ps and n in sam2_dec_ps)],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.sam2_dec_lr
            }, {
                'params': [p for n, p in grad_ps if (n not in decay_ps and n in sam2_dec_ps)],
                'weight_decay': 0.0,
                'lr': self.args.sam2_dec_lr
            }, {
                'params': [p for n, p in grad_ps if (n in decay_ps and n in router_ps)],
                'weight_decay': self.args.weight_decay,
                'lr': router_lr
            }, {
                'params': [p for n, p in grad_ps if (n not in decay_ps and n in router_ps)],
                'weight_decay': 0.0,
                'lr': router_lr
            }]

            optim_cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optim_cls(groups, **kwargs)

        return self.optimizer

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        self.debug_logger.debug(f"[data] {[s.get('meta', 'unknown') for s in batch_samples]}")
        return batch_samples, num_items_in_batch

    def training_step(self, model, inputs, num_items_in_batch=None):
        meta = inputs.pop('meta', 'unknown')
        self._current_meta = meta
        self.debug_logger.debug(f'[step] {meta}')
        try:
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        except Exception as e:
            print(f'Error batch (rank {self.accelerator.local_process_index}): {meta}')
            raise e

        if hasattr(self, '_seg_losses'):
            self.log(self._seg_losses)
            del self._seg_losses

        return loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)

        if not torch.isfinite(loss).all():
            meta = getattr(self, '_current_meta', inputs.get('meta', 'unknown'))
            message = (
                f'non-finite loss in compute_loss '
                f'(rank {self.accelerator.local_process_index}); batch={meta}')
            self.debug_logger.error(message)
            raise FloatingPointError(message)

        if hasattr(outputs, 'seg_losses'):
            self._seg_losses = {k: v.item() for k, v in outputs.seg_losses.items()}

        return (loss, outputs) if return_outputs else loss

    def gather_and_save_model(self):
        deepspeed_zero3 = self.accelerator.deepspeed_config['zero_optimization']['stage'] == 3
        output_dir = self.args.output_dir

        if self.args.should_save:
            print(f'Saving final model to {nncore.abs_path(output_dir)}...')

        if self.processing_class is not None and self.args.should_save:
            self.processing_class.save_pretrained(output_dir)

        if self.args.save_full_model and self.args.lora_enable and deepspeed_zero3:
            warnings.warn('LoRA models cannot be saved in full mode under zero3, saving adapters instead')
            self.args.save_full_model = False

        if self.args.save_full_model:
            if self.args.lora_enable:
                self.model = self.model.merge_and_unload()

            if deepspeed_zero3 and not self.model_wrapped.zero_gather_16bit_weights_on_model_save():
                warnings.warn('Saving zero checkpoint, use zero_to_fp32.py to recover weights')
                self.model_wrapped.save_checkpoint(output_dir)
                return

            if deepspeed_zero3:
                state_dict = self.model_wrapped._zero3_consolidated_16bit_state_dict()
            else:
                state_dict = self.model.state_dict()

            if self.args.should_save:
                state_dict = {k[17:] if k.startswith('base_model.model.') else k: v for k, v in state_dict.items()}
                self._save(output_dir, state_dict=state_dict)
        else:
            if self.args.lora_enable:
                state_dict = gather_lora_params(self.model, self.args.lora_bias)
                if self.args.should_save:
                    self.model.save_pretrained(output_dir, state_dict=state_dict)

            if self.args.should_save:
                self.model.config.save_pretrained(output_dir)
                self.model.generation_config.save_pretrained(output_dir)
                self.tokenizer.save_pretrained(output_dir)

            _, adapter_parameter_names = live_checkpoint_components(
                self.model)
            state_dict = gather_non_lora_params(
                self.model, adapter_parameter_names=adapter_parameter_names)
            if self.args.should_save and state_dict:
                save_file(state_dict, nncore.join(output_dir, 'pytorch_model.safetensors'))

    def _save_checkpoint(self, model, trial, **kwargs):
        output_dir = self._get_output_dir(trial)
        output_dir = nncore.join(output_dir, f'{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}')

        if self.args.should_save:
            print(f'Saving checkpoint to {nncore.abs_path(output_dir)}...')

        super()._save_checkpoint(model, trial, **kwargs)

        if self.processing_class is not None and self.args.should_save:
            self.processing_class.save_pretrained(output_dir)

        live_components, adapter_parameter_names = live_checkpoint_components(
            self.model)
        partial_state = None
        if isinstance(self.model, PeftModel):
            partial_state = gather_non_lora_params(
                self.model, adapter_parameter_names=adapter_parameter_names)
            if self.args.should_save:
                self.model.config.save_pretrained(output_dir)
                if partial_state:
                    save_file(
                        partial_state,
                        nncore.join(output_dir, 'pytorch_model.safetensors'))

        # Every rank participates in any ZeRO gathers in the same deterministic
        # order.  Only compact specs/digests survive, so full-model verification
        # does not retain a second CPU copy of all parameters.
        expected_components = {}
        for name in ('adapter', 'partial', 'full'):
            state = partial_state if name == 'partial' else live_components[name]
            expected_components[name] = (
                None if not state else component_expectation_from_state_dict(
                    state, materialize=None if name == 'partial' else gather))

        if self.args.should_save:
            if self.skyanchor_load_recipe is None:
                raise TrainingProtocolError(
                    'trainer has no independently constructed model load recipe')
            for audit_name in (
                    'training_protocol.json', 'dronevideo_split_audit.json'):
                split_audit = nncore.join(self.args.output_dir, audit_name)
                if not nncore.is_file(split_audit):
                    continue
                checkpoint_audit = nncore.join(output_dir, audit_name)
                if nncore.is_file(checkpoint_audit):
                    if not filecmp.cmp(
                            split_audit, checkpoint_audit, shallow=False):
                        raise RuntimeError(
                            'checkpoint contains a conflicting immutable training audit: '
                            f'{checkpoint_audit}')
                else:
                    shutil.copy2(split_audit, checkpoint_audit)
            write_checkpoint_manifest(
                output_dir,
                expected_components=expected_components,
                load_recipe=self.skyanchor_load_recipe,
                parent_checkpoint=self.args.resume_from_checkpoint)
