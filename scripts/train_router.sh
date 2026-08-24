#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to a merged SkyAnchor checkpoint}"
: "${ALLOW_UNVERIFIED_MODEL_ANCESTRY:=False}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-work_dirs/router}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-scripts/zero2.json}"
DATASETS="${DATASETS:-dronevideo}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-2}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-16}"
SAMPLE_FRAMES="${SAMPLE_FRAMES:-8}"

export DRONEVIDEO_ROOT="${DRONEVIDEO_ROOT:-data/dronevideo}"

# The loader deliberately fails closed unless a train allowlist and at least
# one held-out manifest are configured. Conventional files below
# DRONEVIDEO_ROOT are auto-detected; export absolute paths for other layouts.

torchrun --nproc_per_node "${NPROC_PER_NODE}" skyanchor/train/train.py \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_PATH}" \
  --allow_unverified_model_ancestry "${ALLOW_UNVERIFIED_MODEL_ANCESTRY}" \
  --base_model qwen2_5_vl \
  --conv_type chatml \
  --sam2_config configs/sam2.1_hiera_b+ \
  --sam2_image_size 768 \
  --sam2_apply_postprocessing False \
  --sam2_inference_mode False \
  --sam2_hidden_tokens 2 \
  --sam2_batch_mode False \
  --sam2_enable_decoder True \
  --router_enable True \
  --router_merge_size 2 \
  --router_aux_weight 0.1 \
  --router_max_patch_size 960 \
  --router_lr 1e-3 \
  --lora_enable True \
  --lora_type qkvo_all \
  --lora_r 128 \
  --lora_alpha 256 \
  --lora_dropout 0.1 \
  --lora_bias none \
  --tuning_modules router,seg,sam2 \
  --sam2_lr 5e-6 \
  --datasets "${DATASETS}" \
  --sample_frames "${SAMPLE_FRAMES}" \
  --sample_type random \
  --sample_objects 5 \
  --num_threads 1 \
  --max_conv_turns 1 \
  --max_video_frames 500 \
  --max_num_tokens 40960 \
  --num_train_epochs 1 \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --output_dir "${OUTPUT_DIR}" \
  --save_full_model False \
  --save_strategy steps \
  --save_steps 500 \
  --save_total_limit 5 \
  --learning_rate 2e-5 \
  --weight_decay 0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --gradient_checkpointing True \
  --dataloader_num_workers 2 \
  --tf32 True \
  --bf16 True \
  --report_to tensorboard \
  "$@"
