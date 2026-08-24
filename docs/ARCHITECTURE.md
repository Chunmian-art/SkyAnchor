# Architecture

## End-to-end view

```text
media + language prompt
        │
        ▼
Qwen2.5-VL processor ──► visual/text tokens ──► language model
        │                                         │
        │                                  hidden state at <|seg|>
        │                                         │
        └──────────────────────────────► segmentation projection
                                                  │
                                                  ▼
                                            SAM 2 prompt token
                                                  │
                                                  ▼
                                      mask decode / video propagation
```

SkyAnchor combines a checkpoint-compatible multimodal segmentation model with
aerial-data adapters, an experimental training-time token router, and a
streaming re-anchoring path.

## Package responsibilities

| Path | Responsibility |
| --- | --- |
| `skyanchor/model/builder.py` | Loads full models, LoRA adapters, or partial safetensors and selects device/dtype. |
| `skyanchor/model/qwen2_5_vl.py` | Connects Qwen2.5-VL hidden states to SAM 2, computes language/segmentation/router losses, and registers the project Transformers model type. |
| `skyanchor/model/token_router.py` | Scores visual tokens and merges each 2×2 block with learned softmax weights. |
| `skyanchor/dataset/hybrid.py` | Registers and samples mixed datasets. |
| `skyanchor/dataset/collator.py` | Pads text and carries variable-length frame, point, and mask fields. |
| `skyanchor/dataset/utils.py` | Builds multimodal inputs and decodes masks/boxes. |
| `skyanchor/dataset/sub_classes/` | Dataset adapters, including DroneVideo. |
| `skyanchor/train/` | Hugging Face Trainer integration, parameter groups, saving, and distributed training. |
| `skyanchor/streaming/` | Video sources, preprocessing, state helpers, and visualization/output. |
| `skyanchor/eval/` | General benchmark inference and metric scripts. |
| `sam2/` | Vendored SAM 2 model, losses, predictor, and Hydra configs. |

## Training flow

```text
skyanchor/train/train.py
  → parse model/data/training arguments
  → load or initialize Qwen2.5-VL + SAM 2
  → configure LoRA and trainable modules
  → HybridDataset → dataset adapter
  → processor + HybridDataCollator
  → PixelQwen2_5_VLForConditionalGeneration.forward
      ├─ visual encoding
      ├─ TokenRouter (training only, when enabled)
      ├─ language-model loss
      ├─ <|seg|> hidden state → SAM 2 segmentation loss
      └─ router auxiliary loss
  → CustomTrainer → checkpoint
```

The included `scripts/train_router.sh` represents the project-specific aerial
fine-tuning stage. Additional mixed training stages can be configured through
`skyanchor/train/train.py`; machine-specific launch scripts are intentionally
not copied.

## Offline inference flow

```text
tools/inference.py
  → sample image/video frames
  → apply chat template and vision preprocessing
  → model.generate
  → locate generated <|seg|> state
  → SAM 2 propagates masks across sampled frames
  → draw and save PNG/GIF
```

## Streaming inference flow

```text
first frame
  → VLM generates mask + segmentation hidden token
  → initialize SAM 2 state and inject a condition anchor
  → for each new frame
      ├─ extract/cache visual feature
      ├─ periodically rerun VLM
      ├─ inject refreshed condition anchor
      ├─ evict old selected feature/non-condition entries
      ├─ propagate SAM 2 mask
      └─ render/write output
```

`run_streaming.py` is the authoritative streaming entry point. The
`SkyAnchorStreamingInference` class is retained as a reusable earlier API,
but it does not implement the exact same re-anchoring loop.

## Checkpoint compatibility

The following identifiers deliberately keep their existing names:

- `model_type = "pixel_qwen2_5_vl"`
- `PixelQwen2_5_VLConfig`
- `PixelQwen2_5_VLForConditionalGeneration`
- `<|ref|>`, `<|seg|>`, and `<|mem|>`
- parameter names containing `sam2` and `token_router`

Changing these would require a checkpoint migration, not only a source rename.
