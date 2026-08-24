# SkyAnchor

SkyAnchor is research code for anchor-guided streaming, language-conditioned
image and video segmentation. It connects a vision-language model with SAM 2
tracking, periodically refreshes the target from the language model, and
includes experimental token-routing and aerial dataset support.

> **Status:** research preview. Checkpoints and datasets are not included.

## What is included

- Offline image/video inference with mask visualization.
- Streaming inference for files, cameras, and RTSP/HTTP sources.
- Periodic vision-language re-inference that injects new SAM 2 condition
  anchors.
- Sliding-window cleanup for selected feature and non-condition caches.
- Experimental 2×2 learned token merging during training.
- DroneVideo training/evaluation and SkyFind evaluation integrations.
- LoRA/partial-checkpoint merging and general benchmark tools.

## Repository layout

```text
SkyAnchor/
├── skyanchor/
│   ├── model/          # Qwen2.5-VL integration, SAM 2 bridge, token router
│   ├── dataset/        # mixed datasets, collation, mask/vision processing
│   ├── streaming/      # sources, frame processing, state and output helpers
│   ├── train/          # training entry point and custom Trainer
│   ├── eval/           # general benchmark inference/evaluation
│   └── utils/          # I/O, transforms, visualization, environment helpers
├── sam2/               # vendored and locally modified SAM 2 implementation
├── eval/               # DroneVideo and SkyFind task-specific evaluation
├── scripts/            # training example and DeepSpeed configurations
├── tools/inference.py  # offline image/video inference
├── run_streaming.py    # streaming inference entry point
└── merge_checkpoint.py # LoRA + partial-weight checkpoint merger
```

For the complete call graph and module responsibilities, see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation

The reference environment uses Python 3.12, CUDA 12.8, PyTorch 2.7.1, and
TorchVision 0.22.1. Install the PyTorch build matching your CUDA runtime first:

```bash
conda create -n skyanchor python=3.12 -y
conda activate skyanchor

pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

FlashAttention 2 is optional. The included entry points use SDPA by default
where practical.

## Quick start

Offline inference:

```bash
python tools/inference.py image-or-video.mp4 \
  "Please segment the vehicle" \
  --model_path /path/to/skyanchor-checkpoint
```

Streaming inference:

```bash
python run_streaming.py \
  --source video.mp4 \
  --prompt "segment the vehicle" \
  --model /path/to/checkpoint \
  --output outputs/vehicle.mp4 \
  --no-display
```

The source may be a video path, camera ID such as `0`, or an RTSP/HTTP URL.
Use `--reinference-interval` to control anchor refresh and
`--no-reinference` to disable it. Set `SKYANCHOR_MODEL` to avoid passing a
model path on every invocation.

## Training

The public training example fine-tunes the router/segmentation/SAM 2 modules
from an already merged SkyAnchor checkpoint:

```bash
export MODEL_PATH=/path/to/merged-checkpoint
export DRONEVIDEO_ROOT=/path/to/dronevideo
export DRONEVIDEO_TRAIN_MANIFEST=/path/to/dronevideo/train_videos.txt
export DRONEVIDEO_TEST_MANIFEST=/path/to/dronevideo/test_videos.txt
export NPROC_PER_NODE=8
bash scripts/train_router.sh
```

The default DroneVideo path trains Level2 from full-video temporal samples and
excludes untimestamped Level1 box prompts. Split manifests are mandatory and
checked for normalized train/test ID overlap before training begins. This is a
check of caller-supplied declarations, not authentication of the publisher's
canonical split and not detection of renamed/transcoded copies.

Training writes unsigned model/data protocol records and exact checkpoint
manifests. Unverified model ancestry, GT/annotation-selected timestamps, and
ground-truth-answer-conditioned adapters fail closed or require an explicit
debug opt-in whose `NOT_REPORTABLE` restriction is inherited by descendants.
Because local annotations and split files are not independently attested, these
records support auditing but never certify that a run is benchmark-leakage-free.

Additional Trainer arguments can be appended to the script command. Dataset
layouts and environment variables are documented in
[docs/DATASETS.md](docs/DATASETS.md); training details are in
[docs/TRAINING.md](docs/TRAINING.md).

## Evaluation

```bash
# DroneVideo Level2 referring segmentation
python eval/eval_dronevideo.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --testset /path/to/level2-seg-video-testset.json \
  --expected-testset-sha256 <publisher-provided-sha256>

# DroneVideo Level1 attribute QA
python eval/eval_dronevideo_level1.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --testset /path/to/level1-ref-video-testset.json \
  --expected-testset-sha256 <publisher-provided-sha256>

# SkyFind
python eval/eval_skyfind.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --test-json /path/to/Test.json \
  --expected-count <canonical-count> \
  --expected-testset-sha256 <published-sha256>
```

SkyFind accepts both released JSON layouts: flat query-pair rows and nested
image rows with `annotations[].expressions[]`. The expected count always means
the deterministically expanded query-pair count; the raw manifest hash and
detected schema are saved with the result.

DroneVideo Level2 requires `data_type: seg_video`. Level1 requires
`data_type: ref_video` and is explicitly query-name-conditioned attribute QA;
its headline lexical metrics remove the supplied target phrase from both
reference and prediction. Expected hashes pin a manifest for reproducibility,
but do not make it official because no trusted canonical DroneVideo hash
registry is bundled. DroneVideo resume caches store raw model outputs only:
Level1 metrics and optional judge inputs are rebuilt from the current canonical
testset, while Level2 J/F/A/R are rebuilt from canonical video/PKL assets and
strictly validated binary mask files. Raw prediction artifacts are unsigned, so
this binding supports reproducible recomputation rather than authenticity
attestation against malicious local replacement.

See [docs/EVALUATION.md](docs/EVALUATION.md) for inputs, outputs, and optional
LLM-as-a-judge configuration.

## Current limitations

- The token router is enabled in the current model path only during training;
  standard inference does not perform token reduction.
- Streaming cleanup bounds selected cached features and non-condition outputs,
  but retained input images and permanent condition anchors can still grow over
  long sessions. Memory is therefore not strictly constant.
- `skyanchor.streaming.SkyAnchorStreamingInference` is an earlier high-level
  API; `run_streaming.py` contains the current periodic hidden-token
  re-anchoring path.
- No pretrained SkyAnchor checkpoint, dataset, or benchmark result is bundled
  in this source release.
- DroneVideo checkpoints trained before the mandatory split-manifest checks are
  not suitable for benchmark reporting; clean retraining is required.
- The included training/audit pipeline produces unsigned, explicitly
  non-reportable local provenance. Independent publisher-controlled manifests
  or signatures are still required for any benchmark claim.
- Optional GroundMoRe, TAO/ReVOS, and VideoRefer adapters use disclosed
  annotation-conditioned temporal preprocessing; two memory adapters also feed
  the ground-truth answer into localization, while region/referring components
  derive input prompts from GT masks. They are separately gated and not enabled
  by the default recipe.

## Acknowledgements

SkyAnchor is derived from
[UniPixel](https://github.com/PolyU-ChenLab/UniPixel), based on upstream commit
`73bb17181bf4a04f8f855e210f5e0b2f7081da77`. We thank its authors for making
their work available. If you use the derived components, please cite:

```bibtex
@inproceedings{liu2025unipixel,
  title={UniPixel: Unified Object Referring and Segmentation for Pixel-Level Visual Reasoning},
  author={Liu, Ye and Ma, Zongyang and Pu, Junfu and Qi, Zhongang and Wu, Yang and Ying, Shan and Chen, Chang Wen},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

Please also cite [SAM 2](https://github.com/facebookresearch/sam2) when using the
vendored SAM 2 implementation. Add a SkyAnchor citation here if/when a public
paper record becomes available. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full provenance and
component licenses.
