# SkyAnchor

**Official implementation of _Memory-Augmented Multimodal Large Language Models for Small Object Understanding in Streaming Aerial Videos_.**

[Paper](https://arxiv.org/abs/2607.19857) · [Project Page](https://sites.google.com/view/skyanchor/main-page) · [Architecture](docs/ARCHITECTURE.md) · [Datasets](docs/DATASETS.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md)

SkyAnchor is research code for anchor-guided, streaming, language-conditioned image and video segmentation, with an emphasis on small-object understanding in aerial videos. It connects a vision-language model with SAM 2 tracking, periodically refreshes the target through vision-language re-inference, and includes experimental token routing, memory management, and aerial-dataset integrations.

> **Status — Research preview.** Pretrained SkyAnchor checkpoints, datasets, and benchmark results are not included.

## Highlights

- **Image and video inference:** run offline language-conditioned segmentation with mask visualization.
- **Streaming inference:** process video files, cameras, and RTSP/HTTP streams.
- **Periodic re-anchoring:** refresh the target with the vision-language model and inject new SAM 2 condition anchors.
- **Memory-aware streaming:** clean selected feature and non-condition caches with a sliding window.
- **Experimental token routing:** train with learned 2×2 token merging.
- **Aerial-video support:** train and evaluate on DroneVideo and evaluate on SkyFind.
- **Reproducibility safeguards:** record model/data protocols, checkpoint manifests, test-manifest hashes, and reportability restrictions.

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

For the complete call graph and module responsibilities, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation

The reference environment uses Python 3.12, CUDA 12.8, PyTorch 2.7.1, and TorchVision 0.22.1. Install the PyTorch build that matches your CUDA runtime before installing SkyAnchor:

```bash
conda create -n skyanchor python=3.12 -y
conda activate skyanchor

pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

FlashAttention 2 is optional. The included entry points use SDPA by default where practical.

## Quick start

### Offline inference

```bash
python tools/inference.py image-or-video.mp4 \
  "Please segment the vehicle" \
  --model_path /path/to/skyanchor-checkpoint
```

### Streaming inference

```bash
python run_streaming.py \
  --source video.mp4 \
  --prompt "segment the vehicle" \
  --model /path/to/checkpoint \
  --output outputs/vehicle.mp4 \
  --no-display
```

`--source` may be a video path, a camera ID such as `0`, or an RTSP/HTTP URL. Use `--reinference-interval` to control anchor refresh, or `--no-reinference` to disable periodic refresh.

Set the model path once through the environment if preferred:

```bash
export SKYANCHOR_MODEL=/path/to/checkpoint
```

## Training

The public training example fine-tunes the router, segmentation, and SAM 2 modules from an already merged SkyAnchor checkpoint:

```bash
export MODEL_PATH=/path/to/merged-checkpoint
export DRONEVIDEO_ROOT=/path/to/dronevideo
export DRONEVIDEO_TRAIN_MANIFEST=/path/to/dronevideo/train_videos.txt
export DRONEVIDEO_TEST_MANIFEST=/path/to/dronevideo/test_videos.txt
export NPROC_PER_NODE=8

bash scripts/train_router.sh
```

The default DroneVideo recipe trains Level2 from full-video temporal samples and excludes untimestamped Level1 box prompts. Additional Trainer arguments may be appended to the script command. Dataset layouts and environment variables are documented in [docs/DATASETS.md](docs/DATASETS.md); training details are in [docs/TRAINING.md](docs/TRAINING.md).

### Split and provenance safeguards

- Train/test split manifests are mandatory. SkyAnchor normalizes the declared video IDs and rejects overlap before training starts.
- This check validates caller-supplied declarations only. It does not authenticate the publisher's canonical split or detect renamed, copied, or transcoded videos.
- Training writes unsigned model/data protocol records and exact checkpoint manifests.
- Unverified model ancestry, ground-truth- or annotation-selected timestamps, and ground-truth-answer-conditioned adapters fail closed or require an explicit debug opt-in. The resulting `NOT_REPORTABLE` restriction is inherited by descendant checkpoints.
- Because local annotations and split files are not independently attested, these records support auditing but do not certify that a run is free of benchmark leakage.

## Evaluation

### DroneVideo Level2: referring segmentation

```bash
python eval/eval_dronevideo.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --testset /path/to/level2-seg-video-testset.json \
  --expected-testset-sha256 <publisher-provided-sha256>
```

### DroneVideo Level1: attribute QA

```bash
python eval/eval_dronevideo_level1.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --testset /path/to/level1-ref-video-testset.json \
  --expected-testset-sha256 <publisher-provided-sha256>
```

### SkyFind

```bash
python eval/eval_skyfind.py \
  --model /path/to/checkpoint \
  --gpus 0,1 \
  --test-json /path/to/Test.json \
  --expected-count <canonical-count> \
  --expected-testset-sha256 <published-sha256>
```

See [docs/EVALUATION.md](docs/EVALUATION.md) for input formats, output artifacts, metric details, and optional LLM-as-a-judge configuration.

### Evaluation contracts

- **SkyFind:** both released JSON layouts are supported: flat query-pair rows and nested image rows with `annotations[].expressions[]`. `--expected-count` always refers to the deterministically expanded query-pair count. The raw manifest hash and detected schema are saved with the result.
- **DroneVideo Level2:** the test set must use `data_type: seg_video`.
- **DroneVideo Level1:** the test set must use `data_type: ref_video`. This task is explicitly query-name-conditioned attribute QA; headline lexical metrics remove the supplied target phrase from both the reference and prediction.
- Expected hashes pin a manifest for reproducibility. They do not establish that a manifest is official because this repository does not bundle a trusted canonical DroneVideo hash registry.

### Resume and recomputation behavior

DroneVideo resume caches contain raw model outputs only:

- Level1 metrics and optional judge inputs are rebuilt from the current canonical test set.
- Level2 J/F/A/R metrics are rebuilt from canonical video/PKL assets and strictly validated binary mask files.

Raw prediction artifacts are unsigned. This binding supports reproducible recomputation, not authenticity attestation against malicious local replacement.

## Current limitations

- The token router is enabled in the current model path only during training; standard inference does not perform token reduction.
- Streaming cleanup bounds selected cached features and non-condition outputs, but retained input images and permanent condition anchors can still grow during long sessions. Memory use is therefore not strictly constant.
- `skyanchor.streaming.SkyAnchorStreamingInference` is an earlier high-level API. `run_streaming.py` contains the current periodic hidden-token re-anchoring path.
- No pretrained SkyAnchor checkpoint, dataset, or benchmark result is bundled in this source release.
- DroneVideo checkpoints trained before the mandatory split-manifest checks are not suitable for benchmark reporting; clean retraining is required.
- The included training/audit pipeline produces unsigned, explicitly non-reportable local provenance. Independent publisher-controlled manifests or signatures are still required for benchmark claims.
- Optional GroundMoRe, TAO/ReVOS, and VideoRefer adapters use disclosed annotation-conditioned temporal preprocessing. Two memory adapters also feed the ground-truth answer into localization, while region/referring components derive input prompts from ground-truth masks. These adapters are separately gated and are not enabled by the default recipe.

## Citation

Please cite the SkyAnchor paper if this repository is useful in your research:

```bibtex
@misc{sun2026memoryaugmentedmultimodallargelanguage,
  title         = {Memory-Augmented Multimodal Large Language Models for Small Object Understanding in Streaming Aerial Videos},
  author        = {Penglei Sun and Yehua Huang and Zhuoli Tao and Xiang Li and Runwei Guan and Yaoxian Song and Kaiyong Zhao and Henghui Ding and Bo Han and Yang Yang and Xiaowen Chu},
  year          = {2026},
  eprint        = {2607.19857},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.19857}
}
```

SkyAnchor is derived from [UniPixel](https://github.com/PolyU-ChenLab/UniPixel), based on upstream commit `73bb17181bf4a04f8f855e210f5e0b2f7081da77`. Please also cite UniPixel when using the derived components:

```bibtex
@inproceedings{liu2025unipixel,
  title     = {UniPixel: Unified Object Referring and Segmentation for Pixel-Level Visual Reasoning},
  author    = {Liu, Ye and Ma, Zongyang and Pu, Junfu and Qi, Zhongang and Wu, Yang and Ying, Shan and Chen, Chang Wen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

Please cite [SAM 2](https://github.com/facebookresearch/sam2) when using the vendored SAM 2 implementation.

## Acknowledgements

We thank the authors of UniPixel and SAM 2 for making their work available. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full provenance and component licenses.
