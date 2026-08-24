# Training

## Environment

The reference stack is Python 3.12, CUDA 12.8, PyTorch 2.7.1, TorchVision
0.22.1, Transformers 4.53.3, and DeepSpeed 0.17.4.

Install the CUDA-specific PyTorch build first, then install SkyAnchor:

```bash
pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Router/aerial fine-tuning

`scripts/train_router.sh` starts from a merged checkpoint that already
contains the SkyAnchor segmentation modules. A derived SkyAnchor checkpoint
must carry both its inherited `training_protocol.json` and a content-bound
`model_manifest.json`; an older/unverified model is refused unless the run is
explicitly downgraded to non-reportable debug use:

```bash
export MODEL_PATH=/path/to/merged-checkpoint
export DRONEVIDEO_ROOT=/path/to/dronevideo
export DRONEVIDEO_TRAIN_MANIFEST=/path/to/dronevideo/train_videos.txt
export DRONEVIDEO_TEST_MANIFEST=/path/to/dronevideo/test_videos.txt
export OUTPUT_DIR=work_dirs/router
export NPROC_PER_NODE=8
export PER_DEVICE_BATCH_SIZE=2
export GRAD_ACCUM_STEPS=2
# Debug migration only; never use this for reported numbers:
# export ALLOW_UNVERIFIED_MODEL_ANCESTRY=True

bash scripts/train_router.sh
```

The DroneVideo loader requires an explicit training allowlist and at least one
test/exclusion manifest. It aborts before loading samples if normalized video
IDs overlap. The conventional files `train_videos.txt` and `test_videos.txt`
under `DRONEVIDEO_ROOT` are detected automatically; the environment variables
above make the split provenance explicit in launch logs/configuration.
The global writer process also creates an immutable, unsigned
`dronevideo_split_audit.json` in `OUTPUT_DIR`, containing
the raw manifest SHA256 values, normalized-ID-set digests/counts, and the
fail-closed zero-overlap result. Retain this record and the pinned manifests
with every checkpoint used for comparison. Each saved `checkpoint-*` receives
a copy. An existing audit is never overwritten with a different split, and
`--resume_from_checkpoint` is rejected unless the checkpoint carries a matching
audit and an exact `checkpoint_manifest.json` whose inventory still matches all
weights and trainer-state bytes. This prevents a clean current manifest from
masking an accidentally substituted checkpoint. These local records are not
signatures and do not stop a malicious editor from forging both data and audit.

The DroneVideo split record proves only normalized-ID disjointness for the
caller-supplied manifests. It does **not** authenticate that the exclusion file
is the publisher's canonical test split, nor detect renamed/transcoded copies.
It is therefore explicitly marked `reportable_as_test_leakage_proof: false`.

DroneVideo Level2 samples use the complete video timeline by default; GT mask
timestamps do not choose the sampled frames. Untimestamped Level1 box prompts
are excluded. `--dronevideo_oracle_positive_frames True` restores the legacy
positive-frame crop and Level1 samples strictly for a disclosed oracle ablation.

Do not report a DroneVideo result from a checkpoint trained before these split
manifests were enforced: its train/test provenance cannot be established by the
new evaluator after the fact. Even a new local run remains an unsigned audit,
not independent proof of benchmark cleanliness. Retain canonical manifests and
publish externally verifiable hashes/signatures with any research claim.

Training is fail-closed for data and numerical errors. A failed dataset index is
not replaced by another sample; `--max_retries N` retries only that same index
(`N=0` by default). A NaN or infinite loss stops the run instead of contributing
a silent zero-loss step.

Checkpoint continuation is also explicit. If `OUTPUT_DIR` already contains a
`checkpoint-*` directory, a new launch aborts unless its exact source is given:

```bash
bash scripts/train_router.sh \
  --resume_from_checkpoint work_dirs/router/checkpoint-1000
```

The trainer never chooses the latest checkpoint automatically.

Provide a comma-separated dataset expression supported by `HybridDataset` to
configure additional training mixtures.

The portable script enables only DroneVideo. Several legacy adapters retain
annotation-conditioned temporal preprocessing from their benchmark recipes:
GroundMoRe training enumerates annotated mask frames, and TAO-backed ReVOS
training crops to the first/last GT-positive timestamps. Treat runs that opt
into either adapter as **GT-positive temporal-conditioning** experiments, not
causal/full-timeline training, and disclose that distinction with reported
results. They are intentionally not part of the default SkyAnchor recipe and
are rejected unless `--allow_gt_positive_temporal_training True` is supplied.
The same gate covers VideoRefer adapters whose decoded frame candidate pool is
selected from annotation timestamps. `videorefer_qa_mem` and
`inst_it_video_qa_raw_mem` additionally append the ground-truth answer to the
localization input; they require `--allow_answer_conditioned_training True` and
are labelled `ANSWER_CONDITIONED_LOCALIZATION`, never end-to-end QA. Region,
referring, and memory component adapters that derive an input region/point/box
prompt from a GT mask separately require
`--allow_gt_derived_prompt_training True` and carry the
`GT_DERIVED_SPATIAL_PROMPT` restriction.

Every launch writes an immutable, unsigned `training_protocol.json` into `OUTPUT_DIR`
and copies it into each checkpoint. It records the exact dataset mixture,
sampling configuration, DroneVideo oracle flag, any GroundMoRe/ReVOS temporal
conditioning, and a conspicuous reporting class. Resume requires an identical
protocol audit beside the checkpoint or in its run root; a standard declaration
cannot silently continue an oracle/answer-conditioned or unverified checkpoint.
The audit also fingerprints every local model/partial/SAM2 source and propagates
all ancestor restrictions. Merely copying a training audit beside other weights
does not work: project checkpoints and merged models require a matching exact
asset manifest.

SkyAnchor deliberately sets `reportable: false` for these self-authored local
records. Dataset names, local hashes, and caller-supplied splits cannot prove
that training annotations match a publisher-controlled clean split. The files
support reproducibility and expose risky conditioning; they are not a
certificate of no leakage.

Arguments passed after the script name override or extend Trainer settings:

```bash
bash scripts/train_router.sh --save_steps 200 --num_train_epochs 2
```

## Checkpoint merging

Training may save LoRA adapters and non-LoRA parameters separately. Merge them
before standalone deployment:

```bash
python merge_checkpoint.py \
  --checkpoint work_dirs/router/checkpoint-1000 \
  --output work_dirs/merged/skyanchor-3b
```

The merger intentionally preserves the existing `pixel_qwen2_5_vl`
checkpoint schema. It requires an intact checkpoint manifest and every
declared overlay component to be non-empty and exactly contracted. It rejects
mismatched, missing, uninitialized, or non-finite parameters, requires a fresh
output path, copies inherited audits, and writes an unsigned
`model_manifest.json` over the exact merged assets.

## Full multi-stage training

The code supports reference, segmentation, and joint-training stages through
`skyanchor/train/train.py`. Machine-specific launch scripts from the
development workspace are not included because they contained personal paths,
private host configuration, and assumptions about a particular cluster. Use
the included router script as a portable template for additional stages.
