# Datasets

Datasets and generated annotations are intentionally excluded from this source
release. Paths are relative to the repository by default and may be overridden
with environment variables.

## DroneVideo

Set `DRONEVIDEO_ROOT` or place the data under `data/dronevideo`:

```text
dronevideo/
├── train_videos.txt
├── test_videos.txt
├── vlm_label/
│   └── <split>/
│       └── <video>.json
├── sam3-batch-save-seg/
│   └── <video>.pkl
└── pexels.com_new/
    └── <video>.mp4
```

The JSON annotations provide Level1 attribute QA and Level2 referring
segmentation conversations. Each PKL file stores per-object, per-frame masks;
the object ID must match the sample `qid`.

Training is fail-closed and never treats every directory below `vlm_label/` as
training data. `train_videos.txt` is the explicit training allowlist, with one
video ID (or media filename) per line. `test_videos.txt` is automatically used
as a held-out exclusion list. Both lists are normalized by basename and common
video/annotation extensions; any overlap aborts dataset construction.

Paths may be overridden when manifests live elsewhere:

```bash
export DRONEVIDEO_TRAIN_MANIFEST=/path/to/train_videos.txt
export DRONEVIDEO_TEST_MANIFEST=/path/to/testset.json
# Optional additional held-out lists, separated by ':' on Linux/macOS:
export DRONEVIDEO_EXCLUDE_MANIFEST=/path/to/val.txt:/path/to/private_test.txt
```

Relative manifest paths are resolved below `DRONEVIDEO_ROOT`. Text manifests
contain one video per line and may contain blank lines or lines beginning with
`#`. JSON manifests may be a list of video IDs or evaluation records containing
`vid`, `video_id`, `video_name`, or `video_path`. At least one test/exclusion
manifest is required. Missing allowlisted annotations, masks, or media are
reported as errors instead of being silently skipped.

Level2 temporal frames are sampled from the complete video timeline, without
consulting the object's GT-positive mask timestamps. Frames with no stored mask
use the adapter's existing zero-mask semantics. Level1 box annotations do not
record the timestamp at which the box was drawn, so Level1 samples are excluded
by default rather than assigning the box to an arbitrary frame.

For legacy-result reproduction only, the following flag restores sampling from
GT-positive timestamps and includes Level1:

```bash
bash scripts/train_router.sh --dronevideo_oracle_positive_frames True
```

This is an **oracle temporal ablation**. Runs using it must be labelled as such
and must not be compared with full-timeline/causal results without disclosure.

Do not point `DRONEVIDEO_TRAIN_MANIFEST` at a JSON file produced by scanning all
of `vlm_label/` unless it has first been filtered against every held-out split.
The overlap check protects known test manifests, but it cannot detect an
undisclosed held-out set, a caller-supplied dummy exclusion list, or a renamed/
transcoded copy. The emitted split audit therefore labels itself as ID-only and
`reportable_as_test_leakage_proof: false`.

## Additional datasets

The remaining adapters under `skyanchor/dataset/sub_classes/` expect their
task-specific directory layouts below `data/`. Download each dataset from its
official provider and follow the provider's redistribution terms.

Some VideoRefer adapters select decoded frames from annotation timestamps, and
the `videorefer_qa_mem` / `inst_it_video_qa_raw_mem` adapters additionally put
the ground-truth answer into the localization input. Training gates these paths
behind explicit oracle/conditioning flags. Region/referring component adapters
whose input prompt is derived from a GT mask have a separate explicit gate; all
restrictions are persisted in descendant checkpoints.

Do not commit raw media, annotations with restricted redistribution terms, or
generated mask files. The repository `.gitignore` excludes `data/`.
