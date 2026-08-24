# Release manifest

This repository was assembled from the current development working tree using
an explicit allowlist.

Included:

- the `skyanchor/` Python package
- the modified vendored `sam2/` package and configs
- offline and streaming inference
- checkpoint merging
- project-specific DroneVideo/SkyFind evaluation
- a portable router fine-tuning script and DeepSpeed configs
- provenance, architecture, dataset, training, streaming, and evaluation docs

Excluded:

- source `.git/` history and nested repositories
- checkpoints, datasets, videos, masks, logs, generated results, and work dirs
- local batch-demo inputs/configuration
- private cluster hostfiles, IPs, conda paths, and absolute launch paths
- ablation outputs, deprecated experiments, visualizations, and paper drafts
- VideoRefer-Bench-D scoring utilities with unclear upstream licensing
- IDE/agent metadata

The source workspace was not modified while assembling this release.
