# Acknowledgements and third-party notices

SkyAnchor is an independent derivative of
[UniPixel](https://github.com/PolyU-ChenLab/UniPixel), based on upstream
commit `73bb17181bf4a04f8f855e210f5e0b2f7081da77`. UniPixel is distributed
under the BSD 3-Clause License. Its original copyright notices and the root
`LICENSE` file are retained.

The `sam2/` directory is derived from
[Meta SAM 2](https://github.com/facebookresearch/sam2). SAM 2 code and model
checkpoints are distributed under the Apache License 2.0; see
`LICENSES/Apache-2.0.txt`. The optional connected-components CUDA source is
adapted from `Connected_components_PyTorch`; see
`LICENSES/BSD-3-Clause-cc_torch.txt`.

Several individual files retain their original adaptation notices:

- `skyanchor/utils/visualizer.py`: adapted from Detectron2 (Apache 2.0),
  retaining Meta/Facebook's file-level copyright notice.
- `skyanchor/dataset/sub_classes/utils.py`: adapted from REFER (Apache 2.0),
  retaining the upstream `licheng` author attribution.
- Parts of `sam2/` reference Segment Anything, timm, and ConvNeXt.

SkyAnchor changes to `sam2/modeling/sam2_base.py` and
`sam2/sam2_video_predictor.py` are identified by prominent file-level
modification notices as required by the Apache License 2.0.

Those file-level notices remain authoritative. SkyAnchor does not claim
ownership of upstream names, papers, models, datasets, or checkpoints and is
not affiliated with or endorsed by the original UniPixel or SAM 2 authors.

The VideoRefer-Bench-D scoring utilities present in the development workspace
are intentionally excluded because their current upstream repository does not
state a software license. The corresponding dataset adapter and inference code
do not include those scoring files.
