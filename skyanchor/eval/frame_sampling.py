"""Deterministic frame selection helpers for evaluation protocols."""

from __future__ import annotations

from collections.abc import Sequence


def uniform_indices_with_required(total_frames: int, sample_frames: int,
                                  required_index: int) -> list[int]:
    """Uniformly sample the full timeline while retaining one prompt frame."""

    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    if sample_frames <= 0:
        raise ValueError("sample_frames must be positive")
    if not 0 <= required_index < total_frames:
        raise ValueError(
            f"required frame {required_index} is outside [0, {total_frames})")
    if sample_frames >= total_frames:
        return list(range(total_frames))
    if sample_frames == 1:
        return [required_index]

    indices = [
        int(round(position * (total_frames - 1) / (sample_frames - 1)))
        for position in range(sample_frames)
    ]
    if len(indices) != len(set(indices)):
        raise RuntimeError("uniform sampling unexpectedly produced duplicate indices")
    if required_index not in indices:
        replace_at = min(
            range(len(indices)),
            key=lambda position: (abs(indices[position] - required_index), position),
        )
        indices[replace_at] = required_index
        indices.sort()
    if len(indices) != sample_frames or len(indices) != len(set(indices)):
        raise RuntimeError("required-frame insertion changed the sampling denominator")
    return indices


def align_object_masks_to_frames(annotation_frame_ids: Sequence[int],
                                 object_masks: Sequence[Sequence[object]],
                                 sampled_frame_ids: Sequence[int]) -> list[list[object]]:
    """Align sparse annotation masks to absolute full-timeline frame IDs."""

    frame_ids = [int(frame) for frame in annotation_frame_ids]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("annotation frame IDs must be unique")
    aligned: list[list[object]] = []
    for object_index, masks in enumerate(object_masks):
        if len(masks) != len(frame_ids):
            raise ValueError(
                f"object {object_index} has {len(masks)} masks for "
                f"{len(frame_ids)} annotation frames")
        lookup = dict(zip(frame_ids, masks))
        aligned.append([lookup.get(int(frame), [None]) for frame in sampled_frame_ids])
    return aligned
