import pytest

from skyanchor.eval.frame_sampling import (align_object_masks_to_frames,
                                           uniform_indices_with_required)


def test_full_timeline_sampling_retains_prompt_without_using_annotation_pool():
    sampled = uniform_indices_with_required(101, 5, 37)
    assert sampled == sorted(sampled)
    assert len(sampled) == len(set(sampled)) == 5
    assert 37 in sampled
    assert sampled[0] == 0 and sampled[-1] == 100


def test_sparse_masks_are_aligned_to_absolute_sampled_frames():
    masks = [[['at-10'], ['at-37']]]
    aligned = align_object_masks_to_frames([10, 37], masks, [0, 10, 25, 37, 100])
    assert aligned == [[[None], ['at-10'], [None], ['at-37'], [None]]]


def test_required_frame_must_be_in_decoded_timeline():
    with pytest.raises(ValueError, match='outside'):
        uniform_indices_with_required(20, 4, 20)
