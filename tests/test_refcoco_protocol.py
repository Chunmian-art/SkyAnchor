import pytest

from skyanchor.eval.refcoco_protocol import (normalize_refcoco_id_records,
                                             refcoco_mask_relative_path)


def test_prediction_mask_path_is_stable_and_cannot_traverse():
    first = refcoco_mask_relative_path('../video', '../../query')
    second = refcoco_mask_relative_path('../video', '../../query')
    assert first == second
    assert first.startswith('refcoco_masks/')
    assert '..' not in first
    assert first.endswith('.png')


def test_expected_id_manifest_normalizes_numeric_query_ids():
    assert normalize_refcoco_id_records([{'vid': 'v1', 'qid': 7}]) == [
        {'vid': 'v1', 'qid': '7'}
    ]


def test_expected_id_manifest_rejects_ambiguous_or_duplicate_records():
    with pytest.raises(ValueError, match='exactly vid and qid'):
        normalize_refcoco_id_records([{'vid': 'v1', 'qid': 1, 'answer': 'hidden'}])
    with pytest.raises(ValueError, match='duplicate expected ID'):
        normalize_refcoco_id_records([
            {'vid': 'v1', 'qid': 1},
            {'vid': 'v1', 'qid': '1'},
        ])
