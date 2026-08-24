import hashlib
import json
import tempfile
import unittest

from skyanchor.eval.validation import (canonical_record_id, load_canonical_scoring_manifest,
                                       parse_choice_label, safe_divide,
                                       validate_exact_identity_membership, validate_expected_keys,
                                       validate_pixelqa_prediction_record,
                                       validate_prediction_ids_against_canonical,
                                       validate_protocolized_records,
                                       validate_segmentation_metric_record,
                                       validate_unique_records)


class EvalValidationTest(unittest.TestCase):

    def test_safe_divide_preserves_fraction(self):
        self.assertAlmostEqual(safe_divide(1, 3), 1 / 3)
        self.assertEqual(safe_divide(1, 0), 0.0)

    def test_choice_parser_rejects_word_initial_shortcuts(self):
        self.assertEqual(parse_choice_label('(B)', 4), 'b')
        self.assertEqual(parse_choice_label('The best option is (C).', 4), 'c')
        self.assertIsNone(parse_choice_label('apple', 4))
        self.assertIsNone(parse_choice_label('E', 4))

    def test_response_does_not_change_annotation_identity(self):
        first = {'vid': 'v1', 'qid': 3, 'question': 'q', 'response': 'A'}
        second = {'vid': 'v1', 'qid': 3, 'question': 'q', 'response': 'B'}
        self.assertEqual(canonical_record_id(first), canonical_record_id(second))
        with self.assertRaisesRegex(ValueError, 'duplicate prediction'):
            validate_unique_records([first, second], expected_count=2)

    def test_partial_collection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'incomplete prediction set'):
            validate_unique_records([{'id': 1}], expected_count=2, identity_fields=('id',))

    def test_explicit_identity_fields_are_required(self):
        with self.assertRaisesRegex(ValueError, 'missing identity field'):
            validate_unique_records([{'vid': 'v1'}], expected_count=1, identity_fields=('vid', 'qid'))

    def test_expected_result_keys_are_exact(self):
        validate_expected_keys([('v1', '0'), ('v2', '0')], [('v2', '0'), ('v1', '0')])
        with self.assertRaisesRegex(RuntimeError, 'missing=1'):
            validate_expected_keys([('v1', '0'), ('v2', '0')], [('v1', '0')])

    def test_explicit_identity_ignores_arbitrary_nonce_fields(self):
        records = [
            {'vid': 'v1', 'qid': 7, 'nonce': 'first'},
            {'vid': 'v1', 'qid': 7, 'nonce': 'second'},
        ]
        with self.assertRaisesRegex(ValueError, 'duplicate prediction'):
            validate_unique_records(
                records, expected_count=2, identity_fields=('vid', 'qid'))

    def test_identity_manifest_membership_is_exact(self):
        expected = [{'vid': 'v1', 'qid': 1}, {'vid': 'v2', 'qid': 2}]
        actual = [
            {'vid': 'v2', 'qid': 2, 'response': 'A'},
            {'vid': 'v1', 'qid': 1, 'response': 'B'},
        ]
        validate_exact_identity_membership(
            actual, expected, identity_fields=('vid', 'qid'))

        substituted = [actual[0], {'vid': 'v3', 'qid': 3}]
        with self.assertRaisesRegex(RuntimeError, 'missing=1.*unexpected=1'):
            validate_exact_identity_membership(
                substituted, expected, identity_fields=('vid', 'qid'))

        duplicate_manifest = [expected[0], dict(expected[0], note='does not create an ID')]
        with self.assertRaisesRegex(ValueError, 'duplicate manifest identity'):
            validate_exact_identity_membership(
                actual, duplicate_manifest, identity_fields=('vid', 'qid'))

    @staticmethod
    def _protocol_record(index, total=2):
        return {
            'eval_id': f'videorefer:q:test:{index}',
            'eval_index': index,
            'eval_total': total,
            'eval_protocol': 'videorefer_full_timeline_single_frame_region_prompt',
            'eval_model_path': '/checkpoint',
            'eval_model_sha256': 'a' * 64,
            'eval_model_reporting_class': 'UNVERIFIED_OR_RESTRICTED_TRAINING_ANCESTRY',
            'eval_model_reportable': False,
            'eval_model_restrictions': ['UNVERIFIED_TRAINING_ANCESTRY'],
            'eval_reportable': False,
            'eval_reporting_restrictions': [
                'SPATIAL_ORACLE_TEACHER_FORCED_LOCALIZATION',
                'UNVERIFIED_TRAINING_ANCESTRY',
            ],
            'eval_testset_sha256': 'b' * 64,
            'eval_media_sha256': 'c' * 64,
            'eval_evaluator_sha256': 'd' * 64,
            'eval_sample_frames': 16,
        }

    def test_protocolized_records_require_exact_indices_ids_and_metadata(self):
        metadata_fields = (
            'eval_protocol', 'eval_model_path', 'eval_model_sha256',
            'eval_testset_sha256', 'eval_media_sha256', 'eval_evaluator_sha256',
            'eval_sample_frames')
        expected_metadata = {'eval_testset_sha256': 'b' * 64}
        records = [self._protocol_record(1), self._protocol_record(0)]
        validate_protocolized_records(
            records,
            expected_count=2,
            metadata_fields=metadata_fields,
            expected_metadata=expected_metadata)

        bad_index = [self._protocol_record(0), self._protocol_record(2)]
        with self.assertRaisesRegex(ValueError, r'exactly cover 0\.\.1'):
            validate_protocolized_records(
                bad_index,
                expected_count=2,
                metadata_fields=metadata_fields,
                expected_metadata=expected_metadata)

        duplicate_id = [self._protocol_record(0), self._protocol_record(1)]
        duplicate_id[1]['eval_id'] = duplicate_id[0]['eval_id']
        with self.assertRaisesRegex(ValueError, 'eval_id must be unique'):
            validate_protocolized_records(
                duplicate_id,
                expected_count=2,
                metadata_fields=metadata_fields,
                expected_metadata=expected_metadata)

        missing_media = [self._protocol_record(0), self._protocol_record(1)]
        missing_media[1].pop('eval_media_sha256')
        with self.assertRaisesRegex(ValueError, 'eval_media_sha256'):
            validate_protocolized_records(
                missing_media,
                expected_count=2,
                metadata_fields=metadata_fields,
                expected_metadata=expected_metadata)

        with self.assertRaisesRegex(ValueError, 'independently supplied value'):
            validate_protocolized_records(
                records,
                expected_count=2,
                metadata_fields=metadata_fields,
                expected_metadata={'eval_testset_sha256': 'e' * 64})

    def test_segmentation_metrics_are_bounded(self):
        validate_segmentation_metric_record({'inter': 2, 'union': 4, 'iou': 0.5, 'hit': True})
        validate_segmentation_metric_record({'inter': 0, 'union': 0, 'iou': 1.0})
        with self.assertRaisesRegex(ValueError, 'intersection/union'):
            validate_segmentation_metric_record({'inter': 5, 'union': 4, 'iou': 1.0})
        with self.assertRaisesRegex(ValueError, r'\[0, 1\]'):
            validate_segmentation_metric_record({'inter': 1, 'union': 1, 'iou': 1.1})
        with self.assertRaisesRegex(ValueError, 'inconsistent with intersection/union'):
            validate_segmentation_metric_record({'inter': 2, 'union': 4, 'iou': 0.75})
        with self.assertRaisesRegex(ValueError, 'strictly positive union'):
            validate_segmentation_metric_record(
                {'inter': 0, 'union': 0, 'iou': 1.0}, require_nonempty_union=True)

    @staticmethod
    def _pixelqa_record():
        return {
            'eval_id': 'videorefer_bench_q:0',
            'eval_index': 0,
            'eval_total': 1,
            'eval_dataset': 'videorefer_bench_q',
            'eval_split': 'test',
            'eval_dataset_binding_sha256': 'e' * 64,
            'eval_mask_protocol_sha256': 'f' * 64,
            'eval_sampling_gt_protocol_sha256': '1' * 64,
            'eval_protocol': (
                'single_frame_spatial_oracle_teacher_forced_localization_full_timeline:point'),
            'eval_temporal_sampling': (
                'uniform_full_decoded_timeline_with_required_prompt_frame_v1'),
            'eval_prompt_type': 'point',
            'eval_seed': 0,
            'eval_model_path': '/checkpoint',
            'eval_model_sha256': 'a' * 64,
            'eval_model_reporting_class': 'UNVERIFIED_OR_RESTRICTED_TRAINING_ANCESTRY',
            'eval_model_reportable': False,
            'eval_model_restrictions': ['UNVERIFIED_TRAINING_ANCESTRY'],
            'eval_reportable': False,
            'eval_reporting_restrictions': [
                'SPATIAL_ORACLE_TEACHER_FORCED_LOCALIZATION',
                'UNVERIFIED_TRAINING_ANCESTRY',
            ],
            'eval_testset_sha256': 'b' * 64,
            'eval_media_sha256': 'c' * 64,
            'eval_evaluator_sha256': 'd' * 64,
            'eval_sample_frames': 16,
            'eval_sampled_frame_indices': [0, 3],
            'eval_prompt_frame_index': 3,
            'eval_frame_size': [4, 5],
            'masks': [['object-0'], ['object-1']],
            'options': ['A. first', 'B. second'],
            'ans': 'b',
            'response': 'B)',
            'qa_choice': 'b',
            'qa_correct': True,
            'localization_failed': False,
            'sample_failed': False,
            'prediction_mask_asset': 'pixelqa_masks/' + '0' * 64 + '.npz',
            'prediction_mask_encoding': 'npz_uint8_object_time_height_width_v1',
            'prediction_mask_sha256': '0' * 64,
            'prediction_mask_shape': [2, 2, 4, 5],
        }

    @staticmethod
    def _pixelqa_canonical():
        return {
            'eval_index': 0,
            'eval_id': 'videorefer_bench_q:0',
            'options': ['A. first', 'B. second'],
            'ans': 'b',
            'task': 'reasoning',
            'object_count': 2,
        }

    def test_pixelqa_record_recomputes_qa_and_checks_every_object(self):
        record = self._pixelqa_record()
        self.assertTrue(validate_pixelqa_prediction_record(record, self._pixelqa_canonical()))

        missing_media = dict(record)
        missing_media.pop('eval_media_sha256')
        with self.assertRaisesRegex(ValueError, 'eval_media_sha256'):
            validate_pixelqa_prediction_record(missing_media, self._pixelqa_canonical())

        forged_qa = dict(record, qa_correct=False)
        with self.assertRaisesRegex(ValueError, 'qa_correct=.*disagrees'):
            validate_pixelqa_prediction_record(forged_qa, self._pixelqa_canonical())

        # The independent object_count, not prediction-copied masks, controls
        # the required raw prediction object's dimension.
        dropped_object = dict(record, masks=[['forged-one-object']],
                              prediction_mask_shape=[1, 2, 4, 5])
        with self.assertRaisesRegex(ValueError, 'canonical object_count is 2'):
            validate_pixelqa_prediction_record(dropped_object, self._pixelqa_canonical())

        forged_annotation = dict(record, options=['A. forged'], ans='a', qa_correct=True)
        self.assertTrue(validate_pixelqa_prediction_record(
            forged_annotation, self._pixelqa_canonical()))

    def test_pixelqa_raw_mask_shape_and_full_timeline_frames_are_bound(self):
        record = self._pixelqa_record()
        record['eval_sampled_frame_indices'] = [3, 0]
        with self.assertRaisesRegex(ValueError, 'unique sorted non-negative'):
            validate_pixelqa_prediction_record(record, self._pixelqa_canonical())

        record = self._pixelqa_record()
        record['eval_prompt_frame_index'] = 2
        with self.assertRaisesRegex(ValueError, 'included in sampled'):
            validate_pixelqa_prediction_record(record, self._pixelqa_canonical())

        record = self._pixelqa_record()
        record['eval_frame_size'] = [5, 4]
        with self.assertRaisesRegex(ValueError, 'match prediction mask'):
            validate_pixelqa_prediction_record(record, self._pixelqa_canonical())

        record = self._pixelqa_record()
        record['volume_iou_values'] = [1.0, 1.0]
        with self.assertRaisesRegex(ValueError, 'self-reported localization metrics are not accepted'):
            validate_pixelqa_prediction_record(record, self._pixelqa_canonical())

        record = self._pixelqa_record()
        record.update(response='', qa_choice=None, qa_correct=False, sample_failed=False)
        with self.assertRaisesRegex(ValueError, 'sample_failed=.*disagrees'):
            validate_pixelqa_prediction_record(record, self._pixelqa_canonical())

    def test_canonical_scoring_manifest_is_pinned_and_owns_fields(self):
        records = [self._pixelqa_canonical()]
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', suffix='.json') as stream:
            json.dump(records, stream, ensure_ascii=False)
            stream.flush()
            with open(stream.name, 'rb') as raw:
                digest = hashlib.sha256(raw.read()).hexdigest()
            loaded, actual = load_canonical_scoring_manifest(
                stream.name,
                expected_count=1,
                expected_sha256=digest,
                require_object_count=True,
            )
            self.assertEqual(actual, digest)
            validate_prediction_ids_against_canonical(
                [{'eval_id': records[0]['eval_id'], 'eval_index': 0}], loaded)

            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                load_canonical_scoring_manifest(
                    stream.name,
                    expected_count=1,
                    expected_sha256='0' * 64,
                    require_object_count=True,
                )

    def test_canonical_membership_rejects_index_swap_and_partial(self):
        canonical = [
            dict(self._pixelqa_canonical(), eval_index=0, eval_id='sample:0'),
            dict(self._pixelqa_canonical(), eval_index=1, eval_id='sample:1'),
        ]
        with self.assertRaisesRegex(ValueError, 'does not match canonical'):
            validate_prediction_ids_against_canonical(
                [{'eval_id': 'sample:0', 'eval_index': 1},
                 {'eval_id': 'sample:1', 'eval_index': 0}], canonical)
        with self.assertRaisesRegex(ValueError, 'missing canonical eval_ids'):
            validate_prediction_ids_against_canonical(
                [{'eval_id': 'sample:0', 'eval_index': 0}], canonical)


if __name__ == '__main__':
    unittest.main()
