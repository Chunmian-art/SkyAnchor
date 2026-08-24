# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping

import nncore
from tabulate import tabulate

from skyanchor.eval.dronevideo_protocol import (effective_model_provenance,
                                                fingerprint_path)
from skyanchor.eval.validation import (canonical_scoring_map,
                                       load_canonical_scoring_manifest,
                                       parse_choice_label, safe_divide,
                                       validate_exact_identity_membership,
                                       validate_prediction_ids_against_canonical,
                                       validate_protocolized_records,
                                       validate_unique_records)


OUTPUT_RE = re.compile(r'^output(?:_\d+)?\.(?:json|jsonl)$')
PROTOCOL_FIELDS = (
    'eval_protocol',
    'eval_model_path',
    'eval_model_sha256',
    'eval_model_reporting_class',
    'eval_model_reportable',
    'eval_model_restrictions',
    'eval_reportable',
    'eval_reporting_restrictions',
    'eval_testset_sha256',
    'eval_media_sha256',
    'eval_evaluator_sha256',
    'eval_sample_frames',
)


def check_ans(options, ans, response):
    if not isinstance(response, str) or not response.strip():
        nncore.log(f'ERROR: empty response: {response!r}')
        return

    a = str(ans).lower()
    b = parse_choice_label(response, len(options))
    if b is None:
        nncore.log(f'ERROR: response does not begin with an unambiguous choice label: {response!r}')
        return
    return a == b


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pred_path')
    parser.add_argument(
        '--expected-count',
        type=int,
        required=True,
        help='Exact number of unique samples in the evaluated split (required to reject partial shards).')
    parser.add_argument(
        '--expected-testset-sha256',
        help='Optional publisher-provided pin for the bytes read from --testset-json.')
    parser.add_argument(
        '--testset-json',
        help='Canonical annotation JSON to open and content-hash (required for protocolized output).')
    parser.add_argument(
        '--model-path',
        help='Local checkpoint directory whose effective builder load graph is fingerprinted.')
    parser.add_argument(
        '--expected-model-sha256',
        help='Optional pin for the effective aggregate model SHA256 (wrapper/base/SAM2/ancestry).')
    parser.add_argument(
        '--canonical-records-json',
        help='Independent JSON list owning eval_index/eval_id/options/ans/task for scoring.')
    parser.add_argument(
        '--canonical-records-sha256',
        help='Required independent SHA256 pin for --canonical-records-json.')
    parser.add_argument(
        '--id-fields',
        nargs='+',
        default=None,
        help='Fields forming a stable legacy sample ID (required for non-protocolized output).')
    legacy_group = parser.add_mutually_exclusive_group()
    legacy_group.add_argument(
        '--expected-ids-json',
        help='Independent JSON list containing the exact canonical legacy sample identities.')
    legacy_group.add_argument(
        '--allow-unverified-legacy',
        action='store_true',
        help='Debug only: aggregate exact-count legacy output without an independent ID manifest. '
             'The result is labelled partial/unverified.')
    parser.add_argument(
        '--expected-ids-sha256',
        help='Optional independently obtained SHA256 of --expected-ids-json.')
    parser.add_argument('--out_name', default='metrics.log')
    args = parser.parse_args()
    if args.expected_count <= 0:
        parser.error('--expected-count must be positive')
    for name in ('expected_testset_sha256', 'expected_model_sha256',
                 'canonical_records_sha256'):
        value = getattr(args, name)
        if value:
            value = value.lower()
            if len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
                parser.error(f'--{name.replace("_", "-")} must be exactly 64 hexadecimal characters')
            setattr(args, name, value)
    if bool(args.canonical_records_json) != bool(args.canonical_records_sha256):
        parser.error('--canonical-records-json and --canonical-records-sha256 must be supplied together')
    if args.expected_ids_sha256:
        value = args.expected_ids_sha256.lower()
        if len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            parser.error('--expected-ids-sha256 must be exactly 64 hexadecimal characters')
        if not args.expected_ids_json:
            parser.error('--expected-ids-sha256 requires --expected-ids-json')
        args.expected_ids_sha256 = value
    return args


def find_prediction_files(pred_path):
    paths = nncore.ls(pred_path, ext=['json', 'jsonl'], join_path=True)
    return sorted(path for path in paths if OUTPUT_RE.fullmatch(os.path.basename(path)))


def load_predictions(pred_paths):
    records = []
    for path in pred_paths:
        shard = nncore.load(path)
        if not isinstance(shard, list):
            raise ValueError(f'prediction shard must contain a list: {path}')
        records.extend(shard)
    return records


def load_expected_id_manifest(path, expected_count, expected_sha256=None):
    with open(path, 'rb') as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f'expected ID manifest SHA256 mismatch: expected {expected_sha256}, found {digest}')
    try:
        records = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'expected ID manifest is not valid UTF-8 JSON: {path}') from exc
    if not isinstance(records, list):
        raise ValueError('expected ID manifest must be a JSON list of identity objects')
    if len(records) != expected_count:
        raise ValueError(
            f'expected ID manifest count mismatch: --expected-count={expected_count}, '
            f'manifest={len(records)}')
    return records, digest


if __name__ == '__main__':
    args = parse_args()

    assert nncore.is_dir(args.pred_path)

    log_file = nncore.join(args.pred_path, args.out_name)
    nncore.set_default_logger(logger='eval', fmt=None, log_file=log_file)

    pred_paths = find_prediction_files(args.pred_path)
    if not pred_paths:
        raise FileNotFoundError(f'no output.json/output_<rank>.json prediction shards found in {args.pred_path}')
    nncore.log(f'Total number of files: {len(pred_paths)}')

    samples = load_predictions(pred_paths)
    protocolized = any(
        isinstance(sample, Mapping) and 'eval_protocol' in sample for sample in samples)
    manifest_sha256 = None
    canonical_by_id = None
    testset_fingerprint = None
    model_fingerprint = None
    if protocolized:
        if args.id_fields or args.expected_ids_json or args.allow_unverified_legacy:
            raise ValueError(
                '--id-fields, --expected-ids-json, and --allow-unverified-legacy are '
                'legacy-only options and must not be used with protocolized output')
        required = {
            '--testset-json': args.testset_json,
            '--model-path': args.model_path,
            '--canonical-records-json': args.canonical_records_json,
            '--canonical-records-sha256': args.canonical_records_sha256,
        }
        missing_required = [name for name, value in required.items() if not value]
        if missing_required:
            raise ValueError(
                'protocolized predictions require independent evaluator inputs: '
                + ', '.join(missing_required))
        testset_fingerprint = fingerprint_path(args.testset_json)
        if testset_fingerprint['kind'] != 'file':
            raise ValueError('--testset-json must name a regular file')
        model_fingerprint = effective_model_provenance(args.model_path)
        if (args.expected_testset_sha256
                and testset_fingerprint['sha256'] != args.expected_testset_sha256):
            raise ValueError(
                'testset file SHA256 mismatch: '
                f"expected {args.expected_testset_sha256}, found {testset_fingerprint['sha256']}")
        if (args.expected_model_sha256
                and model_fingerprint['sha256'] != args.expected_model_sha256):
            raise ValueError(
                'model path SHA256 mismatch: '
                f"expected {args.expected_model_sha256}, found {model_fingerprint['sha256']}")
        canonical_records, manifest_sha256 = load_canonical_scoring_manifest(
            args.canonical_records_json,
            expected_count=args.expected_count,
            expected_sha256=args.canonical_records_sha256,
        )
        canonical_by_id = canonical_scoring_map(canonical_records)
        samples = validate_protocolized_records(
            samples,
            expected_count=args.expected_count,
            metadata_fields=PROTOCOL_FIELDS,
            expected_metadata={
                'eval_testset_sha256': testset_fingerprint['sha256'],
                'eval_model_sha256': model_fingerprint['sha256'],
                'eval_model_reporting_class': model_fingerprint['reporting_class'],
                'eval_model_reportable': model_fingerprint['reportable'],
                'eval_model_restrictions': model_fingerprint['restrictions'],
            },
        )
        validate_prediction_ids_against_canonical(samples, canonical_records)
        integrity_status = (
            'CALLER_PINNED_SCORING_MANIFEST_COMPLETE_NOT_SEMANTICALLY_'
            'CROSSCHECKED_NOT_OFFICIAL_NOT_REPORTABLE'
        )
    else:
        if (args.testset_json or args.model_path or args.expected_testset_sha256
                or args.expected_model_sha256 or args.canonical_records_json):
            raise ValueError(
                '--testset-json/--model-path/canonical scoring options are for protocolized '
                'output; legacy output uses --expected-ids-json for identity verification')
        if not args.id_fields:
            raise ValueError(
                'legacy predictions require explicit --id-fields; arbitrary extra record '
                'fields are not accepted as sample identity')
        samples = validate_unique_records(
            samples, expected_count=args.expected_count, identity_fields=args.id_fields)
        if args.expected_ids_json:
            expected_ids, manifest_sha256 = load_expected_id_manifest(
                args.expected_ids_json, args.expected_count, args.expected_ids_sha256)
            validate_exact_identity_membership(
                samples, expected_ids, identity_fields=args.id_fields)
            integrity_status = 'LEGACY_ID_BOUND_SELF_REPORTED_SCORING_UNVERIFIED_NOT_COMPLETE'
        elif args.allow_unverified_legacy:
            integrity_status = 'UNVERIFIED_LEGACY_PARTIAL_NOT_COMPLETE'
        else:
            raise ValueError(
                'legacy predictions require an independent --expected-ids-json; for debug '
                'only, explicitly pass --allow-unverified-legacy')

    nncore.log(f'Evaluation integrity status: {integrity_status}')
    if protocolized:
        nncore.log(f'Canonical testset: {testset_fingerprint["path"]}')
        nncore.log(f'Canonical testset SHA256 (read by evaluator): {testset_fingerprint["sha256"]}')
        nncore.log(f'Model path: {model_fingerprint["path"]}')
        nncore.log(f'Model SHA256 (fingerprinted by evaluator): {model_fingerprint["sha256"]}')
        nncore.log(f'Model training reporting class: {model_fingerprint["reporting_class"]}')
        nncore.log(f'Model ancestry reportable: {model_fingerprint["reportable"]}')
        nncore.log(f'Model ancestry restrictions: {model_fingerprint["restrictions"]}')
        nncore.log(f'Canonical scoring manifest: {os.path.realpath(args.canonical_records_json)}')
        nncore.log(f'Canonical scoring manifest SHA256: {manifest_sha256}')
    elif manifest_sha256 is not None:
        nncore.log(f'Expected ID manifest: {os.path.realpath(args.expected_ids_json)}')
        nncore.log(f'Expected ID manifest SHA256: {manifest_sha256}')
    if integrity_status.startswith('CALLER_PINNED_SCORING_MANIFEST_COMPLETE_'):
        nncore.log(
            'WARNING: the evaluator opens and hashes the supplied testset/checkpoint and '
            'scores only from the pinned manifest, but the generic schema cannot prove that '
            'the caller-supplied scoring fields were derived from that testset. This result '
            'is auditable but not official or reportable without an external publisher trust root.')
    if integrity_status in {
            'LEGACY_ID_BOUND_SELF_REPORTED_SCORING_UNVERIFIED_NOT_COMPLETE',
            'UNVERIFIED_LEGACY_PARTIAL_NOT_COMPLETE'}:
        nncore.log(
            'WARNING: UNVERIFIED LEGACY DEBUG RESULT. Exact canonical identity membership '
            'may be checked, but scoring fields are still prediction-embedded. This output '
            'is unverified and must not be reported as a complete benchmark result.')

    tab_ans = dict()
    tab_ans_all = [0, 0, 0]

    for sample in samples:
        scoring_record = canonical_by_id[sample['eval_id']] if canonical_by_id else sample
        task = scoring_record.get('task', 'unknown')
        if isinstance(task, str):
            task = [task]
        if not isinstance(task, list) or not task:
            raise ValueError(f'invalid task label: {task!r}')
        task = list(dict.fromkeys(task))

        for t in task:
            if t not in tab_ans:
                tab_ans[t] = [0, 0, 0]
            tab_ans[t][0] += 1
        tab_ans_all[0] += 1

        correct = check_ans(
            scoring_record['options'], scoring_record['ans'], sample.get('response'))
        if correct:
            for t in task:
                tab_ans[t][2] += 1
            tab_ans_all[2] += 1
        elif correct is None:
            for t in task:
                tab_ans[t][1] += 1
            tab_ans_all[1] += 1

    tasks = sorted(list(tab_ans.keys()))

    tab = tabulate(
        [[task, tab_ans[task][0], tab_ans[task][1], f'{safe_divide(tab_ans[task][2], tab_ans[task][0]) * 100:.2f}']
         for task in tasks if task in tab_ans] +
        [['all', tab_ans_all[0], tab_ans_all[1], f'{safe_divide(tab_ans_all[2], tab_ans_all[0]) * 100:.2f}']],
        headers=['Task', '#Samples', 'Failed', 'Acc'],
        tablefmt='pretty',
        stralign='left')
    nncore.log(f'\n{tab}')
