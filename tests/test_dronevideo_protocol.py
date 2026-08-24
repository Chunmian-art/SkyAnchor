import pytest

from skyanchor.eval.dronevideo_protocol import (
    LEVEL1_RAW_KIND,
    LEVEL2_RAW_KIND,
    ProtocolError,
    aggregate_raw_video_payloads,
    atomic_write_json,
    build_protocol,
    expected_ids_by_video,
    find_completed_raw_videos,
    fingerprint_path,
    fingerprint_paths,
    initialize_protocol_dir,
    make_raw_video_payload,
    prediction_asset_relpath,
    resolve_prediction_asset,
    rows_with_failures_as_zero,
    save_binary_prediction_asset,
    load_binary_prediction_asset,
    validate_safe_video_name,
)


METRICS = {"iou": (0.0, 1.0), "f": (0.0, 1.0)}


def _samples():
    return [
        {
            "video_name": "video-a",
            "items": [{"obj_id": "2"}, {"obj_id": "1"}],
        },
        {
            "video_name": "video-b",
            "items": [{"obj_id": "9"}],
        },
    ]


def _protocol(tmp_path, expected, *, model_text="model", partial_reasons=()):
    model = tmp_path / "model.bin"
    testset = tmp_path / "testset.json"
    evaluator = tmp_path / "evaluator.py"
    model.write_text(model_text)
    testset.write_text("[]")
    evaluator.write_text("# evaluator")
    return build_protocol(
        task="unit-test",
        model_fingerprint=fingerprint_path(str(model)),
        testset_fingerprint=fingerprint_path(str(testset)),
        evaluator_fingerprint=fingerprint_path(str(evaluator)),
        config={"sample_frames": 8},
        expected=expected,
        partial_reasons=partial_reasons,
    )


def test_expected_manifest_rejects_duplicate_ids():
    samples = [{"video_name": "v", "items": [{"obj_id": "1"}, {"obj_id": 1}]}]
    with pytest.raises(ProtocolError, match="Duplicate expected sample ID"):
        expected_ids_by_video(samples)


@pytest.mark.parametrize("video", ["../escape", "/absolute", "nested/name", "protocol", "summary"])
def test_video_cache_names_reject_traversal_and_reserved_files(video):
    with pytest.raises(ProtocolError, match="video ID"):
        validate_safe_video_name(video)


def test_protocol_fingerprint_changes_with_model_content(tmp_path):
    expected = expected_ids_by_video(_samples())
    first = _protocol(tmp_path, expected, model_text="checkpoint-one")
    second = _protocol(tmp_path, expected, model_text="checkpoint-two")
    assert first["protocol_fingerprint"] != second["protocol_fingerprint"]
    assert first["protocol"]["model"]["sha256"] != second["protocol"]["model"]["sha256"]


def test_source_asset_manifest_changes_on_replacement_and_tracks_missing(tmp_path):
    video = tmp_path / "video.mp4"
    pkl = tmp_path / "masks.pkl"
    missing = tmp_path / "missing.mp4"
    video.write_bytes(b"first-video")
    pkl.write_bytes(b"masks")
    first = fingerprint_paths([str(video), str(pkl), str(missing)], allow_missing=True)

    video.write_bytes(b"replacement-video")
    second = fingerprint_paths([str(video), str(pkl), str(missing)], allow_missing=True)

    assert first["sha256"] != second["sha256"]
    assert first["missing_count"] == 1
    assert first["asset_count"] == 3


def test_fingerprint_rejects_symlinked_directories_but_binds_symlinked_files(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    external_dir = tmp_path / "external-dir"
    external_dir.mkdir()
    (external_dir / "weights.bin").write_bytes(b"weights")
    (root / "linked-dir").symlink_to(external_dir, target_is_directory=True)
    with pytest.raises(ProtocolError, match="Directory symlinks are unsupported"):
        fingerprint_path(str(root))

    (root / "linked-dir").unlink()
    external_file = tmp_path / "external.bin"
    external_file.write_bytes(b"first")
    (root / "linked-file.bin").symlink_to(external_file)
    first = fingerprint_path(str(root))
    external_file.write_bytes(b"second")
    second = fingerprint_path(str(root))
    assert first["sha256"] != second["sha256"]


@pytest.mark.parametrize(
    ("record_kind", "success", "derived_field"),
    [
        (
            LEVEL1_RAW_KIND,
            {"video": "v", "obj_id": "1", "pred_answer": "red car"},
            "attribute_bleu4",
        ),
        (
            LEVEL2_RAW_KIND,
            {
                "video": "v",
                "obj_id": "1",
                "sampled_frame_indices": [0, 4],
                "prediction_asset": prediction_asset_relpath("v", "1"),
                "prediction_sha256": "0" * 64,
                "prediction_shape": [2, 8, 8],
            },
            "iou",
        ),
    ],
)
def test_raw_cache_rejects_injected_derived_metrics(record_kind, success, derived_field):
    tampered = dict(success, **{derived_field: 1.0})
    with pytest.raises(ProtocolError, match="raw prediction fields"):
        make_raw_video_payload(
            protocol_fingerprint="fp",
            video="v",
            expected_ids=["1"],
            results=[tampered],
            record_kind=record_kind,
        )


def test_posthoc_metric_edit_invalidates_raw_cache_instead_of_raising_score(tmp_path):
    expected = {"v": ["1"]}
    protocol = _protocol(tmp_path, expected)
    result_dir = tmp_path / "results"
    initialize_protocol_dir(str(result_dir), protocol)
    payload = make_raw_video_payload(
        protocol_fingerprint=protocol["protocol_fingerprint"],
        video="v",
        expected_ids=["1"],
        results=[{"video": "v", "obj_id": "1", "pred_answer": "raw output"}],
        record_kind=LEVEL1_RAW_KIND,
    )
    payload["results"][0]["attribute_bleu4"] = 1.0
    atomic_write_json(str(result_dir / "v.json"), payload)

    records, failures = aggregate_raw_video_payloads(
        str(result_dir),
        expected=expected,
        protocol_fingerprint=protocol["protocol_fingerprint"],
        record_kind=LEVEL1_RAW_KIND,
    )
    assert records == []
    assert len(failures) == 1
    rows = rows_with_failures_as_zero(records, failures, {"attribute_bleu4": (0.0, 1.0)})
    assert rows[0]["attribute_bleu4"] == 0.0


@pytest.mark.parametrize(
    "asset_ref",
    ["../escape.npy", "/absolute.npy", "raw_predictions/../escape.npy", "nested/file.npy"],
)
def test_prediction_asset_reference_rejects_traversal_and_noncanonical_paths(tmp_path, asset_ref):
    with pytest.raises(ProtocolError, match="prediction_asset must be exactly"):
        resolve_prediction_asset(
            str(tmp_path), asset_ref, video="v", obj_id="../../publisher-id"
        )


def test_prediction_asset_path_hashes_untrusted_object_id():
    path = prediction_asset_relpath("video", "../../escape")
    assert path.startswith("raw_predictions/")
    assert path.endswith(".npy")
    assert ".." not in path


def test_binary_prediction_asset_requires_canonical_time_and_spatial_shape(tmp_path):
    np = pytest.importorskip("numpy")
    record = save_binary_prediction_asset(
        str(tmp_path),
        video="v",
        obj_id="1",
        sampled_frame_indices=[0, 3],
        masks=np.zeros((2, 8, 9), dtype=np.uint8),
    )
    loaded = load_binary_prediction_asset(
        str(tmp_path),
        record,
        expected_frame_indices=[0, 3],
        expected_spatial_shape=(8, 9),
    )
    assert loaded.shape == (2, 8, 9)

    with pytest.raises(ProtocolError, match="canonical full-timeline sample"):
        load_binary_prediction_asset(
            str(tmp_path),
            record,
            expected_frame_indices=[0, 4],
            expected_spatial_shape=(8, 9),
        )
    with pytest.raises(ProtocolError, match="canonical decoded video shape"):
        load_binary_prediction_asset(
            str(tmp_path),
            record,
            expected_frame_indices=[0, 3],
            expected_spatial_shape=(1, 1),
        )


@pytest.mark.parametrize("bad", [2, 256, -255])
def test_binary_prediction_asset_rejects_nonbinary_integer_values(tmp_path, bad):
    np = pytest.importorskip("numpy")
    masks = np.zeros((1, 2, 2), dtype=np.int64)
    masks[0, 0, 0] = bad
    with pytest.raises(ProtocolError, match="only 0/1"):
        save_binary_prediction_asset(
            str(tmp_path),
            video="v",
            obj_id="1",
            sampled_frame_indices=[0],
            masks=masks,
        )


def test_subset_is_recorded_as_partial_in_protocol(tmp_path):
    protocol = _protocol(tmp_path, expected_ids_by_video(_samples()), partial_reasons=["max_videos=1"])
    assert protocol["protocol"]["partial"] is True
    assert protocol["protocol"]["partial_reasons"] == ["max_videos=1"]


def test_legacy_cache_directory_is_rejected_by_default(tmp_path):
    expected = expected_ids_by_video(_samples())
    protocol = _protocol(tmp_path, expected)
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    (result_dir / "video-a.json").write_text("[]")

    with pytest.raises(ProtocolError, match="Legacy/unidentified caches"):
        initialize_protocol_dir(str(result_dir), protocol)


def test_cache_requires_matching_fingerprint_and_exact_unique_ids(tmp_path):
    expected = expected_ids_by_video(_samples())
    protocol = _protocol(tmp_path, expected)
    result_dir = tmp_path / "results"
    initialize_protocol_dir(str(result_dir), protocol)

    payload = make_raw_video_payload(
        protocol_fingerprint=protocol["protocol_fingerprint"],
        video="video-a",
        expected_ids=expected["video-a"],
        results=[
            {"video": "video-a", "obj_id": "1", "pred_answer": "one"},
            {"video": "video-a", "obj_id": "2", "pred_answer": "two"},
        ],
        record_kind=LEVEL1_RAW_KIND,
    )
    atomic_write_json(str(result_dir / "video-a.json"), payload)

    completed, invalid = find_completed_raw_videos(
        str(result_dir),
        expected=expected,
        protocol_fingerprint=protocol["protocol_fingerprint"],
        record_kind=LEVEL1_RAW_KIND,
    )
    assert completed == {"video-a"}
    assert invalid == {}

    payload["protocol_fingerprint"] = "wrong-checkpoint"
    atomic_write_json(str(result_dir / "video-a.json"), payload)
    completed, invalid = find_completed_raw_videos(
        str(result_dir),
        expected=expected,
        protocol_fingerprint=protocol["protocol_fingerprint"],
        record_kind=LEVEL1_RAW_KIND,
    )
    assert completed == set()
    assert "video-a" in invalid


def test_raw_result_builder_rejects_duplicate_or_missing_rows():
    duplicate = [
        {"video": "v", "obj_id": "1", "pred_answer": "one"},
        {"video": "v", "obj_id": "1", "pred_answer": "duplicate"},
    ]
    with pytest.raises(ProtocolError, match="duplicate obj_id"):
        make_raw_video_payload(
            protocol_fingerprint="fp",
            video="v",
            expected_ids=["1", "2"],
            results=duplicate,
            record_kind=LEVEL1_RAW_KIND,
        )

    with pytest.raises(ProtocolError, match="expected 2 rows, found 1"):
        make_raw_video_payload(
            protocol_fingerprint="fp",
            video="v",
            expected_ids=["1", "2"],
            results=[{"video": "v", "obj_id": "1", "pred_answer": "one"}],
            record_kind=LEVEL1_RAW_KIND,
        )


def test_aggregation_keeps_fixed_denominator_and_zeros_failures(tmp_path):
    expected = expected_ids_by_video(_samples())
    protocol = _protocol(tmp_path, expected)
    result_dir = tmp_path / "results"
    initialize_protocol_dir(str(result_dir), protocol)
    payload = make_raw_video_payload(
        protocol_fingerprint=protocol["protocol_fingerprint"],
        video="video-a",
        expected_ids=expected["video-a"],
        results=[
            {"video": "video-a", "obj_id": "1", "pred_answer": "raw output"},
            {"video": "video-a", "obj_id": "2", "error": "inference failed"},
        ],
        record_kind=LEVEL1_RAW_KIND,
    )
    atomic_write_json(str(result_dir / "video-a.json"), payload)

    records, failures = aggregate_raw_video_payloads(
        str(result_dir),
        expected=expected,
        protocol_fingerprint=protocol["protocol_fingerprint"],
        record_kind=LEVEL1_RAW_KIND,
    )
    # Simulate freshly recomputed derived values for the one successful raw row.
    derived = [dict(record, iou=1.0, f=1.0) if "error" not in record else record
               for record in records]
    rows = rows_with_failures_as_zero(derived, failures, METRICS)

    # video-a contributes both its success and explicit error; missing video-b
    # contributes a synthetic zero. No row can disappear from the denominator.
    assert len(rows) == 3
    assert sum(row["iou"] for row in rows) / len(rows) == pytest.approx(1 / 3)
    assert sum("error" in row for row in rows) == 2

    completed, invalid = find_completed_raw_videos(
        str(result_dir),
        expected=expected,
        protocol_fingerprint=protocol["protocol_fingerprint"],
        record_kind=LEVEL1_RAW_KIND,
    )
    assert completed == set()
    assert "video-a" in invalid  # explicit inference failures are retried on resume


def test_manifest_conflict_cannot_relabel_old_results(tmp_path):
    expected = expected_ids_by_video(_samples())
    first = _protocol(tmp_path, expected, model_text="old")
    result_dir = tmp_path / "results"
    initialize_protocol_dir(str(result_dir), first)
    second = _protocol(tmp_path, expected, model_text="new")

    with pytest.raises(ProtocolError, match="another checkpoint/testset/config"):
        initialize_protocol_dir(str(result_dir), second)
