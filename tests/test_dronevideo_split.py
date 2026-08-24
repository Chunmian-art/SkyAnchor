import json

import pytest

from skyanchor.dronevideo_split import (
    build_split_audit_record,
    DroneVideoSplitError,
    normalize_video_id,
    read_video_manifest,
    resolve_dronevideo_split,
    select_training_annotations,
    select_training_assets,
    write_split_audit_record,
)


def _write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_video_ids_are_normalized_across_paths_and_extensions():
    assert normalize_video_id(" /dataset/Videos/Example.MP4 ") == "example"
    assert normalize_video_id(r"masks\Example.PKL") == "example"
    assert normalize_video_id("annotations/Example.MP4.JSON") == "example"


def test_json_evaluation_manifest_extracts_unique_video_ids(tmp_path):
    manifest = tmp_path / "testset.json"
    manifest.write_text(json.dumps([
        {"vid": "Alpha", "samples": [{"qid": "not-a-video-id"}]},
        {"video_path": "videos/BETA.mp4"},
        {"vid": "alpha"},
    ]), encoding="utf-8")

    assert read_video_manifest(manifest) == frozenset({"alpha", "beta"})


def test_split_requires_an_explicit_train_allowlist(tmp_path):
    _write(tmp_path / "test_videos.txt", "held-out\n")

    with pytest.raises(DroneVideoSplitError, match="explicit train video allowlist"):
        resolve_dronevideo_split(tmp_path, environ={})


def test_normalized_train_test_overlap_fails_closed(tmp_path):
    _write(tmp_path / "train.txt", "folder/Leaked-Video.mp4\ntrain-only\n")
    _write(tmp_path / "test.txt", "LEAKED-VIDEO.json\n")

    with pytest.raises(DroneVideoSplitError, match="split leakage"):
        resolve_dronevideo_split(tmp_path, environ={
            "DRONEVIDEO_TRAIN_MANIFEST": "train.txt",
            "DRONEVIDEO_TEST_MANIFEST": "test.txt",
        })


def test_validated_split_writes_content_bound_audit_record(tmp_path):
    train = _write(tmp_path / "train.txt", "train-a\ntrain-b\n")
    test = _write(tmp_path / "test.txt", "held-out\n")
    split = resolve_dronevideo_split(tmp_path, environ={
        "DRONEVIDEO_TRAIN_MANIFEST": str(train),
        "DRONEVIDEO_TEST_MANIFEST": str(test),
    })

    record = build_split_audit_record(split, oracle_positive_frames=False)
    assert record["normalized_overlap_count"] == 0
    assert record["train_manifest"]["normalized_id_count"] == 2
    assert record["excluded_normalized_id_count"] == 1
    assert record["training_protocol"] == {
        "dronevideo_oracle_positive_frames": False,
        "temporal_sampling": "complete_decoded_video_timeline",
        "level1_policy": "exclude_untimestamped_box_prompts",
        "reporting_class": "STANDARD_FULL_TIMELINE",
    }
    assert len(record["train_manifest"]["sha256"]) == 64

    output = tmp_path / "run" / "dronevideo_split_audit.json"
    assert write_split_audit_record(
        output, split, oracle_positive_frames=False) == record
    assert json.loads(output.read_text(encoding="utf-8")) == record

    train.write_text("changed-train\n", encoding="utf-8")
    with pytest.raises(DroneVideoSplitError, match="changed between split validation and audit"):
        build_split_audit_record(split, oracle_positive_frames=False)
    changed_split = resolve_dronevideo_split(tmp_path, environ={
        "DRONEVIDEO_TRAIN_MANIFEST": str(train),
        "DRONEVIDEO_TEST_MANIFEST": str(test),
    })
    assert (build_split_audit_record(
        changed_split, oracle_positive_frames=False)["train_manifest"]["sha256"]
            != record["train_manifest"]["sha256"])


def test_split_audit_is_immutable_and_resume_requires_matching_history(tmp_path):
    train = _write(tmp_path / "train.txt", "train-a\n")
    test = _write(tmp_path / "test.txt", "held-out\n")
    split = resolve_dronevideo_split(tmp_path, environ={
        "DRONEVIDEO_TRAIN_MANIFEST": str(train),
        "DRONEVIDEO_TEST_MANIFEST": str(test),
    })
    run_root = tmp_path / "run"
    audit_path = run_root / "dronevideo_split_audit.json"
    write_split_audit_record(
        audit_path, split, oracle_positive_frames=False)

    checkpoint = run_root / "checkpoint-10"
    checkpoint.mkdir()
    resumed_output = tmp_path / "continued" / "dronevideo_split_audit.json"
    resumed = write_split_audit_record(
        resumed_output, split, oracle_positive_frames=False,
        resume_from_checkpoint=checkpoint)
    assert resumed["resumed_from"]["checkpoint"] == str(checkpoint.resolve())
    assert len(resumed["resumed_from"]["audit_sha256"]) == 64

    unknown_checkpoint = tmp_path / "unknown" / "checkpoint-1"
    unknown_checkpoint.mkdir(parents=True)
    with pytest.raises(DroneVideoSplitError, match="without a prior split audit"):
        write_split_audit_record(
            tmp_path / "unknown-output" / "dronevideo_split_audit.json",
            split,
            oracle_positive_frames=False,
            resume_from_checkpoint=unknown_checkpoint)

    other_train = _write(tmp_path / "other-train.txt", "other\n")
    other_split = resolve_dronevideo_split(tmp_path, environ={
        "DRONEVIDEO_TRAIN_MANIFEST": str(other_train),
        "DRONEVIDEO_TEST_MANIFEST": str(test),
    })
    with pytest.raises(DroneVideoSplitError, match="different manifests"):
        write_split_audit_record(
            audit_path, other_split, oracle_positive_frames=False)
    with pytest.raises(DroneVideoSplitError, match="different or unverifiable"):
        write_split_audit_record(
            tmp_path / "bad-resume" / "dronevideo_split_audit.json",
            other_split,
            oracle_positive_frames=False,
            resume_from_checkpoint=checkpoint)


def test_oracle_mode_is_part_of_immutable_and_resume_audit_identity(tmp_path):
    train = _write(tmp_path / "train.txt", "train-a\n")
    test = _write(tmp_path / "test.txt", "held-out\n")
    split = resolve_dronevideo_split(tmp_path, environ={
        "DRONEVIDEO_TRAIN_MANIFEST": str(train),
        "DRONEVIDEO_TEST_MANIFEST": str(test),
    })
    run_root = tmp_path / "run"
    audit_path = run_root / "dronevideo_split_audit.json"
    standard = write_split_audit_record(
        audit_path, split, oracle_positive_frames=False)
    assert standard["training_protocol"]["reporting_class"] == \
        "STANDARD_FULL_TIMELINE"

    with pytest.raises(DroneVideoSplitError, match="different manifests"):
        write_split_audit_record(
            audit_path, split, oracle_positive_frames=True)

    checkpoint = run_root / "checkpoint-10"
    checkpoint.mkdir()
    with pytest.raises(DroneVideoSplitError, match="different or unverifiable"):
        write_split_audit_record(
            tmp_path / "oracle-resume" / "dronevideo_split_audit.json",
            split,
            oracle_positive_frames=True,
            resume_from_checkpoint=checkpoint)

    oracle = build_split_audit_record(split, oracle_positive_frames=True)
    assert oracle["training_protocol"] == {
        "dronevideo_oracle_positive_frames": True,
        "temporal_sampling": "gt_positive_timestamp_candidate_pool",
        "level1_policy": "include_untimestamped_boxes_via_gt_positive_frames",
        "reporting_class": "ORACLE_TEMPORAL_ABLATION_NOT_STANDARD",
    }


def test_split_requires_a_test_or_exclusion_manifest(tmp_path):
    _write(tmp_path / "train_videos.txt", "train-only\n")

    with pytest.raises(DroneVideoSplitError, match="test/exclusion manifest"):
        resolve_dronevideo_split(tmp_path, environ={})


def test_only_allowlisted_annotation_files_are_selected(tmp_path):
    vlm_root = tmp_path / "vlm_label"
    allowed = _write(vlm_root / "split_0" / "allowed.json", "[]")
    _write(vlm_root / "split_0" / "held-out.json", "[]")

    assert select_training_annotations(vlm_root, {"ALLOWED.mp4"}) == [allowed]


def test_missing_allowlisted_annotation_is_an_error(tmp_path):
    vlm_root = tmp_path / "vlm_label"
    vlm_root.mkdir()

    with pytest.raises(DroneVideoSplitError, match="have no JSON annotation"):
        select_training_annotations(vlm_root, {"missing"})


def test_asset_index_preserves_case_sensitive_publisher_filename(tmp_path):
    root = tmp_path / "videos"
    actual = _write(root / "MixedCase.MP4", "video")
    selected = select_training_assets(root, {"mixedcase"}, ".mp4")
    assert selected == {"mixedcase": actual}


def test_asset_index_rejects_case_only_duplicates(tmp_path):
    root = tmp_path / "videos"
    _write(root / "Clip.mp4", "one")
    _write(root / "clip.MP4", "two")
    with pytest.raises(DroneVideoSplitError, match="ambiguous"):
        select_training_assets(root, {"clip"}, ".mp4")
