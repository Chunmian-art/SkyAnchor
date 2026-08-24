import json
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file

from skyanchor.checkpoint_contract import (
    CheckpointContractError, build_local_runtime_source_inventory,
    canonical_sha256, inspect_parameter_contract, remap_state_dict_keys,
    strip_peft_base_prefix,
    validate_component_against_state, validate_expected_components,
    validate_parameter_contract)
from skyanchor.training_protocol import (
    TrainingProtocolError, build_load_recipe, build_model_ancestry,
    verify_load_recipe_sources)


def _save(path, **tensors):
    save_file(tensors, path)


def _reseal(contract):
    for component in contract["components"].values():
        component["tensors_sha256"] = canonical_sha256(component["tensors"])
        component["tensor_count"] = len(component["tensors"])
    payload = {key: value for key, value in contract.items()
               if key != "contract_sha256"}
    contract["contract_sha256"] = canonical_sha256(payload)


@pytest.mark.parametrize("mutation", ["missing", "extra", "shape", "dtype"])
def test_artifact_contract_must_equal_independent_live_state(tmp_path, mutation):
    _save(tmp_path / "adapter_model.safetensors", weight=torch.ones(2, 3))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    expected = {"weight": torch.ones(2, 3)}
    if mutation == "missing":
        expected["other"] = torch.ones(1)
    elif mutation == "extra":
        expected = {}
    elif mutation == "shape":
        expected["weight"] = torch.ones(3, 2)
    else:
        expected["weight"] = torch.ones(2, 3, dtype=torch.float16)
    with pytest.raises(CheckpointContractError, match="live model state"):
        validate_expected_components(contract, expected={
            "adapter": expected or None, "partial": None, "full": None})


def test_writer_must_bind_artifact_values_to_live_state(tmp_path):
    _save(tmp_path / "adapter_model.safetensors", weight=torch.zeros(2, 3))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    expected = {
        "adapter": {"weight": torch.ones(2, 3)},
        "partial": None,
        "full": None,
    }
    # Resume/load coverage intentionally does not require pre-load values.
    validate_expected_components(contract, expected=expected)
    with pytest.raises(CheckpointContractError, match="values do not match"):
        validate_expected_components(
            contract, expected=expected, compare_values=True)


def test_merge_runtime_inventory_binds_model_and_sam2_sources():
    root = Path(__file__).resolve().parents[1]
    files = build_local_runtime_source_inventory(
        root, entrypoint="merge_checkpoint.py")
    paths = {item["path"] for item in files}
    assert {
        "merge_checkpoint.py",
        "pyproject.toml",
        "requirements.txt",
        "skyanchor/checkpoint_contract.py",
        "skyanchor/constants.py",
        "skyanchor/model/builder.py",
        "skyanchor/model/qwen2_5_vl.py",
        "skyanchor/model/token_router.py",
        "sam2/build_sam.py",
        "sam2/modeling/sam2_base.py",
        "sam2/configs/sam2.1_hiera_b+.yaml",
    } <= paths


def test_merge_runtime_fingerprint_embeds_complete_inventory():
    import merge_checkpoint

    record = merge_checkpoint._merge_runtime_fingerprint(dtype_name="bfloat16")
    assert record["schema_version"] == 2
    assert record["effective_sha256"] == canonical_sha256({
        key: value for key, value in record.items()
        if key != "effective_sha256"
    })
    paths = {item["path"] for item in record["files"]}
    assert "skyanchor/model/token_router.py" in paths
    assert "sam2/configs/sam2.1_hiera_b+.yaml" in paths
    distributions = {
        item["distribution"] for item in record["environment"]["distributions"]}
    assert {"hydra-core", "nncore", "torch", "transformers"} <= distributions


def test_merge_runtime_inventory_rejects_nested_directory_symlink(tmp_path):
    (tmp_path / "merge_checkpoint.py").write_text("# merge\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "skyanchor").mkdir()
    (tmp_path / "sam2").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "malicious.py").write_text("raise SystemExit\n", encoding="utf-8")
    (tmp_path / "skyanchor" / "model").symlink_to(
        outside, target_is_directory=True)
    with pytest.raises(CheckpointContractError, match="symlink"):
        build_local_runtime_source_inventory(
            tmp_path, entrypoint="merge_checkpoint.py", required_sources=(),
            allowed_root_sources=())


def test_merge_runtime_inventory_rejects_sourceless_bytecode(tmp_path):
    (tmp_path / "merge_checkpoint.py").write_text("# merge\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    package = tmp_path / "skyanchor"
    package.mkdir()
    (tmp_path / "sam2").mkdir()
    (package / "injected.pyc").write_bytes(b"importable bytecode placeholder")
    with pytest.raises(CheckpointContractError, match="sourceless"):
        build_local_runtime_source_inventory(
            tmp_path, entrypoint="merge_checkpoint.py", required_sources=(),
            allowed_root_sources=())


def test_merge_runtime_inventory_rejects_native_module_shadow(tmp_path):
    (tmp_path / "merge_checkpoint.py").write_text("# merge\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    package = tmp_path / "skyanchor"
    package.mkdir()
    (tmp_path / "sam2").mkdir()
    (package / "module.py").write_text("value = 1\n", encoding="utf-8")
    (package / "module.cpython-311-x86_64-linux-gnu.so").write_bytes(b"native")
    with pytest.raises(CheckpointContractError, match="shadows"):
        build_local_runtime_source_inventory(
            tmp_path, entrypoint="merge_checkpoint.py", required_sources=(),
            allowed_root_sources=())


@pytest.mark.parametrize("shadow", ["torch.py", "transformers"])
def test_merge_runtime_inventory_rejects_root_import_shadow(tmp_path, shadow):
    (tmp_path / "merge_checkpoint.py").write_text("# merge\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "skyanchor").mkdir()
    (tmp_path / "sam2").mkdir()
    target = tmp_path / shadow
    if target.suffix:
        target.write_text("# shadows installed dependency\n", encoding="utf-8")
    else:
        target.mkdir()
        (target / "__init__.py").write_text(
            "# shadows installed dependency\n", encoding="utf-8")
    with pytest.raises(CheckpointContractError, match="shadow"):
        build_local_runtime_source_inventory(
            tmp_path, entrypoint="merge_checkpoint.py", required_sources=(),
            allowed_root_sources=())


def test_training_args_bin_is_never_a_weight_component(tmp_path):
    (tmp_path / "training_args.bin").write_bytes(b"pickle-like metadata")
    with pytest.raises(CheckpointContractError, match="no recognised model component"):
        inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")

    _save(tmp_path / "adapter_model.safetensors", weight=torch.ones(1))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    assert contract["components"]["adapter"]["present"] is True
    assert contract["components"]["full"]["present"] is False


@pytest.mark.parametrize(
    "name", ["adapter_model.safetensors", "pytorch_model.safetensors",
             "model.safetensors"])
def test_empty_safetensors_component_is_rejected(tmp_path, name):
    save_file({}, tmp_path / name)
    with pytest.raises(CheckpointContractError, match="component is empty"):
        inspect_parameter_contract(
            tmp_path,
            artifact_kind="derived_model" if name == "model.safetensors" else "checkpoint")


def test_zero_length_dimension_is_explicitly_contractible(tmp_path):
    _save(tmp_path / "adapter_model.safetensors", weight=torch.empty(0, 3))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    assert contract["components"]["adapter"]["tensors"][0]["shape"] == [0, 3]


def test_partial_prefix_collision_and_empty_target_are_rejected():
    values = {
        "base_model.model.x": torch.ones(1),
        "x": torch.ones(1),
    }
    with pytest.raises(CheckpointContractError, match="prefix collision"):
        remap_state_dict_keys(values, key_transform=strip_peft_base_prefix)
    component = {
        "present": True,
        "tensors": [
            {"key": "base_model.model.x", "shape": [1], "dtype": "F32"},
            {"key": "x", "shape": [1], "dtype": "F32"},
        ],
    }
    with pytest.raises(CheckpointContractError, match="prefix collision"):
        validate_component_against_state(
            component, {"x": torch.ones(1)},
            key_transform=strip_peft_base_prefix)
    with pytest.raises(CheckpointContractError, match="empty target"):
        remap_state_dict_keys(
            {"base_model.model.": torch.ones(1)},
            key_transform=strip_peft_base_prefix)


@pytest.mark.parametrize("failure", ["missing", "shape", "dtype"])
def test_partial_target_shape_and_dtype_are_checked_before_load(failure):
    component = {
        "present": True,
        "tensors": [{"key": "x", "shape": [2], "dtype": "F32"}],
    }
    live = {"x": torch.ones(2)}
    if failure == "missing":
        live = {"y": torch.ones(2)}
    elif failure == "shape":
        live = {"x": torch.ones(3)}
    else:
        live = {"x": torch.ones(2, dtype=torch.float16)}
    with pytest.raises(CheckpointContractError, match="incompatible"):
        validate_component_against_state(component, live)


def test_shard_index_must_bind_each_key_to_its_actual_file(tmp_path):
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    _save(tmp_path / first, a=torch.ones(1))
    _save(tmp_path / second, b=torch.ones(1))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": second, "b": first}}), encoding="utf-8")
    with pytest.raises(CheckpointContractError, match="tensor/file mapping mismatch"):
        inspect_parameter_contract(tmp_path, artifact_kind="derived_model")


def test_single_shard_index_still_requires_exact_coverage(tmp_path):
    shard = "model-00001-of-00001.safetensors"
    _save(tmp_path / shard, a=torch.ones(1))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"bogus": shard}}), encoding="utf-8")
    with pytest.raises(CheckpointContractError, match="tensor/file mapping mismatch"):
        inspect_parameter_contract(tmp_path, artifact_kind="derived_model")


def test_stale_shard_index_without_shards_is_rejected(tmp_path):
    _save(tmp_path / "adapter_model.safetensors", a=torch.ones(1))
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{}}', encoding="utf-8")
    with pytest.raises(CheckpointContractError, match="stale"):
        inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")


@pytest.mark.parametrize("bad_shape", [[True], [1.0], "1"])
def test_manifest_shape_requires_json_integer_list(tmp_path, bad_shape):
    _save(tmp_path / "adapter_model.safetensors", a=torch.ones(1))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    contract["components"]["adapter"]["tensors"][0]["shape"] = bad_shape
    _reseal(contract)
    with pytest.raises(CheckpointContractError, match="shape|dimensions|tensor spec"):
        validate_parameter_contract(contract)


@pytest.mark.parametrize("files", [[None], ["../adapter_model.safetensors"],
                                    ["x", "x"]])
def test_manifest_component_files_are_canonical(tmp_path, files):
    _save(tmp_path / "adapter_model.safetensors", a=torch.ones(1))
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    contract["components"]["adapter"]["files"] = files
    _reseal(contract)
    with pytest.raises(CheckpointContractError, match="files"):
        validate_parameter_contract(contract)


def test_supported_unsigned_integer_dtype_codes(tmp_path):
    tensors = {
        "u16": torch.ones(1, dtype=torch.uint16),
        "u32": torch.ones(1, dtype=torch.uint32),
        "u64": torch.ones(1, dtype=torch.uint64),
    }
    _save(tmp_path / "adapter_model.safetensors", **tensors)
    contract = inspect_parameter_contract(tmp_path, artifact_kind="checkpoint")
    assert {spec["dtype"] for spec in
            contract["components"]["adapter"]["tensors"]} == {"U16", "U32", "U64"}


def test_final_style_key_remap_rejects_silent_overwrite():
    with pytest.raises(CheckpointContractError, match="prefix collision"):
        remap_state_dict_keys(
            {
                "model.language_model.x": torch.ones(1),
                "model.x": torch.ones(1),
            },
            key_transform=lambda key: (
                "model." + key[len("model.language_model."):]
                if key.startswith("model.language_model.") else key),
        )


def test_full_builder_does_not_claim_configured_sam2_was_loaded(tmp_path):
    model = tmp_path / "full"
    model.mkdir()
    ancestry = {
        "sources": [{
            "role": "model_name_or_path", "requested": str(model),
            "resolved_path": str(model), "source_kind": "directory",
            "content_fingerprint": {"sha256": "x", "file_count": 1,
                                    "size_bytes": 1},
        }],
    }
    recipe = build_load_recipe(
        model_name_or_path=str(model), model_type="pixel_qwen2_5_vl",
        model_ancestry=ancestry,
        effective_config={
            "base_model_path": "unused-base", "sam2_checkpoint": "unused-sam2"},
        partial_checkpoint=None, loader_mode="builder_full")
    assert recipe["sam2_source_role"] is None
    assert recipe["source_roles"] == ["model_name_or_path"]


def test_direct_loader_requires_actual_sam2_descriptor(tmp_path):
    model = tmp_path / "full"
    model.mkdir()
    ancestry = {"sources": [{"role": "model_name_or_path"}]}
    with pytest.raises(TrainingProtocolError, match="SAM2 checkpoint"):
        build_load_recipe(
            model_name_or_path=str(model), model_type="qwen2_5_vl",
            model_ancestry=ancestry,
            effective_config={
                "base_model_path": str(model), "sam2_checkpoint": "sam2.pt"},
            partial_checkpoint=None, loader_mode="direct_full")


def test_composite_recipe_binds_effective_base_and_sam2_bytes(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "weights").write_bytes(b"base")
    sam2 = tmp_path / "sam2.pt"
    sam2.write_bytes(b"sam2")
    model = tmp_path / "composite"
    model.mkdir()
    _save(model / "adapter_model.safetensors", a=torch.ones(1))
    (model / "config.json").write_text(json.dumps({
        "model_type": "pixel_qwen2_5_vl",
        "base_model_path": "stale-base",
        "sam2_checkpoint": "stale-sam2",
    }), encoding="utf-8")
    effective = {
        "base_model_path": str(base), "sam2_checkpoint": str(sam2)}
    ancestry = build_model_ancestry(
        model_name_or_path=str(model), partial_checkpoint=None,
        sam2_checkpoint=None, allow_unverified_model_ancestry=True,
        effective_config=effective)
    roles = [source["role"] for source in ancestry["sources"]]
    assert roles == [
        "model_name_or_path", "config.base_model_path",
        "config.sam2_checkpoint"]
    recipe = build_load_recipe(
        model_name_or_path=str(model), model_type="pixel_qwen2_5_vl",
        model_ancestry=ancestry, effective_config=effective,
        partial_checkpoint=None, loader_mode="builder_composite")
    resolved = verify_load_recipe_sources(recipe, effective_config=effective)
    assert resolved["config.base_model_path"] == str(base.resolve())
    assert resolved["config.sam2_checkpoint"] == str(sam2.resolve())

    sam2.write_bytes(b"changed")
    with pytest.raises(TrainingProtocolError, match="source bytes changed"):
        verify_load_recipe_sources(recipe, effective_config=effective)
