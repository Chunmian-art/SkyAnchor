import importlib.util

import pytest


def test_builder_import_registers_skyanchor_auto_classes():
    """Public inference imports builder directly, so builder must register first."""

    if importlib.util.find_spec("nncore") is None:
        pytest.skip("optional full inference dependencies are not installed")

    import skyanchor.model.builder  # noqa: F401
    from transformers import AutoConfig

    config = AutoConfig.for_model("pixel_qwen2_5_vl")
    assert config.model_type == "pixel_qwen2_5_vl"
