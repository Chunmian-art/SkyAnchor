# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

"""Model registry with lazy loading of the optional full training stack.

Importing a lightweight submodule such as ``skyanchor.model.token_router``
must not eagerly import Transformers, nncore, and the complete SAM 2 bridge.
The training entry point still receives the same tuple when it indexes
``MODELS['qwen2_5_vl']``.
"""

from collections.abc import Iterator, Mapping


_QWEN_EXPORTS = {
    "PatchedQwen2_5_VLProcessor",
    "PixelQwen2_5_VLConfig",
    "PixelQwen2_5_VLForConditionalGeneration",
}


def _load_qwen_tuple():
    from .qwen2_5_vl import (PatchedQwen2_5_VLProcessor, PixelQwen2_5_VLConfig,
                             PixelQwen2_5_VLForConditionalGeneration)
    return (
        PixelQwen2_5_VLConfig,
        PixelQwen2_5_VLForConditionalGeneration,
        PatchedQwen2_5_VLProcessor,
    )


class _LazyModelRegistry(Mapping):

    def __getitem__(self, key):
        if key != "qwen2_5_vl":
            raise KeyError(key)
        return _load_qwen_tuple()

    def __iter__(self) -> Iterator[str]:
        yield "qwen2_5_vl"

    def __len__(self) -> int:
        return 1


MODELS = _LazyModelRegistry()


def __getattr__(name):
    if name not in _QWEN_EXPORTS:
        raise AttributeError(name)
    config_cls, model_cls, processor_cls = _load_qwen_tuple()
    return {
        "PixelQwen2_5_VLConfig": config_cls,
        "PixelQwen2_5_VLForConditionalGeneration": model_cls,
        "PatchedQwen2_5_VLProcessor": processor_cls,
    }[name]


__all__ = ["MODELS", *_QWEN_EXPORTS]
