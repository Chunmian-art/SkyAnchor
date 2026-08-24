# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.
# Streaming video inference module for SkyAnchor

from .frame_processor import (
    StreamingFrameProcessor,
    StreamingNormalize,
    StreamingResize,
    StreamingToTensor,
    get_streaming_transform,
)
from .inference_state_manager import (
    StreamingInferenceStateManager,
    SkyAnchorStreamingInference,
)
from .output_handler import (
    StreamingOutputHandler,
    draw_mask_streaming,
)
from .video_source import (
    CameraVideoSource,
    FileVideoSource,
    StreamVideoSource,
    VideoStreamSource,
    create_video_source,
)

__all__ = [
    # Video sources
    'VideoStreamSource',
    'FileVideoSource',
    'CameraVideoSource',
    'StreamVideoSource',
    'create_video_source',
    # Frame processing
    'StreamingFrameProcessor',
    'StreamingNormalize',
    'StreamingResize',
    'StreamingToTensor',
    'get_streaming_transform',
    # Inference state management
    'StreamingInferenceStateManager',
    'SkyAnchorStreamingInference',
    # Output handling
    'StreamingOutputHandler',
    'draw_mask_streaming',
]
