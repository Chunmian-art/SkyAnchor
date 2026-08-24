# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.
# Streaming frame processor for SAM2 preprocessing

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


# SAM2 normalization constants (same as in transforms.py)
HIERA_MEAN = [0.485, 0.456, 0.406]
HIERA_STD = [0.229, 0.224, 0.225]


class StreamingNormalize:
    """Normalize video frames for SAM2."""

    def __init__(self, mean: list = HIERA_MEAN, std: list = HIERA_STD):
        self.mean = mean
        self.std = std

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """
        Normalize video tensor.

        Args:
            video: Tensor of shape (N, C, H, W) with values in [0, 1]

        Returns:
            Normalized tensor
        """
        mean = video.new_tensor(self.mean)
        std = video.new_tensor(self.std)
        mean = mean[None, :, None, None]
        std = std[None, :, None, None]
        return (video - mean) / std


class StreamingResize(T.Resize):
    """Resize video frames with antialiasing."""

    def __init__(self, size: int):
        super().__init__(size, antialias=True)


class StreamingToTensor:
    """Convert video frames to tensor format."""

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """
        Convert video to float tensor and normalize to [0, 1].

        Args:
            video: Tensor of shape (N, H, W, C) with uint8 values

        Returns:
            Tensor of shape (N, C, H, W) with float values in [0, 1]
        """
        return video.float().permute(0, 3, 1, 2) / 255


class StreamingFrameProcessor:
    """
    Frame processor for streaming video inference.
    Handles preprocessing of video frames for SAM2 model input.
    """

    def __init__(self, image_size: int = 1024, device: Optional[torch.device] = None):
        """
        Initialize frame processor.

        Args:
            image_size: Target size for SAM2 input (usually 1024)
            device: Target device for tensors
        """
        self.image_size = image_size
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Build transform pipeline
        self.to_tensor = StreamingToTensor()
        self.resize = StreamingResize((image_size, image_size))
        self.normalize = StreamingNormalize()

    def process_frame(
        self,
        frame: Union[np.ndarray, torch.Tensor, Image.Image],
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Process a single frame for SAM2 input.

        Args:
            frame: Input frame as numpy array (H, W, 3), tensor, or PIL Image
            dtype: Target dtype for output tensor

        Returns:
            Processed tensor of shape (1, 3, image_size, image_size)
        """
        # Convert to tensor if needed
        if isinstance(frame, Image.Image):
            frame = np.array(frame)

        if isinstance(frame, np.ndarray):
            # Ensure RGB format
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=-1)
            elif frame.shape[2] == 4:
                frame = frame[:, :, :3]
            frame = torch.from_numpy(frame)

        # Add batch dimension if needed
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)  # (1, H, W, C)

        # Apply transforms
        tensor = self.to_tensor(frame)  # (1, C, H, W), float [0, 1]
        tensor = self.resize(tensor)     # (1, C, image_size, image_size)
        tensor = self.normalize(tensor)  # normalized

        return tensor.to(self.device, dtype=dtype)

    def process_batch(
        self,
        frames: list,
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Process a batch of frames for SAM2 input.

        Args:
            frames: List of frames (numpy arrays, tensors, or PIL Images)
            dtype: Target dtype for output tensor

        Returns:
            Processed tensor of shape (N, 3, image_size, image_size)
        """
        processed = [self.process_frame(f, dtype) for f in frames]
        return torch.cat(processed, dim=0)

    def get_original_size(self, frame: Union[np.ndarray, torch.Tensor, Image.Image]) -> Tuple[int, int]:
        """
        Get original frame size.

        Args:
            frame: Input frame

        Returns:
            Tuple of (height, width)
        """
        if isinstance(frame, Image.Image):
            return (frame.height, frame.width)
        elif isinstance(frame, np.ndarray):
            return frame.shape[:2]
        elif isinstance(frame, torch.Tensor):
            if frame.dim() == 4:
                return (frame.shape[2], frame.shape[3])
            elif frame.dim() == 3:
                if frame.shape[0] in (1, 3, 4):  # C, H, W format
                    return (frame.shape[1], frame.shape[2])
                else:  # H, W, C format
                    return (frame.shape[0], frame.shape[1])
        raise ValueError(f"Unsupported frame type: {type(frame)}")

    def frame_to_pil(self, frame: Union[np.ndarray, torch.Tensor]) -> Image.Image:
        """
        Convert frame to PIL Image for LLM input.

        Args:
            frame: Input frame as numpy array or tensor

        Returns:
            PIL Image
        """
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()

        # Handle different formats
        if frame.ndim == 4:
            frame = frame[0]  # Remove batch dimension

        if frame.shape[0] in (1, 3, 4):  # C, H, W format
            frame = frame.transpose(1, 2, 0)

        # Ensure uint8
        if frame.dtype == np.float32 or frame.dtype == np.float64:
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)

        return Image.fromarray(frame)


def get_streaming_transform(image_size: int) -> T.Compose:
    """
    Get the complete transform pipeline for streaming inference.

    Args:
        image_size: Target size for SAM2 input

    Returns:
        Composed transform pipeline
    """
    return T.Compose([
        StreamingToTensor(),
        StreamingResize((image_size, image_size)),
        StreamingNormalize()
    ])
