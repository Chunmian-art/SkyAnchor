# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.
# Streaming output handler for real-time visualization and video writing

import io
import os
import time
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch

try:
    import imageio.v3 as iio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False


class StreamingOutputHandler:
    """
    Handles real-time output for streaming video inference.
    Supports display window, video file writing, and keyboard interaction.
    """

    def __init__(
        self,
        output_path: Optional[str] = None,
        display: bool = True,
        window_name: str = "SkyAnchor Streaming",
        fps: float = 30.0,
        frame_size: Optional[Tuple[int, int]] = None,
        colors: Optional[np.ndarray] = None
    ):
        """
        Initialize output handler.

        Args:
            output_path: Path to save output video (optional)
            display: Whether to show real-time display window
            window_name: Name of the display window
            fps: Output video FPS
            frame_size: Frame size as (width, height)
            colors: Color array for mask visualization
        """
        self.output_path = output_path
        self.display = display
        self.window_name = window_name
        self.fps = fps
        self.frame_size = frame_size
        self.colors = colors

        self._video_writer = None
        self._frame_count = 0
        self._start_time = None
        self._should_stop = False

        # Initialize display window if needed
        if self.display:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        # Initialize video writer if output path is specified
        if self.output_path and self.frame_size:
            self._init_video_writer()

    def _init_video_writer(self):
        """Initialize video writer for saving output."""
        if self.output_path is None or self.frame_size is None:
            return

        # Determine codec based on output format
        ext = os.path.splitext(self.output_path)[1].lower()

        if ext in ('.mp4', '.m4v'):
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        elif ext in ('.avi',):
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        elif ext in ('.mov',):
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        width, height = self.frame_size
        self._video_writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            self.fps,
            (width, height)
        )

    def set_frame_size(self, frame_size: Tuple[int, int]):
        """
        Set frame size (useful when size is not known at initialization).

        Args:
            frame_size: Frame size as (width, height)
        """
        self.frame_size = frame_size

        # Initialize video writer if output path is specified but writer not yet created
        if self.output_path and self._video_writer is None:
            self._init_video_writer()

    def process_frame(
        self,
        frame: Union[np.ndarray, torch.Tensor],
        masks: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Process frame with mask overlay for visualization.

        Args:
            frame: Original frame (H, W, 3) in RGB or BGR
            masks: Optional mask(s) to overlay
            alpha: Mask transparency (0-1)

        Returns:
            Processed frame with mask overlay
        """
        # Convert to numpy if needed
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()

        # Ensure correct shape
        if frame.ndim == 4:
            frame = frame[0]
        if frame.shape[0] in (1, 3, 4) and frame.shape[0] < frame.shape[1]:
            frame = frame.transpose(1, 2, 0)

        # Ensure uint8
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)

        # Make a copy for overlay
        output = frame.copy()

        # Apply mask overlay if provided
        if masks is not None:
            output = self._overlay_masks(output, masks, alpha)

        return output

    def _overlay_masks(
        self,
        frame: np.ndarray,
        masks: Union[np.ndarray, torch.Tensor, List],
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay masks on frame.

        Args:
            frame: Original frame (H, W, 3)
            masks: Mask(s) to overlay
            alpha: Mask transparency

        Returns:
            Frame with mask overlay
        """
        # Handle list of masks
        if isinstance(masks, list):
            for i, mask in enumerate(masks):
                frame = self._overlay_single_mask(frame, mask, i, alpha)
            return frame

        # Convert tensor to numpy
        if isinstance(masks, torch.Tensor):
            masks = masks.cpu().numpy()

        # Handle batch dimension
        if masks.ndim == 4:
            masks = masks[0]  # Remove batch dim

        # Handle multiple objects
        if masks.ndim == 3:
            for i in range(masks.shape[0]):
                frame = self._overlay_single_mask(frame, masks[i], i, alpha)
        else:
            frame = self._overlay_single_mask(frame, masks, 0, alpha)

        return frame

    def _overlay_single_mask(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        obj_idx: int,
        alpha: float
    ) -> np.ndarray:
        """
        Overlay a single mask on frame.

        Args:
            frame: Original frame (H, W, 3)
            mask: Binary mask (H, W)
            obj_idx: Object index for color selection
            alpha: Mask transparency

        Returns:
            Frame with mask overlay
        """
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        # Ensure mask is 2D and boolean/binary
        if mask.ndim > 2:
            mask = mask.squeeze()
        mask = mask.astype(bool)

        # Resize mask if needed
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0])) > 0

        # Get color for this object
        if self.colors is not None and obj_idx < len(self.colors):
            color = (self.colors[obj_idx] * 255).astype(np.uint8)
        else:
            # Default colors
            default_colors = [
                [255, 0, 0],    # Red
                [0, 255, 0],    # Green
                [0, 0, 255],    # Blue
                [255, 255, 0],  # Yellow
                [255, 0, 255],  # Magenta
                [0, 255, 255],  # Cyan
            ]
            color = np.array(default_colors[obj_idx % len(default_colors)], dtype=np.uint8)

        # Create colored mask
        colored_mask = np.zeros_like(frame)
        colored_mask[mask] = color

        # Blend with original frame
        frame = cv2.addWeighted(frame, 1, colored_mask, alpha, 0)

        # Draw contour
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, color.tolist(), 2)

        return frame

    def write_frame(self, frame: np.ndarray):
        """
        Write frame to output video.

        Args:
            frame: Frame to write (H, W, 3) in RGB format
        """
        if self._video_writer is None:
            return

        # Convert RGB to BGR for OpenCV
        if frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame

        self._video_writer.write(frame_bgr)
        self._frame_count += 1

    def show_frame(self, frame: np.ndarray) -> int:
        """
        Display frame in window.

        Args:
            frame: Frame to display (H, W, 3) in RGB format

        Returns:
            Key code from waitKey (or -1 if display is disabled)
        """
        if not self.display:
            return -1

        # Convert RGB to BGR for OpenCV display
        if frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame

        cv2.imshow(self.window_name, frame_bgr)
        return cv2.waitKey(1)

    def output_frame(
        self,
        frame: Union[np.ndarray, torch.Tensor],
        masks: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        alpha: float = 0.5
    ) -> bool:
        """
        Process, display, and optionally write frame.

        Args:
            frame: Original frame
            masks: Optional mask(s) to overlay
            alpha: Mask transparency

        Returns:
            False if user requested to stop (pressed 'q'), True otherwise
        """
        # Record start time
        if self._start_time is None:
            self._start_time = time.time()

        # Process frame with mask overlay
        processed = self.process_frame(frame, masks, alpha)

        # Update frame size if not set
        if self.frame_size is None:
            self.set_frame_size((processed.shape[1], processed.shape[0]))

        # Write to video file
        self.write_frame(processed)

        # Display frame
        key = self.show_frame(processed)

        # Check for quit key
        if key & 0xFF == ord('q'):
            self._should_stop = True
            return False

        return True

    def check_should_stop(self) -> bool:
        """
        Check if user requested to stop (e.g., pressed 'q').

        Returns:
            True if should stop, False otherwise
        """
        # Also check for key press without frame
        if self.display:
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q'):
                self._should_stop = True

        return self._should_stop

    def get_fps_stats(self) -> Tuple[float, int]:
        """
        Get FPS statistics.

        Returns:
            Tuple of (actual_fps, frame_count)
        """
        if self._start_time is None or self._frame_count == 0:
            return 0.0, 0

        elapsed = time.time() - self._start_time
        actual_fps = self._frame_count / elapsed if elapsed > 0 else 0.0
        return actual_fps, self._frame_count

    def release(self):
        """Release all resources."""
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        if self.display:
            cv2.destroyWindow(self.window_name)

        # Print stats
        actual_fps, count = self.get_fps_stats()
        if count > 0:
            print(f"Processed {count} frames at {actual_fps:.2f} FPS")
            if self.output_path:
                print(f"Output saved to: {self.output_path}")

    def __del__(self):
        """Cleanup on deletion."""
        self.release()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False


def draw_mask_streaming(
    frame: np.ndarray,
    masks: List[torch.Tensor],
    colors: Optional[np.ndarray] = None,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Draw masks on a single frame for streaming (simplified version of draw_mask).

    Args:
        frame: Frame as numpy array (H, W, 3)
        masks: List of mask tensors
        colors: Color array for visualization
        alpha: Mask transparency

    Returns:
        Frame with masks drawn
    """
    handler = StreamingOutputHandler(colors=colors, display=False)
    return handler.process_frame(frame, masks, alpha)
