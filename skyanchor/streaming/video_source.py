# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.
# Streaming video source abstraction layer

import abc
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

try:
    import decord
    from decord import VideoReader
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False


class VideoStreamSource(abc.ABC):
    """
    Abstract base class for video stream sources.
    Provides a unified interface for reading video frames from various sources.
    """

    def __init__(self):
        self._frame_count = 0
        self._fps = 30.0
        self._width = 0
        self._height = 0

    @abc.abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next frame from the video source.

        Returns:
            Tuple[bool, Optional[np.ndarray]]:
                - success: True if frame was successfully read
                - frame: BGR numpy array of shape (H, W, 3) or None if failed
        """
        pass

    @abc.abstractmethod
    def release(self) -> None:
        """Release the video source and free resources."""
        pass

    @abc.abstractmethod
    def is_opened(self) -> bool:
        """Check if the video source is currently open and available."""
        pass

    @property
    def fps(self) -> float:
        """Get the frames per second of the video source."""
        return self._fps

    @property
    def frame_count(self) -> int:
        """Get the total number of frames (0 for live streams)."""
        return self._frame_count

    @property
    def width(self) -> int:
        """Get the frame width."""
        return self._width

    @property
    def height(self) -> int:
        """Get the frame height."""
        return self._height

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Get the frame size as (height, width)."""
        return (self._height, self._width)

    def get_frame_as_tensor(self) -> Tuple[bool, Optional[torch.Tensor]]:
        """
        Read the next frame and convert to torch tensor.

        Returns:
            Tuple[bool, Optional[torch.Tensor]]:
                - success: True if frame was successfully read
                - frame: RGB torch tensor of shape (1, H, W, 3) or None if failed
        """
        success, frame = self.read_frame()
        if not success or frame is None:
            return False, None

        # Convert BGR to RGB and to tensor
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).unsqueeze(0)  # (1, H, W, 3)
        return True, tensor

    def get_frame_as_pil(self) -> Tuple[bool, Optional[Image.Image]]:
        """
        Read the next frame and convert to PIL Image.

        Returns:
            Tuple[bool, Optional[Image.Image]]:
                - success: True if frame was successfully read
                - frame: RGB PIL Image or None if failed
        """
        success, frame = self.read_frame()
        if not success or frame is None:
            return False, None

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return True, Image.fromarray(frame_rgb)


class FileVideoSource(VideoStreamSource):
    """
    Video source for local video files.
    Supports reading frames sequentially from a video file.
    """

    def __init__(self, video_path: str, use_decord: bool = True, num_threads: int = 1):
        """
        Initialize file video source.

        Args:
            video_path: Path to the video file
            use_decord: Whether to use decord library (faster) or OpenCV
            num_threads: Number of threads for decord video reader
        """
        super().__init__()
        self._video_path = video_path
        self._use_decord = use_decord and DECORD_AVAILABLE
        self._current_frame_idx = 0
        self._cap = None
        self._vr = None

        if self._use_decord:
            self._init_decord(num_threads)
        else:
            self._init_opencv()

    def _init_decord(self, num_threads: int):
        """Initialize using decord library."""
        decord.bridge.set_bridge('native')
        self._vr = VideoReader(self._video_path, num_threads=num_threads)
        self._frame_count = len(self._vr)
        self._fps = self._vr.get_avg_fps()
        # Get frame dimensions from first frame
        if self._frame_count > 0:
            first_frame = self._vr[0].asnumpy()
            self._height, self._width = first_frame.shape[:2]

    def _init_opencv(self):
        """Initialize using OpenCV."""
        self._cap = cv2.VideoCapture(self._video_path)
        if not self._cap.isOpened():
            raise ValueError(f"Failed to open video file: {self._video_path}")

        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the video file."""
        if self._use_decord:
            if self._current_frame_idx >= self._frame_count:
                return False, None
            frame = self._vr[self._current_frame_idx].asnumpy()
            # Decord returns RGB, convert to BGR for consistency
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self._current_frame_idx += 1
            return True, frame
        else:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            success, frame = self._cap.read()
            if success:
                self._current_frame_idx += 1
            return success, frame

    def release(self) -> None:
        """Release video file resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._vr = None
        self._current_frame_idx = 0

    def is_opened(self) -> bool:
        """Check if video file is open."""
        if self._use_decord:
            return self._vr is not None and self._current_frame_idx < self._frame_count
        else:
            return self._cap is not None and self._cap.isOpened()

    def seek(self, frame_idx: int) -> bool:
        """
        Seek to a specific frame index.

        Args:
            frame_idx: Target frame index

        Returns:
            bool: True if seek was successful
        """
        if frame_idx < 0 or frame_idx >= self._frame_count:
            return False

        if self._use_decord:
            self._current_frame_idx = frame_idx
            return True
        else:
            if self._cap is None:
                return False
            success = self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            if success:
                self._current_frame_idx = frame_idx
            return success

    @property
    def current_frame_idx(self) -> int:
        """Get current frame index."""
        return self._current_frame_idx


class CameraVideoSource(VideoStreamSource):
    """
    Video source for camera capture.
    Supports reading frames from webcam or other camera devices.
    """

    def __init__(self, camera_id: int = 0, width: int = 640, height: int = 480, fps: float = 30.0):
        """
        Initialize camera video source.

        Args:
            camera_id: Camera device ID (usually 0 for default camera)
            width: Desired frame width
            height: Desired frame height
            fps: Desired frames per second
        """
        super().__init__()
        self._camera_id = camera_id
        self._cap = cv2.VideoCapture(camera_id)

        if not self._cap.isOpened():
            raise ValueError(f"Failed to open camera with ID: {camera_id}")

        # Set camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        # Get actual properties (may differ from requested)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._frame_count = 0  # Live stream has no frame count

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the camera."""
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def release(self) -> None:
        """Release camera resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_opened(self) -> bool:
        """Check if camera is open."""
        return self._cap is not None and self._cap.isOpened()


class StreamVideoSource(VideoStreamSource):
    """
    Video source for network streams (RTSP, HTTP, etc.).
    Supports reading frames from network video streams with reconnection capability.
    """

    def __init__(self, stream_url: str, max_retries: int = 3, retry_delay: float = 1.0):
        """
        Initialize stream video source.

        Args:
            stream_url: URL of the video stream (RTSP, HTTP, etc.)
            max_retries: Maximum number of reconnection attempts
            retry_delay: Delay in seconds between reconnection attempts
        """
        super().__init__()
        self._stream_url = stream_url
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._cap = None
        self._retry_count = 0

        self._connect()

    def _connect(self) -> bool:
        """
        Connect to the video stream.

        Returns:
            bool: True if connection was successful
        """
        import time

        # Release existing capture if any
        if self._cap is not None:
            self._cap.release()

        self._cap = cv2.VideoCapture(self._stream_url)

        # Set buffer size to reduce latency
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self._cap.isOpened():
            self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._fps = self._cap.get(cv2.CAP_PROP_FPS)
            if self._fps <= 0:
                self._fps = 30.0  # Default FPS for streams
            self._frame_count = 0  # Live stream has no frame count
            self._retry_count = 0
            return True

        return False

    def _try_reconnect(self) -> bool:
        """
        Attempt to reconnect to the stream.

        Returns:
            bool: True if reconnection was successful
        """
        import time

        while self._retry_count < self._max_retries:
            self._retry_count += 1
            print(f"Attempting to reconnect to stream (attempt {self._retry_count}/{self._max_retries})...")
            time.sleep(self._retry_delay)

            if self._connect():
                print("Reconnection successful!")
                return True

        print(f"Failed to reconnect after {self._max_retries} attempts")
        return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the network stream."""
        if self._cap is None or not self._cap.isOpened():
            if not self._try_reconnect():
                return False, None

        success, frame = self._cap.read()

        if not success:
            # Try to reconnect on failure
            if self._try_reconnect():
                success, frame = self._cap.read()

        return success, frame

    def release(self) -> None:
        """Release stream resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_opened(self) -> bool:
        """Check if stream is connected."""
        return self._cap is not None and self._cap.isOpened()

    def reconnect(self) -> bool:
        """
        Manually trigger reconnection.

        Returns:
            bool: True if reconnection was successful
        """
        self._retry_count = 0
        return self._connect()


def create_video_source(source: str, **kwargs) -> VideoStreamSource:
    """
    Factory function to create appropriate video source based on input.

    Args:
        source: Video source string (file path, camera ID, or stream URL)
        **kwargs: Additional arguments for the video source

    Returns:
        VideoStreamSource: Appropriate video source instance
    """
    # Check if it's a camera ID
    if source.isdigit():
        return CameraVideoSource(int(source), **kwargs)

    # Check if it's a stream URL
    if source.startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
        return StreamVideoSource(source, **kwargs)

    # Assume it's a file path
    return FileVideoSource(source, **kwargs)
