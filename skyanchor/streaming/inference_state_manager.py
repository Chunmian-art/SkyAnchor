# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.
# Streaming inference state manager for SAM2 video propagation

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class StreamingInferenceStateManager:
    """
    Manages SAM2 inference state for streaming video processing.
    Handles state initialization, mask injection, and video propagation.
    """

    def __init__(
        self,
        sam2_predictor,
        image_size: int = 1024,
        offload_video_to_cpu: bool = True,
        offload_state_to_cpu: bool = False,
        max_memory_frames: int = 6,
        device: Optional[torch.device] = None
    ):
        """
        Initialize inference state manager.

        Args:
            sam2_predictor: SAM2VideoPredictor instance
            image_size: SAM2 image size
            offload_video_to_cpu: Whether to offload video frames to CPU
            offload_state_to_cpu: Whether to offload inference state to CPU
            max_memory_frames: Maximum number of frames to keep in memory
            device: Target device for computation
        """
        self.sam2 = sam2_predictor
        self.image_size = image_size
        self.offload_video_to_cpu = offload_video_to_cpu
        self.offload_state_to_cpu = offload_state_to_cpu
        self.max_memory_frames = max_memory_frames
        self.device = device or sam2_predictor.device

        # Streaming state
        self._inference_state = None
        self._frame_buffer = []
        self._current_frame_idx = 0
        self._is_initialized = False
        self._object_ids = []

    def init_streaming_state(self, first_frame: torch.Tensor, frame_size: Tuple[int, int]) -> Dict[str, Any]:
        """
        Initialize streaming inference state with the first frame.

        Args:
            first_frame: First frame tensor of shape (1, 3, H, W) normalized for SAM2
            frame_size: Original frame size as (height, width)

        Returns:
            Initialized inference state dictionary
        """
        # Reset state
        self._frame_buffer = [first_frame]
        self._current_frame_idx = 0
        self._object_ids = []

        # Initialize SAM2 inference state
        self._inference_state = self._create_inference_state(first_frame, frame_size)
        self._is_initialized = True

        return self._inference_state

    def _create_inference_state(self, frames: torch.Tensor, frame_size: Tuple[int, int]) -> Dict[str, Any]:
        """
        Create SAM2 inference state from frames.

        Args:
            frames: Frame tensor(s) of shape (N, 3, H, W)
            frame_size: Original frame size as (height, width)

        Returns:
            Inference state dictionary
        """
        compute_device = self.device
        video_height, video_width = frame_size

        # Ensure frames are on the correct device
        if frames.device != compute_device:
            frames = frames.to(compute_device)

        inference_state = {}
        inference_state["images"] = frames
        inference_state["num_frames"] = len(frames)
        inference_state["offload_video_to_cpu"] = self.offload_video_to_cpu
        inference_state["offload_state_to_cpu"] = self.offload_state_to_cpu
        inference_state["video_height"] = video_height
        inference_state["video_width"] = video_width
        inference_state["device"] = compute_device

        if self.offload_state_to_cpu:
            inference_state["storage_device"] = torch.device("cpu")
        else:
            inference_state["storage_device"] = compute_device

        # Initialize per-object data structures
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        inference_state["cached_features"] = {}
        inference_state["constants"] = {}
        inference_state["obj_id_to_idx"] = OrderedDict()
        inference_state["obj_idx_to_id"] = OrderedDict()
        inference_state["obj_ids"] = []
        inference_state["output_dict_per_obj"] = {}
        inference_state["temp_output_dict_per_obj"] = {}
        inference_state["frames_tracked_per_obj"] = {}

        # Warm up visual features for first frame
        self.sam2._get_image_feature(inference_state, frame_idx=0, batch_size=1)

        return inference_state

    def add_initial_mask(
        self,
        mask: torch.Tensor,
        obj_id: int = 0,
        frame_idx: int = 0
    ) -> Tuple[int, List[int], torch.Tensor]:
        """
        Add initial segmentation mask to the inference state.

        Args:
            mask: Binary mask tensor of shape (H, W) or (1, H, W)
            obj_id: Object ID for tracking
            frame_idx: Frame index where the mask is applied

        Returns:
            Tuple of (frame_idx, obj_ids, video_res_masks)
        """
        if not self._is_initialized:
            raise RuntimeError("Inference state not initialized. Call init_streaming_state first.")

        # Squeeze mask if needed
        if mask.dim() == 3:
            mask = mask.squeeze(0)

        # Add object ID if not present
        if obj_id not in self._object_ids:
            self._object_ids.append(obj_id)

        # Use SAM2's add_new_mask method
        return self.sam2.add_new_mask(
            self._inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            mask=mask
        )

    def add_new_frame(self, frame: torch.Tensor) -> int:
        """
        Add a new frame to the inference state for tracking.

        Args:
            frame: Frame tensor of shape (1, 3, H, W) normalized for SAM2

        Returns:
            New frame index
        """
        if not self._is_initialized:
            raise RuntimeError("Inference state not initialized. Call init_streaming_state first.")

        # Ensure frame is on correct device
        if frame.device != self.device:
            frame = frame.to(self.device)

        # Add frame to buffer
        self._frame_buffer.append(frame)
        self._current_frame_idx += 1

        # Update inference state with new frame
        current_images = self._inference_state["images"]
        if isinstance(current_images, torch.Tensor):
            self._inference_state["images"] = torch.cat([current_images, frame], dim=0)
        else:
            self._inference_state["images"] = torch.cat(
                [torch.stack(current_images) if isinstance(current_images, list) else current_images, frame],
                dim=0
            )
        self._inference_state["num_frames"] = len(self._inference_state["images"])

        # Apply memory management - trim old frames if exceeding limit
        self._manage_memory()

        return self._current_frame_idx

    def _manage_memory(self):
        """Manage memory by limiting the number of cached frames."""
        num_frames = self._inference_state["num_frames"]

        if num_frames > self.max_memory_frames:
            # We keep references but clear features for old frames
            if "cached_features" in self._inference_state:
                cached = self._inference_state["cached_features"]
                frames_to_remove = list(cached.keys())[:-self.max_memory_frames]
                for frame_idx in frames_to_remove:
                    if frame_idx in cached:
                        del cached[frame_idx]

    def propagate_to_frame(self, frame_idx: int) -> Optional[torch.Tensor]:
        """
        Propagate masks to a specific frame.

        Args:
            frame_idx: Target frame index

        Returns:
            Mask tensor for all objects at the target frame, or None if no objects
        """
        if not self._is_initialized or len(self._object_ids) == 0:
            return None

        # Run propagation
        masks = []
        for frame_idx_out, obj_ids, video_res_masks in self.sam2.propagate_in_video(
            self._inference_state,
            start_frame_idx=frame_idx,
            max_frame_num_to_track=1,
            verbose=False
        ):
            masks.append(video_res_masks)

        if masks:
            return torch.cat(masks, dim=1)
        return None

    def propagate_single_frame(self) -> Tuple[int, Optional[torch.Tensor]]:
        """
        Propagate masks to the current frame.

        Returns:
            Tuple of (frame_idx, mask_tensor) or (frame_idx, None) if no objects
        """
        if not self._is_initialized or len(self._object_ids) == 0:
            return self._current_frame_idx, None

        # Get mask for current frame
        mask = self.propagate_to_frame(self._current_frame_idx)
        return self._current_frame_idx, mask

    def reset(self):
        """Reset the inference state for a new video."""
        self._inference_state = None
        self._frame_buffer = []
        self._current_frame_idx = 0
        self._is_initialized = False
        self._object_ids = []

    @property
    def is_initialized(self) -> bool:
        """Check if inference state is initialized."""
        return self._is_initialized

    @property
    def current_frame_idx(self) -> int:
        """Get current frame index."""
        return self._current_frame_idx

    @property
    def num_objects(self) -> int:
        """Get number of tracked objects."""
        return len(self._object_ids)

    @property
    def inference_state(self) -> Optional[Dict[str, Any]]:
        """Get the underlying SAM2 inference state."""
        return self._inference_state


class SkyAnchorStreamingInference:
    """
    High-level streaming inference class that integrates a SkyAnchor model with
    SAM2 video tracking.
    """

    def __init__(
        self,
        model,
        processor,
        sam2_transform,
        image_size: int = 1024,
        offload_video_to_cpu: bool = True,
        offload_state_to_cpu: bool = False,
        max_memory_frames: int = 6,
        device: Optional[torch.device] = None
    ):
        """
        Initialize SkyAnchor streaming inference.

        Args:
            model: SkyAnchor model
                (PixelQwen2_5_VLForConditionalGeneration)
            processor: Model processor
            sam2_transform: SAM2 transform for frame preprocessing
            image_size: SAM2 image size
            offload_video_to_cpu: Whether to offload video frames to CPU
            offload_state_to_cpu: Whether to offload inference state to CPU
            max_memory_frames: Maximum number of frames to keep in memory
            device: Target device for computation
        """
        self.model = model
        self.processor = processor
        self.sam2_transform = sam2_transform
        self.image_size = image_size
        self.device = device or next(model.parameters()).device

        # Initialize state manager with SAM2
        self.state_manager = StreamingInferenceStateManager(
            sam2_predictor=model.sam2,
            image_size=image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
            max_memory_frames=max_memory_frames,
            device=self.device
        )

        # Store first frame info for LLM processing
        self._first_frame_pil = None
        self._first_frame_processed = None
        self._frame_size = None

    def initialize_with_frame(
        self,
        frame_tensor: torch.Tensor,
        frame_pil,
        frame_size: Tuple[int, int]
    ):
        """
        Initialize streaming with the first frame.

        Args:
            frame_tensor: Preprocessed frame tensor for SAM2
            frame_pil: PIL Image of the frame for LLM
            frame_size: Original frame size as (height, width)
        """
        self._first_frame_pil = frame_pil
        self._first_frame_processed = frame_tensor
        self._frame_size = frame_size

        # Initialize SAM2 state
        self.state_manager.init_streaming_state(frame_tensor, frame_size)

    def generate_initial_mask(self, prompt: str) -> Optional[torch.Tensor]:
        """
        Use the vision-language model to generate an initial segmentation mask.

        Args:
            prompt: Text prompt describing the object to segment

        Returns:
            Initial segmentation mask tensor or None if failed
        """
        from skyanchor.constants import SEG_TOKEN
        from skyanchor.dataset.utils import process_vision_info

        if self._first_frame_pil is None:
            raise RuntimeError("Not initialized. Call initialize_with_frame first.")

        # Build message for single image/frame
        messages = [{
            'role': 'user',
            'content': [{
                'type': 'image',
                'image': self._first_frame_pil,
            }, {
                'type': 'text',
                'text': prompt
            }]
        }]

        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

        data = self.processor(
            text=[text],
            images=images,
            videos=videos,
            return_tensors='pt',
            **kwargs
        )

        # Add frames for SAM2
        frames = self._first_frame_processed.unsqueeze(0)  # (1, 1, 3, H, W)
        data['frames'] = [frames.squeeze(0).to(self.model.sam2.dtype)]  # (1, 3, H, W)
        data['frame_size'] = [self._frame_size]

        # Generate response
        with torch.no_grad():
            output_ids = self.model.generate(
                **data.to(self.device),
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=None,
                max_new_tokens=512
            )

        # Check if segmentation was generated
        if hasattr(self.model, 'seg') and len(self.model.seg) > 0:
            # Get the first mask
            mask = self.model.seg[0]  # Shape: (1, N_frames, H, W)
            if mask.dim() == 4:
                mask = mask[0, 0]  # Get first object, first frame
            elif mask.dim() == 3:
                mask = mask[0]
            return mask

        return None

    def add_initial_mask(self, mask: torch.Tensor, obj_id: int = 0):
        """
        Add initial mask to SAM2 state for tracking.

        Args:
            mask: Binary mask tensor
            obj_id: Object ID for tracking
        """
        self.state_manager.add_initial_mask(mask, obj_id=obj_id, frame_idx=0)

    def process_new_frame(self, frame_tensor: torch.Tensor) -> Tuple[int, Optional[torch.Tensor]]:
        """
        Process a new frame and get propagated mask.

        Args:
            frame_tensor: Preprocessed frame tensor for SAM2

        Returns:
            Tuple of (frame_idx, mask_tensor)
        """
        # Add frame to state
        frame_idx = self.state_manager.add_new_frame(frame_tensor)

        # Propagate mask
        return self.state_manager.propagate_single_frame()

    def reset(self):
        """Reset for a new video."""
        self.state_manager.reset()
        self._first_frame_pil = None
        self._first_frame_processed = None
        self._frame_size = None

    @property
    def is_initialized(self) -> bool:
        """Check if initialized."""
        return self.state_manager.is_initialized
