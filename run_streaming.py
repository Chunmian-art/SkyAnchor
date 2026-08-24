#!/usr/bin/env python
# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause license.
# Streaming video inference entry script for SkyAnchor

import argparse
import os
import re
import time
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from skyanchor.constants import SEG_TOKEN
from skyanchor.dataset.utils import process_vision_info
from skyanchor.model.builder import build_model
from skyanchor.streaming import (
    StreamingFrameProcessor,
    StreamingOutputHandler,
    create_video_source,
)
from skyanchor.utils.transforms import get_sam2_transform
from skyanchor.utils.visualizer import sample_color


# ============================================================================
# Memory Management Functions
# ============================================================================

def get_gpu_memory_usage() -> float:
    """
    Get current GPU memory usage ratio.

    Returns:
        float: Memory usage ratio (0-1), or 0 if CUDA is not available
    """
    if not torch.cuda.is_available():
        return 0.0

    allocated = torch.cuda.memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    return allocated / total if total > 0 else 0.0


def cleanup_old_frames(
    inference_state: dict,
    model,
    current_frame_idx: int,
    memory_frames: int,
    non_cond_window: int = 30,
    verbose: bool = False
) -> int:
    """
    Clean up old frames outside the sliding window to free GPU memory.

    Implements a sink + sliding window strategy inspired by streaming-vlm:
    - cached_features: sliding window of `memory_frames` (image backbone features)
    - non_cond_frame_outputs: sliding window of `non_cond_window` (mask memory)
    - cond_frame_outputs: NEVER cleaned (these are "sink" anchor frames from
      VLM re-inference, always attended to by SAM2)

    Args:
        inference_state: SAM2 inference state dictionary
        model: SkyAnchor model
        current_frame_idx: Current frame index being processed
        memory_frames: Number of frames to keep for cached_features
        non_cond_window: Number of non-conditioning frames to keep
        verbose: Whether to print cleanup logs

    Returns:
        int: Number of frames cleaned up
    """
    cleanup_threshold = current_frame_idx - memory_frames
    non_cond_threshold = current_frame_idx - non_cond_window

    if cleanup_threshold <= 0 and non_cond_threshold <= 0:
        return 0

    cleaned_count = 0

    # === Step 1: Clean up cached_features (image backbone features) ===
    if cleanup_threshold > 0:
        cached_features = inference_state.get("cached_features", {})
        frames_to_remove = [
            frame_idx for frame_idx in list(cached_features.keys())
            if frame_idx > 0 and frame_idx < cleanup_threshold
        ]

        for frame_idx in frames_to_remove:
            removed_data = cached_features.pop(frame_idx, None)
            if removed_data is not None:
                del removed_data
                cleaned_count += 1

    # === Step 2: Clean up non_cond_frame_outputs (mask memory sliding window) ===
    # Only evict non-conditioning frames outside the window.
    # cond_frame_outputs (VLM re-inference "sink" frames) are NEVER cleaned.
    non_cond_cleaned = 0
    if non_cond_threshold > 0:
        output_dict_per_obj = inference_state.get("output_dict_per_obj", {})
        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            non_cond_outputs = obj_output_dict.get("non_cond_frame_outputs", {})
            frames_to_remove = [
                frame_idx for frame_idx in list(non_cond_outputs.keys())
                if frame_idx > 0 and frame_idx < non_cond_threshold
            ]
            for frame_idx in frames_to_remove:
                non_cond_outputs.pop(frame_idx, None)
                non_cond_cleaned += 1

    # === Step 3: Release CUDA cache ===
    if cleaned_count > 0 or non_cond_cleaned > 0:
        torch.cuda.empty_cache()

        if verbose:
            gpu_usage = get_gpu_memory_usage() * 100
            n_cond = sum(
                len(obj.get("cond_frame_outputs", {}))
                for obj in inference_state.get("output_dict_per_obj", {}).values()
            )
            print(f"\nMemory cleanup: {cleaned_count} cached_features, "
                  f"{non_cond_cleaned} non_cond_frames removed. "
                  f"Sink (cond) frames: {n_cond}, GPU: {gpu_usage:.1f}%")

    # === Step 4: Verify first frame protection ===
    if 0 not in inference_state.get("cached_features", {}):
        print("ERROR: First frame cached features were accidentally deleted!")

    return cleaned_count + non_cond_cleaned


# A checkpoint must be supplied explicitly or through the environment.
DEFAULT_MODEL = os.environ.get('SKYANCHOR_MODEL')


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='SkyAnchor Streaming Video Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a video file
  python run_streaming.py --source video.mp4 --prompt "Segment the cat"

  # Use webcam (camera ID 0)
  python run_streaming.py --source 0 --prompt "Track the person"

  # Process RTSP stream
  python run_streaming.py --source rtsp://ip:port/stream --prompt "Segment the car"

  # Save output without display
  python run_streaming.py --source demo/highway.mp4 --prompt "Segment the vehicle" --output out.mp4 --no-display
        """
    )

    # Required arguments
    parser.add_argument(
        '--source', '-s',
        type=str,
        required=True,
        help='Video source: file path, camera ID (e.g., "0"), or stream URL (rtsp://...)'
    )
    parser.add_argument(
        '--prompt', '-p',
        type=str,
        required=True,
        help='Text prompt describing the object to segment'
    )

    # Model arguments
    parser.add_argument(
        '--model', '-m',
        type=str,
        default=DEFAULT_MODEL,
        required=DEFAULT_MODEL is None,
        help='Model path or Hugging Face ID (or set SKYANCHOR_MODEL)'
    )

    # Output arguments
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output video file path (optional, default: input_streaming.mp4)'
    )
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable real-time display window'
    )

    # Processing arguments
    parser.add_argument(
        '--fps',
        type=float,
        default=0,
        help='Target output FPS (0 = use source FPS, default: 0)'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=0,
        help='Maximum number of frames to process (0 = no limit, default: 0)'
    )
    parser.add_argument(
        '--skip-frames',
        type=int,
        default=0,
        help='Number of frames to skip between processing (default: 0)'
    )

    # Memory arguments
    parser.add_argument(
        '--memory-frames',
        type=int,
        default=64,
        help='Cached-feature window size (default: 64)'
    )
    parser.add_argument(
        '--offload-video',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Offload video frames to CPU (default: enabled)'
    )
    parser.add_argument(
        '--offload-state',
        action='store_true',
        default=False,
        help='Offload inference state to CPU (slower but saves GPU memory)'
    )
    parser.add_argument(
        '--adaptive-memory',
        action='store_true',
        default=False,
        help='Enable adaptive memory management based on GPU memory usage'
    )
    parser.add_argument(
        '--memory-threshold',
        type=float,
        default=0.9,
        help='GPU memory usage threshold for adaptive memory management (0-1, default: 0.9)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=False,
        help='Enable verbose logging for memory management'
    )

    # Visualization arguments
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Mask overlay transparency (0-1, default: 0.5)'
    )

    # VLM re-inference arguments
    parser.add_argument(
        '--reinference-interval',
        type=int,
        default=30,
        help='Re-invoke VLM every N frames to refresh segmentation (default: 30)'
    )
    parser.add_argument(
        '--no-reinference',
        action='store_true',
        default=False,
        help='Disable periodic VLM re-inference'
    )
    parser.add_argument(
        '--non-cond-window',
        type=int,
        default=30,
        help='Sliding window size for non-conditioning frame outputs (default: 30)'
    )

    return parser.parse_args()


def reinference_on_frame(
    model,
    processor,
    frame_rgb: np.ndarray,
    frame_tensor: torch.Tensor,
    frame_size: Tuple[int, int],
    prompt: str,
    device: torch.device
) -> Optional[torch.Tensor]:
    """
    Re-invoke VLM on a single frame to get a fresh seg_token.

    This is used periodically to refresh SAM2's conditioning, preventing
    tracking drift on long videos (inspired by streaming-vlm's sink concept).

    Args:
        model: SkyAnchor model
        processor: Model processor
        frame_rgb: Current frame as RGB numpy array
        frame_tensor: Current frame as SAM2-preprocessed tensor (1, 3, H, W)
        frame_size: Original frame size (height, width)
        prompt: Text prompt for segmentation
        device: Computation device

    Returns:
        seg_token tensor, or None if failed
    """
    frame_pil = Image.fromarray(frame_rgb)

    messages = [{
        'role': 'user',
        'content': [{
            'type': 'image',
            'image': frame_pil,
        }, {
            'type': 'text',
            'text': prompt
        }]
    }]

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

    data = processor(
        text=[text],
        images=images,
        videos=videos,
        return_tensors='pt',
        **kwargs
    )

    data['frames'] = [frame_tensor.to(model.sam2.dtype)]
    data['frame_size'] = [frame_size]

    with torch.no_grad():
        model.generate(
            **data.to(device),
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            repetition_penalty=None,
            max_new_tokens=512
        )

    if hasattr(model, 'seg_tokens') and len(model.seg_tokens) > 0:
        return model.seg_tokens[0]

    return None


def generate_initial_mask_from_prompt(
    model,
    processor,
    sam2_transform,
    first_frame_pil: Image.Image,
    first_frame_tensor: torch.Tensor,
    frame_size: Tuple[int, int],
    prompt: str,
    device: torch.device
) -> Optional[torch.Tensor]:
    """
    Generate an initial segmentation mask with the vision-language model.

    Args:
        model: SkyAnchor model
        processor: Model processor
        sam2_transform: SAM2 transform
        first_frame_pil: First frame as PIL Image
        first_frame_tensor: First frame as tensor for SAM2
        frame_size: Original frame size (height, width)
        prompt: Text prompt for segmentation
        device: Computation device

    Returns:
        Initial mask tensor or None if failed
    """
    # Build message for single image
    messages = [{
        'role': 'user',
        'content': [{
            'type': 'image',
            'image': first_frame_pil,
        }, {
            'type': 'text',
            'text': prompt
        }]
    }]

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

    data = processor(
        text=[text],
        images=images,
        videos=videos,
        return_tensors='pt',
        **kwargs
    )

    # Prepare frames for SAM2
    # first_frame_tensor should be (1, 3, H, W)
    data['frames'] = [first_frame_tensor.to(model.sam2.dtype)]
    data['frame_size'] = [frame_size]

    # Generate response
    print("Generating initial segmentation...")
    with torch.no_grad():
        output_ids = model.generate(
            **data.to(device),
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            repetition_penalty=None,
            max_new_tokens=512
        )

    # Decode response
    output_ids = output_ids[0, data.input_ids.size(1):]
    if output_ids[-1] == processor.tokenizer.eos_token_id:
        output_ids = output_ids[:-1]

    response = processor.decode(output_ids, clean_up_tokenization_spaces=False)
    response = response.replace(f' {SEG_TOKEN}', SEG_TOKEN).replace(f'{SEG_TOKEN} ', SEG_TOKEN)
    print(f"Model response: {response}")

    # Extract seg_token and mask from model
    if hasattr(model, 'seg_tokens') and len(model.seg_tokens) > 0:
        seg_token = model.seg_tokens[0]  # (1, hidden_tokens, dim)
        mask = model.seg[0]  # (1, N_frames, H, W)
        # Get first frame mask for visualization
        if mask.dim() == 4:
            mask = mask[0, 0]  # (H, W)
        elif mask.dim() == 3:
            mask = mask[0]
        print(f"Initial mask generated with shape: {mask.shape}")
        return mask, seg_token

    print("Warning: No segmentation mask generated from prompt")
    return None, None


def streaming_inference_loop(
    model,
    processor,
    sam2_transform,
    frame_processor: StreamingFrameProcessor,
    video_source,
    output_handler: StreamingOutputHandler,
    initial_mask: torch.Tensor,
    seg_token: torch.Tensor,
    prompt: str,
    args
):
    """
    Main streaming inference loop with VLM re-inference and memory management.

    Implements sink + sliding window strategy:
    - VLM re-inference every `reinference_interval` frames creates conditioning
      frames (sinks) that SAM2 always attends to
    - non_cond_frame_outputs are bounded by sliding window
    - cached_features are bounded by memory_frames window
    """
    device = next(model.parameters()).device
    dtype = model.sam2.dtype

    # Read first frame for initialization
    success, first_frame_np = video_source.read_frame()
    if not success:
        raise RuntimeError("Failed to read first frame")

    # Convert BGR to RGB
    import cv2
    first_frame_rgb = cv2.cvtColor(first_frame_np, cv2.COLOR_BGR2RGB)
    frame_size = (first_frame_rgb.shape[0], first_frame_rgb.shape[1])  # (H, W)

    # Preprocess first frame for SAM2
    first_frame_tensor = frame_processor.process_frame(first_frame_rgb, dtype=dtype)

    # Initialize SAM2 inference state
    print("Initializing SAM2 streaming state...")
    inference_state = model.sam2.init_state(
        first_frame_tensor,
        frame_size=frame_size,
        offload_video_to_cpu=args.offload_video,
        offload_state_to_cpu=args.offload_state
    )

    # Add initial segmentation using hidden state (same as run.py)
    print("Adding initial hidden state to SAM2 state...")
    model.sam2.add_new_hidden_state(
        inference_state,
        frame_idx=0,
        obj_id=0,
        hidden=seg_token
    )

    # Get first frame mask via propagation (consistent with run.py)
    initial_mask_np = None
    for out_frame_idx, out_obj_ids, out_masks in model.sam2.propagate_in_video(
        inference_state,
        start_frame_idx=0,
        max_frame_num_to_track=1,
        verbose=False
    ):
        if out_masks.dim() == 4:
            initial_mask_np = (out_masks[:, 0] > 0).cpu().numpy()
        else:
            initial_mask_np = (out_masks > 0).cpu().numpy()

    # Get colors for visualization
    colors = sample_color()
    output_handler.colors = colors

    # Output first frame with initial mask
    output_handler.output_frame(first_frame_rgb, initial_mask_np, alpha=args.alpha)

    # Main loop
    frame_idx = 1
    skip_counter = 0

    # Determine re-inference settings
    reinference_interval = 0 if args.no_reinference else args.reinference_interval

    print(f"\nStarting streaming inference...")
    print(f"Video offload to CPU: {args.offload_video}")
    print(f"Memory frames limit: {args.memory_frames}")
    print(f"Non-cond window: {args.non_cond_window}")
    if reinference_interval > 0:
        print(f"VLM re-inference: every {reinference_interval} frames")
    else:
        print(f"VLM re-inference: disabled")
    if args.adaptive_memory:
        print(f"Adaptive memory: enabled (threshold: {args.memory_threshold*100:.0f}%)")
    print(f"Press 'q' to quit\n")

    start_time = time.time()

    while True:
        # Check stopping conditions
        if output_handler.check_should_stop():
            print("\nUser requested stop")
            break

        if args.max_frames > 0 and frame_idx >= args.max_frames:
            print(f"\nReached maximum frame limit ({args.max_frames})")
            break

        # Read next frame
        success, frame_np = video_source.read_frame()
        if not success:
            print("\nEnd of video stream")
            break

        # Skip frames if requested
        if args.skip_frames > 0:
            skip_counter += 1
            if skip_counter <= args.skip_frames:
                continue
            skip_counter = 0

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_np, cv2.COLOR_BGR2RGB)

        # Preprocess frame for SAM2
        frame_tensor = frame_processor.process_frame(frame_rgb, dtype=dtype)

        # Add frame to inference state and compute features
        # Update images in state
        current_images = inference_state["images"]
        stored_frame = frame_tensor.cpu() if args.offload_video else frame_tensor
        inference_state["images"] = torch.cat([current_images, stored_frame], dim=0)
        inference_state["num_frames"] = len(inference_state["images"])

        # Compute and cache features for the new frame
        # This is essential for propagate_in_video to work correctly
        # Ensure frame tensor has correct dtype (BFloat16) to match model weights
        frame_tensor_device = frame_tensor.to(device=inference_state["device"], dtype=dtype)
        with torch.no_grad():
            backbone_out = model.sam2.forward_image(frame_tensor_device)

        # Cache the features for the new frame
        # backbone_out contains 'backbone_fpn' and 'vision_pos_enc' as lists
        # We need to cache them in the same format as _get_image_feature expects
        inference_state["cached_features"][frame_idx] = (
            frame_tensor_device,
            {
                "backbone_fpn": [feat for feat in backbone_out["backbone_fpn"]],
                "vision_pos_enc": [pos for pos in backbone_out["vision_pos_enc"]],
            }
        )

        # === VLM Re-inference: Create new conditioning (sink) frames ===
        # Periodically re-invoke VLM to get fresh seg_token and inject as
        # conditioning frame. SAM2 always attends to cond frames, preventing
        # tracking drift on long videos.
        if (reinference_interval > 0
                and frame_idx > 0
                and frame_idx % reinference_interval == 0):
            print(f"\n[Re-inference] Running VLM on frame {frame_idx}...")
            new_seg_token = reinference_on_frame(
                model=model,
                processor=processor,
                frame_rgb=frame_rgb,
                frame_tensor=frame_tensor,
                frame_size=frame_size,
                prompt=prompt,
                device=device
            )
            if new_seg_token is not None:
                model.sam2.add_new_hidden_state(
                    inference_state,
                    frame_idx=frame_idx,
                    obj_id=0,
                    hidden=new_seg_token
                )
                print(f"[Re-inference] New conditioning frame added at frame {frame_idx}")
            else:
                print(f"[Re-inference] Warning: failed to generate seg_token at frame {frame_idx}")

        # === Memory Management: Sliding Window Cleanup ===
        # Clean up old frames outside the memory window to prevent GPU OOM
        if frame_idx > args.memory_frames:
            effective_memory_frames = args.memory_frames

            # Adaptive memory management: reduce window size if GPU memory is high
            if args.adaptive_memory:
                gpu_usage = get_gpu_memory_usage()
                if gpu_usage > args.memory_threshold:
                    # Reduce effective window size by half under memory pressure
                    effective_memory_frames = max(4, args.memory_frames // 2)
                    if args.verbose:
                        print(f"\nAdaptive memory: GPU usage {gpu_usage*100:.1f}% > threshold, "
                              f"reducing window to {effective_memory_frames} frames")

            cleanup_old_frames(
                inference_state=inference_state,
                model=model,
                current_frame_idx=frame_idx,
                memory_frames=effective_memory_frames,
                non_cond_window=args.non_cond_window,
                verbose=args.verbose
            )

        # Propagate mask to current frame
        pred_masks = []
        for out_frame_idx, out_obj_ids, out_masks in model.sam2.propagate_in_video(
            inference_state,
            start_frame_idx=frame_idx,
            max_frame_num_to_track=1,
            verbose=False
        ):
            pred_masks.append(out_masks)

        # Get mask for current frame
        if pred_masks:
            current_mask = pred_masks[-1]  # (num_objs, 1, H, W)
            if current_mask.dim() == 4:
                current_mask = current_mask[:, 0]  # (num_objs, H, W)

            # Convert to numpy for visualization
            mask_np = (current_mask > 0).cpu().numpy()
        else:
            mask_np = None

        # Output frame with mask
        if not output_handler.output_frame(frame_rgb, mask_np, alpha=args.alpha):
            break

        frame_idx += 1

        # Print progress
        if frame_idx % 30 == 0:
            elapsed = time.time() - start_time
            fps = frame_idx / elapsed
            gpu_usage = get_gpu_memory_usage() * 100
            print(f"Processed {frame_idx} frames ({fps:.2f} FPS, GPU: {gpu_usage:.1f}%)", end='\r')

    # Print final stats
    elapsed = time.time() - start_time
    fps = frame_idx / elapsed if elapsed > 0 else 0
    gpu_usage = get_gpu_memory_usage() * 100
    print(f"\n\nProcessed {frame_idx} frames in {elapsed:.2f}s ({fps:.2f} FPS)")
    print(f"Final GPU memory usage: {gpu_usage:.1f}%")


def main():
    """Main entry point for streaming inference."""
    args = parse_args()

    print("=" * 60)
    print("SkyAnchor Streaming Video Inference")
    print("=" * 60)

    # Initialize model
    print(f"\nLoading model from: {args.model}")
    model, processor = build_model(args.model, attn_implementation='sdpa')
    device = next(model.parameters()).device
    print(f"Model loaded on device: {device}")

    # Get SAM2 transform
    sam2_transform = get_sam2_transform(model.config.sam2_image_size)
    frame_processor = StreamingFrameProcessor(
        image_size=model.config.sam2_image_size,
        device=device
    )

    # Initialize video source
    print(f"\nOpening video source: {args.source}")
    video_source = create_video_source(args.source)

    if not video_source.is_opened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    print(f"Video properties:")
    print(f"  - Size: {video_source.width}x{video_source.height}")
    print(f"  - FPS: {video_source.fps:.2f}")
    if video_source.frame_count > 0:
        print(f"  - Frames: {video_source.frame_count}")

    # Determine output FPS
    output_fps = args.fps if args.fps > 0 else video_source.fps
    if output_fps <= 0:
        output_fps = 30.0

    # Determine output path
    output_path = args.output
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(args.source))[0]
        if args.source.isdigit() or args.source.startswith(('rtsp://', 'rtmp://', 'http://')):
            base_name = 'stream'
        output_path = f"{base_name}_streaming.mp4"

    # Read first frame for initial mask generation
    print(f"\nReading first frame...")
    success, first_frame_np = video_source.read_frame()
    if not success:
        raise RuntimeError("Failed to read first frame from video source")

    import cv2
    first_frame_rgb = cv2.cvtColor(first_frame_np, cv2.COLOR_BGR2RGB)
    first_frame_pil = Image.fromarray(first_frame_rgb)
    frame_size = (first_frame_rgb.shape[0], first_frame_rgb.shape[1])  # (H, W)

    # Preprocess first frame for SAM2
    first_frame_tensor = frame_processor.process_frame(first_frame_rgb, dtype=model.sam2.dtype)

    # Generate initial mask from prompt
    print(f"\nPrompt: {args.prompt}")
    initial_mask, seg_token = generate_initial_mask_from_prompt(
        model=model,
        processor=processor,
        sam2_transform=sam2_transform,
        first_frame_pil=first_frame_pil,
        first_frame_tensor=first_frame_tensor,
        frame_size=frame_size,
        prompt=args.prompt,
        device=device
    )

    if initial_mask is None or seg_token is None:
        print("Error: Failed to generate initial segmentation mask")
        return 1

    # Reset video source to start (seek back if possible)
    if hasattr(video_source, 'seek'):
        video_source.seek(0)
    else:
        # Re-open video source
        video_source.release()
        video_source = create_video_source(args.source)

    # Initialize output handler
    output_handler = StreamingOutputHandler(
        output_path=output_path,
        display=not args.no_display,
        fps=output_fps,
        frame_size=(video_source.width, video_source.height)
    )

    try:
        # Run streaming inference loop
        streaming_inference_loop(
            model=model,
            processor=processor,
            sam2_transform=sam2_transform,
            frame_processor=frame_processor,
            video_source=video_source,
            output_handler=output_handler,
            initial_mask=initial_mask,
            seg_token=seg_token,
            prompt=args.prompt,
            args=args
        )
    finally:
        # Cleanup
        output_handler.release()
        video_source.release()

    print(f"\n✅ Success! Output saved to: {output_path}")
    return 0


if __name__ == '__main__':
    exit(main())
