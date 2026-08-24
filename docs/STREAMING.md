# Streaming inference

`run_streaming.py` accepts video files, camera IDs, and RTSP/HTTP streams. It
uses the language model on the first frame, tracks with SAM 2, and can
periodically refresh the target with another language-model pass.

## Example

```bash
python run_streaming.py \
  --source input.mp4 \
  --prompt "segment the white car" \
  --model /path/to/checkpoint \
  --reinference-interval 30 \
  --memory-frames 64 \
  --non-cond-window 30 \
  --output outputs/white-car.mp4 \
  --no-display
```

Important controls:

| Option | Default | Meaning |
| --- | ---: | --- |
| `--reinference-interval` | 30 | Refresh the language-conditioned anchor every N processed frames. |
| `--no-reinference` | off | Disable periodic refresh. |
| `--memory-frames` | 64 | Window for selected cached image features. |
| `--non-cond-window` | 30 | Window for non-condition SAM 2 outputs. |
| `--offload-video` / `--no-offload-video` | on | Store video tensors on CPU or the compute device. |
| `--offload-state` | off | Offload inference state to CPU. |
| `--adaptive-memory` | off | Trigger cleanup based on GPU utilization. |
| `--skip-frames` | 0 | Skip input frames between processed frames. |
| `--max-frames` | 0 | Stop after N frames; zero means no explicit limit. |

## Memory behavior

The implementation evicts old `cached_features` entries and
`non_cond_frame_outputs`, while keeping frame zero and all refreshed
`cond_frame_outputs` as anchors. Other state, including retained images and
condition anchors, can continue to grow. Treat the window settings as partial
memory controls, not a strict constant-memory guarantee.
