# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchCropper:
    """
    Crop a high-resolution frame into a regular grid of patches.
    Each patch size is kept ≤ max_patch_size and divisible by 14 (ViT patch size).
    """

    def __init__(self, max_patch_size=960, patch_size=14):
        self.max_patch_size = max_patch_size
        self.patch_size = patch_size
        # ViT spatial merge requires token grid H/W to be even,
        # so patch pixel size must be divisible by 14*2 = 28
        self.align_size = patch_size * 2

    def compute_grid(self, height, width):
        """
        Compute the crop grid for a given resolution.

        Returns:
            n_rows, n_cols: grid dimensions
            patch_h, patch_w: per-patch pixel size (divisible by 28)
        """
        n_rows = math.ceil(height / self.max_patch_size)
        n_cols = math.ceil(width / self.max_patch_size)

        # round up to multiple of align_size (28) so token grid is always even
        patch_h = math.ceil(height / n_rows / self.align_size) * self.align_size
        patch_w = math.ceil(width / n_cols / self.align_size) * self.align_size

        return n_rows, n_cols, patch_h, patch_w

    def crop(self, frames):
        """
        Crop frames into patches.

        Args:
            frames: (T, H, W, C) or (T, C, H, W) tensor

        Returns:
            patches: list of (T, C, patch_h, patch_w) tensors
            grid_info: dict with grid metadata
        """
        if frames.dim() == 4 and frames.shape[-1] in (1, 3):
            # (T, H, W, C) -> (T, C, H, W)
            frames = frames.permute(0, 3, 1, 2)

        T, C, H, W = frames.shape
        n_rows, n_cols, patch_h, patch_w = self.compute_grid(H, W)

        patches = []
        for r in range(n_rows):
            for c in range(n_cols):
                y0 = r * patch_h
                x0 = c * patch_w
                y1 = min(y0 + patch_h, H)
                x1 = min(x0 + patch_w, W)

                patch = frames[:, :, y0:y1, x0:x1].contiguous()

                # pad to exact patch size if at boundary
                if patch.shape[2] < patch_h or patch.shape[3] < patch_w:
                    patch = F.pad(patch, (0, patch_w - patch.shape[3], 0, patch_h - patch.shape[2]))

                patches.append(patch)

        grid_info = dict(
            n_rows=n_rows,
            n_cols=n_cols,
            patch_h=patch_h,
            patch_w=patch_w,
            orig_h=H,
            orig_w=W,
            token_h=patch_h // self.patch_size,
            token_w=patch_w // self.patch_size)

        return patches, grid_info


class TokenRouter(nn.Module):
    """
    Token Router for selective merging of ViT output tokens.

    Strategy: fixed 2×2 block softmax-weighted merge (compression ratio 1/4).
    Within each 2×2 block, tokens are weighted by learned importance scores
    and merged into a single token. High-score tokens contribute more,
    low-score tokens are "absorbed".

    This is fully differentiable (softmax weighting), stable to train,
    and produces a fixed output size for reliable LLM token count alignment.
    """

    def __init__(self, hidden_dim=1152, merge_size=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.merge_size = merge_size

        # importance scoring network (lightweight)
        self.score_net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # merge projection (project weighted-sum back to original dim)
        self.merge_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, tokens, grid_h, grid_w):
        """
        Args:
            tokens: (N, dim) all ViT tokens for one temporal step
            grid_h: int, token grid height
            grid_w: int, token grid width

        Returns:
            merged: (M, dim) merged tokens, M = (grid_h//k) * (grid_w//k)
            scores: (N, 1) importance scores for each input token
            merge_info: dict with output grid dimensions
        """
        dim = tokens.shape[-1]
        k = self.merge_size

        # 1. compute importance scores
        scores = self.score_net(tokens)  # (N, 1)

        # 2. reshape to spatial grid
        h_out = grid_h // k
        w_out = grid_w // k

        # trim to exact multiple of k
        tokens_2d = tokens.view(grid_h, grid_w, dim)[:h_out * k, :w_out * k]
        scores_2d = scores.view(grid_h, grid_w, 1)[:h_out * k, :w_out * k]

        # 3. reshape into blocks: (h_out, k, w_out, k, dim) -> (h_out, w_out, k*k, dim)
        tokens_blocks = tokens_2d.reshape(h_out, k, w_out, k, dim)
        tokens_blocks = tokens_blocks.permute(0, 2, 1, 3, 4).reshape(h_out * w_out, k * k, dim)

        scores_blocks = scores_2d.reshape(h_out, k, w_out, k, 1)
        scores_blocks = scores_blocks.permute(0, 2, 1, 3, 4).reshape(h_out * w_out, k * k, 1)

        # 4. softmax-weighted merge within each block
        weights = torch.softmax(scores_blocks, dim=1)  # (M, 4, 1)
        merged = (tokens_blocks * weights).sum(dim=1)   # (M, dim)

        # 5. project
        merged = self.merge_proj(merged)  # (M, dim)

        merge_info = dict(h_out=h_out, w_out=w_out, k=k)
        return merged, scores, merge_info


def router_aux_loss(scores_list, label_mask, grid_infos):
    """
    Auxiliary BCE loss to guide Router scores using GT mask.

    Tokens that overlap with the GT mask should have higher scores.
    Weight is kept low (called with config.router_aux_weight) to avoid
    the Router overfitting to "only keep target region".

    Args:
        scores_list: list of (N_t, 1) tensors, one per temporal step
        label_mask: list of (T, num_objs, H, W) tensors (one per batch item)
        grid_infos: list of merge_info dicts with 'h_out', 'w_out', 'k'

    Returns:
        loss: scalar BCE loss
    """
    if len(scores_list) == 0:
        if label_mask is not None and len(label_mask) > 0:
            return label_mask[0].new_tensor(0.0, dtype=torch.float32)
        return torch.tensor(0.0)
    if label_mask is None:
        return scores_list[0].new_tensor(0.0)

    # flatten label_mask list: concatenate all batch items along temporal dim
    # each item: (T_i, num_objs, H, W) -> collapse objects -> (T_i, H, W)
    all_masks = []
    for mask in label_mask:
        all_masks.append(mask.any(dim=1).float())  # (T_i, H, W)
    target_mask = torch.cat(all_masks, dim=0)  # (total_T, H, W)

    total_loss = 0.0
    count = 0

    for t, (scores, merge_info) in enumerate(zip(scores_list, grid_infos)):
        if t >= target_mask.size(0):
            break

        # Router output grid: h_out × w_out (after 2×2 merge)
        # But scores are for the input grid: h_out*k × w_out*k
        k = merge_info['k']
        score_h = merge_info['h_out'] * k
        score_w = merge_info['w_out'] * k

        mask_t = target_mask[t:t + 1, None]  # (1, 1, H, W)
        # resize to score grid using max_pool to preserve small objects
        mask_downsampled = F.adaptive_max_pool2d(mask_t, (score_h, score_w))
        mask_flat = mask_downsampled.view(-1)  # (N_t,)

        # match sizes (scores might be trimmed at borders)
        n = min(scores.size(0), mask_flat.size(0))
        loss = F.binary_cross_entropy_with_logits(
            scores[:n, 0],
            mask_flat[:n],
            reduction='mean')

        total_loss += loss
        count += 1

    return total_loss / max(count, 1)
