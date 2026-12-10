# SPDX-License-Identifier: Apache-2.0
"""Window layout and patch merging for the MiniCPM-o 5 vision tower.

The hybrid vision tower attends within small windows and merges every window
into one token, so a slice's patch grid shrinks by the window size at that
point instead of at the end of the tower.
"""

from __future__ import annotations

import torch

WINDOW_KERNEL = (2, 2)
"""Attention window and merge kernel of the inserted vision block."""


def _as_int(value: object) -> int:
    return int(value.item() if hasattr(value, "item") else value)


def window_attention_layout(
    tgt_sizes: torch.Tensor,
    window_kernel: tuple[int, int] = WINDOW_KERNEL,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return the reordering index, its cu_seqlens and the tokens per window.

    Each image contributes num_windows segments of window_h * window_w tokens,
    laid out row by row, so attention runs inside a window rather than across
    the whole slice.
    """
    window_h, window_w = window_kernel
    tokens_per_window = window_h * window_w
    device = tgt_sizes.device
    indices: list[torch.Tensor] = []
    cu_seqlens = [0]
    offset = 0
    for height, width in tgt_sizes:
        height = _as_int(height)
        width = _as_int(width)
        if height % window_h != 0 or width % window_w != 0:
            raise ValueError(
                f"patch grid {height}x{width} is not divisible by the window "
                f"{window_h}x{window_w}"
            )
        else:
            pass
        grid = torch.arange(height * width, device=device).reshape(height, width)
        rows = height // window_h
        columns = width // window_w
        windows = grid.reshape(rows, window_h, columns, window_w)
        windows = windows.permute(0, 2, 1, 3).reshape(rows * columns, tokens_per_window)
        indices.append(windows.reshape(-1) + offset)
        windows_per_image = rows * columns
        cu_seqlens.extend(
            (
                torch.arange(1, windows_per_image + 1) * tokens_per_window
                + cu_seqlens[-1]
            ).tolist()
        )
        offset += height * width
    return (
        torch.cat(indices),
        torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
        tokens_per_window,
    )


def image_patch_offsets(tgt_sizes: torch.Tensor) -> torch.Tensor:
    """Return the patch offsets between images, one entry more than the image count."""
    counts = tgt_sizes[:, 0].to(torch.int64) * tgt_sizes[:, 1].to(torch.int64)
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=tgt_sizes.device),
            counts.cumsum(0).to(torch.int32),
        ]
    )


def merge_window_patches(
    hidden_states: torch.Tensor,
    tgt_sizes: torch.Tensor,
    image_offsets: torch.Tensor,
    merge_kernel: tuple[int, int] = WINDOW_KERNEL,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Flatten each merge window into one row and return the new patch grids.

    The merged row keeps the window mean as a residual, so the block adds
    detail rather than replacing what the tower already encoded.
    """
    merge_h, merge_w = merge_kernel
    merged: list[tuple[torch.Tensor, torch.Tensor]] = []
    new_sizes = torch.zeros_like(tgt_sizes)
    for index, (height, width) in enumerate(tgt_sizes):
        height = _as_int(height)
        width = _as_int(width)
        if height % merge_h != 0 or width % merge_w != 0:
            raise ValueError(
                f"patch grid {height}x{width} is not divisible by the merge "
                f"{merge_h}x{merge_w}"
            )
        else:
            pass
        patch = hidden_states[0, image_offsets[index] : image_offsets[index + 1], :]
        hidden_dim = patch.shape[-1]
        rows = height // merge_h
        columns = width // merge_w
        windowed = patch.reshape(rows, merge_h, columns, merge_w, hidden_dim).permute(
            0, 2, 1, 3, 4
        )
        flat = windowed.reshape(rows * columns, merge_h * merge_w * hidden_dim)
        residual = windowed.reshape(rows * columns, merge_h * merge_w, hidden_dim).mean(
            dim=1
        )
        merged.append((flat, residual))
        new_sizes[index, :2] = torch.tensor(
            [rows, columns], dtype=new_sizes.dtype, device=new_sizes.device
        )
    return merged, new_sizes
