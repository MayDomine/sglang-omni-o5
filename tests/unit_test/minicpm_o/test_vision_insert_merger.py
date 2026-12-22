# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniCPM-o 5.5 window layout and patch merging."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
    image_patch_offsets,
    merge_window_patches,
    window_attention_layout,
)

# One 448-pixel image at patch 14 gives a 32 by 32 patch grid, the shape a single slice produces.
SLICE_GRID = (32, 32)


def test_window_layout_reorders_each_two_by_two_window() -> None:
    index, cu_seqlens, tokens_per_window = window_attention_layout(
        torch.tensor([SLICE_GRID])
    )
    assert tokens_per_window == 4
    assert index.shape == (32 * 32,)
    # The first window holds the four patches at the top left, row major.
    assert index[:4].tolist() == [0, 1, 32, 33]
    assert index[4:8].tolist() == [2, 3, 34, 35]


def test_window_layout_counts_one_segment_per_window() -> None:
    _, lengths, longest = window_attention_layout(torch.tensor([SLICE_GRID]))
    windows = (SLICE_GRID[0] // 2) * (SLICE_GRID[1] // 2)
    assert lengths.shape == (windows,)
    assert lengths.unique().tolist() == [4]
    assert longest == 4


def test_window_layout_keeps_a_ragged_edge_window_shorter() -> None:
    index, lengths, longest = window_attention_layout(torch.tensor([(5, 5)]))
    # Three windows per row: two full and a narrow last column, then a shorter last row.
    assert lengths.tolist() == [4, 4, 2, 4, 4, 2, 2, 2, 1]
    assert longest == 4
    assert index.numel() == 25


def test_window_layout_offsets_the_second_image() -> None:
    index, lengths, _ = window_attention_layout(torch.tensor([SLICE_GRID, (16, 32)]))
    first = SLICE_GRID[0] * SLICE_GRID[1]
    assert int(index[first]) == first
    assert int(lengths.sum()) == first + 16 * 32


def test_window_layout_accepts_a_grid_that_does_not_fill_windows() -> None:
    _, lengths, _ = window_attention_layout(torch.tensor([(31, 32)]))
    assert int(lengths.sum()) == 31 * 32


def test_merge_returns_one_row_per_window_and_the_new_grid() -> None:
    tgt_sizes = torch.tensor([SLICE_GRID])
    hidden = torch.zeros(1, 32 * 32, 8)
    merged, new_sizes = merge_window_patches(
        hidden, tgt_sizes, image_patch_offsets(tgt_sizes)
    )
    flat, residual = merged[0]
    assert flat.shape == (16 * 16, 2 * 2 * 8)
    assert residual.shape == (16 * 16, 8)
    assert new_sizes.tolist() == [[16, 16]]


def test_merge_keeps_window_order_and_takes_the_window_mean() -> None:
    tgt_sizes = torch.tensor([SLICE_GRID])
    hidden = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 32 * 32, 1)
    merged, _ = merge_window_patches(hidden, tgt_sizes, image_patch_offsets(tgt_sizes))
    flat, residual = merged[0]
    # The first window covers patches 0, 1, 32, 33.
    assert flat[0].tolist() == [0.0, 1.0, 32.0, 33.0]
    assert residual[0].tolist() == [16.5]


def test_merge_handles_two_images_with_different_grids() -> None:
    tgt_sizes = torch.tensor([SLICE_GRID, (16, 32)])
    hidden = torch.zeros(1, 32 * 32 + 16 * 32, 8)
    merged, new_sizes = merge_window_patches(
        hidden, tgt_sizes, image_patch_offsets(tgt_sizes)
    )
    assert merged[0][0].shape == (16 * 16, 32)
    assert merged[1][0].shape == (8 * 16, 32)
    assert new_sizes.tolist() == [[16, 16], [8, 16]]


def test_merge_rejects_a_grid_that_does_not_fill_windows() -> None:
    with pytest.raises(ValueError):
        merge_window_patches(
            torch.zeros(1, 31 * 32, 8),
            torch.tensor([(31, 32)]),
            torch.tensor([0, 31 * 32], dtype=torch.int32),
        )
