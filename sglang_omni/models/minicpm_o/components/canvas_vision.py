# SPDX-License-Identifier: Apache-2.0
"""Vision tower iteration with the MiniCPM-o 5 window merge inserted.

The tower runs one stack of encoder layers, but this checkpoint merges patches
partway up it: after layer six the tokens are reordered into windows, attended
inside each window, and folded four to one. Every later layer therefore sees a
shorter sequence per image, so the attention metadata is rebuilt at that point
rather than computed once for the whole stack.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    prepare_vision_attention_metadata,
)
from sglang.srt.models.idefics2 import Idefics2VisionMLP

from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
    image_patch_offsets,
    merge_window_patches,
    window_attention_layout,
)

INSERT_LAYER_ID = 6
"""Layer after which this checkpoint's tower merges patches."""


class WindowMergeBlock(nn.Module):
    """Window attention plus a window-sized merge, replacing one tower layer."""

    def __init__(self, config: object) -> None:
        super().__init__()
        embed_dim = config.hidden_size
        self.embed_dim = embed_dim
        self.merge_kernel = (2, 2)
        self.self_attn = VisionAttention(
            embed_dim=embed_dim,
            num_heads=config.num_attention_heads,
            projection_size=embed_dim,
            use_qkv_parallel=True,
            dropout=config.attention_dropout,
            softmax_in_single_precision=True,
            flatten_batch=False,
        )
        self.layer_norm1 = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        # note (MayDomine): The reference merger loads both modules from the inserted
        # tower layer but never runs them in forward; they stay so checkpoint loading
        # matches the module tree.
        self.mlp = Idefics2VisionMLP(config)
        self.layer_norm2 = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        merged_dim = embed_dim * self.merge_kernel[0] * self.merge_kernel[1]
        merged_intermediate = (
            config.intermediate_size * self.merge_kernel[0] * self.merge_kernel[1]
        )
        self.pre_norm = nn.LayerNorm(merged_dim, eps=1e-6)
        self.linear_1 = nn.Linear(merged_dim, merged_intermediate)
        self.linear_2 = nn.Linear(merged_intermediate, embed_dim)
        self.act = nn.GELU(approximate="tanh")

    def forward(
        self,
        hidden_states: torch.Tensor,
        tgt_sizes: torch.Tensor,
        image_offsets: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the merged tokens, their new patch grids and their offsets."""
        residual = hidden_states
        normalized = self.layer_norm1(hidden_states)

        window_index, window_lengths, longest_window = window_attention_layout(
            tgt_sizes, self.merge_kernel
        )
        windowed = normalized[:, window_index, :]
        # note (MayDomine): Pack every window into one varlen attention call; the
        # cu_seqlens boundaries keep windows from attending across one another.
        cu_seqlens = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.cumsum(window_lengths, dim=0, dtype=torch.int32),
            ]
        )
        attended = self.self_attn(
            windowed,
            cu_seqlens=cu_seqlens,
            forward_metadata=prepare_vision_attention_metadata(
                cu_seqlens, device=device, max_seqlen=longest_window
            ),
        )
        hidden_states = residual + attended[:, torch.argsort(window_index), :]

        merged_rows, new_tgt_sizes = merge_window_patches(
            hidden_states, tgt_sizes, image_offsets, self.merge_kernel
        )
        outputs = [
            self.linear_2(self.act(self.linear_1(self.pre_norm(flat)))) + mean
            for flat, mean in merged_rows
        ]
        return (
            torch.cat(outputs, dim=0).unsqueeze(0),
            new_tgt_sizes,
            image_patch_offsets(new_tgt_sizes),
        )


def run_tower_with_insert(
    layers: nn.ModuleList,
    packed: torch.Tensor,
    tgt_sizes: torch.Tensor,
    image_offsets: torch.Tensor,
    block: WindowMergeBlock | None,
    insert_layer_id: int = INSERT_LAYER_ID,
) -> torch.Tensor:
    """Run the tower layers, merging patches after the configured layer."""
    hidden_states = packed
    cu_seqlens = image_offsets
    device = packed.device
    metadata = prepare_vision_attention_metadata(
        cu_seqlens, device=device, max_seqlen=int(torch.diff(cu_seqlens).max())
    )
    for index, layer in enumerate(layers):
        hidden_states = layer(
            hidden_states, cu_seqlens=cu_seqlens, forward_metadata=metadata
        )
        if block is not None and index == insert_layer_id:
            hidden_states, tgt_sizes, image_offsets = block(
                hidden_states, tgt_sizes, image_offsets, device
            )
            cu_seqlens = image_offsets
            # note (MayDomine): the sequence each later layer attends over shrank, so the
            # metadata computed for the full patch grids no longer describes it.
            metadata = prepare_vision_attention_metadata(
                cu_seqlens, device=device, max_seqlen=int(torch.diff(cu_seqlens).max())
            )
        else:
            pass
    return hidden_states


class DownsampleMLP(nn.Module):
    """One 2x2 merge step: normalize the flattened window, then project it."""

    def __init__(self, hidden_size: int, output_size: int) -> None:
        super().__init__()
        merged_dim = hidden_size * 4
        self.pre_norm = nn.LayerNorm(merged_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(merged_dim, merged_dim),
            nn.GELU(),
            nn.Linear(merged_dim, output_size),
        )


class CanvasPatchMerger(nn.Module):
    """Final downsample from the vision width to the language width.

    The checkpoint keeps it as a single-entry module list, so the names line up
    with resampler.mlp.0.* without a translation table.
    """

    def __init__(self, hidden_size: int, llm_embed_dim: int) -> None:
        super().__init__()
        self.mlp = nn.ModuleList([DownsampleMLP(hidden_size, llm_embed_dim)])

    def forward(self, rows: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        step = self.mlp[0]
        outputs = [step.mlp(step.pre_norm(flat)) for flat, _ in rows]
        return torch.cat(outputs, dim=0)
