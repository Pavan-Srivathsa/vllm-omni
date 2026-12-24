from __future__ import annotations

import os
from typing import Any

import torch

FISH_KVCACHE_SMALL_PATH_MAX_SEQ_LEN = 1024

_FISH_KVCACHE_ATTN_ENV = "VLLM_OMNI_FISH_KVCACHE_ATTN"
_ENABLED_VALUES = frozenset({"1", "true", "yes", "on", "required"})
_DISABLED_VALUES = frozenset({"0", "false", "no", "off", "disabled", "disable"})
_REQUIRED_VALUES = frozenset({"required"})


# ---------- the switch ----------
def is_fish_kvcache_attn_enabled() -> bool:
    value = os.environ.get(_FISH_KVCACHE_ATTN_ENV)
    if value is None:
        return True
    value = value.lower()
    if value in _DISABLED_VALUES:
        return False
    return value in _ENABLED_VALUES or value == ""


def is_fish_kvcache_attn_required() -> bool:
    return os.environ.get(_FISH_KVCACHE_ATTN_ENV, "").lower() in _REQUIRED_VALUES


# ---------- the guard ----------
def _is_sliding_window_disabled(sliding_window: Any) -> bool:
    # vLLM writes "no sliding window" as None or as (-1, -1)
    if sliding_window is None:
        return True
    if isinstance(sliding_window, (list, tuple)) and len(sliding_window) == 2:
        return int(sliding_window[0]) == -1 and int(sliding_window[1]) == -1
    return False


def can_use_fish_kvcache_attn(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor | None,
    seq_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    dcp_world_size: int,
    use_cascade: bool,
    alibi_slopes: Any,
    sliding_window: Any,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
) -> bool:
    if not is_fish_kvcache_attn_enabled():
        return False

    # only the simple case: one new token per request, no special features
    if max_query_len != 1 or use_cascade or dcp_world_size != 1:
        return False
    if block_table is None or alibi_slopes is not None or not _is_sliding_window_disabled(sliding_window):
        return False
    if output_scale is not None or output_block_scale is not None:
        return False

    # the tensors have the expected number of dimensions and rows
    if query.dim() != 3 or key_cache.dim() != 4 or value_cache.dim() != 4:
        return False
    if block_table.dim() != 2 or seq_lens.dim() != 1:
        return False
    if block_table.shape[0] != query.shape[0] or seq_lens.shape[0] != query.shape[0]:
        return False

    # head size 128, block size 16
    if query.shape[-1] != 128 or key_cache.shape[-1] != 128:
        return False
    if key_cache.shape[1] != 16:
        return False

    # half precision, and the same type everywhere
    if query.dtype not in (torch.float16, torch.bfloat16):
        return False
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        return False
    if block_table.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        return False

    # the length fits in the block table
    if max_seq_len <= 0:
        return False
    if max_seq_len > block_table.shape[1] * key_cache.shape[1]:
        return False

    # each tensor sits in memory in one unbroken piece
    return all(t.is_contiguous() for t in (query, key_cache, value_cache, block_table, seq_lens))