from __future__ import annotations

import os
from typing import Any
import threading
import torch

FISH_KVCACHE_SMALL_PATH_MAX_SEQ_LEN = 1024
FISH_KVCACHE_LONG_SPLIT_TOKENS = 1024

_WORKSPACE_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_WORKSPACE_CACHE_LOCK = threading.Lock()

_FISH_KVCACHE_ATTN_ENV = "VLLM_OMNI_FISH_KVCACHE_ATTN"
_ENABLED_VALUES = frozenset({"1", "true", "yes", "on", "required"})
_DISABLED_VALUES = frozenset({"0", "false", "no", "off", "disabled", "disable"})
_REQUIRED_VALUES = frozenset({"required"})



def _triton_backend() -> Any:
    from vllm_omni.attention import fish_kvcache_triton

    return fish_kvcache_triton


def is_available() -> bool:            # is Triton installed and working?
    return _triton_backend().is_available()


def load_error() -> Exception | None:  # if not, what went wrong?
    return _triton_backend().load_error()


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
    if not is_available():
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

# ---------- the scratch space ----------
def _is_cuda_graph_capturing() -> bool:
    return bool(torch.cuda.is_current_stream_capturing())


def _raise_workspace_capture_miss() -> None:
    raise RuntimeError("Fish kvcache attention workspace was not prewarmed before CUDA graph capture")


def _get_decode_workspace(
    query: torch.Tensor,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, num_q_heads, head_dim = query.shape

    # short input: no shelf needed, use an empty one
    if int(max_seq_len) <= FISH_KVCACHE_SMALL_PATH_MAX_SEQ_LEN:
        key = (query.device.type, query.device.index, "empty")
        partial_shapes = ((0,), (0,), (0,))
    # long input: how many pieces, and how big is the shelf?
    else:
        num_splits = (int(max_seq_len) + FISH_KVCACHE_LONG_SPLIT_TOKENS - 1) // FISH_KVCACHE_LONG_SPLIT_TOKENS
        key = (
            query.device.type,
            query.device.index,
            int(batch_size),
            int(num_q_heads),
            int(head_dim),
            int(num_splits),
        )
        partial_shapes = (
            (num_splits, batch_size, num_q_heads),            # m
            (num_splits, batch_size, num_q_heads),            # l
            (num_splits, batch_size, num_q_heads, head_dim),  # acc
        )

    with _WORKSPACE_CACHE_LOCK:                    # one thread at a time
        workspace = _WORKSPACE_CACHE.get(key)      # do we have this shelf?
        if workspace is None:
            if _is_cuda_graph_capturing():         # recording? too late
                _raise_workspace_capture_miss()
            workspace = (
                torch.empty(partial_shapes[0], device=query.device, dtype=torch.float32),
                torch.empty(partial_shapes[1], device=query.device, dtype=torch.float32),
                torch.empty(partial_shapes[2], device=query.device, dtype=torch.float32),
            )
            _WORKSPACE_CACHE[key] = workspace      # keep it for next time
        return workspace


def prewarm_fish_kvcache_attn_workspace(
    query: torch.Tensor,
    max_seq_len: int,
) -> None:
    _get_decode_workspace(query, int(max_seq_len))


# ---------- call the kernel ----------
def fish_decode_kvcache_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    max_seq_len: int,
) -> torch.Tensor:
    # get the shelf, then hand everything to the launcher
    partial_m, partial_l, partial_acc = _get_decode_workspace(query, int(max_seq_len))
    return _triton_backend().fish_decode_kvcache_attn_triton(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        out,
        scale=float(scale),
        max_seq_len=int(max_seq_len),
        small_path_max_seq_len=FISH_KVCACHE_SMALL_PATH_MAX_SEQ_LEN,
        long_split_tokens=FISH_KVCACHE_LONG_SPLIT_TOKENS,
        partial_m=partial_m,
        partial_l=partial_l,
        partial_acc=partial_acc,
    )