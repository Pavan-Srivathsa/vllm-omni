from __future__ import annotations

import types
from typing import Any

from vllm_omni.attention.fish_kvcache_attn import is_fish_kvcache_attn_enabled


def install_fish_kvcache_attn_backend(model: Any) -> int:
    if not is_fish_kvcache_attn_enabled():
        return 0

    installed = 0
    for layer in model.layers:
        impl = layer.self_attn.attn.impl
        if getattr(impl, "_fish_kvcache_attn_installed", False):
            continue

        original_forward = impl.forward

        def fish_forward(this_impl, *args, _original_forward=original_forward, **kwargs):
            # The fast path goes here later. For now, always use the original.
            return _original_forward(*args, **kwargs)

        impl.forward = types.MethodType(fish_forward, impl)
        impl._fish_kvcache_attn_installed = True
        installed += 1
    return installed