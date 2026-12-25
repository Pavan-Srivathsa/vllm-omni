import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

# Use the vllm_omni folder without running its __init__.py, which needs the real vLLM.
package = ModuleType("vllm_omni")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "vllm_omni")]
sys.modules["vllm_omni"] = package

from vllm_omni.attention.fish_kvcache_attn import can_use_fish_kvcache_attn
from vllm_omni.attention.fish_kvcache_backend import install_fish_kvcache_attn_backend


def guard(**changes):
    """A good input for the guard, with any changes you pass in."""
    inputs = dict(
        query=torch.zeros(2, 32, 128, dtype=torch.bfloat16),
        key_cache=torch.zeros(10, 16, 8, 128, dtype=torch.bfloat16),
        value_cache=torch.zeros(10, 16, 8, 128, dtype=torch.bfloat16),
        block_table=torch.zeros(2, 5, dtype=torch.int32),
        seq_lens=torch.zeros(2, dtype=torch.int32),
        max_query_len=1,
        max_seq_len=80,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=(-1, -1),
    )
    inputs.update(changes)
    return can_use_fish_kvcache_attn(**inputs)


def test_guard_accepts_the_simple_case():
    assert guard()
    assert guard(sliding_window=None)


def test_guard_rejects_everything_else():
    assert not guard(max_query_len=5)  # more than one new token
    assert not guard(max_seq_len=81)  # 5 blocks x 16 = 80 is the most that fits
    assert not guard(sliding_window=(512, 0))  # a real sliding window
    assert not guard(query=torch.zeros(2, 32, 64, dtype=torch.bfloat16))  # wrong head size
    assert not guard(query=torch.zeros(2, 32, 128, dtype=torch.float32))  # not half precision


class FakeAttention:
    def forward(self, x):
        return x + 1


def test_installer_wraps_each_layer_once():
    layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=FakeAttention()))) for _ in range(3)]
    model = SimpleNamespace(layers=layers)

    assert install_fish_kvcache_attn_backend(model) == 3
    assert install_fish_kvcache_attn_backend(model) == 0  # already wrapped
    assert layers[0].self_attn.attn.impl.forward(5) == 6  # same answer as before
