import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

# Use the vllm_omni folder without running its __init__.py, which needs the real vLLM.
package = ModuleType("vllm_omni")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "vllm_omni")]
sys.modules["vllm_omni"] = package

from vllm_omni.attention import fish_kvcache_attn

fish_kvcache_attn.is_available = lambda: True  # pretend Triton is here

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
    scale, dcp_world_size, alibi_slopes, sliding_window = 0.1, 1, None, None

    def forward(self, *args, **kwargs):
        return "old forward"


def fake_model(count):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=FakeAttention()))) for _ in range(count)]
    return SimpleNamespace(layers=layers)


def test_installer_wraps_each_layer_once():
    model = fake_model(3)

    assert install_fish_kvcache_attn_backend(model) == 3
    assert install_fish_kvcache_attn_backend(model) == 0  # already wrapped


def test_forward_picks_fast_kernel_or_old_forward(monkeypatch):
    from vllm_omni.attention import fish_kvcache_backend as backend

    kernel_calls = []
    monkeypatch.setattr(backend, "fish_decode_kvcache_attn", lambda *args, **kw: kernel_calls.append(kw["max_seq_len"]))

    model = fake_model(1)
    install_fish_kvcache_attn_backend(model)
    output = torch.zeros(3, 32, 128, dtype=torch.bfloat16)

    def step(max_query_len):
        metadata = SimpleNamespace(
            use_cascade=False,
            num_actual_tokens=3,
            block_table=torch.zeros(3, 64, dtype=torch.int32),
            seq_lens=torch.zeros(3, dtype=torch.int32),
            max_query_len=max_query_len,
            max_seq_len=700,
            seq_lens_cpu_upper_bound=torch.tensor([40, 300, 700]),
        )
        query = torch.zeros(3, 32, 128, dtype=torch.bfloat16)
        kv_cache = torch.zeros(2, 10, 16, 8, 128, dtype=torch.bfloat16)
        return model.layers[0].self_attn.attn.impl.forward(None, query, None, None, kv_cache, metadata, output)

    assert step(max_query_len=1) is output  # decode step: the fast kernel ran
    assert kernel_calls == [1024]  # 700 was rounded up
    assert step(max_query_len=5) == "old forward"  # someone is still reading their prompt
    assert kernel_calls == [1024]  # the kernel did not run again


def test_installer_wraps_each_layer_once():
    layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=FakeAttention()))) for _ in range(3)]
    model = SimpleNamespace(layers=layers)

    assert install_fish_kvcache_attn_backend(model) == 3
    assert install_fish_kvcache_attn_backend(model) == 0  # already wrapped

def test_prewarm_makes_one_shelf_per_batch_size(monkeypatch):
    from vllm_omni.attention.fish_kvcache_backend import prewarm_fish_kvcache_attn_capture_workspaces

    monkeypatch.setattr(fish_kvcache_attn, "_is_cuda_graph_capturing", lambda: False)  # no GPU on a Mac
    text_config = SimpleNamespace(num_attention_heads=32, head_dim=128)
    model_config = SimpleNamespace(
        model_arch="FishSpeechSlowARForConditionalGeneration",
        max_model_len=3000,
        hf_config=SimpleNamespace(text_config=text_config),
    )

    made = prewarm_fish_kvcache_attn_capture_workspaces(
        model_config=model_config,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        capture_sizes=[1, 2, 4],
    )

    assert made == 4  # 1 empty shelf + 3 real ones
    assert len(fish_kvcache_attn._WORKSPACE_CACHE) == 4


def test_cpu_lengths_pick_the_right_size():
    from vllm_omni.attention import fish_kvcache_backend as backend

    model_config = SimpleNamespace(model_arch="FishSpeechSlowARForConditionalGeneration", max_model_len=3000)

    def longest(recording):
        metadata = SimpleNamespace(max_query_len=1, max_seq_len=3000)
        backend.maybe_attach_fish_kvcache_seq_lens_upper_bound(
            model_config=model_config,
            attn_metadata=metadata,
            input_batch=SimpleNamespace(num_computed_tokens_cpu=torch.tensor([39, 299, 699])),
            optimistic_seq_lens_cpu=torch.zeros(4, dtype=torch.int32),
            num_reqs=3,
            num_reqs_padded=4,
            max_query_len=1,
            pad_attn=True,
            for_cudagraph_capture=recording,
            num_scheduled_tokens_np=torch.tensor([1, 1, 1]),
        )
        lengths = metadata.seq_lens_cpu_upper_bound.tolist()
        return lengths, backend._dispatch_max_seq_len(metadata, 4, None)

    assert longest(recording=False) == ([40, 300, 700, 1], 1024)  # 700 is rounded up
    assert longest(recording=True) == ([3000, 3000, 3000, 3000], 3000)  # worst case


