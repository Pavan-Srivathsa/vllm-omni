"""Setup for the Fast AR tests. The tests themselves go in test_fast_ar_cache.py.

Builds two tiny Fast AR models with the same random weights:
  old = the code before the PR, new = your code.
Needs only PyTorch. The vLLM layers are replaced by simple PyTorch versions.
"""
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
FILE = "vllm_omni/model_executor/models/fish_speech/fish_speech_fast_ar.py"
OLD_COMMIT = "37eebff"


# ---------- simple stand-ins for the vLLM layers ----------
class Linear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None  # vLLM layers return a pair


def make_qkv(hidden_size, head_size, total_num_heads, total_num_kv_heads, **_):
    return Linear(hidden_size, head_size * (total_num_heads + 2 * total_num_kv_heads), bias=False)


def make_row(input_size, output_size, **_):
    return Linear(input_size, output_size, bias=False)


def make_merged(input_size, output_sizes, **_):
    return Linear(input_size, sum(output_sizes), bias=False)


def make_rope(dim, rope_parameters, **_):
    freqs = rope_parameters["rope_theta"] ** (-torch.arange(0, dim, 2) / dim)

    def rotate(pos, x):
        x = x.reshape(len(pos), -1, dim)
        angle = (pos[:, None] * freqs).to(x.dtype)[:, None, :]
        a, b = x[..., 0::2], x[..., 1::2]
        pair = (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos())
        return torch.stack(pair, dim=-1).flatten(1)

    return lambda pos, q, k: (rotate(pos, q), rotate(pos, k))


def install_stand_ins():
    layers = "vllm.model_executor.layers"
    for name in (
        "vllm", "vllm.config", "vllm.config.vllm", "vllm.logger", "vllm.model_executor", layers,
        f"{layers}.layernorm", f"{layers}.linear", f"{layers}.rotary_embedding",
        "vllm.model_executor.model_loader", "vllm.model_executor.model_loader.weight_utils",
        "vllm.model_executor.models", "vllm.model_executor.models.utils",
        "fish", "fish.configuration_fish_speech",
    ):
        sys.modules[name] = MagicMock()
    sys.modules[f"{layers}.layernorm"].RMSNorm = nn.RMSNorm
    sys.modules[f"{layers}.rotary_embedding"].get_rope = make_rope
    linear = sys.modules[f"{layers}.linear"]
    linear.QKVParallelLinear = make_qkv
    linear.RowParallelLinear = make_row
    linear.MergedColumnParallelLinear = make_merged


# ---------- build the models ----------
def load_class(name, source):
    module = ModuleType(f"fish.{name}")
    module.__package__ = "fish"
    sys.modules[module.__name__] = module
    exec(compile(source, name, "exec"), module.__dict__)
    return module.FishSpeechFastAR


def build(cls):
    config = SimpleNamespace(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_hidden_layers=4, intermediate_size=128, max_position_embeddings=11,
        rope_theta=1_000_000.0, rms_norm_eps=1e-6, attention_qk_norm=False,
        vocab_size=4096, num_codebooks=10,
    )
    slow = SimpleNamespace(hidden_size=64, semantic_begin_id=0, semantic_end_id=4095)
    model = cls(vllm_config=None, config=config, slow_ar_config=slow).double()
    model._compile_attempted = True  # skip torch.compile, it doesn't change the answer
    model._compiled_model_fwd = model.model.forward
    return model


def load_old_and_new():
    install_stand_ins()
    torch.manual_seed(0)
    old_source = subprocess.check_output(["git", "show", f"{OLD_COMMIT}:{FILE}"], text=True, cwd=REPO)
    old = build(load_class("old", old_source))
    new = build(load_class("new", (REPO / FILE).read_text(encoding="utf-8")))
    new.load_state_dict(old.state_dict())  # same weights in both
    return old, new


# ---------- used by the tests ----------
def make_input(batch):
    """One fake frame: the Slow AR output and the first code of each request."""
    return torch.randn(batch, 64, dtype=torch.float64), torch.randint(0, 4096, (batch,))


def run(model, frame):
    """Run one frame. Returns .codes, .scores and .tokens (tokens sent per request)."""
    hidden, first_code = frame
    scores, tokens = [], []
    hooks = [
        model.fast_output.register_forward_hook(lambda _, __, out: scores.append(out)),
        model.model.layers[0].self_attn.qkv_proj.register_forward_pre_hook(
            lambda _, args: tokens.append(args[0].shape[0])
        ),
    ]
    try:
        codes = model(hidden, first_code, do_sample=False)
    finally:
        for hook in hooks:
            hook.remove()
    return SimpleNamespace(codes=codes, scores=torch.stack(scores), tokens=sum(tokens) // len(first_code))
