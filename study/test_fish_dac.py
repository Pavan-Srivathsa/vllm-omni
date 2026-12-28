import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

FOLDER = "vllm_omni.model_executor.models"
FILE = Path(__file__).resolve().parents[1] / FOLDER.replace(".", "/") / "fish_speech/fish_speech_dac_decoder.py"


def fake(name, **things):
    module = ModuleType(name)
    module.__dict__.update(things)
    return module


# Load only the DAC decoder file, with stand-ins for packages your Mac doesn't have.
stand_ins = {
    "vllm": fake("vllm"),
    "vllm.config": fake("vllm.config", VllmConfig=object),
    "vllm.forward_context": fake(
        "vllm.forward_context", get_forward_context=None, is_forward_context_available=lambda: False
    ),
    "vllm.logger": fake("vllm.logger", init_logger=lambda name: MagicMock()),
    f"{FOLDER}.fish_speech.dac_utils": fake(
        "dac_utils", DAC_HOP_LENGTH=1, DAC_NUM_CODEBOOKS=10, DAC_SAMPLE_RATE=44100, build_dac_codec=None
    ),
    f"{FOLDER}.output_templates": fake("output_templates", OmniOutput=SimpleNamespace),
}
with patch.dict(sys.modules, stand_ins):
    spec = importlib.util.spec_from_file_location("fish_dac", FILE)
    dac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dac)
    dac.FishSpeechDACDecoder._codec_decode_takes_lengths = True


class FakeCodec:
    """Turns each frame into one sound sample, and notes the size of every box."""

    def __init__(self):
        self.boxes = []

    def decode(self, codes, lengths):
        self.boxes.append((codes.shape[0], codes.shape[2]))  # users, longest chunk
        return codes[:, :1, :].to(dtype=torch.float32), lengths


def run(chunk_lengths, limit):
    decoder = object.__new__(dac.FishSpeechDACDecoder)
    decoder._codec = FakeCodec()
    decoder._num_codebooks = 10
    decoder._output_sample_rate = 44100
    decoder._logged_codec_stats = True
    decoder._decode_batch_max_padded_frames = limit
    decoder._decode_batch_max_batch = 0

    # User 0's codes are all 1, user 1's are all 2, and so on.
    chunks = [torch.full((10 * n,), user + 1, dtype=torch.long) for user, n in enumerate(chunk_lengths)]
    out = decoder.forward(torch.cat(chunks), seq_token_counts=[10 * n for n in chunk_lengths])
    return decoder._codec.boxes, out.multimodal_outputs["model_outputs"]


def test_phones_and_tv_go_in_separate_boxes():
    old, _ = run([4, 4, 4, 4, 75], limit=0)
    new, _ = run([4, 4, 4, 4, 75], limit=256)

    assert old == [(5, 75)]  # 375 frames
    assert new == [(4, 4), (1, 75)]  # 16 + 75 = 91 frames


def test_everyone_gets_their_own_sound_back():
    boxes, sounds = run([100, 4, 100], limit=256)  # Asha, Ben, Chen

    assert boxes == [(2, 100), (1, 100)]  # Ben + Asha, then Chen
    for user, frames in enumerate([100, 4, 100]):
        assert sounds[user].tolist() == [user + 1.0] * frames



def test_box_limit_comes_from_settings():
    def limit(extra):
        model = SimpleNamespace(model="fish", stage_connector_config={"extra": extra})
        decoder = dac.FishSpeechDACDecoder(vllm_config=SimpleNamespace(model_config=model))
        return decoder._decode_batch_max_padded_frames

    assert limit({"fish_speech_dac_max_padded_frames": 256}) == 256
    assert limit({}) == 0  # no setting, no limit


def test_dac_opens_the_closed_box():
    decoder = object.__new__(dac.FishSpeechDACDecoder)
    decoder._codec = FakeCodec()
    decoder._num_codebooks = 10
    decoder._output_sample_rate = 44100
    decoder._logged_codec_stats = True

    ticket = torch.zeros((1,), dtype=torch.long)  # Section 5 sends only a [0] here
    box = torch.full((10, 4), 7, dtype=torch.long)  # the real codes, 10 by 4 frames
    out = decoder.forward(ticket, runtime_additional_information=[{"codes": {"audio": box}}])

    assert out.multimodal_outputs["model_outputs"][0].tolist() == [7.0] * 4

def test_smaller_numbers_only_when_asked():
    def number_type(extra):
        model = SimpleNamespace(model="fish", stage_connector_config={"extra": extra})
        return dac.FishSpeechDACDecoder(vllm_config=SimpleNamespace(model_config=model))._dac_dtype

    assert number_type({"fish_speech_dac_dtype": "fp16"}) == torch.float16
    assert number_type({}) == torch.float32