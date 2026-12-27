import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

# Load only fish_speech.py. The full project needs packages your Mac doesn't have.
fake_keys = ModuleType("vllm_omni.data_entry_keys")
fake_keys.CodesStruct = fake_keys.MetaStruct = fake_keys.OmniPayloadStruct = SimpleNamespace
FILE = Path(__file__).resolve().parents[1] / "vllm_omni/model_executor/stage_input_processors/fish_speech.py"
spec = importlib.util.spec_from_file_location("fish_chunks", FILE)
fish = importlib.util.module_from_spec(spec)
sys.modules.setdefault("vllm_omni", ModuleType("vllm_omni"))
sys.modules["vllm_omni.data_entry_keys"] = fake_keys
spec.loader.exec_module(fish)


def test_bigger_trips_only_when_busy():
    settings = {"fish_speech_backlog_codec_chunk_frames": 50}

    def trip_size(active, with_25_frames):
        users = {i: [0] * (25 if i < with_25_frames else 5) for i in range(active)}
        shop = SimpleNamespace(code_prompt_token_ids=users, scheduler_max_num_seqs=64)
        return fish._select_backlog_chunk_size(shop, settings, 25, 0)

    assert trip_size(active=10, with_25_frames=10) == 25  # quiet
    assert trip_size(active=60, with_25_frames=20) == 25  # full, but most just started
    assert trip_size(active=60, with_25_frames=50) == 50  # busy




import torch


def trips(settings, total_frames):
    """Make frames one at a time and note when a chunk is sent."""
    settings = {"codec_chunk_frames": 25, "initial_codec_chunk_frames": 4, **settings}
    shop = SimpleNamespace(
        connector=SimpleNamespace(config={"extra": settings}),
        code_prompt_token_ids={"user": []},
        put_req_chunk={"user": 0},
        scheduler_max_num_seqs=64,
    )
    sent, boxes = [], []
    for frame in range(1, total_frames + 1):
        done = frame == total_frames
        request = SimpleNamespace(external_req_id="user", is_finished=lambda: done)
        one_frame = {"audio_codes": torch.ones(1, 10, dtype=torch.long)}
        box = fish.slow_ar_to_dac_decoder_async_chunk(shop, one_frame, request)
        if box is not None:
            shop.put_req_chunk["user"] += 1
            sent.append(frame)
            boxes.append(box.codes.audio)
    return sent, boxes


def test_one_small_trip_then_big_ones():
    old, _ = trips({}, total_frames=80)
    new, _ = trips({"fish_speech_single_initial_chunk": True}, total_frames=80)

    assert old == [4, 8, 12, 16, 20, 24, 49, 74, 80]  # six small trips
    assert new == [4, 29, 54, 79, 80]  # one small trip, the last one sends what's left


def test_box_stays_closed():
    _, old_boxes = trips({}, total_frames=4)
    _, new_boxes = trips({"fish_speech_tensor_codes": True}, total_frames=4)

    assert old_boxes[0].shape == (40,)  # one long row
    assert new_boxes[0].shape == (10, 4)  # 10 codes by 4 frames



from collections import defaultdict
from unittest.mock import MagicMock


def load_connector():
    """Load only the connector file, with stand-ins for everything it imports."""
    home = "vllm_omni.distributed.omni_connectors"
    for name in ("vllm", "vllm.v1", "vllm.v1.request", "vllm_omni.distributed", home, f"{home}.factory",
                 f"{home}.utils", f"{home}.utils.config", f"{home}.utils.logging", f"{home}.transfer_adapter"):
        sys.modules.setdefault(name, MagicMock())
    sys.modules[f"{home}.transfer_adapter.base"] = SimpleNamespace(OmniTransferAdapterBase=object)
    fake_keys.unflatten_payload = None
    sys.modules["vllm_omni.data_entry_keys"] = fake_keys
    file = FILE.parents[2] / "distributed/omni_connectors/transfer_adapter/chunk_transfer_adapter.py"
    spec = importlib.util.spec_from_file_location(f"{home}.transfer_adapter.chunk_transfer_adapter", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OmniChunkTransferAdapter


def test_ticket_and_empty_box():
    connector_class = load_connector()

    def receive(box, finished):
        connector = connector_class.__new__(connector_class)
        payload = {"codes": {"audio": box}, "meta": {"finished": finished}}
        connector.connector = SimpleNamespace(stage_id=1, get=lambda *args: (payload, 0))
        connector.model_mode = "generation"
        connector.get_req_chunk = defaultdict(int)
        connector.request_ids_mapping = {}
        connector.finished_requests = set()
        connector._finished_load_reqs = set()
        request = SimpleNamespace(request_id="user", additional_information=None)
        ready = connector._poll_single_request(request)
        return ready, request.prompt_token_ids

    assert receive(torch.ones(10, 4), finished=False) == (True, [0])  # closed box, one ticket
    assert receive(torch.ones(10, 0), finished=False) == (False, [])  # empty, more coming: ask again
    assert receive(torch.ones(10, 0), finished=True) == (True, [])  # empty, but that was the end