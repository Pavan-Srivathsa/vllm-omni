# Evidence for vllm-project/vllm-omni#13553

Raw files for the Fish Speech S2 Pro fused Fast AR PR, unzipped so they can be opened in the browser. They are the same files as in `fish_fused_evidence.zip`, which is attached to the PR and also has the earlier runs and the scripts.

**All audio here is generated** by Fish Speech S2 Pro. The reference voice it copies was made by Kokoro.

"on" is `fish_speech_fused_fast_ar: true`. "off" is the original path, which is the default.

`speed/`, `audio/`, `quality/`, `memory/` and `gpu_tests/l4_final.log` are from PR commit `b2e8fc288c52f23c7cfe16a8ac54018e483667d2`. `profiling/` and `gpu_tests/l4_earlier_with_accuracy_numbers.log` are from earlier runs, as the PR description says.

| To check | Open |
|---|---|
| Speed, all numbers in one place | `speed/report.txt` |
| Raw benchmark results, 12 on and 12 off | `speed/*.bench.json` |
| When each piece of audio arrived, with the text of each request | `speed/*.chunks.jsonl` |
| Streamed audio, on and off, with the exact text in `clips.jsonl` | `audio/streamed/` |
| Long clips from all four servers, with the text in the JSON | `audio/long/` |
| WER and UTMOS of every clip, with the text and what Whisper heard | `quality/quality_per_clip.jsonl` |
| GPU memory | `memory/` |
| GPU tests | `gpu_tests/l4_final.log` |
| Accuracy against FP32 | `gpu_tests/l4_earlier_with_accuracy_numbers.log` |
| Where the time goes | `profiling/` |

Server names in the reports: ON1, OFF1, OFF2, ON2, in the order they ran.
