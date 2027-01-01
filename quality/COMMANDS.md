# How the quality test was run

Run these where vLLM-Omni is installed, with `jiwer==3.0.5` and `zhon==2.1.1`, from a folder with `wer_tool.py` and `final_tool.py` (both in `scripts/`). `$OUT` is the results folder. The scores were made in 4 parts at once.

```bash
# 1. sentences.json: 500 test sentences, picked by wer_tool.py from the English Seed-TTS set (the same ones for every server)
python wer_tool.py prepare $OUT ref_voice.wav ref_text.txt

# 2. for each server (ON1, OFF1, OFF2, ON2), after its speed tests: every sentence once, 16 at a time
python wer_tool.py generate http://127.0.0.1:8091 $OUT/sentences.json test $OUT/quality/ON1

# 3. score all 2,000 clips with Whisper large-v3 and UTMOS (int16 scale), then print the table and the paired bootstrap
for part in 0 1 2 3; do SEED_TTS_EVAL_DEVICE=cuda:0 python final_tool.py score $OUT $part 4; done
python final_tool.py quality $OUT
```

`python quality_summary.py quality_per_clip.jsonl` prints the same differences from the clip scores in this folder. We wrote that short script for this zip.
