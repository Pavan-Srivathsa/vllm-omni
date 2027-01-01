"""Prints the WER and UTMOS table and the paired bootstrap from quality_per_clip.jsonl."""

import json
import sys

import numpy as np

rows = sorted(map(json.loads, open(sys.argv[1])), key=lambda r: (r["server"], r["n"]))  # off 1, off 2, on 1, on 2
draws = np.random.default_rng(0).integers(0, 500, (10000, 500))
for key, scale in (("wer", 100), ("utmos", 1)):
    x = np.array([r[key] for r in rows]).reshape(4, 500) * scale
    difference = x[2:].mean(0) - x[:2].mean(0)
    low, high = np.percentile(difference[draws].mean(1), [2.5, 97.5])
    print(f"{key}: off {x[:2].mean():.3f}, on {x[2:].mean():.3f}, on minus off {difference.mean():+.4f} ({low:+.4f} to {high:+.4f}), one clip varies by {x.std():.3f}")
