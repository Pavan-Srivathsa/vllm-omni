"""Saves Fast AR codes from an UNCHANGED vLLM-Omni package, for test_switch_off_matches_original_codes.

Run it with a vLLM-Omni install that does not have this PR:
    python make_baseline_codes.py <checkpoint folder> <path to the PR's fast_ar_loader.py> baseline.npz
The same steps made the file for our L4 runs. There the loader path was fixed in the script.
"""

import importlib.util
import sys

import numpy as np

model_dir, loader_path, out_path = sys.argv[1:]
spec = importlib.util.spec_from_file_location("fast_ar_loader", loader_path)
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
fast_ar, semantic_begin = loader.build_fast_ar(model_dir)
out = {}
for seed in range(4):
    hidden, semantic, _ = loader.make_inputs(4, seed=100 + seed)
    codes = fast_ar.forward(
        hidden, semantic + semantic_begin, do_sample=True, temperature=0.8, top_k=30, top_p=0.9, seed=seed
    )
    out[f"seed{seed}"] = codes.cpu().numpy()
np.savez(out_path, **out)
