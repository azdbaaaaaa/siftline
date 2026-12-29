#!/usr/bin/env python3
"""Convert the RouterBench 0-shot pickle to the compact JSON eval uses.

Usage:
    pip install pandas
    python3 eval/data/convert.py routerbench_0shot.pkl

Downloads the pickle from HuggingFace (withmartian/routerbench) if the
path does not exist. Writes routerbench_0shot.json next to the pickle.
The pickle itself is not committed; the JSON is.
"""
import hashlib
import json
import os
import sys

import pandas as pd

MIRROR = "https://hf-mirror.com/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl"


def in_train(sample_id) -> bool:
    return int(hashlib.md5(str(sample_id).encode()).hexdigest(), 16) % 10 < 7


def main() -> None:
    pkl = sys.argv[1] if len(sys.argv) > 1 else "routerbench_0shot.pkl"
    if not os.path.exists(pkl):
        print(f"{pkl} not found; downloading from {MIRROR}")
        os.system(f"curl -L -o {pkl} {MIRROR}")
    df = pd.read_pickle(pkl)
    models = sorted(c.replace("|total_cost", "") for c in df.columns if c.endswith("|total_cost"))
    train = df[df.sample_id.map(in_train)]
    cap = {m: {k: round(float(v), 4) for k, v in train.groupby("eval_name")[m].mean().items()} for m in models}
    glob = {m: round(float(train[m].mean()), 4) for m in models}
    out = {
        "models": models,
        "eval_names": df.eval_name.tolist(),
        "train": [1 if in_train(s) else 0 for s in df.sample_id],
        "correct": {m: df[m].astype(int).tolist() for m in models},
        "cost": {m: [round(float(x), 8) for x in df[m + "|total_cost"].tolist()] for m in models},
        "capabilities_train": cap,
        "global_accuracy_train": glob,
    }
    dst = os.path.splitext(pkl)[0] + ".json"
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {dst}: {len(df)} samples, {len(models)} models, train={sum(out['train'])}")


if __name__ == "__main__":
    main()
