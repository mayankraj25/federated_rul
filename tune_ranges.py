"""
Compare settings of our range method on validation engines (no training needed).

  python tune_ranges.py            all variants below, seeds 0-4
Reads data/predictions/seed{S}_fedavg.parquet and drops test and demo rows at once.
"""
import importlib
import numpy as np
import pandas as pd
import common as c

ranges = importlib.import_module("04_ranges")
SEEDS = c.seeds_from_command_line([0, 1, 2, 3, 4])

FULL, NO_COND = [["op", "cond", "band"], ["op", "band"], ["op"]], [["op", "band"], ["op"]]
VARIANTS = {
    # settings to choose between, one change each
    "start: absolute, 3 bands, by condition": {},
    "4 bands (split at 100)": {"bands": [30, 60, 100]},
    "score: quantile": {"kind": "quantile"},
    "score: scaled": {"kind": "scaled"},
    "no flying condition": {"levels": NO_COND},
    # not a candidate, only shows what the bands contribute
    "ablation: operator only": {"levels": [["op"]]},
}


def measure(df, low, high, limit):
    low, high, limit = (np.clip(v, 0, c.RUL_CAP) for v in (low, high, limit))
    d = df.assign(hit=(df.y >= low) & (df.y <= high), width=high - low, holds=df.y >= limit)

    def per_engine(rows):        # every engine counts equally
        return rows.groupby(["op", "unit"])[["hit", "width", "holds"]].mean()
    by_op = per_engine(d).groupby("op").mean()
    near = per_engine(d[d.rul <= 30]).mean()
    return {**{op: by_op.hit[op] for op in c.OPERATORS}, "cover": by_op.hit.mean(),
            "width": by_op.width.mean(), "limit": by_op.holds.mean(),
            "near_cover": near.hit, "near_width": near.width}


def main():
    rows = {}
    for seed in SEEDS:
        base = pd.read_parquet(f"{c.PRED_DIR}/seed{seed}_fedavg.parquet")
        cal = base[base.split == "cal"].reset_index(drop=True)
        val = base[base.split == "val"].reset_index(drop=True)
        rows.setdefault("plain conformal", []).append(measure(val, *ranges.plain(cal, val)))
        for name, change in VARIANTS.items():
            settings = {"kind": "absolute", "bands": [30, 60], "levels": FULL, "min_engines": 15, **change}
            low, high, limit, _ = ranges.ours(cal, val, **settings)
            rows.setdefault(name, []).append(measure(val, low, high, limit))
    print(pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in rows.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()
