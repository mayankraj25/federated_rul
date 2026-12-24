"""
Stage 1 - Prepare the data.

Reads : data/raw/{train,test,RUL}_FD00x.txt
Writes: data/processed/seed{S}_{FD00x}.npz   (one file per seed and operator)
        results/data_summary.csv

What it does
  1. Splits every operator's training engines BY ENGINE:
     train 60% / validation 10% / calibration 20% / demo 10%.
     The demo engines are the same for every seed. The rest are reshuffled per
     seed, so the spread over seeds includes the luck of the split.
  2. Scales each sensor per flying condition, using only that operator's own
     training engines. No operator ever sees another operator's statistics.
  3. Runs automatic checks for leakage and shapes, and stops if one fails.

Short test engines are kept whole here. They are padded by repeating their first
flight when windows are cut (see make_windows in common.py).
"""
import os
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
RESULTS_DIR = "results"
OPERATORS = ["FD001", "FD002", "FD003", "FD004"]
SEEDS = [0, 1, 2, 3, 4]
DEMO_SEED = 2024                 # fixes the demo engines for good
SHARES = {"val": 0.10, "cal": 0.20, "demo": 0.10}      # the rest is train

SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + SENSORS

# The six flying conditions of C-MAPSS (altitude, Mach number, throttle angle).
# FD001 and FD003 only ever fly the first one.
CONDITIONS = np.array([[0, 0.00, 100], [10, 0.25, 100], [20, 0.70, 100],
                       [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]])

# Published engine counts, used to confirm the raw files are the real ones.
EXPECTED = {"FD001": (100, 100, 20631, 13096), "FD002": (260, 259, 53759, 33991),
            "FD003": (100, 100, 24720, 16596), "FD004": (249, 248, 61249, 41214)}


def read_raw(op):
    """Load one operator and add the true remaining flights to every row."""
    train = pd.read_csv(f"{RAW_DIR}/train_{op}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(f"{RAW_DIR}/test_{op}.txt", sep=r"\s+", header=None, names=COLUMNS)
    final_rul = np.loadtxt(f"{RAW_DIR}/RUL_{op}.txt")

    train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    at_end = dict(zip(range(1, len(final_rul) + 1), final_rul))
    test["rul"] = (test.groupby("unit")["cycle"].transform("max") - test["cycle"]
                   + test["unit"].map(at_end))

    counts = (train.unit.nunique(), test.unit.nunique(), len(train), len(test))
    assert counts == EXPECTED[op], f"{op}: unexpected file contents {counts}"
    assert len(final_rul) == counts[1], f"{op}: RUL file does not match test engines"
    return train, test


def add_condition(df):
    """Label each flight with its nearest flying condition (0-5)."""
    size = np.array([42, 0.84, 100])                     # puts settings on one scale
    settings = df[["set1", "set2", "set3"]].to_numpy()
    distance = np.linalg.norm((settings[:, None] - CONDITIONS[None]) / size, axis=2)
    assert distance.min(axis=1).max() < 0.02, "a flight matches no known condition"
    df["cond"] = distance.argmin(axis=1)


def split_engines(units, op_number, seed):
    """Return {split name: engine ids}. Demo engines do not depend on the seed."""
    units = np.sort(units)
    size = {name: round(len(units) * share) for name, share in SHARES.items()}
    shuffled = np.random.default_rng([DEMO_SEED, op_number]).permutation(units)
    demo, others = shuffled[:size["demo"]], np.sort(shuffled[size["demo"]:])
    others = np.random.default_rng([seed, op_number]).permutation(others)
    v, c = size["val"], size["val"] + size["cal"]
    return {"val": others[:v], "cal": others[v:c], "train": others[c:], "demo": demo}


def scale(df, fit_rows):
    """Standardise each sensor inside each flying condition.

    fit_rows marks the rows statistics may come from: training engines only.
    Sensors that never move in a condition become 0.
    """
    out = np.zeros((len(df), len(SENSORS)), dtype=np.float32)
    values, cond = df[SENSORS].to_numpy(float), df["cond"].to_numpy()
    stats = {}
    for c in np.unique(cond):
        fit = values[fit_rows & (cond == c)]
        assert len(fit) > 100, f"condition {c} has too few training rows"
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        moves = std > 1e-6 * np.maximum(1, np.abs(mean))
        rows = cond == c
        out[rows] = np.where(moves, (values[rows] - mean) / np.where(moves, std, 1), 0)
        stats[c] = (mean, std)
    return out, stats


def check(df, scaled, stats, splits, op):
    """Leakage and shape checks. Any failure stops the pipeline."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(splits[a]) & set(splits[b]), f"{op}: engine in both {a} and {b}"
    n_engines = df.loc[df.split != "test", "unit"].nunique()
    assert sum(len(v) for v in splits.values()) == n_engines, f"{op}: engines lost in split"
    assert (df[df.split != "test"].groupby("unit")["split"].nunique() == 1).all()

    # Recompute the scaling from training engines only: it must match what was used.
    train = df[df.split == "train"]
    for c, (mean, std) in stats.items():
        rows = train.loc[train.cond == c, SENSORS].to_numpy(float)
        assert np.allclose(mean, rows.mean(axis=0)) and np.allclose(std, rows.std(axis=0)), \
            f"{op}: scaling used rows outside the training engines"

    assert scaled.shape == (len(df), len(SENSORS)) and np.isfinite(scaled).all()
    assert (df.rul >= 0).all()
    ends = df[df.split != "test"].groupby("unit")["rul"].min()
    assert (ends == 0).all(), f"{op}: a training engine does not run to failure"
    steps = df.groupby([df.split == "test", "unit"])["cycle"].diff().dropna()
    assert (steps == 1).all(), f"{op}: flights are missing or out of order"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary, demo_seen = [], {}

    for number, op in enumerate(OPERATORS):
        train, test = read_raw(op)
        test["split"] = "test"
        for seed in SEEDS:
            splits = split_engines(train.unit.unique(), number, seed)
            assert demo_seen.setdefault(op, set(splits["demo"])) == set(splits["demo"])
            train["split"] = train.unit.map({u: s for s, us in splits.items() for u in us})
            df = pd.concat([train, test], ignore_index=True)
            add_condition(df)
            scaled, stats = scale(df, (df.split == "train").to_numpy())
            check(df, scaled, stats, splits, op)
            np.savez_compressed(
                f"{OUT_DIR}/seed{seed}_{op}.npz", sensors=scaled,
                unit=df.unit.to_numpy(np.int32), cycle=df.cycle.to_numpy(np.int32),
                rul=df.rul.to_numpy(np.float32), cond=df.cond.to_numpy(np.int8),
                split=df.split.to_numpy(str))

        summary.append({"operator": op, "conditions": df.cond.nunique(),
                        **{f"{k}_engines": len(splits[k]) for k in ("train", "val", "cal", "demo")},
                        "test_engines": test.unit.nunique(),
                        "shortest_test_engine": test.groupby("unit").size().min()})
        print(f"{op}: all checks passed for seeds {SEEDS}")

    table = pd.DataFrame(summary)
    table.to_csv(f"{RESULTS_DIR}/data_summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
