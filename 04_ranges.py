"""
Stage 4 - Turn predictions into ranges that should be right 90% of the time.

Reads : data/predictions/seed{S}_{fedavg,member1..4}.parquet
Writes: results/ranges/seed{S}.parquet   (ranges for validation, demo and test flights)
        results/demo_flights.csv         (seed 0, demo engines only: all the app needs)
        results/calibration_groups.csv   (the correction each group ended up with)

Methods, all built on the same federated model
  ensemble  5 models, each giving a mean and a variance; normal range around the mix.
  quantile  the network's own 5% and 95% outputs, uncorrected.
  plain     split conformal: one correction for all operators, every window counted
            as if it were independent. Errors are shared as histogram counts.
  ours      grouped conformal, computed inside each operator (details below).

How "ours" works
  Groups      operator, flying condition and predicted-RUL band. The band uses the
              PREDICTED life, because the true one is unknown in flight.
  Engines     Windows of one engine are near copies of each other, so 5000 windows
              from 20 engines carry about 20 engines' worth of evidence. Each engine
              therefore gets one vote in a group: its windows share a weight of
              1/(K+1), where K is the number of engines. The last 1/(K+1) stands for
              the new engine, whose error we do not know (hierarchical conformal
              prediction). More windows per engine never make us more confident.
  Fallback    A group with fewer than MIN_ENGINES engines uses its parent group:
              operator+condition+band -> operator+band -> operator.
  Lower limit The same recipe on (prediction - truth) gives "at least N flights left".

Life is capped at 125, so an upper end of 125 means "125 or more".
"""
import os
import numpy as np
import pandas as pd
import common as c

SEEDS = [0, 1, 2, 3, 4]
BASE = "fedavg"
MEMBERS = [BASE, "member1", "member2", "member3", "member4"]
OUT_DIR = "results/ranges"
COVERAGE = 0.90
Z_TWO_SIDED, Z_ONE_SIDED = 1.645, 1.282          # normal quantiles for 90%
HISTOGRAM_STEP = 0.25                            # flights, for the shared histogram

# Choices for "ours", made on validation engines
BANDS = [30, 60, 100]            # predicted RUL: 0-30, 31-60, 61-100, 101+
LEVELS = [["op", "cond", "band"], ["op", "band"], ["op"]]
MIN_ENGINES = 15
SCORE = "absolute"               # see range_scores


def range_scores(df, kind):
    """How far the truth falls outside a starting range; negative means inside.

    absolute : start from the point prediction.
    quantile : start from the network's 5%-95% range (conformalised quantiles).
    scaled   : absolute error divided by the network's own error estimate (sd), so
               the range is wide where the network says it is unsure.
    """
    if kind == "absolute":
        return (df.y - df.point).abs().to_numpy()
    if kind == "scaled":
        return ((df.y - df.point).abs() / df.sd).to_numpy()
    return np.maximum(df.q_low - df.y, df.y - df.q_high).to_numpy()


def start_range(df, kind):
    if kind in ("absolute", "scaled"):
        return df.point.to_numpy(), df.point.to_numpy()
    return df.q_low.to_numpy(), df.q_high.to_numpy()


def engine_quantile(scores, units, level):
    """Quantile where every engine has the same total weight, however many windows.

    Returns infinity when there are too few engines to support the level.
    """
    _, position, count = np.unique(units, return_inverse=True, return_counts=True)
    weight = 1 / count[position] / (len(count) + 1)
    order = np.argsort(scores)
    reached = np.cumsum(weight[order]) >= level - 1e-9
    return scores[order][reached.argmax()] if reached.any() else np.inf


def add_groups(df, bands):
    return df.assign(band=np.digitize(df.point, np.array(bands) + 0.5))


def grouped_corrections(cal, target, scores, levels, min_engines):
    """Correction for every target row, from the finest group with enough engines."""
    result = np.full(len(target), np.nan)
    record = []
    for depth, keys in enumerate(levels):
        table = {}
        for name, rows in cal.groupby(keys).indices.items():
            units = cal.unit.to_numpy()[rows]
            if len(np.unique(units)) >= min_engines:
                q = engine_quantile(scores[rows], units, COVERAGE)
                if np.isfinite(q):
                    table[name] = q
                    record.append((depth, name, len(np.unique(units)), q))
        found = np.full(len(target), np.nan)
        for name, rows in target.groupby(keys).indices.items():
            found[rows] = table.get(name, np.nan)
        result = np.where(np.isnan(result), found, result)
    assert not np.isnan(result).any(), "a flight found no calibration group"
    return result, record


def ours(cal, target, bands=BANDS, levels=LEVELS, min_engines=MIN_ENGINES, kind=SCORE):
    cal, target = add_groups(cal, bands), add_groups(target, bands)
    widen, record = grouped_corrections(cal, target, range_scores(cal, kind), levels, min_engines)
    low, high = start_range(target, kind)
    unit = target.sd.to_numpy() if kind == "scaled" else 1.0     # size of one score step
    cal_unit = cal.sd.to_numpy() if kind == "scaled" else 1.0
    # the lower limit starts from the lower edge of the starting range
    slack = (start_range(cal, kind)[0] - cal.y.to_numpy()) / cal_unit
    drop, _ = grouped_corrections(cal, target, slack, levels, min_engines)
    return low - widen * unit, high + widen * unit, low - drop * unit, record


def histogram_quantile(cal, scores):
    """Quantile of all operators' errors from counts only, windows as independent."""
    edges = np.arange(-c.RUL_CAP, c.RUL_CAP + HISTOGRAM_STEP, HISTOGRAM_STEP)
    counts = sum(np.histogram(scores[cal.op == op], edges)[0] for op in c.OPERATORS)
    need = np.ceil((counts.sum() + 1) * COVERAGE)
    return edges[1:][np.cumsum(counts) >= need][0]


def plain(cal, target):
    error = (cal.point - cal.y).to_numpy()
    q, drop = histogram_quantile(cal, np.abs(error)), histogram_quantile(cal, error)
    return target.point - q, target.point + q, target.point - drop


def ensemble(tables):
    """Mix the members' normal distributions into one mean and variance."""
    means = np.stack([t.point for t in tables])
    variances = np.stack([t.sd for t in tables]) ** 2
    mean = means.mean(axis=0)
    sd = np.sqrt(variances.mean(axis=0) + means.var(axis=0))
    return mean, mean - Z_TWO_SIDED * sd, mean + Z_TWO_SIDED * sd, mean - Z_ONE_SIDED * sd


def load(seed):
    return [pd.read_parquet(f"{c.PRED_DIR}/seed{seed}_{m}.parquet") for m in MEMBERS]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    records = []
    for seed in c.seeds_from_command_line(SEEDS):
        tables = load(seed)
        base = tables[0]
        cal = base[base.split == "cal"].reset_index(drop=True)
        keep = (base.split != "cal").to_numpy()
        target = base[keep].reset_index(drop=True)

        ranges = {"plain": plain(cal, target),
                  # the network's 5% output is stricter than a 90% lower limit needs
                  "quantile": (target.q_low, target.q_high, target.q_low)}
        mean, *ranges["ensemble"] = ensemble([t[keep] for t in tables])
        *ranges["ours"], record = ours(cal, target)

        out = target[["op", "split", "unit", "cycle", "cond", "rul", "y", "point"]].copy()
        out["ensemble_point"] = mean
        for name, (low, high, limit) in ranges.items():
            low, high = np.minimum(low, high), np.maximum(low, high)
            out[f"{name}_low"] = np.clip(low, 0, c.RUL_CAP)
            out[f"{name}_high"] = np.clip(high, 0, c.RUL_CAP)
            out[f"{name}_limit"] = np.clip(limit, 0, c.RUL_CAP)
        out.to_parquet(f"{OUT_DIR}/seed{seed}.parquet")
        if seed == 0:
            out[out.split == "demo"].round(2).to_csv("results/demo_flights.csv", index=False)
        records += [(seed, "+".join(LEVELS[d]), str(g), k, q) for d, g, k, q in record]
        print(f"seed {seed}: ranges for {len(out)} flights, {len(record)} calibration groups")

    pd.DataFrame(records, columns=["seed", "level", "group", "engines", "correction"]).to_csv(
        "results/calibration_groups.csv", index=False)


if __name__ == "__main__":
    main()
