"""
Stage 5 - Score everything and draw the figures.

  python 05_evaluate.py val     validation engines, used while improving
  python 05_evaluate.py val 0   the same for seed 0 only
  python 05_evaluate.py test    official test engines, for final reporting only

Reads : data/predictions/, results/ranges/, results/curves/
Writes: results/{validation,final}/*.csv and *.png

Two views of the test engines
  official    one prediction per engine, at its last recorded flight (the benchmark)
  all_flights every flight of every engine, each engine counted equally. Far more
              data, so it is the steadier view of how often the ranges are right.
Validation engines run to failure, so only all_flights makes sense for them.

Scores are against life capped at 125. RMSE against the raw life is given as well.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

SEEDS = [int(a) for a in sys.argv[2:]] or [0, 1, 2, 3, 4]
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
OUT_DIR = {"val": "results/validation", "test": "results/final"}[SPLIT]
POINT_METHODS = ["local", "pooled", "fedavg", "fedprox"]
RANGE_METHODS = ["ensemble", "quantile", "plain", "ours"]
BANDS = {"all": (0, 999), "0-30": (0, 30), "31-60": (31, 60), "61+": (61, 999)}
NAMES = {"local": "Local only", "pooled": "Pooled", "fedavg": "FedAvg", "fedprox": "FedProx",
         "fed_ensemble": "FedAvg x5", "ensemble": "Deep ensemble", "quantile": "Quantile regression",
         "plain": "Plain conformal", "ours": "Ours"}
COLOURS = {"local": "#f47230", "pooled": "#00b894", "fedavg": "#257de0", "fedprox": "#f2a600",
           "fed_ensemble": "#6a4ce2", "ensemble": "#f47230", "quantile": "#00b894",
           "plain": "#f2a600", "ours": "#257de0"}
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- tables
def views(df):
    """Yield (view name, rows, weights). Weights make every engine count equally."""
    if SPLIT == "test":
        last = df[df.cycle == df.groupby(["op", "unit"]).cycle.transform("max")]
        yield "official", last
    yield "all_flights", df


def engine_weights(df):
    w = 1 / df.groupby(["op", "unit"])["cycle"].transform("size").to_numpy()
    return w / w.sum()


def score_points():
    rows = []
    for seed in SEEDS:
        tables = {m: pd.read_parquet(f"{c.PRED_DIR}/seed{seed}_{m}.parquet") for m in POINT_METHODS}
        mixed = pd.read_parquet(f"results/ranges/seed{seed}.parquet")
        tables["fed_ensemble"] = mixed.assign(point=mixed.ensemble_point.clip(0, c.RUL_CAP))
        for method, table in tables.items():
            for view, df in views(table[table.split == SPLIT]):
                for op, d in df.groupby("op"):
                    w = engine_weights(d)
                    rows.append({"view": view, "method": method, "op": op, "seed": seed,
                                 "rmse": np.sqrt(np.sum(w * (d.point - d.y) ** 2)),
                                 "rmse_raw_life": np.sqrt(np.sum(w * (d.point - d.rul) ** 2)),
                                 "nasa": c.nasa_score(d.point, d.y) if view == "official" else np.nan,
                                 "overestimates": np.sum(w * (d.point > d.y))})
    return pd.DataFrame(rows)


def score_ranges():
    rows = []
    for seed in SEEDS:
        table = pd.read_parquet(f"results/ranges/seed{seed}.parquet")
        for view, df in views(table[table.split == SPLIT]):
            groups = [(op, d) for op, d in df.groupby("op")] + [("ALL", df)]
            for op, d_op in groups:
                for band, (lo, hi) in BANDS.items():
                    d = d_op[d_op.rul.between(lo, hi)]
                    if d.empty:
                        continue
                    w = engine_weights(d)
                    for m in RANGE_METHODS:
                        low, high, limit = d[f"{m}_low"], d[f"{m}_high"], d[f"{m}_limit"]
                        rows.append({"view": view, "method": m, "op": op, "band": band, "seed": seed,
                                     "engines": len(d.groupby(["op", "unit"])),
                                     "coverage": np.sum(w * ((d.y >= low) & (d.y <= high))),
                                     "width": np.sum(w * (high - low)),
                                     # truth below the whole range: life was overestimated
                                     "overestimates": np.sum(w * (d.y < low)),
                                     "limit_holds": np.sum(w * (d.y >= limit))})
    return pd.DataFrame(rows)


def summarise(df, keys):
    """Mean and std over seeds, one row per group."""
    values = [col for col in df.columns if col not in keys + ["seed"]]
    out = df.groupby(keys, sort=False)[values].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


# ---------------------------------------------------------------- figures
def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, color=SOFT)
    ax.tick_params(colors=SOFT, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def save(fig, name):
    fig.savefig(f"{OUT_DIR}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grouped_dots(ax, table, methods, groups, key, value):
    """Mean with a one-std bar, per method, side by side inside each group."""
    for i, m in enumerate(methods):
        d = table[table.method == m].set_index(key).reindex(groups)
        x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * 0.17
        ax.errorbar(x, d[f"{value}_mean"], yerr=d[f"{value}_std"], fmt="o", ms=7, lw=1.5,
                    color=COLOURS[m], label=NAMES[m], markeredgecolor="white")
    ax.set_xticks(range(len(groups)), groups)


def draw_points(points, view):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    methods = ["local", "fedavg", "fedprox", "pooled"]
    grouped_dots(ax, points[points["view"] == view], methods, c.OPERATORS, "op", "rmse")
    style(ax, "Prediction error per operator (mean and std over 5 seeds)", "RMSE, flights")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=SOFT)
    save(fig, "rmse_by_operator")


def draw_ranges(ranges, view):
    d = ranges[ranges["view"] == view]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
    for col, (table, key, groups, what) in enumerate([
            (d[d.band == "all"], "op", c.OPERATORS, "per operator"),
            (d[(d.op == "ALL") & (d.band != "all")], "band", list(BANDS)[1:], "by true flights left")]):
        for row, (value, title, unit) in enumerate([
                ("coverage", "How often the range is right", "share of predictions"),
                ("width", "Range width", "flights")]):
            grouped_dots(axes[row, col], table, RANGE_METHODS, groups, key, value)
            style(axes[row, col], f"{title}, {what}", unit)
        axes[0, col].axhline(0.9, color=INK, lw=1, ls="--")
        axes[0, col].text(axes[0, col].get_xlim()[1], 0.9, " 90%", va="center", color=SOFT, fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.04), labelcolor=SOFT)
    fig.suptitle({"official": "Test engines, last recorded flight",
                  "all_flights": f"{SPLIT.capitalize()} engines, every flight"}[view],
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    save(fig, f"ranges_{view}")


def draw_curves():
    curves = pd.concat([pd.read_csv(f"results/curves/seed{s}_federated.csv") for s in SEEDS])
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), sharey=True)
    for ax, op in zip(axes, c.OPERATORS):
        for m in ("fedavg", "fedprox"):
            d = curves[(curves.op == op) & (curves.method == m)].groupby("round").val_rmse
            mean, std = d.mean(), d.std()
            ax.plot(mean.index, mean, lw=2, color=COLOURS[m], label=NAMES[m])
            ax.fill_between(mean.index, mean - std, mean + std, color=COLOURS[m], alpha=0.12, lw=0)
        style(ax, op, "Validation RMSE, flights" if op == "FD001" else "")
        ax.set_xlabel("Round", color=SOFT)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0].legend(frameon=False, labelcolor=SOFT)
    fig.tight_layout()
    save(fig, "federated_curves")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    points, ranges = score_points(), score_ranges()
    points.to_csv(f"{OUT_DIR}/points_per_seed.csv", index=False)
    ranges.to_csv(f"{OUT_DIR}/ranges_per_seed.csv", index=False)
    points, ranges = summarise(points, ["view", "method", "op"]), summarise(ranges, ["view", "method", "op", "band"])
    points.round(4).to_csv(f"{OUT_DIR}/points.csv", index=False)
    ranges.round(4).to_csv(f"{OUT_DIR}/ranges.csv", index=False)

    main_view = "official" if SPLIT == "test" else "all_flights"
    draw_points(points, main_view)
    for view in ranges["view"].unique():
        draw_ranges(ranges, view)
    draw_curves()

    for view in points["view"].unique():
        print(f"\n=== {SPLIT} engines, view: {view} ===\nRMSE")
        print(points[points["view"] == view].pivot(index="method", columns="op", values="rmse_mean")
              .reindex(POINT_METHODS + ["fed_ensemble"]).round(2).to_string())
        d = ranges[ranges["view"] == view].assign(cell=lambda t: t.op + " " + t.band)
        d = d[(d.band == "all") | (d.op == "ALL") | (d.band == "0-30")]
        for value in ("coverage", "width", "limit_holds"):
            print(value)
            print(d.pivot(index="method", columns="cell", values=f"{value}_mean")
                  .reindex(RANGE_METHODS).round(3 if value != "width" else 1).to_string())


if __name__ == "__main__":
    main()
