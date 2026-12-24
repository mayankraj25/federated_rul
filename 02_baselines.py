"""
Stage 2 - Baselines.

Reads : data/processed/
Writes: models/seed{S}_local_{op}.pt, models/seed{S}_pooled.pt
        data/predictions/seed{S}_{local,pooled}.parquet
        results/curves/seed{S}_baselines.csv   (validation RMSE per epoch)

local  : every operator trains alone on its own engines.
pooled : all rows in one place. Not allowed in practice; it is the reference to reach.

Test engines are predicted here but only scored in 05_evaluate.py.
"""
import os
import time
import pandas as pd
import torch
import common as c

SEEDS = [0, 1, 2, 3, 4]
MODEL_DIR = "models"
CURVE_DIR = "results/curves"


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CURVE_DIR, exist_ok=True)
    cfg = c.SETTINGS
    for seed in c.seeds_from_command_line(SEEDS):
        start, curves = time.time(), []
        train = {op: c.to_device(c.make_windows(seed, op, "train", cfg)) for op in c.OPERATORS}
        val = {op: c.to_device(c.make_windows(seed, op, "val", cfg)) for op in c.OPERATORS}

        # (a) each operator alone
        tables = []
        for op in c.OPERATORS:
            model, history = c.train_central(train[op], {op: val[op]}, cfg, seed)
            torch.save(model.state_dict(), f"{MODEL_DIR}/seed{seed}_local_{op}.pt")
            tables.append(c.predictions_table(model, seed, op, cfg))
            curves += [("local", op, e + 1, h[op]) for e, h in enumerate(history)]
            print(f"seed {seed} local  {op}: validation RMSE {c.val_rmse(model, val[op]):.2f}", flush=True)
        c.save_predictions(tables, seed, "local")

        # (b) all data pooled
        model, history = c.train_central(c.merge(list(train.values())), val, cfg, seed)
        torch.save(model.state_dict(), f"{MODEL_DIR}/seed{seed}_pooled.pt")
        c.save_predictions([c.predictions_table(model, seed, op, cfg) for op in c.OPERATORS],
                           seed, "pooled")
        curves += [("pooled", op, e + 1, h[op]) for e, h in enumerate(history) for op in h]
        print(f"seed {seed} pooled: " + ", ".join(
            f"{op} {c.val_rmse(model, val[op]):.2f}" for op in c.OPERATORS)
            + f"  ({time.time() - start:.0f}s)", flush=True)

        pd.DataFrame(curves, columns=["method", "op", "epoch", "val_rmse"]).to_csv(
            f"{CURVE_DIR}/seed{seed}_baselines.csv", index=False)


if __name__ == "__main__":
    main()
