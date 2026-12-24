"""
Stage 3 - Federated training with four clients (one per operator).

Reads : data/processed/
Writes: models/seed{S}_{fedavg,fedprox}.pt, models/seed{S}_member{M}.pt
        data/predictions/seed{S}_{fedavg,fedprox,member1..4}.parquet
        results/curves/seed{S}_federated.csv   (validation RMSE per round and client)

What crosses the network: model weights, window counts and validation RMSE.
Never rows, windows, labels or scaling statistics. See train_federated in common.py.

The extra members are the base method trained again from other random starts. They
are only used as the deep ensemble in stage 4.
"""
import os
import time
import pandas as pd
import torch
import common as c

SEEDS = [0, 1, 2, 3, 4]
BASE = "fedavg"                  # method used for the ranges, chosen on validation
EXTRA_MEMBERS = 4                # with the base model this makes an ensemble of 5
MODEL_DIR = "models"
CURVE_DIR = "results/curves"


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CURVE_DIR, exist_ok=True)
    cfg = c.SETTINGS
    mu_of = {"fedavg": 0.0, "fedprox": cfg["mu"]}
    for seed in c.seeds_from_command_line(SEEDS):
        curves = []
        clients = {op: c.to_device(c.make_windows(seed, op, "train", cfg)) for op in c.OPERATORS}
        val = {op: c.to_device(c.make_windows(seed, op, "val", cfg)) for op in c.OPERATORS}

        runs = [(name, seed, mu) for name, mu in mu_of.items()]
        runs += [(f"member{m}", 100 * m + seed, mu_of[BASE]) for m in range(1, EXTRA_MEMBERS + 1)]
        for name, start_seed, mu in runs:
            start = time.time()
            model, history = c.train_federated(clients, val, cfg, start_seed, mu)
            torch.save(model.state_dict(), f"{MODEL_DIR}/seed{seed}_{name}.pt")
            c.save_predictions([c.predictions_table(model, seed, op, cfg) for op in c.OPERATORS],
                               seed, name)
            curves += [(name, op, r + 1, h[op]) for r, h in enumerate(history) for op in h]
            print(f"seed {seed} {name:8s}: " + ", ".join(
                f"{op} {c.val_rmse(model, val[op]):.2f}" for op in c.OPERATORS)
                + f"  ({time.time() - start:.0f}s)", flush=True)

        pd.DataFrame(curves, columns=["method", "op", "round", "val_rmse"]).to_csv(
            f"{CURVE_DIR}/seed{seed}_federated.csv", index=False)


if __name__ == "__main__":
    main()
