"""
Try one change of settings and print validation RMSE. Never loads test or demo.

  python tune.py fedavg window=30              one change, seeds 0-2
  python tune.py pooled smooth=10 --seeds 0
Methods: local, pooled, fedavg, fedprox. Results are logged in results/EXPERIMENTS.md.
"""
import ast
import sys
import time
import numpy as np
import common as c


def main():
    args, seeds = sys.argv[1:], [0, 1, 2]
    if "--seeds" in args:
        at = args.index("--seeds")
        args, seeds = args[:at], [int(a) for a in args[at + 1:]]
    method, cfg = args[0], dict(c.SETTINGS)
    assert method in ("local", "pooled", "fedavg", "fedprox"), f"unknown method {method!r}"
    for change in args[1:]:
        key, value = change.split("=")
        assert key in cfg, f"unknown setting {key}"
        cfg[key] = value if key == "client_weight" else ast.literal_eval(value)

    rows = []
    for seed in seeds:
        start = time.time()
        train = {op: c.to_device(c.make_windows(seed, op, "train", cfg)) for op in c.OPERATORS}
        val = {op: c.to_device(c.make_windows(seed, op, "val", cfg)) for op in c.OPERATORS}
        if method == "local":
            models = {op: c.train_central(train[op], {op: val[op]}, cfg, seed)[0] for op in val}
        elif method == "pooled":
            model, history = c.train_central(c.merge(list(train.values())), val, cfg, seed)
            models = dict.fromkeys(val, model)
        else:
            mu = cfg["mu"] if method == "fedprox" else 0.0
            model, history = c.train_federated(train, val, cfg, seed, mu)
            models = dict.fromkeys(val, model)
        rows.append([c.val_rmse(models[op], val[op]) for op in c.OPERATORS])
        best = "" if method == "local" else \
            f" best step {np.argmin([np.mean(list(h.values())) for h in history]) + 1}/{len(history)}"
        print(f"  seed {seed}: {np.round(rows[-1], 2)}{best} ({time.time() - start:.0f}s)", flush=True)
    mean = np.mean(rows, axis=0)
    print(f"{' '.join(args)}: " + " ".join(f"{op} {m:.2f}" for op, m in zip(c.OPERATORS, mean))
          + f" | mean {mean.mean():.2f}")


if __name__ == "__main__":
    main()
