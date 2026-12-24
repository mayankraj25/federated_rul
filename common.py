"""
Pieces shared by the numbered scripts: settings, windows, the network, training
loops and point metrics. Nothing here reads test or demo engines by itself.
"""
import copy
import os
import numpy as np
import pandas as pd
import torch
from torch import nn

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

DATA_DIR = "data/processed"
OPERATORS = ["FD001", "FD002", "FD003", "FD004"]
RUL_CAP = 125            # a healthy engine shows no wear, so "125 or more" is one class
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Settings chosen on validation engines only. results/EXPERIMENTS.md has the history.
SETTINGS = {
    "window": 80,                # flights the network looks back on
    "sensors": [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21],
    "smooth": 0,                 # span of the backward-looking sensor average (0 = off)
    "age": True,                 # also feed the flight number
    "channels": 32,
    "hidden": 128,
    "dropout": 0.2,
    "lr": 1e-3,
    "batch": 256,
    "epochs": 12,                # epochs for local-only and pooled training
    "rounds": 12,                # federated rounds
    "local_epochs": 1,           # passes over own data per round
    "mu": 0.01,                  # FedProx pull towards the shared model
    "client_weight": "equal",    # "equal" = same say, "size" = by number of windows
}
MIN_FLIGHTS = 15         # do not predict before an engine has flown this often

# Network outputs, in order.
POINT, Q_LOW, Q_HIGH, LOG_VAR = 0, 1, 2, 3
QUANTILES = {Q_LOW: 0.05, Q_HIGH: 0.95}


# ---------------------------------------------------------------- data
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_windows(seed, op, split, cfg):
    """Cut one operator's split into windows, one per flight.

    Returns a dict. "rows" holds the sensor rows and "index" says which rows make
    up each window. An engine shorter than the window repeats its first flight.
    """
    z = np.load(f"{DATA_DIR}/seed{seed}_{op}.npz")
    keep = z["split"] == split
    unit, cycle = z["unit"][keep], z["cycle"][keep]
    x = z["sensors"][keep][:, [s - 1 for s in cfg["sensors"]]]
    if cfg["smooth"]:            # uses current and earlier flights only
        x = (pd.DataFrame(x).groupby(unit).ewm(span=cfg["smooth"]).mean()
             .sort_index(level=1).to_numpy(np.float32))
    if cfg["age"]:
        x = np.column_stack([x, cycle / 200.0]).astype(np.float32)

    row = np.arange(len(unit))
    first = row - (cycle - 1)                            # first row of the same engine
    index = np.maximum(row[:, None] - np.arange(cfg["window"])[::-1], first[:, None])
    assert (unit[index] == unit[:, None]).all(), "a window mixes two engines"
    ok = cycle >= MIN_FLIGHTS
    rul = z["rul"][keep][ok]
    return {"rows": torch.tensor(x), "index": torch.tensor(index[ok]),
            "y": torch.tensor(np.minimum(rul, RUL_CAP)),
            "rul": rul, "unit": unit[ok], "cycle": cycle[ok], "cond": z["cond"][keep][ok]}


def merge(parts):
    """Join several operators' windows (used by the pooled baseline only)."""
    offset, index = 0, []
    for p in parts:
        index.append(p["index"] + offset)
        offset += len(p["rows"])
    return {"rows": torch.cat([p["rows"] for p in parts]), "index": torch.cat(index),
            "y": torch.cat([p["y"] for p in parts])}


def to_device(d):
    return {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in d.items()}


# ---------------------------------------------------------------- network
class CnnLstm(nn.Module):
    """Two convolutions find short patterns, an LSTM follows them over time.

    Four outputs come from one network: the prediction, a 5% and a 95% quantile
    (for quantile regression), and a log variance (for the deep ensemble).
    """
    def __init__(self, cfg):
        super().__init__()
        n_in, c, h = len(cfg["sensors"]) + cfg["age"], cfg["channels"], cfg["hidden"]
        self.conv = nn.Sequential(nn.Conv1d(n_in, c, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(c, c, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(c, h, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(h, 32), nn.ReLU(),
                                  nn.Linear(32, 4))

    def forward(self, x):                                # x: batch, flights, sensors
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.head(self.lstm(z)[0][:, -1])


def loss_fn(out, y):
    """Huber loss for the prediction plus small losses for the uncertainty outputs.

    Targets are divided by the cap, so everything is on a 0-1 scale. The variance
    is fitted around the detached prediction so it cannot disturb it.
    """
    y = y / RUL_CAP
    loss = nn.functional.smooth_l1_loss(out[:, POINT], y, beta=0.1) * 10
    for column, q in QUANTILES.items():
        error = y - out[:, column]
        loss = loss + torch.maximum(q * error, (q - 1) * error).mean()
    log_var = out[:, LOG_VAR].clamp(-9, 3)
    squared = (y - out[:, POINT].detach()) ** 2
    return loss + 0.05 * (log_var + squared / log_var.exp()).mean()


# ---------------------------------------------------------------- training
def run_epoch(model, data, cfg, optimiser, anchor=None, mu=0.0):
    """One pass over the data. anchor and mu > 0 add the FedProx pull."""
    model.train()
    for batch in torch.randperm(len(data["y"])).to(DEVICE).split(cfg["batch"]):
        loss = loss_fn(model(data["rows"][data["index"][batch]]), data["y"][batch])
        if mu > 0:
            loss = loss + mu / 2 * sum(((p - a) ** 2).sum()
                                       for p, a in zip(model.parameters(), anchor))
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()


def cosine(cfg, steps):
    """Learning rate that falls smoothly from cfg['lr'] to 5% of it."""
    t = np.arange(steps) / max(1, steps - 1)
    return cfg["lr"] * (0.05 + 0.95 * (1 + np.cos(np.pi * t)) / 2)


@torch.no_grad()
def predict(model, data):
    """All four outputs in flights (log variance stays on the 0-1 scale)."""
    model.eval()
    out = torch.cat([model(data["rows"][i]) for i in data["index"].split(4096)]).cpu().numpy()
    out[:, :LOG_VAR] *= RUL_CAP
    out[:, POINT] = out[:, POINT].clip(0, RUL_CAP)
    return out


def train_central(train, val, cfg, seed):
    """Train on one data set. Keeps the epoch that is best on validation engines.

    val is a dict {operator: windows}; the score is the mean RMSE over them.
    """
    set_seed(seed)
    model = CnnLstm(cfg).to(DEVICE)
    best, best_state, history = np.inf, None, []
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    for lr in cosine(cfg, cfg["epochs"]):
        optimiser.param_groups[0]["lr"] = float(lr)
        run_epoch(model, train, cfg, optimiser)
        scores = {op: val_rmse(model, v) for op, v in val.items()}
        history.append(scores)
        if np.mean(list(scores.values())) < best:
            best, best_state = np.mean(list(scores.values())), copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


def train_federated(clients, val, cfg, seed, mu=0.0):
    """FedAvg (mu = 0) or FedProx (mu > 0).

    Each round the server sends one set of weights out. Every client trains a copy
    on its own engines and returns only: its weights, its window count and its
    validation RMSE. The server averages the weights. No rows are exchanged.
    """
    set_seed(seed)
    server = CnnLstm(cfg).to(DEVICE)
    sizes = {op: len(c["y"]) for op, c in clients.items()}
    if cfg["client_weight"] == "equal":
        sizes = {op: 1 for op in sizes}
    share = {op: s / sum(sizes.values()) for op, s in sizes.items()}
    best, best_state, history = np.inf, None, []
    for lr in cosine(cfg, cfg["rounds"]):
        anchor = [p.detach().clone() for p in server.parameters()]
        average = {k: torch.zeros_like(v) for k, v in server.state_dict().items()}
        for op, own_data in clients.items():
            local = copy.deepcopy(server)
            optimiser = torch.optim.Adam(local.parameters(), lr=float(lr))
            for _ in range(cfg["local_epochs"]):
                run_epoch(local, own_data, cfg, optimiser, anchor, mu)
            for k, v in local.state_dict().items():
                average[k] += share[op] * v
        server.load_state_dict(average)
        scores = {op: val_rmse(server, v) for op, v in val.items()}
        history.append(scores)
        if np.mean(list(scores.values())) < best:
            best, best_state = np.mean(list(scores.values())), copy.deepcopy(average)
    server.load_state_dict(best_state)
    return server, history


# ---------------------------------------------------------------- point metrics
def rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def nasa_score(pred, true):
    """NASA's penalty, summed over engines. Predicting too much life costs more."""
    d = np.asarray(pred) - np.asarray(true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1))


def val_rmse(model, data):
    return rmse(predict(model, data)[:, POINT], data["y"].cpu().numpy())


# ---------------------------------------------------------------- saving predictions
PRED_DIR = "data/predictions"


def seeds_from_command_line(default):
    """`python 02_baselines.py 0 3` runs seeds 0 and 3. No arguments: all seeds."""
    import sys
    return [int(a) for a in sys.argv[1:]] or default


def predictions_table(model, seed, op, cfg, splits=("val", "cal", "demo", "test")):
    """Predict every flight of the given splits. Nothing is scored here."""
    parts = []
    for split in splits:
        data = to_device(make_windows(seed, op, split, cfg))
        out = predict(model, data)
        parts.append(pd.DataFrame({
            "op": op, "split": split, "unit": data["unit"], "cycle": data["cycle"],
            "cond": data["cond"], "rul": data["rul"], "y": np.minimum(data["rul"], RUL_CAP),
            "point": out[:, POINT], "q_low": out[:, Q_LOW], "q_high": out[:, Q_HIGH],
            "sd": np.exp(out[:, LOG_VAR].clip(-9, 3) / 2) * RUL_CAP}))
    return pd.concat(parts, ignore_index=True)


def save_predictions(tables, seed, name):
    os.makedirs(PRED_DIR, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_parquet(f"{PRED_DIR}/seed{seed}_{name}.parquet")
