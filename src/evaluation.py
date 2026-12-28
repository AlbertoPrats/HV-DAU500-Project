"""How every model is tested: splits by bearing, start of wear, target and figures of merit."""
import numpy as np
import pandas as pd

from config import BEARINGS

SEEDS = (0, 1, 2)
FOLDS = (1, 2, 3, 4, 5)
LATE = 0.2                  # a prediction is late if it is more than this above the true value


def split(fold, seed):
    """Return the training, validation and test bearings of one fold.

    Tested are bearings 1_f, 2_f and 3_f, one per condition. Three of the other twelve are used
    for validation (different ones for every seed) and nine for training."""
    val = (fold + seed) % 5 + 1
    test_b, val_b = [[f"{c}_{i}" for c in (1, 2, 3)] for i in (fold, val)]
    train_b = [b for b in BEARINGS if b not in test_b + val_b]
    assert len(train_b) == 9 and fold != val
    return train_b, val_b, test_b


def bearing_weights(bearing):
    """Weight per recording, so that every bearing counts the same however long it lived (mean 1)."""
    w = 1 / bearing.map(bearing.value_counts()).to_numpy(float)
    return w / w.mean()


# ---------------------------------------------------------------- start of wear and target

def first_run(above, consecutive=3):
    """Index of the first run of `consecutive` True values, or None."""
    for t in range(len(above) - consecutive + 1):
        if above[t:t + consecutive].all():
            return t
    return None


def wear_onset(rms, factor=1.5, healthy=10):
    """Index of the recording where wear starts: the RMS of a channel stays above factor x its
    healthy level (median of the first recordings) for three recordings. Without such a point: the
    last recording. rms has the shape (recordings, 2)."""
    ratio = (rms / np.median(rms[:healthy], axis=0)).max(axis=1)
    onset = first_run(ratio > factor)
    return len(rms) - 1 if onset is None else onset


def sensitive_onset(signals, k=3):
    """Second definition of the start of wear, used to test the conclusions (second_target.py):
    a signal stays above mean + k standard deviations of the first tenth of the life (5 to 100
    recordings) for three recordings. Without such a point: 0. signals: (recordings, signals)."""
    n = int(np.clip(len(signals) // 10, 5, 100))
    above = signals > signals[:n].mean(axis=0) + k * signals[:n].std(axis=0)
    runs = [first_run(column[n:]) for column in above.T]
    return min((n + t for t in runs if t is not None), default=0)


def detected_wear(rms, healthy=10, consecutive=3):
    """Wear as it would be noticed during operation: True from the recording that completes the run
    of high values, and not before the healthy level itself is known."""
    out = np.zeros(len(rms), bool)
    onset = wear_onset(rms, healthy=healthy)
    if onset < len(rms) - 1:
        out[max(onset + consecutive, healthy) - 1:] = True
    return out


def piecewise_target(life, onset):
    """1 until wear starts, then a straight line down to 0 at the last recording."""
    t = np.arange(life)
    return np.clip((life - 1 - t) / max(life - 1 - onset, 1), 0, 1)


# ---------------------------------------------------------------- figures of merit

def phm_score(true, pred):
    """Score of the IEEE PHM 2012 challenge (1 = perfect). Predicting too much life costs more."""
    ok = true > 0
    error = 100 * (true[ok] - pred[ok]) / true[ok]
    return np.exp(np.log(.5) * np.where(error <= 0, -error / 5, error / 20)).mean()


def bearing_metrics(g):
    """Figures of merit of one bearing. g: table with the columns true, pred and worn."""
    true, pred, worn = g.true.to_numpy(), g.pred.to_numpy(), g.worn.to_numpy()
    error = pred - true
    return pd.Series({"rmse": np.sqrt((error ** 2).mean()), "mae": np.abs(error).mean(),
                      "mse": (error ** 2).mean(), "true_mean": true.mean(), "true_sq": (true ** 2).mean(),
                      "phm": phm_score(true, pred), "late": 100 * (error[worn] > LATE).mean()})


def per_bearing(predictions):
    """Figures of merit for every model, seed and bearing."""
    groups = predictions.groupby(["model", "seed", "bearing"])
    return groups.apply(bearing_metrics, include_groups=False).reset_index()


def summary(metrics):
    """One row per model: mean over the 15 bearings, then mean and standard deviation over the seeds.

    skill: how much lower the RMSE is than that of the model "mean" [%]
    r2:    over all bearings together, because per bearing it explodes if the target hardly changes
    late:  share of late predictions in the wear stage [%]"""
    columns = ["rmse", "mae", "phm", "late", "mse", "true_mean", "true_sq"]
    by_seed = metrics.groupby(["model", "seed"])[columns].mean()
    by_seed["r2"] = 1 - by_seed.mse / (by_seed.true_sq - by_seed.true_mean ** 2)
    by_seed = by_seed[["rmse", "mae", "r2", "phm", "late"]]
    out = by_seed.groupby("model").mean()
    by_bearing = metrics.groupby(["model", "bearing"]).rmse.mean()
    out.insert(0, "skill", 100 * (1 - out.rmse / out.rmse.get("mean", np.nan)))
    out.insert(2, "rmse_seed_sd", by_seed.rmse.groupby("model").std())
    out.insert(3, "rmse_bearing_sd", by_bearing.groupby("model").std())
    return out.sort_values("rmse", ascending=False)


# ---------------------------------------------------------------- uncertainty

def bootstrap_rows(n=15, repeats=10_000):
    """Random samples of the n bearings with replacement, shape (repeats, n). Always the same ones."""
    return np.random.default_rng(0).integers(0, n, (repeats, n))


def interval(values):
    """95 % interval of bootstrap results."""
    return np.percentile(values, [2.5, 97.5])


def difference(a, b):
    """Mean of a - b over the bearings and its 95 % interval, as text."""
    d = np.asarray(a) - np.asarray(b)
    low, high = interval(d[bootstrap_rows(len(d))].mean(axis=1))
    return f"{d.mean():+.3f} [{low:+.3f}, {high:+.3f}]"
