"""A Random Forest that predicts a cautious remaining life, for fewer late warnings.

    python src/cautious.py          # needs the run "tuned"; results in results/cautious/

Quantile regression forest (Meinshausen, 2006): every leaf keeps the distribution of its training
targets and not only their mean. The remaining life is larger than the predicted quantile q with
probability 1 - q, so a small q is cautious. In every fold, the largest q with at most 10 % late
predictions on the validation bearings (mean of the seeds) is chosen, or 0.1 if there is none."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from config import RESULTS_DIR
from evaluation import FOLDS, LATE, SEEDS, bearing_weights, difference, per_bearing, split
from experiment import load_data, tuned_options
from models import Options, feature_matrix, masks, train_forest

QUANTILES = (.5, .4, .3, .2, .1)
LIMIT = 10                                              # accepted share of late predictions [%]
LEVELS = np.linspace(0, 1, 201)                         # targets are stored in steps of 0.005
FOLDER = RESULTS_DIR / "cautious"


def leaf_matrix(forest, x):
    """Sparse matrix (rows of x, all nodes of all trees) with a 1 for every leaf a row falls into."""
    leaves = forest.apply(x)
    offset = np.concatenate([[0], np.cumsum([tree.tree_.node_count for tree in forest.estimators_])])
    rows, columns = np.repeat(np.arange(len(x)), leaves.shape[1]), (leaves + offset[:-1]).ravel()
    return sparse.csr_matrix((np.ones(columns.size), (rows, columns)), shape=(len(x), offset[-1]))


def predict_quantiles(forest, x_train, target, weight, x):
    """Quantiles of the remaining life, shape (rows of x, quantiles)."""
    level = np.round(target * (len(LEVELS) - 1)).astype(int)
    targets = sparse.csr_matrix((weight, (np.arange(len(level)), level)), shape=(len(level), len(LEVELS)))
    per_leaf = (leaf_matrix(forest, x_train).T @ targets).tocsr()       # weight of each target level
    total = np.asarray(per_leaf.sum(axis=1)).ravel()
    per_leaf = sparse.diags(1 / np.where(total > 0, total, 1)) @ per_leaf
    share = np.cumsum((leaf_matrix(forest, x) @ per_leaf).toarray(), axis=1)
    share /= share[:, -1:]
    return np.stack([LEVELS[(share >= q - 1e-9).argmax(axis=1)] for q in QUANTILES], axis=1)


def predict_all(data):
    """Mean and quantiles for the validation and test bearings of all folds and seeds."""
    x = feature_matrix(data, Options())

    def one_training(job):
        fold, seed = job
        train, val, test = masks(data, split(fold, seed))
        target, weight = data.target[train].to_numpy(), bearing_weights(data.bearing[train])
        settings = tuned_options("forest", fold, seed).settings
        forest = train_forest(x[train], target, data.bearing[train], seed, settings, n_jobs=3)
        tables = []
        for part, rows in (("val", val), ("test", test)):
            quantiles = predict_quantiles(forest, x[train], target, weight, x[rows])
            for name, pred in zip(("mean", *QUANTILES), (forest.predict(x[rows]), *quantiles.T)):
                tables.append(data.loc[rows, ["bearing", "minute", "worn"]].assign(
                    true=data.target[rows], pred=pred, model=str(name), seed=seed, fold=fold, part=part))
        return pd.concat(tables)

    with ThreadPoolExecutor(4) as pool:
        return pd.concat(pool.map(one_training, [(f, s) for f in FOLDS for s in SEEDS]))


def choose_quantiles(predictions):
    """Quantile for every fold, chosen on the validation bearings."""
    val = predictions[predictions.part == "val"]
    late = pd.DataFrame({fold: per_bearing(g).groupby("model").late.mean() for fold, g in val.groupby("fold")})
    print(f"late predictions on the validation bearings, per fold [%]\n{late.round(1).to_string()}")
    return {fold: next((q for q in QUANTILES if late.loc[str(q), fold] <= LIMIT), QUANTILES[-1])
            for fold in FOLDS}


def early_share(predictions):
    """Share of predictions that are too low by more than the limit used for late ones [%]."""
    early = predictions.assign(early=predictions.pred < predictions.true - LATE)
    return 100 * early.groupby(["model", "seed", "bearing"]).early.mean().groupby("model").mean()


def main():
    predictions = predict_all(load_data()[0])
    chosen = choose_quantiles(predictions)
    print("quantile per fold:", chosen)

    test = predictions[predictions.part == "test"].drop(columns="part")
    cautious = pd.concat([test[(test.fold == fold) & (test.model == str(q))] for fold, q in chosen.items()])
    everything = pd.concat([test, cautious.assign(model="cautious")])
    metrics = per_bearing(everything)
    table = metrics.groupby("model")[["rmse", "mae", "phm", "late"]].mean()
    table["late_seed_sd"] = metrics.groupby(["model", "seed"]).late.mean().groupby("model").std()
    table["early_wear_stage"] = early_share(everything[everything.worn])
    table["early_healthy_stage"] = early_share(everything[~everything.worn])
    print(f"\ntest bearings\n{table.round(3).to_string()}")
    bearings = metrics.groupby(["bearing", "model"])[["rmse", "late"]].mean().unstack()
    for name in ("rmse", "late"):
        print(f"{name}, cautious - mean:", difference(bearings[name, "cautious"], bearings[name, "mean"]))

    FOLDER.mkdir(parents=True, exist_ok=True)
    table.to_csv(FOLDER / "tradeoff.csv")
    everything[everything.model == "cautious"].to_csv(FOLDER / "predictions.csv", index=False)
    (FOLDER / "quantiles.json").write_text(json.dumps(chosen))


if __name__ == "__main__":
    main()
