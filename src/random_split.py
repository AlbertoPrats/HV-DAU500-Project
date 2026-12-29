"""Why the data is split by bearing: the first Random Forest, tested with recordings split at random.

Recordings of the same bearing are then in the training and in the test data, so the model can
recognise the bearing and the error looks far too small. Needs the run "first".

    python src/random_split.py"""
import numpy as np
import pandas as pd

from evaluation import FOLDS, SEEDS, per_bearing
from experiment import load_data, load_predictions, prediction_table, save_run
from models import Options, feature_matrix, train_forest


def predict(data, x, seed):
    """Test every recording once. As in the split by bearing, one fifth of the data is used for
    testing and three fifths for training. The last fifth (validation there) is not needed."""
    part = np.random.default_rng(seed).permutation(len(data)) % 5 + 1
    pred = np.empty(len(data))
    for fold in FOLDS:
        test, unused = part == fold, part == fold % 5 + 1
        train = ~test & ~unused
        forest = train_forest(x[train], data.target[train], data.bearing[train], seed, {}, n_jobs=-1)
        pred[test] = forest.predict(x[test])
    return prediction_table(data, data.bearing.unique(), pred, model="forest", seed=seed, fold=part)


def main():
    data, _ = load_data(target="linear")
    x = feature_matrix(data, Options(inputs="absolute"))
    tables = []
    for seed in SEEDS:
        tables.append(predict(data, x, seed))
        save_run("random_split", "forest", seed, tables[-1], [])
    print("RMSE of the first Random Forest (mean of the bearings, then mean and sd of the seeds)")
    for name, table in (("split by bearing", load_predictions("first", ["forest"])),
                        ("random split", pd.concat(tables))):
        rmse = per_bearing(table).groupby("seed").rmse.mean()
        print(f"{name:17s} {rmse.mean():.3f} (sd {rmse.std():.3f})")


if __name__ == "__main__":
    main()
