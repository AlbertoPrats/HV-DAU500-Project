"""Choose between runs separately in every fold and seed, by the error on the validation bearings.

    python src/choose.py forest relative fault_frequencies"""
import sys

import numpy as np
import pandas as pd

from evaluation import FOLDS, SEEDS, per_bearing
from experiment import load_info, load_predictions


def main(model, runs):
    chosen, picks = [], []
    for seed in SEEDS:
        val = np.array([[info["val_rmse"] for info in load_info(run, model, seed)] for run in runs])
        test = [load_predictions(run, [model], [seed]) for run in runs]
        for fold, best in zip(FOLDS, val.argmin(axis=0)):
            picks.append(runs[best])
            chosen.append(test[best][test[best].fold == fold])
    rmse = per_bearing(pd.concat(chosen)).groupby("seed").rmse.mean()
    counts = {run: picks.count(run) for run in runs}
    print(f"\n{model}: times chosen {counts}, test RMSE {rmse.mean():.3f} (sd {rmse.std():.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
