"""Look for better settings of the Random Forest and the CNN.

    python src/tune.py forest                 # train all settings, then choose
    python src/tune.py cnn --part 1/3         # train only the first third (parts can run in parallel)
    python src/tune.py cnn                    # afterwards: train what is missing, then choose

In every fold, the settings with the lowest validation error, averaged over the three seeds, are
chosen. The three seeds have nine different validation bearings, none of them a test bearing of that
fold. The predictions with the chosen settings are saved as the run "tuned". Finished trainings are
kept in results/tuned/grid/, so an interrupted search can be continued."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from evaluation import FOLDS, SEEDS, split
from experiment import load_data, prediction_table, prepare_tensorflow, save_run
from models import CNN, FOREST, Options, fit_predict

GRIDS = {"forest": {"max_features": [.1, 1 / 3, 1.0], "max_depth": [None, 6],
                    "min_weight_fraction_leaf": [0.0, .002, .01, .03]},
         "cnn": {"learning_rate": [3e-4, 1e-3, 3e-3], "dropout": [0.0, .3, .5], "l2": [0.0, 1e-3]}}
FIRST = {"forest": FOREST, "cnn": CNN}
FOLDER = RESULTS_DIR / "tuned"


def grid(model):
    """All combinations of the settings, as a list of dicts."""
    return [dict(zip(GRIDS[model], values)) for values in itertools.product(*GRIDS[model].values())]


def path(model, number, fold, seed, suffix):
    """File of one training. number: position of the settings in grid(model)."""
    return FOLDER / "grid" / f"{model}_{number:02d}_f{fold}_s{seed}{suffix}"


def train(model, data, spectra, part, parts):
    """Train one part of the grid in all folds and with all seeds, except what is already there."""
    (FOLDER / "grid").mkdir(parents=True, exist_ok=True)
    for number, settings in list(enumerate(grid(model)))[part - 1::parts]:
        for fold, seed in itertools.product(FOLDS, SEEDS):
            if path(model, number, fold, seed, ".json").exists():
                continue
            bearings = split(fold, seed)
            pred, info = fit_predict(model, data, spectra, bearings, seed, Options(settings=settings))
            np.save(path(model, number, fold, seed, ".npy"), pred)
            path(model, number, fold, seed, ".json").write_text(
                json.dumps({"fold": fold, "val": bearings[1], **settings, **info}))
        print(model, number, settings, flush=True)


def choose(model, data):
    """Pick the best settings of every fold and save their test predictions."""
    settings = grid(model)
    info = {(i, fold, seed): json.loads(path(model, i, fold, seed, ".json").read_text())
            for i in range(len(settings)) for fold in FOLDS for seed in SEEDS}
    val = np.array([[np.mean([info[i, fold, seed]["val_rmse"] for seed in SEEDS]) for fold in FOLDS]
                    for i in range(len(settings))])
    best = val.argmin(axis=0)
    table = pd.DataFrame(settings).assign(val_rmse=val.mean(axis=1),
                                          folds_chosen=np.bincount(best, minlength=len(settings)),
                                          first_settings=[s == FIRST[model] for s in settings])
    table.to_csv(FOLDER / f"grid_{model}.csv", index=False)
    print(table.sort_values("val_rmse").round(4).to_string())
    for seed in SEEDS:
        tables = [prediction_table(data, split(fold, seed)[2], np.load(path(model, i, fold, seed, ".npy")),
                                   model=model, seed=seed, fold=fold) for fold, i in zip(FOLDS, best)]
        save_run("tuned", model, seed, pd.concat(tables),
                 [info[i, fold, seed] for fold, i in zip(FOLDS, best)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(GRIDS))
    parser.add_argument("--part", help="train only a part of the grid, for example 1/3")
    args = parser.parse_args()
    if args.model == "cnn":
        prepare_tensorflow()
    data, spectra = load_data()
    part, parts = map(int, (args.part or "1/1").split("/"))
    train(args.model, data, spectra, part, parts)
    if not args.part:
        choose(args.model, data)


if __name__ == "__main__":
    main()
