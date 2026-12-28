"""Which frequency bands does the final Random Forest use? Needs the run "tuned".

    python src/bands.py

shuffled: rise in validation RMSE when one band (both sensors) is shuffled
alone:    validation RMSE of a forest that sees nothing but this band"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from evaluation import FOLDS, SEEDS, split
from experiment import load_data, tuned_options
from features import N_ENERGY_BANDS
from importance import error_rise
from models import Options, feature_matrix, feature_names, masks, mean_bearing_rmse, train_forest
from plot_style import BLUE, COLUMN, plt, save

EDGES = [f"{1.6 * i:.1f}" for i in range(N_ENERGY_BANDS + 1)]       # [kHz]


def main():
    data, _ = load_data()
    x, names = feature_matrix(data, Options()), feature_names(data, Options())
    bands = {f"{low}-{high}": [names.index(f"{channel}_band{i}") for channel in "hv"]
             for i, (low, high) in enumerate(zip(EDGES, EDGES[1:]), start=1)}

    def one_training(job):
        fold, seed = job
        train, val, _ = masks(data, split(fold, seed))
        target, bearing = data.target, data.bearing
        settings = tuned_options("forest", fold, seed).settings
        forest = train_forest(x[train], target[train], bearing[train], seed, settings, n_jobs=3)
        shuffled = error_rise(forest, x[val], target[val], bearing[val], bands, np.random.default_rng(seed))
        alone = {}
        for band, columns in bands.items():
            small = train_forest(x[train][:, columns], target[train], bearing[train], seed,
                                 {**settings, "max_features": 1.0}, n_jobs=3)
            alone[band] = mean_bearing_rmse(small.predict(x[val][:, columns]), target[val], bearing[val])
        return shuffled, alone

    with ThreadPoolExecutor(4) as pool:
        shuffled, alone = zip(*pool.map(one_training, [(f, s) for f in FOLDS for s in SEEDS]))
    shuffled, alone = pd.DataFrame(shuffled), pd.DataFrame(alone)
    table = pd.DataFrame({"shuffled": shuffled.mean(), "shuffled_sd": shuffled.std(), "alone": alone.mean()})
    table.to_csv(RESULTS_DIR / "bands.csv", index_label="kHz")
    print(table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
    ax.bar(range(len(table)), table.shuffled, width=.8, color=BLUE)
    top = int(table.shuffled.argmax())
    ax.annotate(f"{table.shuffled.iloc[top]:.3f}", (top, table.shuffled.iloc[top]), (0, 2),
                textcoords="offset points", ha="center", fontsize=7)
    ax.set(xlabel="Frequency band [kHz]", ylabel="Rise in RMSE\nwhen shuffled")
    ax.set_xticks(np.arange(len(EDGES)) - .5, EDGES)
    ax.grid(axis="x", visible=False)
    ax.margins(y=.12)
    save(fig, "bands")


if __name__ == "__main__":
    main()
