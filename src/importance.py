"""What does the Random Forest use?

    python src/importance.py

Groups of features are shuffled on the validation bearings. The more the error rises, the more the
forest relies on the group. Features that belong together are shuffled together, because a forest can
replace one of them by another. Uses the forest before tuning, with the fault-frequency features."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from evaluation import FOLDS, SEEDS, split
from experiment import load_data
from models import Options, feature_matrix, feature_names, masks, mean_bearing_rmse, train_forest
from plot_style import BLUE, COLUMN, plt, save

# name of the group: beginnings of the feature names (after h_ or v_) that belong to it
GROUPS = {"Vibration level (RMS, peak)": ("rms", "peak"),
          "Energy per frequency band": ("band",),
          "Impulsiveness (kurtosis, crest, ...)": ("kurtosis", "skewness", "crest", "impulse", "shape"),
          "Spectrum shape (centroid, entropy)": ("centroid", "entropy"),
          "Outer-race frequency": ("BPFO",), "Inner-race frequency": ("BPFI",),
          "Ball frequency": ("BSF",), "Cage frequency": ("FTF",), "Speed and load": ("speed", "load")}


def error_rise(forest, x, true, bearing, groups, rng, repeats=3):
    """Rise in RMSE when each group of columns is shuffled. groups: dict name -> list of columns.
    The new values are drawn from all bearings equally, however long they lived."""
    share = 1 / bearing.map(bearing.value_counts()).to_numpy(float)
    share /= share.sum()
    normal = mean_bearing_rmse(forest.predict(x), true, bearing)
    rises = {}
    for name, columns in groups.items():
        errors = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[:, columns] = x[rng.choice(len(x), len(x), p=share)][:, columns]
            errors.append(mean_bearing_rmse(forest.predict(shuffled), true, bearing))
        rises[name] = np.mean(errors) - normal
    return rises


def main():
    data, _ = load_data()
    options = Options(fault_features="relative")
    x, names = feature_matrix(data, options), feature_names(data, options)
    groups = {group: [i for i, name in enumerate(names) if name.split("_")[-1].startswith(starts)]
              for group, starts in GROUPS.items()}
    assert sorted(sum(groups.values(), [])) == list(range(x.shape[1]))      # every column in one group

    def one_training(job):
        fold, seed = job
        train, val, _ = masks(data, split(fold, seed))
        forest = train_forest(x[train], data.target[train], data.bearing[train], seed, {}, n_jobs=3)
        return error_rise(forest, x[val], data.target[val], data.bearing[val], groups,
                          np.random.default_rng(seed))

    with ThreadPoolExecutor(4) as pool:
        rises = pd.DataFrame(list(pool.map(one_training, [(f, s) for f in FOLDS for s in SEEDS])))
    table = pd.DataFrame({"rise": rises.mean(), "sd": rises.std()}).sort_values("rise")
    table.to_csv(RESULTS_DIR / "importance.csv")
    print(table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(COLUMN, 2.3))
    ax.barh(table.index, table.rise, height=.65, color=BLUE)
    for i, rise in enumerate(table.rise):
        ax.annotate(f"{rise:.3f}" if rise >= .002 else "≈ 0", (max(rise, 0), i), (3, 0),
                    textcoords="offset points", va="center", fontsize=7)
    ax.set_xlabel("Rise in RMSE when shuffled")
    ax.grid(axis="y", visible=False)
    ax.margins(x=.15)
    save(fig, "importance")


if __name__ == "__main__":
    main()
