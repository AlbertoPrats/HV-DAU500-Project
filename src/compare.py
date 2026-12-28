"""Did a change help? Compare two runs.

    python src/compare.py first piecewise

Skill = how much lower the RMSE is than that of predicting the mean of the same target [%], so runs
with different targets can be compared. The 95 % intervals come from a bootstrap over the bearings."""
import sys

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from evaluation import bootstrap_rows, interval
from experiment import rmse_table


def skill(table, model, rows):
    """Skill of a model over the given rows (bearings) of a table from rmse_table."""
    return 100 * (1 - table[model].to_numpy()[rows].mean(-1) / table["mean"].to_numpy()[rows].mean(-1))


def main(old_run, new_run):
    old, new = rmse_table(old_run), rmse_table(new_run)
    everything, samples = np.arange(len(new)), bootstrap_rows()
    models = [m for m in ("rule", "ridge", "forest", "cnn") if m in old and m in new]

    print(f"\n{old_run} -> {new_run}")
    val_old, val_new = [pd.read_csv(RESULTS_DIR / run / "summary.csv", index_col=0).val_rmse
                        for run in (old_run, new_run)]
    print("validation RMSE:", ", ".join(f"{m} {val_old[m]:.3f} -> {val_new[m]:.3f}" for m in models))
    for m in models:
        before, after = skill(old, m, everything), skill(new, m, everything)
        low, high = interval(skill(new, m, samples) - skill(old, m, samples))
        by_condition = [skill(new, m, np.flatnonzero(new.index.str.startswith(c))) for c in "123"]
        print(f"{m:7s} skill {before:5.1f} -> {after:5.1f} %   change {after - before:+5.1f} "
              f"[{low:+5.1f}, {high:+5.1f}]   by condition " + " ".join(f"{v:5.1f}" for v in by_condition))
    for m in models[1:]:
        low, high = interval(skill(new, m, samples) - skill(new, "rule", samples))
        gain = skill(new, m, everything) - skill(new, "rule", everything)
        print(f"{new_run}: {m} minus rule {gain:+5.1f} [{low:+5.1f}, {high:+5.1f}]")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
