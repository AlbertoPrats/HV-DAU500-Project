"""Do the conclusions depend on how the start of wear is defined? Needs the run "tuned".

    python src/second_target.py

Trains the final models again on a target whose wear stage starts with a more sensitive alarm (see
sensitive_onset in evaluation.py). Everything else stays the same, including the settings, which were
chosen for the first target. The results are saved as the run "second_target"."""
import pandas as pd

from config import RESULTS_DIR
from evaluation import FOLDS, SEEDS, difference, piecewise_target, sensitive_onset, wear_onset
from experiment import load_data, prepare_tensorflow, report, rmse_table, run_folds, save_run, tuned_options
from models import MODELS

SIGNALS = ["h_rms", "v_rms", "h_kurtosis", "v_kurtosis"]
PAIRS = (("cnn", "forest"), ("ridge", "forest"), ("ridge", "cnn"), ("rule", "forest"), ("rule", "cnn"),
         ("rule", "ridge"))


def load_second_target():
    """Data with the second target, and the start of wear by both definitions (% of the life)."""
    data, spectra = load_data()
    onsets = {}
    for bearing, g in data.groupby("bearing"):
        onset = sensitive_onset(g[SIGNALS].to_numpy())
        data.loc[g.index, "target"] = piecewise_target(len(g), onset)
        data.loc[g.index, "worn"] = g.minute - 1 >= onset
        data.loc[g.index, "detected"] = g.minute - 1 >= onset + 2       # known with the third high value
        first = wear_onset(g[["h_rms", "v_rms"]].to_numpy())
        onsets[bearing] = {"first": 100 * first / len(g), "second": 100 * onset / len(g)}
    return data, spectra, pd.DataFrame(onsets).T


def main():
    prepare_tensorflow()
    data, spectra, onsets = load_second_target()
    for model in MODELS:
        for seed in SEEDS:
            options = {fold: tuned_options(model, fold, seed) for fold in FOLDS}
            predictions, infos = run_folds(model, data, spectra, seed, options)
            save_run("second_target", model, seed, predictions, infos)
            print(f"{model} seed {seed} done", flush=True)
    onsets.to_csv(RESULTS_DIR / "second_target" / "onsets.csv", index_label="bearing")
    print(f"\nstart of wear by both definitions [% of the life]\n{onsets.round().astype(int).to_string()}")

    report("second_target")
    for run in ("tuned", "second_target"):
        table = rmse_table(run)
        print(f"\n{run}: difference in RMSE (positive: the second model is better)")
        for a, b in PAIRS:
            print(f"  {a:5s} - {b:6s} {difference(table[a], table[b])}")


if __name__ == "__main__":
    main()
