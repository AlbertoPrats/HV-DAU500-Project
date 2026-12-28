"""Steps shared by all experiments: load the data, run the folds, save and summarise the results.

A run is a folder in results/ with two files per model and seed: <model>_s<seed>.csv holds the
predictions for all 15 bearings and <model>_s<seed>.json the information about the five trainings."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")         # hide the start-up messages of TensorFlow
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR
from evaluation import FOLDS, SEEDS, detected_wear, per_bearing, piecewise_target, split, summary, wear_onset
from models import CNN, FOREST, Options, fit_predict


def load_data(target="piecewise", onset_factor=1.5):
    """Return the table of recordings and the spectra. Added columns:

    target:   what the models predict: linear over the life, or piecewise (1 until wear starts)
    worn:     whether the bearing is in its wear stage (known only afterwards, used for testing)
    detected: whether wear has been noticed so far (used by the threshold rule)"""
    data = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    data["target"], data["worn"], data["detected"] = data.rul, False, False
    for _, g in data.groupby("bearing"):
        rms = g[["h_rms", "v_rms"]].to_numpy()
        data.loc[g.index, "worn"] = g.minute - 1 >= wear_onset(rms)
        data.loc[g.index, "detected"] = detected_wear(rms)
        if target == "piecewise":
            data.loc[g.index, "target"] = piecewise_target(len(g), wear_onset(rms, onset_factor))
    return data, np.load(PROCESSED_DIR / "spectra.npy")


def prepare_tensorflow():
    """Let several programs share the graphics card, and make the same seed give the same result."""
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")               # no hints about speed
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_op_determinism()


def prediction_table(data, test_bearings, pred, **labels):
    """Test predictions together with the true values. labels: extra columns such as seed."""
    table = data.loc[data.bearing.isin(test_bearings), ["bearing", "minute", "worn"]].copy()
    table["true"], table["pred"] = data.target[table.index], pred
    return table.assign(**labels)


def run_folds(model, data, spectra, seed, options):
    """Train and test a model in all five folds. options: dict fold -> Options."""
    tables, infos = [], []
    for fold in FOLDS:
        bearings = split(fold, seed)
        pred, info = fit_predict(model, data, spectra, bearings, seed, options[fold])
        tables.append(prediction_table(data, bearings[2], pred, model=model, seed=seed, fold=fold))
        infos.append({"fold": fold, "val": bearings[1], **info})
    return pd.concat(tables), infos


def save_run(run, model, seed, predictions, infos, **details):
    """Save the predictions and the information of one model and seed."""
    assert not predictions.isna().any().any()
    assert not predictions.duplicated(["bearing", "minute"]).any()
    folder = RESULTS_DIR / run
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(folder / f"{model}_s{seed}.csv", index=False)
    (folder / f"{model}_s{seed}.json").write_text(
        json.dumps({"model": model, "seed": seed, **details, "folds": infos}, indent=1))


def load_predictions(run, models, seeds=SEEDS):
    """Predictions of several models of a run in one table."""
    return pd.concat([pd.read_csv(RESULTS_DIR / run / f"{m}_s{s}.csv") for m in models for s in seeds],
                     ignore_index=True)


def load_info(run, model, seed):
    """Information about the five trainings of one model and seed, in the order of the folds."""
    return json.loads((RESULTS_DIR / run / f"{model}_s{seed}.json").read_text())["folds"]


def tuned_options(model, fold, seed):
    """Final inputs and the settings that tune.py chose for this fold (defaults for other models)."""
    names = {"forest": FOREST, "cnn": CNN}.get(model, {})
    info = load_info("tuned", model, seed)[fold - 1] if names else {}
    return Options(settings={k: info[k] for k in names})


def report(run):
    """Print and save the figures of merit of all models of a run."""
    files = sorted((RESULTS_DIR / run).glob("*_s?.csv"))
    metrics = per_bearing(pd.concat(pd.read_csv(f) for f in files))
    metrics.to_csv(RESULTS_DIR / run / "metrics_per_bearing.csv", index=False)
    table = summary(metrics)
    folds = pd.DataFrame([{"model": info["model"], **fold} for f in files
                          for info in [json.loads(f.with_suffix(".json").read_text())]
                          for fold in info["folds"]]).groupby("model")
    table["val_rmse"], table["seconds_per_fold"] = folds.val_rmse.mean(), folds.seconds.mean()
    table.to_csv(RESULTS_DIR / run / "summary.csv")
    print(f"\n{run}\n{table.round(3).to_string()}")


def rmse_table(run):
    """RMSE per bearing (rows) and model (columns), mean of the seeds. Needs report() first."""
    metrics = pd.read_csv(RESULTS_DIR / run / "metrics_per_bearing.csv")
    return metrics.groupby(["bearing", "model"]).rmse.mean().unstack()
