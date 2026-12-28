"""Time from a CSV file to a prediction, one recording at a time on the processor. Needs "tuned".

    python src/timing.py"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"               # no graphics card
import time

import numpy as np

from config import CONDITIONS, condition
from evaluation import split
from experiment import load_data, tuned_options
from features import recording_features
from models import build_cnn, feature_matrix, masks, train_forest
from prepare_data import read_recording, recording_path

WARM_UP = 3                                             # recordings that are not counted


def main(n=100):
    data, _ = load_data()
    bearings = split(1, 0)
    train, _, test = masks(data, bearings)
    options = tuned_options("forest", 1, 0)
    x = feature_matrix(data, options)
    forest = train_forest(x[train], data.target[train], data.bearing[train], 0, options.settings, n_jobs=1)
    cnn = build_cnn()                                   # untrained: the weights do not change the time

    times = {"read CSV": [], "features and spectrum": [], "forest": [], "cnn": []}
    for row in np.random.default_rng(0).choice(np.flatnonzero(test), n + WARM_UP, replace=False):
        bearing, minute = data.bearing[row], data.minute[row]
        path, shaft_hz = recording_path(bearing, minute), CONDITIONS[condition(bearing)][0]
        clock = [time.perf_counter()]
        recording = read_recording(path)
        clock.append(time.perf_counter())
        _, spectrum = recording_features(recording, shaft_hz)
        clock.append(time.perf_counter())
        forest.predict(x[row:row + 1])
        clock.append(time.perf_counter())
        np.asarray(cnn([spectrum[None], np.zeros((1, 2), "float32")], training=False))
        clock.append(time.perf_counter())
        for step, seconds in zip(times, np.diff(clock)):
            times[step].append(1000 * seconds)

    times = {step: np.array(values[WARM_UP:]) for step, values in times.items()}
    for model in ("forest", "cnn"):
        times[f"total with {model}"] = times["read CSV"] + times["features and spectrum"] + times[model]
    for step, values in times.items():
        print(f"{step:22s} median {np.median(values):6.1f} ms   slowest {values.max():6.1f} ms")


if __name__ == "__main__":
    main()
