"""Do the fault-frequency features react to wear? One line per bearing with a single named fault.

    python src/fault_levels.py

Compares the level at the frequency of the bearing's own fault (mean of both sensors, log scale) in
the wear stage with its level in the first ten recordings and in the whole stage before the wear."""
import pandas as pd

from config import BEARINGS, RESULTS_DIR
from experiment import load_data

FREQUENCY = {"outer race": "BPFO", "inner race": "BPFI", "cage": "FTF"}


def main():
    data, _ = load_data()
    rows = {}
    for bearing, g in data.groupby("bearing"):
        fault = BEARINGS[bearing][1]
        if fault not in FREQUENCY:                      # several faults at once
            continue
        level = g[[f"{channel}_env_{FREQUENCY[fault]}" for channel in "hv"]].mean(axis=1)
        worn = level[g.worn].mean()
        rows[bearing] = {"fault": fault, "rise_from_first_ten": worn - level[g.minute <= 10].mean(),
                         "rise_from_healthy_stage": worn - level[~g.worn].mean()}
    table = pd.DataFrame(rows).T.rename_axis("bearing").infer_objects()
    table.to_csv(RESULTS_DIR / "fault_levels.csv")
    print(table.round(2).to_string())
    for column in ("rise_from_first_ten", "rise_from_healthy_stage"):
        print(f"{column}: higher in {(table[column] > 0).sum()} of {len(table)} bearings")


if __name__ == "__main__":
    main()
