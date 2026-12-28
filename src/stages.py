"""Error of the final models in the healthy stage and in the wear stage. Needs the run "tuned".

    python src/stages.py"""
import numpy as np

from evaluation import difference
from experiment import load_predictions


def main():
    p = load_predictions("tuned", ("mean", "rule", "ridge", "forest", "cnn"))
    p["squared"] = (p.pred - p.true) ** 2
    rmse = np.sqrt(p.groupby(["model", "seed", "worn", "bearing"]).squared.mean())
    rmse = rmse.groupby(["model", "worn", "bearing"]).mean()            # mean of the seeds
    table = rmse.groupby(["model", "worn"]).mean().unstack()
    print(table.rename(columns={False: "healthy", True: "worn"}).round(3).to_string())
    worn = rmse.xs(True, level="worn").unstack("model")
    for a, b in (("rule", "forest"), ("rule", "cnn"), ("ridge", "forest"), ("cnn", "forest")):
        print(f"wear stage, {a} - {b}: {difference(worn[a], worn[b])}")


if __name__ == "__main__":
    main()
