"""Run the whole project, or only some stages of it.

    python run_all.py                    # everything
    python run_all.py data first         # only these stages

Stages, in this order:
    data          features and spectra of all recordings, figures of the data analysis
    first         first models: linear target, inputs as measured; why the data is split by bearing
    improvements  target that follows the wear, own healthy start, fault frequencies
    tuning        search for better settings (the longest stage)
    history       models that also see the previous recordings
    final         cautious predictions and all checks of the final models"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "data": ["prepare_data.py", "make_plots.py"],
    "first": [
        "train.py first --target linear --inputs absolute",
        "plot_results.py first",
        "random_split.py"],
    "improvements": [
        "train.py piecewise --inputs absolute",
        "compare.py first piecewise",
        # does the threshold for the start of wear matter?
        "train.py onset_1.3 --inputs absolute --onset-factor 1.3 --models mean rule ridge forest",
        "train.py onset_2 --inputs absolute --onset-factor 2 --models mean rule ridge forest",
        "train.py relative",
        "train.py both --inputs both",
        "compare.py piecewise relative",
        "compare.py relative both",
        "choose.py forest piecewise relative both",
        "choose.py cnn piecewise relative both",
        "train.py fault_frequencies --fault-features relative --models mean rule ridge forest",
        "compare.py relative fault_frequencies",
        "choose.py forest relative fault_frequencies",
        "fault_levels.py",
        "importance.py"],
    "tuning": [
        "train.py tuned --models mean rule ridge",
        "tune.py forest",
        "tune.py cnn",
        "train.py tuned --report",
        "compare.py relative tuned",
        "plot_results.py tuned"],
    "history": [
        "train.py history --models mean rule ridge",
        "history.py forest",
        "history.py cnn",
        "train.py history --report",
        "compare.py tuned history"],
    "final": ["cautious.py", "stages.py", "bands.py", "timing.py", "second_target.py"],
}


def main(names):
    unknown = set(names) - set(STAGES)
    if unknown:
        sys.exit(f"unknown stage: {', '.join(sorted(unknown))}\n\n{__doc__}")
    for stage, commands in STAGES.items():
        if names and stage not in names:
            continue
        for command in commands:
            print(f"\n=== {stage}: python src/{command}", flush=True)
            start = time.time()
            script, *options = command.split()
            result = subprocess.run([sys.executable, str(ROOT / "src" / script), *options])
            if result.returncode:
                sys.exit(f"stopped: src/{script} failed")
            print(f"=== done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
