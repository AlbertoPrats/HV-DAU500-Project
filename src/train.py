"""Train and test models with five folds, split by bearing, and print the results.

    python src/train.py first --target linear --inputs absolute
    python src/train.py relative --models ridge forest --seeds 0
    python src/train.py relative --report          # only print the results again

The results are saved in results/<run>/."""
import argparse

from evaluation import FOLDS, SEEDS
from experiment import load_data, prepare_tensorflow, report, run_folds, save_run
from models import MODELS, Options


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="name of the run")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--target", default="piecewise", choices=["linear", "piecewise"])
    parser.add_argument("--onset-factor", type=float, default=1.5,
                        help="the piecewise target falls from this multiple of the healthy RMS")
    parser.add_argument("--inputs", default="relative", choices=["absolute", "relative", "both"],
                        help="as measured, change from the bearing's own healthy start, or both")
    parser.add_argument("--fault-features", default="none", choices=["none", "absolute", "relative"],
                        help="add the fault-frequency features (ridge and forest)")
    parser.add_argument("--report", action="store_true", help="only print the results of a finished run")
    args = parser.parse_args()

    if not args.report:
        if "cnn" in args.models:
            prepare_tensorflow()
        data, spectra = load_data(args.target, args.onset_factor)
        options = dict.fromkeys(FOLDS, Options(args.inputs, args.fault_features))
        for model in args.models:
            for seed in args.seeds:
                predictions, infos = run_folds(model, data, spectra, seed, options)
                save_run(args.run, model, seed, predictions, infos, target=args.target,
                         onset_factor=args.onset_factor, inputs=args.inputs,
                         fault_features=args.fault_features)
                print(f"{model} seed {seed} done, {sum(i['seconds'] for i in infos):.0f} s", flush=True)
    report(args.run)


if __name__ == "__main__":
    main()
