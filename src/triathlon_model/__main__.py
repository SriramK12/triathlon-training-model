import argparse
import json
from pathlib import Path
import pandas as pd
from .model import demo_data, training_load, fit_model, race_simulations


def main():
    parser = argparse.ArgumentParser(description="Fit a training model and compare taper schedules")
    parser.add_argument("--training", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--races", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if bool(args.training) != bool(args.runs):
        parser.error("provide both --training and --runs, or neither for synthetic data")
    log, runs = ((pd.read_csv(args.training), pd.read_csv(args.runs)) if args.training else demo_data(args.seed))
    load = training_load(log)
    params, evaluation, report = fit_model(load, runs)
    train = evaluation[evaluation.split == "train"]
    residuals = train.seconds_5k - train.predicted_seconds
    races, taper = race_simulations(load, params, residuals, args.races, args.seed)
    report.update({"seed": args.seed, "data_source": "user CSV" if args.training else "synthetic demonstration",
                   "simulated_races": args.races, "taper_comparison": taper})
    args.output.mkdir(parents=True, exist_ok=True)
    log.to_csv(args.output / "training.csv", index=False)
    evaluation.to_csv(args.output / "run_evaluation.csv", index=False)
    races.to_csv(args.output / "races.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
