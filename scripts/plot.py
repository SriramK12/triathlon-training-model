"""Regenerate the README figure from an experiment output directory."""
import argparse
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=Path("examples/seed42"))
args = parser.parse_args()
root = args.results
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fafafa", "axes.facecolor": "#fafafa"})
data = pd.read_csv(root / "run_evaluation.csv")
report = json.loads((root / "summary.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(data.day, data.predicted_seconds / 60, color="#357eae", label="Fitted model")
for split, color in [("train", "#555555"), ("holdout", "#d36536")]:
    group = data[data.split == split]
    axes[0].scatter(group.day, group.seconds_5k / 60, c=color, label=split.capitalize(), s=24)
axes[0].set_xlabel("Day")
axes[0].set_ylabel("5 km time (minutes)")
axes[0].legend(frameon=False)
axes[0].set_title("Chronological holdout evaluation")
for n, days in enumerate([10, 14]):
    stats = report["taper_comparison"][f"taper_{days}d"]
    low, high = stats["finish_90pct_interval_minutes"]
    median = stats["median_finish_minutes"]
    axes[1].errorbar(median, n, xerr=[[median-low], [high-median]], fmt="o", capsize=6, color="#357eae")
axes[1].set_yticks([0, 1], ["10-day taper", "14-day taper"])
axes[1].set_xlabel("Olympic-distance finish time (minutes)")
axes[1].set_title("Median and 90% simulated finish interval")
axes[1].grid(axis="x", alpha=.2)
TITLE = "Training model · synthetic logs & race scenarios"

fig.suptitle(TITLE, fontsize=15, fontweight="bold")
fig.text(.5, .01, "Synthetic demonstration · seed 42 by default · conditional on model assumptions", ha="center", fontsize=9, color="#555")
fig.tight_layout(rect=[0, .05, 1, .93])
fig.savefig(root / "overview.svg", bbox_inches="tight", metadata={"Date": None})
