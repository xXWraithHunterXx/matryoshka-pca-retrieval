"""Make the two report charts from summary.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plotResults(summaryPath, outputDir):
    with summaryPath.open(newline="", encoding="utf-8") as file:
        rows = {(row["dataset"], row["method"], int(row["dimension"])): row
                for row in csv.DictReader(file)}
    outputDir.mkdir(parents=True, exist_ok=True)
    dims = [64, 128, 256, 512]
    for metric, yLabel, filename in [
        ("ndcg10", "Mean nDCG@10", "ranking_quality.png"),
        ("search_ms_per_query", "Search time (ms/query)", "search_latency.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for axis, (dataset, title) in zip(axes, [("scifact", "SciFact"), ("nfcorpus", "NFCorpus")]):
            for method, label, color, marker in [
                ("prefix", "Matryoshka", "#00776e", "o"),
                ("pca", "PCA", "#a34622", "s"),
            ]:
                values = [float(rows[dataset, method, dim][metric]) for dim in dims]
                axis.plot(range(len(dims)), values, marker=marker, color=color, label=label, linewidth=2)
            baseline = float(rows[dataset, "full", 768][metric])
            axis.axhline(baseline, color="#303b4b", linestyle="--", label="Full 768-d")
            axis.set_title(title)
            axis.set_xticks(range(len(dims)), dims)
            axis.set_xlabel("Embedding dimensions")
            axis.grid(axis="y", alpha=.22)
        axes[0].set_ylabel(yLabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .89))
        fig.savefig(outputDir / filename, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plotResults(args.summary, args.output)
