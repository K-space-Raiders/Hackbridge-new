"""Create a deterministic two-series chart and its point-level ground truth."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    folder = parser.parse_args().output_directory
    folder.mkdir(parents=True, exist_ok=True)

    x_values = [1, 2, 3, 4]
    values = {"Method A": [20, 40, 50, 70], "Method B": [40, 60, 70, 90]}
    expected = {
        "chart_type": "line",
        "x_axis": {"name": "Trial", "unit": None, "scale": "linear"},
        "y_axis": {"name": "Accuracy", "unit": "%", "scale": "linear"},
        "series": [
            {"name": name, "points": [{"x": x, "y": y} for x, y in zip(x_values, y_values)]}
            for name, y_values in values.items()
        ],
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for (name, y_values), marker in zip(values.items(), ["o", "s"]):
        ax.plot(x_values, y_values, marker=marker, label=name)
    ax.set(xlabel="Trial", ylabel="Accuracy (%)", xticks=x_values,
           ylim=(0, 100), yticks=range(0, 101, 10))
    ax.grid(alpha=0.35)
    ax.legend(loc="upper left")
    fig.savefig(folder / "chart.png", dpi=140)
    plt.close(fig)
    (folder / "expected.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
