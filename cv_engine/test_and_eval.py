"""
Generate synthetic 2D scientific line charts with ground-truth data,
run the Graph2Sci CV pipeline, and evaluate numerical recovery accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipeline import extract_chart_data, render_reprojection_overlay


def generate_benchmark_charts(out_dir: Path) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = []

    # Case 1: Exact Graph2Sci example from project spec (Paper A vs Paper B)
    x1 = [100, 200, 300, 400]
    y1_a = [66.0, 74.0, 83.5, 87.5]
    y1_b = [63.5, 80.0, 86.0, 89.0]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(x1, y1_a, marker="o", markersize=8, linewidth=2.5, color="#1f77b4", label="Paper A")
    ax.plot(x1, y1_b, marker="s", markersize=8, linewidth=2.5, color="#d62728", label="Paper B")
    ax.set_title("Model Accuracy vs Sample Size")
    ax.set_xlabel("Sample Size")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x1)
    ax.set_ylim(55, 95)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    p1 = out_dir / "chart_01_paper_ab.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    cases.append({
        "name": "chart_01_paper_ab",
        "image": p1,
        "gt": {
            "Paper A": list(zip(x1, y1_a)),
            "Paper B": list(zip(x1, y1_b)),
        },
    })

    # Case 2: 3-curve experiment with distinct colors
    x2 = [10, 20, 30, 40, 50]
    y2_1 = [32.1, 45.2, 56.8, 67.3, 78.2]
    y2_2 = [28.0, 39.5, 50.1, 61.0, 70.4]
    y2_3 = [35.0, 49.8, 63.2, 74.5, 85.1]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(x2, y2_1, marker="o", markersize=7, linewidth=2.2, color="#2ca02c", label="Method X")
    ax.plot(x2, y2_2, marker="^", markersize=8, linewidth=2.2, color="#ff7f0e", label="Baseline")
    ax.plot(x2, y2_3, marker="D", markersize=7, linewidth=2.2, color="#9467bd", label="Ours")
    ax.set_title("Performance Comparison Across Epochs")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("F1 Score")
    ax.set_xticks(x2)
    ax.set_ylim(20, 95)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)
    p2 = out_dir / "chart_02_three_curves.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    cases.append({
        "name": "chart_02_three_curves",
        "image": p2,
        "gt": {
            "Method X": list(zip(x2, y2_1)),
            "Baseline": list(zip(x2, y2_2)),
            "Ours": list(zip(x2, y2_3)),
        },
    })

    # Case 3: Solid vs Dashed line styles
    x3 = [0, 2, 4, 6, 8, 10]
    y3_s = [0.85, 0.72, 0.61, 0.54, 0.49, 0.46]
    y3_d = [0.90, 0.81, 0.75, 0.70, 0.68, 0.66]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(x3, y3_s, marker="o", markersize=7, linewidth=2.5, linestyle="-", color="#008080", label="SolidNet")
    ax.plot(x3, y3_d, marker="s", markersize=7, linewidth=2.5, linestyle="--", color="#e377c2", label="DashedNet")
    ax.set_title("Loss Decay Over Steps")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("Validation Loss")
    ax.set_xticks(x3)
    ax.set_ylim(0.3, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)
    p3 = out_dir / "chart_03_solid_dashed.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    cases.append({
        "name": "chart_03_solid_dashed",
        "image": p3,
        "gt": {
            "SolidNet": list(zip(x3, y3_s)),
            "DashedNet": list(zip(x3, y3_d)),
        },
    })

    return cases


def evaluate():
    base_dir = Path(__file__).resolve().parent
    sample_dir = base_dir / "samples"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = generate_benchmark_charts(sample_dir)
    all_rel_errors = []
    unmatched = []

    for case in cases:
        name = case["name"]
        img_path = case["image"]
        gt = case["gt"]

        res = extract_chart_data(img_path)
        (out_dir / f"{name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        render_reprojection_overlay(img_path, res, out_dir / f"{name}_overlay.png")

        print(f"\n=== {name} ===")
        print(f"Plot Area: {res['plot_area']}")
        print(f"X mapping R2={res['axes']['x']['mapping']['r2']}, Y mapping R2={res['axes']['y']['mapping']['r2']}")

        for s in res["series"]:
            lbl = s.get("name") or s.get("legend_label") or ""
            pred_pts = s["points"]
            gt_pts = gt.get(lbl)
            if gt_pts is None:
                # Fuzzy match if OCR had minor punctuation diff
                for k, v in gt.items():
                    if k.lower().replace(" ", "") in lbl.lower().replace(" ", ""):
                        gt_pts = v
                        break
            if gt_pts is None:
                print(f"  Series '{lbl}' ({s['line_style']}): {len(pred_pts)} pts (no GT match)")
                unmatched.append(lbl)
                continue

            # Compare nearest x_val
            y_range = max(y for _, y in gt_pts) - min(y for _, y in gt_pts) + 1e-6
            errs = []
            for gx, gy in gt_pts:
                nearest = min(pred_pts, key=lambda p: abs(p.get("x", p.get("x_val")) - gx))
                err = abs(nearest.get("y", nearest.get("y_val")) - gy)
                rel = err / max(abs(gy), 1e-6) * 100.0
                errs.append((err, rel))
                all_rel_errors.append(rel)
            mae = float(np.mean([e[0] for e in errs]))
            mre = float(np.mean([e[1] for e in errs]))
            print(
                f"  Series '{lbl}' [{s['line_style']}]: extracted {len(pred_pts)}/{len(gt_pts)} pts | "
                f"MAE={mae:.3f}, Mean Rel Error={mre:.2f}%"
            )

    if all_rel_errors:
        print(f"\nOverall Mean Relative Error across all test points: {np.mean(all_rel_errors):.2f}%")
    if unmatched:
        print(f"Unmatched series (counted as failures): {unmatched}")


if __name__ == "__main__":
    evaluate()
