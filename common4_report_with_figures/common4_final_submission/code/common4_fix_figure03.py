from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common4_volume_analysis"

df = pd.read_csv(
    OUT / "volume_sensitivity_before_after.csv"
)

thresholds = [2, 3, 5]
horizons = [5, 10, 20]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
x = np.arange(len(thresholds))
width = 0.24

for ax, column, title in [
    (axes[0], "original_median_pct", "(A) Original data"),
    (axes[1], "clean_median_pct", "(B) Sensitivity check")
]:
    for i, h in enumerate(horizons):
        values = (
            df[df["horizon"] == h]
            .set_index("threshold")[column]
            .reindex(thresholds)
        )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=f"After {h}D"
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value - 0.06,
                f"{value:.2f}",
                ha="center",
                va="top",
                fontsize=8
            )

    ax.set_xticks(x, [f"{t}x" for t in thresholds])
    ax.set_title(title)
    ax.set_ylabel("Median return (%)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

fig.suptitle(
    "Volume spike threshold sensitivity",
    fontsize=14,
    fontweight="bold"
)

fig.text(
    0.5, 0.015,
    "Prior 20-day average volume | "
    "Events spaced >20 trading days apart\n"
    "Sensitivity check excludes suspected extreme "
    "daily price-change windows",
    ha="center",
    fontsize=9,
    color="dimgray"
)

fig.tight_layout(rect=[0, 0.08, 1, 0.93])

output = OUT / "03_volume_threshold_sensitivity_final.png"
fig.savefig(output, dpi=220, bbox_inches="tight")
plt.close(fig)

print("===== 원자료와 민감도 분석 비교 =====")
print(
    df[
        ["threshold", "horizon",
         "original_median_pct", "clean_median_pct"]
    ].round(3).to_string(index=False)
)

print("\n저장 완료:", output)
