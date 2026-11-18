from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common4_volume_analysis"

before = pd.read_csv(OUT / "volume_before_day_validation.csv")
after = pd.read_csv(OUT / "volume_sensitivity_before_after.csv")
after = after[after["threshold"] == 3].sort_values("horizon")

labels = ["Before 5D", "Spike day", "After 5D", "After 10D", "After 20D"]

medians = [
    before.iloc[0]["clean_median_pct"],
    before.iloc[1]["clean_median_pct"],
    *after["clean_median_pct"].tolist()
]

positive = [
    before.iloc[0]["clean_positive_pct"],
    before.iloc[1]["clean_positive_pct"],
    *after["clean_positive_pct"].tolist()
]

counts = [
    int(before.iloc[0]["clean_n"]),
    int(before.iloc[1]["clean_n"]),
    *after["clean_n"].astype(int).tolist()
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

x = np.arange(len(labels))

colors = [
    "#6699CC" if v >= 0 else "#D97A70"
    for v in medians
]

bars = axes[0].bar(x, medians, color=colors, width=0.65)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_xticks(x, labels, rotation=15)
axes[0].set_ylabel("Median return (%)")
axes[0].set_title("(A) Median stock returns")
axes[0].grid(axis="y", alpha=0.2)

for bar, value in zip(bars, medians):
    offset = 0.12 if value >= 0 else -0.18
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        value + offset,
        f"{value:+.2f}%",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=9
    )

bars2 = axes[1].bar(
    x, positive,
    color="#648C82",
    width=0.65
)

axes[1].axhline(
    50, color="black",
    linestyle="--", linewidth=1,
    label="50%"
)
axes[1].set_xticks(x, labels, rotation=15)
axes[1].set_ylim(0, 85)
axes[1].set_ylabel("Positive return ratio (%)")
axes[1].set_title("(B) Share of positive returns")
axes[1].grid(axis="y", alpha=0.2)
axes[1].legend()

for bar, value in zip(bars2, positive):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.1f}%",
        ha="center", fontsize=9
    )

fig.suptitle(
    "Stock returns around volume spikes (3x prior 20-day average)",
    fontsize=14, fontweight="bold"
)

fig.text(
    0.5, 0.015,
    "13 fixed sectors / 927 stocks / events spaced >20 trading days apart\n"
    "Suspected extreme daily price-change windows excluded; "
    "sample sizes differ across horizons.",
    ha="center", fontsize=9, color="dimgray"
)

fig.tight_layout(rect=[0, 0.09, 1, 0.94])

path = OUT / "05_volume_spike_before_after_final.png"
fig.savefig(path, dpi=220, bbox_inches="tight")
plt.close(fig)

print("===== 최종 그림 데이터 =====")
for label, n, m, p in zip(labels, counts, medians, positive):
    print(
        f"{label:12s} | n={n:5d}"
        f" | 중앙값={m:+.3f}%"
        f" | 상승 비율={p:.3f}%"
    )

print("\n그림 저장 완료:")
print(path)
