from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
fonts = font_manager.findSystemFonts()
korean = [
    f for f in fonts
    if any(x in f.lower() for x in
           ["nanum", "noto", "unbatang", "undotum"])
]
if korean:
    font_manager.fontManager.addfont(korean[0])
    matplotlib.rcParams["font.family"] = (
        font_manager.FontProperties(fname=korean[0]).get_name()
    )
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question1"

df = pd.read_csv(
    OUT / "step1_stock_data.csv",
    dtype={"code": str}
)

# 동일 업종 안에서 종목별 영업이익률과 수익률 비교
results = []

for sector, g in df.groupby("sector"):
    if len(g) < 5:
        continue

    if g["margin"].nunique() < 2:
        continue

    pearson = g["margin"].corr(
        g["return_pct"], method="pearson"
    )
    spearman = g["margin"].corr(
        g["return_pct"], method="spearman"
    )

    # 업종 내부 영업이익률 중앙값 기준 상위·하위 집단
    median = g["margin"].median()

    high = g[g["margin"] > median]
    low = g[g["margin"] < median]

    if len(high) == 0 or len(low) == 0:
        continue

    results.append({
        "sector": sector,
        "n_stocks": len(g),
        "pearson": pearson,
        "spearman": spearman,
        "high_margin_return": high["return_pct"].mean(),
        "low_margin_return": low["return_pct"].mean(),
        "return_gap": (
            high["return_pct"].mean()
            - low["return_pct"].mean()
        )
    })

result = pd.DataFrame(results)

result.to_csv(
    OUT / "step2_within_sector.csv",
    index=False,
    encoding="utf-8-sig"
)

print("===== 업종 내부 분석 결과 =====")
print("분석 업종 수:", len(result))

print("\n===== 상관계수 요약 =====")
print("Pearson 중앙값:", round(result["pearson"].median(), 4))
print("Spearman 중앙값:", round(result["spearman"].median(), 4))

print("\n===== 영업이익률 상위 집단이 더 높은 업종 =====")
print("업종 수:", int((result["return_gap"] > 0).sum()))

print("\n===== 영업이익률 하위 집단이 더 높은 업종 =====")
print("업종 수:", int((result["return_gap"] < 0).sum()))

print("\n===== 업종별 결과 =====")
print(
    result.sort_values("return_gap", ascending=False)
    .round(3)
    .to_string(index=False)
)

# 업종별 상위·하위 집단 수익률 차이 시각화
plot = result.sort_values("return_gap")

plt.figure(figsize=(10, max(7, len(plot) * 0.27)))
plt.barh(
    range(len(plot)),
    plot["return_gap"]
)
plt.yticks(range(len(plot)), plot["sector"])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("High-margin minus low-margin return (percentage points)")
plt.title("Within-sector operating margin and subsequent return")
plt.tight_layout()
plt.savefig(
    OUT / "step2_within_sector_gap.png",
    dpi=200
)
plt.close()

print("\n저장 완료:")
print(OUT / "step2_within_sector.csv")
print(OUT / "step2_within_sector_gap.png")
