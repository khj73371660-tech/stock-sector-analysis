import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path.home() / "stock_project/common3_analysis"
df = pd.read_parquet(ROOT / "sector_daily_returns.parquet")
df["date"] = pd.to_datetime(df["date"])

# 관측 거래일 500일 이상 업종
coverage = df.groupby("sector")["date"].nunique()
valid_sectors = coverage[coverage >= 500].index
df = df[df["sector"].isin(valid_sectors)].copy()

# 날짜 × 업종 수익률 행렬
returns = df.pivot(
    index="date",
    columns="sector",
    values="sector_return"
).sort_index()

# 피어슨 상관계수
corr = returns.corr(min_periods=400)
corr.to_csv(ROOT / "sector_correlation_matrix.csv", encoding="utf-8-sig")

# 중복 없는 업종 쌍 추출
pairs = []
cols = corr.columns.tolist()

for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        value = corr.iloc[i, j]
        if pd.notna(value):
            pairs.append({
                "sector_1": cols[i],
                "sector_2": cols[j],
                "correlation": value,
                "common_days": returns[[cols[i], cols[j]]].dropna().shape[0]
            })

pairs = pd.DataFrame(pairs)

top = pairs.sort_values("correlation", ascending=False).head(20)
bottom = pairs.sort_values("correlation").head(20)

top.to_csv(ROOT / "top_correlated_pairs.csv", index=False, encoding="utf-8-sig")
bottom.to_csv(ROOT / "bottom_correlated_pairs.csv", index=False, encoding="utf-8-sig")

# 평균 관측 종목 수가 많은 20개 업종 선택
top20_sectors = (
    df.groupby("sector")["stock_count"]
    .mean()
    .sort_values(ascending=False)
    .head(20)
    .index
)

heatmap_corr = corr.loc[top20_sectors, top20_sectors]

# 한글 폰트 설정
from matplotlib import font_manager

font_candidates = [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Malgun Gothic"
]

available = {f.name for f in font_manager.fontManager.ttflist}

for font in font_candidates:
    if font in available:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(15, 13))

im = ax.imshow(
    heatmap_corr.values,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(top20_sectors)))
ax.set_yticks(range(len(top20_sectors)))

ax.set_xticklabels(top20_sectors, rotation=65, ha="right", fontsize=9)
ax.set_yticklabels(top20_sectors, fontsize=9)

ax.set_title(
    "업종 간 일별 수익률 상관계수\n(평균 관측 종목 수 상위 20개 업종)",
    fontsize=16,
    pad=20
)

fig.colorbar(im, ax=ax, label="피어슨 상관계수", shrink=0.8)
fig.tight_layout()

output = ROOT / "01_sector_correlation_heatmap.png"
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)

print("===== 업종 간 상관관계 분석 =====")
print("분석 업종 수:", len(valid_sectors))
print("업종 쌍 수:", len(pairs))
print("전체 업종 쌍 평균 상관계수:", round(pairs["correlation"].mean(), 4))
print("전체 업종 쌍 중앙값:", round(pairs["correlation"].median(), 4))
print("양의 상관관계 비율:", round((pairs["correlation"] > 0).mean() * 100, 2), "%")
print("음의 상관관계 비율:", round((pairs["correlation"] < 0).mean() * 100, 2), "%")

print("\n===== 상관관계 높은 업종 쌍 TOP 10 =====")
print(top.head(10).to_string(index=False))

print("\n===== 상관관계 낮은 업종 쌍 TOP 10 =====")
print(bottom.head(10).to_string(index=False))

print("\n그래프 저장:", output)
