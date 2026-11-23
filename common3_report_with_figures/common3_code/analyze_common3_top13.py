from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
INPUT = ROOT / "common2_final_validation/cap_30_index.csv"
OUT = ROOT / "common3_top13_analysis"
OUT.mkdir(exist_ok=True)

# 한글 글꼴
fonts = {f.name for f in font_manager.fontManager.ttflist}
for name in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if name in fonts:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

sectors = [
    "반도체와반도체장비", "전기제품", "제약", "화학",
    "자동차", "은행", "복합기업", "자동차부품",
    "양방향미디어와서비스", "철강", "기계", "증권", "조선"
]

# 1. 공통 질문 2번의 누적지수 불러오기
index = pd.read_csv(INPUT, index_col=0, parse_dates=True)
index = index[sectors].sort_index()

assert index.index.is_unique
assert (index > 0).all().all()
assert index.notna().all().all()

# 2. 누적지수에서 일별 수익률 복원
returns = index.pct_change(fill_method=None).iloc[1:]
returns = returns.dropna(how="any")
returns.to_csv(OUT / "sector_daily_returns.csv",
               encoding="utf-8-sig")

print("===== 기본 자료 =====")
print("업종 수:", len(sectors))
print("수익률 관측일:", len(returns))
print("기간:", returns.index.min().date(),
      "~", returns.index.max().date())

# --------------------------------------------------
# 그림 1. 업종 간 상관계수 히트맵
# --------------------------------------------------
corr = returns.corr()
corr.to_csv(OUT / "sector_correlation_matrix.csv",
            encoding="utf-8-sig")

pairs = []
for i in range(len(sectors)):
    for j in range(i + 1, len(sectors)):
        pairs.append({
            "sector_1": sectors[i],
            "sector_2": sectors[j],
            "correlation": corr.iloc[i, j]
        })

pairs = pd.DataFrame(pairs).sort_values(
    "correlation", ascending=False
)
pairs.to_csv(OUT / "sector_correlation_pairs.csv",
             index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

ax.set_xticks(range(len(sectors)))
ax.set_yticks(range(len(sectors)))
ax.set_xticklabels(sectors, rotation=55, ha="right", fontsize=10)
ax.set_yticklabels(sectors, fontsize=10)

for i in range(len(sectors)):
    for j in range(len(sectors)):
        value = corr.iloc[i, j]
        ax.text(j, i, f"{value:.2f}",
                ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.65 else "black")

fig.colorbar(im, ax=ax, label="Pearson correlation",
             fraction=0.045, pad=0.04)
ax.set_title("13개 주요 업종의 일별 수익률 상관계수",
             fontsize=15, pad=18)
fig.tight_layout()
fig.savefig(OUT / "01_top13_correlation_heatmap.png",
            dpi=200, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------
# 그림 2. 60거래일 이동 평균 상관계수
# --------------------------------------------------
window = 60
records = []

for end in range(window, len(returns) + 1):
    sample = returns.iloc[end-window:end]
    c = sample.corr()
    vals = c.to_numpy()[np.triu_indices(len(sectors), 1)]
    records.append({
        "date": sample.index[-1],
        "mean_correlation": np.nanmean(vals),
        "median_correlation": np.nanmedian(vals)
    })

rolling = pd.DataFrame(records).set_index("date")
rolling.to_csv(OUT / "rolling_correlation.csv",
               encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(rolling.index, rolling["mean_correlation"],
        label="평균 상관계수", linewidth=1.8)
ax.plot(rolling.index, rolling["median_correlation"],
        label="중앙값", linewidth=1.3, linestyle="--")

ax.axhline(0, color="gray", linewidth=0.8)
ax.set_title("13개 주요 업종의 60거래일 이동 상관계수",
             fontsize=14)
ax.set_ylabel("상관계수")
ax.set_ylim(-1, 1)
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "02_top13_rolling_correlation.png",
            dpi=200, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------
# 그림 3. 급변일과 보통 날 비교
# --------------------------------------------------
# 기존 3번과 같은 정의:
# 13개 업종 동일가중 평균 수익률의 절댓값 상위 10%
market_proxy = returns.mean(axis=1)
threshold = market_proxy.abs().quantile(0.90)
shock = market_proxy.abs() >= threshold

shock_returns = returns.loc[shock]
normal_returns = returns.loc[~shock]

shock_corr = shock_returns.corr()
normal_corr = normal_returns.corr()

tri = np.triu_indices(len(sectors), 1)
shock_vals = shock_corr.to_numpy()[tri]
normal_vals = normal_corr.to_numpy()[tri]

summary = pd.DataFrame({
    "group": ["급변일", "보통 날"],
    "days": [len(shock_returns), len(normal_returns)],
    "mean_correlation": [
        np.nanmean(shock_vals),
        np.nanmean(normal_vals)
    ],
    "median_correlation": [
        np.nanmedian(shock_vals),
        np.nanmedian(normal_vals)
    ]
})
summary.to_csv(OUT / "market_shock_summary.csv",
               index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    ["급변일", "보통 날"],
    summary["mean_correlation"],
    width=0.48,
    color=["#D97757", "#477FA8"]
)

for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            h + 0.025, f"{h:.3f}",
            ha="center", fontsize=12)

ax.set_ylim(-1, 1)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_ylabel("업종 쌍의 평균 상관계수")
ax.set_title("시장 급변일과 보통 날의 업종 간 상관관계",
             fontsize=13)
ax.text(0.5, -0.17,
        f"급변일 기준: 13개 업종 평균 수익률 절댓값 상위 10%"
        f" (기준 {threshold*100:.2f}%)",
        transform=ax.transAxes, ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "03_top13_market_shock.png",
            dpi=200, bbox_inches="tight")
plt.close(fig)

print("\n===== ① 전체 기간 상관관계 =====")
print("업종 쌍:", len(pairs))
print("평균:", round(pairs.correlation.mean(), 4))
print("중앙값:", round(pairs.correlation.median(), 4))
print("최고 상관관계:")
print(pairs.head(5).to_string(index=False))
print("최저 상관관계:")
print(pairs.tail(5).to_string(index=False))

print("\n===== ② 이동 상관관계 =====")
print("평균:", round(rolling.mean_correlation.mean(), 4))
print("최고:", rolling.mean_correlation.idxmax().date(),
      round(rolling.mean_correlation.max(), 4))
print("최저:", rolling.mean_correlation.idxmin().date(),
      round(rolling.mean_correlation.min(), 4))

print("\n===== ③ 급변일과 보통 날 =====")
print("급변일 기준:", round(threshold * 100, 4), "%")
print(summary.to_string(index=False))

print("\n===== 생성된 그림 =====")
for p in sorted(OUT.glob("*.png")):
    print(p)
