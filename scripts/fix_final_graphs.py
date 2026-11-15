from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "final_presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 한글 폰트
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
font_manager.fontManager.addfont(font_path)

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

# -------------------------------------
# 그래프 02: 민감도 분석
# -------------------------------------

path = ROOT / "sector_sensitivity" / "sensitivity_daily_spread.csv"

df = pd.read_csv(path, index_col=0, parse_dates=True)

fig, ax = plt.subplots(figsize=(12, 6))

for col in df.columns:
    ax.plot(df.index, df[col], label=col, linewidth=1.8)

ax.set_title("업종 간 누적수익률 지수 격차: 민감도 분석")
ax.set_xlabel("날짜")
ax.set_ylabel("업종 간 최대·최소 지수 차이")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "02_sensitivity.png", dpi=200)
plt.close(fig)

print("02번 그래프 수정 완료")

# -------------------------------------
# 그래프 03: 업종별 수익률
# -------------------------------------

path = (
    ROOT / "operating_margin_gap_period"
    / "sector_margin_return_ranks.csv"
)

sector = pd.read_csv(path)

# 기존 코드와 동일하게 수익률 순으로 정렬
sector = sector.sort_values(
    "return_median", ascending=False
)

top = sector.head(8)
bottom = sector.tail(8)

selected = pd.concat(
    [top, bottom]
).drop_duplicates("sector")

fig, ax = plt.subplots(figsize=(11, 7))

positions = np.arange(len(selected))

ax.barh(
    positions,
    selected["return_median"]
)

ax.set_yticks(positions)
ax.set_yticklabels(selected["sector"])

ax.invert_yaxis()
ax.axvline(0, color="gray", linewidth=0.8)

ax.set_xlabel("종목 수익률 중앙값 (%)")
ax.set_title(
    "2026년 4월 8일~5월 22일 업종별 수익률"
)

fig.tight_layout()
fig.savefig(OUT / "03_sector_returns.png", dpi=200)
plt.close(fig)

print("03번 그래프 수정 완료")
print("저장 위치:", OUT)
