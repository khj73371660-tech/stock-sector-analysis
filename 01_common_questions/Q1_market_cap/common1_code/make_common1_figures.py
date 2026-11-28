from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project" / "common1_analysis"

# 한글 폰트
for font in [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]:
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = (
            font_manager.FontProperties(fname=font).get_name()
        )
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

a = pd.read_csv(ROOT / "initial_ranking.csv", dtype={"code": str})
b = pd.read_csv(ROOT / "final_ranking.csv", dtype={"code": str})
move = pd.read_csv(ROOT / "sector_rank_movement.csv")

a["code"] = a["code"].str.zfill(6)
b["code"] = b["code"].str.zfill(6)

top_a = a.head(30)
top_b = b.head(30)

# 1. 상위 30위 유지/진입/이탈
stayed = len(set(top_a.code) & set(top_b.code))
entered = 30 - stayed

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    ["상위 30위 유지", "신규 진입"],
    [stayed, entered],
    color=["#247BA0", "#E8A44A"]
)

for bar, value in zip(bars, [stayed, entered]):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        value + 0.3,
        f"{value}개",
        ha="center",
        fontsize=12
    )

ax.set_ylim(0, 24)
ax.set_ylabel("종목 수")
ax.set_title("시가총액 상위 30위 구성 변화\n2024-04-15 → 2026-09-02")
fig.tight_layout()
fig.savefig(ROOT / "01_top30_retention.png", bbox_inches="tight")
plt.close(fig)

# 2. 신규 진입 종목의 업종
new = top_b[~top_b.code.isin(top_a.code)]
sector_count = new.groupby("sector").size().sort_values()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(
    sector_count.index,
    sector_count.values,
    color="#3987B9"
)

for bar, value in zip(bars, sector_count.values):
    ax.text(
        value + 0.05,
        bar.get_y() + bar.get_height()/2,
        str(value),
        va="center"
    )

ax.set_xlim(0, max(sector_count.values) + 0.8)
ax.set_xlabel("신규 진입 종목 수")
ax.set_title("시가총액 상위 30위 신규 진입 종목의 업종")
fig.tight_layout()
fig.savefig(ROOT / "02_new_entries_by_sector.png", bbox_inches="tight")
plt.close(fig)

# 3. 업종별 평균 절대 순위 변화
# 소수 종목의 영향이 큰 업종을 구분하기 위해 10개 이상 관측 업종만 표시
m = move[move["stock_count"] >= 10].copy()
m = m.nlargest(15, "mean_abs_rank_change")
m = m.sort_values("mean_abs_rank_change")

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(
    m["sector"],
    m["mean_abs_rank_change"],
    color="#5975A4"
)

for bar, value, n in zip(
    bars, m["mean_abs_rank_change"], m["stock_count"]
):
    ax.text(
        value + 8,
        bar.get_y() + bar.get_height()/2,
        f"{value:.1f}위 (n={n})",
        va="center",
        fontsize=9
    )

ax.set_xlim(0, m["mean_abs_rank_change"].max() * 1.35)
ax.set_xlabel("평균 절대 순위 변화 (위)")
ax.set_title(
    "업종별 종목의 평균 절대 시가총액 순위 변화\n"
    "양 시점 공통 관측 종목, 업종별 10개 이상"
)
fig.tight_layout()
fig.savefig(ROOT / "03_sector_rank_movement.png", bbox_inches="tight")
plt.close(fig)

# 추가: 실제 순위 이동을 확인할 수 있는 상위 30위 비교표
comparison = top_b.merge(
    a[["code", "rank"]],
    on="code",
    how="left",
    suffixes=("_final", "_initial")
)

comparison["rank_change"] = (
    comparison["rank_final"] - comparison["rank_initial"]
)

comparison.to_csv(
    ROOT / "top30_rank_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("===== 그래프 생성 완료 =====")
for filename in [
    "01_top30_retention.png",
    "02_new_entries_by_sector.png",
    "03_sector_rank_movement.png",
]:
    p = ROOT / filename
    print(f"{p.name} | {p.stat().st_size:,} bytes")

print("\n===== 최종 상위 30위의 초기 순위 비교 =====")
print(
    comparison[
        ["rank_final", "name", "sector",
         "rank_initial", "rank_change"]
    ].to_string(index=False)
)
