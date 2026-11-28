from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path.home() / "stock_project" / "common1_analysis"

for font in [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"
]:
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = (
            font_manager.FontProperties(fname=font).get_name()
        )
        break

plt.rcParams["axes.unicode_minus"] = False

# 1. 주요 업종의 시가총액 순위 변화
df = pd.read_csv(OUT / "sector_marketcap_rank_change.csv")

sectors = [
    "반도체와반도체장비", "은행", "제약", "전기제품",
    "전자장비와기기", "조선", "전기장비",
    "우주항공과국방", "화학", "양방향미디어와서비스",
    "철강"
]

x = df[df["sector"].isin(sectors)].copy()
x = x.sort_values("rank_initial")

fig, ax = plt.subplots(figsize=(11, 7))

for i, row in enumerate(x.itertuples()):
    ax.plot(
        [0, 1],
        [row.rank_initial, row.rank_final],
        marker="o",
        linewidth=1.8
    )
    ax.text(-0.04, row.rank_initial,
            f"{row.sector} ({int(row.rank_initial)})",
            ha="right", va="center", fontsize=9)
    ax.text(1.04, row.rank_final,
            f"{int(row.rank_final)}위",
            ha="left", va="center", fontsize=9)

ax.set_xlim(-0.8, 1.4)
ax.set_ylim(27, 0)
ax.set_xticks([0, 1])
ax.set_xticklabels(["2024-04-15", "2026-09-02"])
ax.set_ylabel("업종별 시가총액 순위 (작을수록 상위)")
ax.set_title("주요 업종의 시가총액 순위 변화")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(
    OUT / "04_sector_marketcap_rank_change.png",
    dpi=180, bbox_inches="tight"
)
plt.close(fig)

# 2. 분기별 초기 상위 30위 유지율
q = pd.read_csv(OUT / "quarterly_top30_retention.csv")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(
    q["date"],
    q["initial_top30_retention_pct"],
    marker="o",
    linewidth=2
)

for i, row in q.iterrows():
    ax.annotate(
        f'{row["initial_top30_stayed"]}개',
        (i, row["initial_top30_retention_pct"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8
    )

ax.set_xticks(range(len(q)))
ax.set_xticklabels(q["date"], rotation=45, ha="right")
ax.set_ylim(50, 108)
ax.set_ylabel("초기 상위 30위 유지율 (%)")
ax.set_title("분기별 초기 시가총액 상위 30개 종목의 유지율")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(
    OUT / "05_quarterly_top30_retention.png",
    dpi=180, bbox_inches="tight"
)
plt.close(fig)

print("===== 추가 그래프 생성 완료 =====")
for name in [
    "04_sector_marketcap_rank_change.png",
    "05_quarterly_top30_retention.png"
]:
    p = OUT / name
    print(name, "|", p.stat().st_size, "bytes")
