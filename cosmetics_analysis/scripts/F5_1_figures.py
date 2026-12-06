
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.dates as mdates

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"
F = ROOT / "figures"

F.mkdir(exist_ok=True)

# 한글 폰트
fonts = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic", "NanumBarunGothic",
    "Noto Sans CJK KR", "Malgun Gothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BLUE = "#3768A6"
RED = "#D65A58"
GREEN = "#429782"
GRAY = "#9299A3"

def read(name):
    return pd.read_csv(
        R / f"F5_1_{name}.csv",
        dtype={"code": str}
    )

def save(fig, name):
    path = F / f"F5_1_{name}.png"
    fig.tight_layout()
    fig.savefig(
        path, dpi=180,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print("저장:", path.name)

def grid(ax):
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)

def annotate(ax, bars, digits=1):
    ax.bar_label(
        bars, fmt=f"%.{digits}f",
        padding=3, fontsize=9
    )

panel = pd.read_parquet(
    D / "F5_1_baseline_pbr_panel.parquet"
)

low = read("low_pbr_stocks")
monthly = read("monthly_low_pbr_trend")
market = read("first_market_comparison")
summary = read("group_summary")
dist = read("pbr_distribution")
roe = read("roe_distribution")

sens = read("corporate_action_sensitivity")
debt = read("corporate_action_debt_sensitivity")
ret = read("corporate_action_return_sensitivity")
events = read("corporate_action_case_events")
decomp = read("corporate_action_decomposition")
returns = read("return_concentration_stocks")

history = pd.read_parquet(
    D / "F5_1_corporate_action_panel.parquet"
)

history["date"] = pd.to_datetime(history.date)
history["code"] = history.code.astype(str).str.zfill(6)
monthly["date"] = pd.to_datetime(monthly.date)

# ==========================================
# 01. 초기 PBR 분포
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    panel.pbr.dropna(),
    bins=np.arange(0, 19, .5),
    color=BLUE, edgecolor="white"
)

ax.axvline(
    1, color=RED, linestyle="--",
    linewidth=2, label="저PBR 기준: 1배"
)

ax.axvline(
    panel.pbr.median(),
    color=GREEN, linestyle=":",
    linewidth=2, label="PBR 중앙값"
)

ax.set(
    title="화장품 업종의 초기 PBR 분포",
    xlabel="PBR(배)", ylabel="종목 수"
)
ax.legend()
grid(ax)

save(fig, "01_initial_pbr_distribution")

# ==========================================
# 02. PBR 구간별 종목 수
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    dist.pbr_band,
    dist.stocks,
    color=[RED]*4+[BLUE]*4
)

annotate(ax, bars, 0)

ax.set(
    title="초기 PBR 구간별 종목 수",
    xlabel="PBR 구간",
    ylabel="종목 수"
)

grid(ax)

save(fig, "02_pbr_bands")

# ==========================================
# 03. 전체 시장과 화장품 비교
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

labels = market.universe.map({
    "first_market": "전체 시장",
    "cosmetics": "화장품 업종"
})

bars = ax.bar(
    labels,
    market.low_pbr_share_pct,
    color=[GRAY, BLUE],
    width=.5
)

annotate(ax, bars, 2)

ax.set_ylim(0, 60)
ax.set(
    title="전체 시장과 화장품 업종의 초기 저PBR 비중",
    ylabel="저PBR 비중(%)"
)

grid(ax)

save(fig, "03_first_market_comparison")

# ==========================================
# 04. 월별 저PBR 비중
# ==========================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    monthly.date,
    monthly.low_pbr_share_pct,
    marker="o", markersize=4,
    color=BLUE, linewidth=2
)

ax.axhline(
    16/54*100,
    color=GRAY, linestyle="--",
    label="2024-04-16 초기 비중"
)

for date in ["2024-11-29", "2026-06-30", "2026-09-02"]:

    d = monthly.loc[
        monthly.date.eq(pd.Timestamp(date))
    ]

    if not d.empty:
        x = d.date.iloc[0]
        y = d.low_pbr_share_pct.iloc[0]

        ax.scatter(x, y, color=RED, zorder=5)

        ax.annotate(
            f"{y:.2f}%",
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center"
        )

ax.xaxis.set_major_locator(
    mdates.MonthLocator(interval=3)
)
ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

ax.set(
    title="화장품 업종 저PBR 비중의 월별 변화",
    ylabel="저PBR 비중(%)"
)

ax.legend()
grid(ax)
fig.autofmt_xdate()

save(fig, "04_monthly_low_pbr_share")

# ==========================================
# 05. 월별 저PBR 종목 수
# ==========================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.bar(
    monthly.date,
    monthly.low_pbr_stocks,
    width=18, color=RED,
    label="저PBR 종목"
)

ax.bar(
    monthly.date,
    monthly.valid_pbr_stocks-monthly.low_pbr_stocks,
    bottom=monthly.low_pbr_stocks,
    width=18, color=BLUE,
    label="일반 PBR 종목"
)

ax.xaxis.set_major_locator(
    mdates.MonthLocator(interval=3)
)
ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

ax.set(
    title="월별 저PBR 및 일반 PBR 종목 수",
    ylabel="종목 수"
)

ax.legend()
fig.autofmt_xdate()

save(fig, "05_monthly_stock_counts")

# ==========================================
# 06. 초기 저PBR 16개 기업
# ==========================================

d = low.sort_values("pbr", ascending=False)

fig, ax = plt.subplots(figsize=(9, 8))

bars = ax.barh(
    d.name, d.pbr,
    color=np.where(
        d.roe.gt(0), BLUE, RED
    )
)

annotate(ax, bars, 2)

ax.axvline(1, color=GRAY, linestyle="--")
ax.set_xlim(0, 1.15)

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(color=BLUE, label="ROE 양수"),
    Patch(color=RED, label="ROE 음수")
])

ax.set(
    title="초기 저PBR 16개 기업과 ROE 부호",
    xlabel="PBR(배)"
)

save(fig, "06_low_pbr_company_list")

# ==========================================
# 07. PBR과 ROE 관계
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

for group, color, label in [
    ("low_pbr", RED, "저PBR"),
    ("normal_pbr", BLUE, "일반 PBR")
]:

    d = panel.loc[
        panel.pbr_group.eq(group)
    ]

    ax.scatter(
        d.pbr, d.roe,
        color=color, alpha=.8,
        s=45, label=label
    )

ax.set_xscale("log")
ax.axvline(1, color=GRAY, linestyle="--")
ax.axhline(0, color=GRAY, linestyle="--")

for name in [
    "현대바이오", "올리패스",
    "에이피알", "컬러레이", "메디앙스"
]:

    d = panel.loc[panel.name.eq(name)]

    if not d.empty:
        row = d.iloc[0]
        ax.annotate(
            name, (row.pbr, row.roe),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

ax.set(
    title="초기 PBR과 ROE의 관계",
    xlabel="PBR(로그 축)",
    ylabel="ROE(%)"
)

ax.legend()
grid(ax)

save(fig, "07_pbr_roe_scatter")

# ==========================================
# 08. 재무 특성 비교
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

metrics = [
    ("roe", "ROE(%)"),
    ("operating_margin", "영업이익률(%)"),
    ("debt_ratio", "부채비율(%)"),
    ("mktcap_100mn", "시가총액(억원)")
]

for ax, (col, title) in zip(axes.flat, metrics):

    values = [
        panel.loc[
            panel.pbr_group.eq(group), col
        ].dropna()
        for group in ["low_pbr", "normal_pbr"]
    ]

    bp = ax.boxplot(
        values, patch_artist=True
    )

    for patch, color in zip(
        bp["boxes"], [RED, BLUE]
    ):
        patch.set_facecolor(color)
        patch.set_alpha(.65)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["저PBR", "일반 PBR"])
    ax.set_title(title)

    if col == "mktcap_100mn":
        ax.set_yscale("log")

    grid(ax)

fig.suptitle(
    "초기 PBR 집단별 재무 특성 비교",
    fontsize=15
)

save(fig, "08_financial_characteristics")

# ==========================================
# 09. 수익률 기여도
# ==========================================

d = returns.sort_values(
    "fixed_weight_contribution",
    ascending=False
)

top = d.head(10)
bottom = d.tail(5)

plot = pd.concat(
    [top, bottom]
).drop_duplicates("code").sort_values(
    "fixed_weight_contribution"
)

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    plot.name,
    plot.fixed_weight_contribution,
    color=np.where(
        plot.fixed_weight_contribution.gt(0),
        BLUE, RED
    )
)

ax.axvline(0, color=GRAY)

ax.set(
    title="종목별 초기 시가총액 가중 수익률 기여도",
    xlabel="수익률 기여도(퍼센트포인트)"
)

save(fig, "09_return_contribution")

# ==========================================
# 10. 기업행위 제외 저PBR 민감도
# ==========================================

labels = [
    "전체", "아우딘 제외", "뷰티스킨 제외",
    "두 기업 제외", "중국 기업 제외",
    "코스나인·올리패스 제외",
    "특이 기업 6개 제외",
    "급변 후보 전체 제외"
]

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(sens))

b1 = ax.bar(
    x-.19, sens.initial_share_pct,
    width=.38, color=GRAY, label="초기"
)

b2 = ax.bar(
    x+.19, sens.final_share_pct,
    width=.38, color=RED, label="최종"
)

annotate(ax, b1)
annotate(ax, b2)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_ylim(0, 67)

ax.set(
    title="기업행위 후보 제외 후 저PBR 비중 변화",
    ylabel="저PBR 비중(%)"
)

ax.legend()
grid(ax)

save(fig, "10_corporate_action_sensitivity")

# ==========================================
# 11. 부채비율 차이 민감도
# ==========================================

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(debt))

b1 = ax.bar(
    x-.19, debt.low_mean_debt,
    width=.38, color=RED, label="저PBR"
)

b2 = ax.bar(
    x+.19, debt.normal_mean_debt,
    width=.38, color=BLUE, label="일반 PBR"
)

annotate(ax, b1)
annotate(ax, b2)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")

ax.set(
    title="특이 기업 제외 후 평균 부채비율 비교",
    ylabel="평균 부채비율(%)"
)

ax.legend()
grid(ax)

save(fig, "11_debt_ratio_sensitivity")

# ==========================================
# 12. 수익률 집중도 민감도
# ==========================================

d = ret.pivot(
    index="scenario",
    columns="excluded_top_contributors",
    values="fixed_cap_weighted_return"
).reindex(sens.scenario)

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(d))

b1 = ax.bar(
    x-.19, d[0],
    width=.38, color=BLUE, label="전체"
)

b2 = ax.bar(
    x+.19, d[5],
    width=.38, color=RED,
    label="기여 상위 5개 제외"
)

annotate(ax, b1)
annotate(ax, b2)

ax.axhline(0, color=GRAY)
ax.set_ylim(-30, 65)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")

ax.set(
    title="특이 기업 제외 후 수익률 집중도",
    ylabel="초기 시가총액 가중 수익률(%)"
)

ax.legend()
grid(ax)

save(fig, "12_return_concentration_sensitivity")

# ==========================================
# 13. 기업행위 전후 변화
# ==========================================

cases = [
    ("227610", "아우딘퓨쳐스",
     "2026-04-01", "2026-07-31",
     ["2026-06-01"]),

    ("406820", "뷰티스킨",
     "2025-12-01", "2026-07-31",
     ["2026-01-07", "2026-01-30"])
]

fig, axes = plt.subplots(
    2, 2, figsize=(14, 9)
)

for i, (code, name, start, end, dates) in enumerate(cases):

    d = history.loc[
        history.code.eq(code)
        & history.date.between(start, end)
    ].sort_values("date").copy()

    ax = axes[i, 0]

    for col, label, color in [
        ("close", "주가", BLUE),
        ("implied_bps", "역산 BPS", RED),
        ("implied_shares", "역산 주식 수", GREEN),
        ("mktcap_100mn", "시가총액", GRAY)
    ]:

        valid = d[col].dropna()

        if not valid.empty and valid.iloc[0] > 0:

            ax.plot(
                d.date,
                d[col]/valid.iloc[0]*100,
                label=label,
                color=color
            )

    ax.set_title(name + " 기업행위 전후 지표")
    ax.set_ylabel("첫 유효 관측값=100")
    ax.legend(fontsize=8)

    ax2 = axes[i, 1]

    ax2.plot(
        d.date, d.pbr, color=BLUE
    )

    ax2.axhline(
        1, color=RED, linestyle="--"
    )

    ax2.set_title(name + " PBR 변화")
    ax2.set_ylabel("PBR(배)")

    for a in [ax, ax2]:

        for date in dates:
            a.axvline(
                pd.Timestamp(date),
                color=GRAY, linestyle=":"
            )

        a.xaxis.set_major_formatter(
            mdates.DateFormatter("%Y-%m")
        )

        a.tick_params(axis="x", rotation=25)
        grid(a)

save(fig, "13_corporate_action_cases")

# ==========================================
# 14. PBR 변화의 총자본 기준 분해
# ==========================================

d = decomp.loc[
    decomp.period.eq("full_period")
    & decomp.transition.isin([
        "entered_low_pbr", "exited_low_pbr"
    ])
].sort_values("log_pbr_change")

fig, ax = plt.subplots(figsize=(11, 8))

y = np.arange(len(d))

ax.barh(
    y-.18, d.log_market_cap_change,
    height=.32, color=BLUE,
    label="로그 시가총액 변화"
)

ax.barh(
    y+.18, -d.log_implied_equity_change,
    height=.32, color=RED,
    label="음의 로그 역산 총자본 변화"
)

ax.scatter(
    d.log_pbr_change, y,
    color="black", s=35,
    label="로그 PBR 변화", zorder=5
)

ax.set_yticks(y)
ax.set_yticklabels(d.name_end)
ax.axvline(0, color=GRAY)

ax.set(
    title="저PBR 진입·이탈 기업의 PBR 변화 분해",
    xlabel="로그 변화량"
)

ax.legend()

save(fig, "14_pbr_equity_decomposition")

# ==========================================
# 15. 저PBR 비중 증가의 구성
# ==========================================

d = sens.loc[
    sens.scenario.eq("all")
].iloc[0]

initial_low = int(d.initial_low_stocks)
final_low = int(d.final_low_stocks)
entered = int(d.entered_low)
exited = int(d.exited_low)
n = int(d.common_valid_stocks)

matrix = np.array([
    [initial_low-exited, exited],
    [entered, n-initial_low-entered]
])

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(matrix, cmap="Blues")

for i in range(2):
    for j in range(2):

        ax.text(
            j, i, f"{matrix[i,j]}개",
            ha="center", va="center",
            fontsize=19,
            color=(
                "white"
                if matrix[i,j] > matrix.max()/2
                else "black"
            )
        )

ax.set_xticks([0, 1])
ax.set_xticklabels(["저PBR", "일반 PBR"])
ax.set_yticks([0, 1])
ax.set_yticklabels(["저PBR", "일반 PBR"])

ax.set_xlabel("2026-09-02")
ax.set_ylabel("2024-04-16")

ax.set_title(
    f"동일 기업 {n}개의 PBR 상태 변화"
)

fig.colorbar(im, ax=ax, label="종목 수")

save(fig, "15_pbr_transition_matrix")

# ==========================================
# 결과 확인
# ==========================================

print("\n===== F5-1 시각화 완료 =====")
print("저장 위치:", F)

paths = sorted(F.glob("F5_1_*.png"))

print("그래프 수:", len(paths))

for path in paths:
    print(
        path.name,
        f"({path.stat().st_size/1024:.1f} KB)"
    )
