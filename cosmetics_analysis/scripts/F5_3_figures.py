
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import matplotlib as mpl
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['mathtext.fontset'] = 'dejavusans'

import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"
F = ROOT / "figures"

F.mkdir(parents=True, exist_ok=True)

# ==========================================
# 0. 그래프 공통 설정
# ==========================================

fonts = {
    f.name for f in font_manager.fontManager.ttflist
}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "NanumBarunGothic",
    "Malgun Gothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break
else:
    print("주의: 한글 글꼴을 찾지 못했습니다.")

plt.rcParams.update({
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False
})

BLUE = "#4477AA"
RED = "#CC6677"
GREEN = "#228833"
ORANGE = "#EE7733"
GRAY = "#AAB2BD"
PURPLE = "#AA3377"

saved = []

def read(name):
    return pd.read_csv(
        R / f"F5_3_{name}.csv",
        dtype={"code": str}
    )

def save(fig, number, name):
    path = F / f"F5_3_{number:02d}_{name}.png"
    fig.tight_layout()
    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    saved.append(path)
    print("저장:", path.name)

def grid(ax, axis="y"):
    ax.grid(axis=axis, alpha=0.2)
    ax.set_axisbelow(True)

def note(fig, text):
    fig.text(
        0.5, 0.015, text,
        ha="center",
        fontsize=9,
        color="#666666"
    )
    fig.subplots_adjust(bottom=0.15)

def normalize(s):
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

# ==========================================
# 1. 데이터 불러오기
# ==========================================

panel = pd.read_parquet(
    D / "F5_3_stock_status_all.parquet"
)

history = pd.read_parquet(
    D / "F5_3_pbr_history.parquet"
)

decomp = read("return_based_pbr_decomposition")
market = read("market_trading_matched_comparison")
sensitivity = read("trading_status_sensitivity")
paths = read("resolution_path_stocks")
monthly = read("monthly_pbr_history")
persistence = read("trading_persistence")
corr = read("pbr_change_correlations")
cosnine = read("cosnine_pbr_history")

for df in [
    panel, history, decomp,
    paths, monthly, persistence
]:
    df["code"] = normalize(df.code)

history["date"] = pd.to_datetime(history.date)
monthly["date"] = pd.to_datetime(monthly.date)
cosnine["date"] = pd.to_datetime(cosnine.date)

name_map = panel.set_index("code")["name"].to_dict()

for df in [
    history, monthly, decomp,
    paths, persistence
]:
    df["name"] = df.code.map(name_map)

status_labels = {
    "resolved": "해소",
    "retained": "유지"
}

status_colors = {
    "resolved": ORANGE,
    "retained": BLUE
}

path_labels = {
    "resolved_not_traded": "해소·종료일 미거래",
    "resolved_traded": "해소·종료일 거래",
    "temporary_resolution": "일시적 해소 후 재진입",
    "never_resolved": "지속적 저PBR",
    "unclassified": "판단 불가"
}

# ==========================================
# 01. 초기 저PBR 기업 최종 상태
# ==========================================

counts = panel.pbr_status.value_counts()

fig, ax = plt.subplots(figsize=(8, 6))

ax.pie(
    [counts.get("resolved", 0),
     counts.get("retained", 0)],
    labels=["저PBR 해소", "저PBR 유지"],
    colors=[ORANGE, BLUE],
    autopct=lambda p: f"{p:.1f}%\n({p*len(panel)/100:.0f}개)",
    startangle=90,
    wedgeprops={"width": 0.42,
                "edgecolor": "white"},
    pctdistance=0.78
)

ax.text(
    0, 0, f"초기 저PBR\n{len(panel)}개 기업",
    ha="center", va="center",
    fontsize=15, fontweight="bold"
)

ax.set_title("초기 저PBR 기업의 최종 상태")

save(fig, 1, "final_pbr_status")

# ==========================================
# 02. 전체 시장 해소율 비교
# ==========================================

conditions = [
    "valid_pbr",
    "traded_valid_pbr"
]

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(2)
width = 0.34

for i, (u, label, color) in enumerate([
    ("cosmetics", "화장품 업종", BLUE),
    ("market_ex_cosmetics", "나머지 시장", GRAY)
]):

    d = (
        market.loc[market.universe.eq(u)]
        .set_index("condition")
        .reindex(conditions)
    )

    bars = ax.bar(
        x+(i-0.5)*width,
        d.resolution_pct_valid,
        width,
        label=label,
        color=color
    )

    for bar, (_, row) in zip(bars, d.iterrows()):
        ax.text(
            bar.get_x()+bar.get_width()/2,
            bar.get_height()+0.3,
            f"{row.resolution_pct_valid:.2f}%\n"
            f"({int(row.resolved)}/{int(row.stocks)})",
            ha="center", fontsize=10
        )

ax.set_xticks(x)
ax.set_xticklabels([
    "유효 PBR 기준",
    "실제 거래 및 유효 PBR 기준"
])

ax.set_ylim(0, 16)
ax.set_ylabel("저PBR 해소율 (%)")
ax.set_title("거래 조건에 따른 저PBR 해소율 비교")
ax.legend()
grid(ax)

note(fig, "Fisher 검정: 유효 PBR p=0.6409, 실제 거래 p=1.0000")

save(fig, 2, "market_resolution_comparison")

# ==========================================
# 03. 해소 유지 기업 수익률 비교
# ==========================================

d = market.loc[
    market.condition.eq("traded_valid_pbr")
].set_index("universe")

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(2)

for i, (u, label, color) in enumerate([
    ("market_ex_cosmetics", "나머지 시장", GRAY),
    ("cosmetics", "화장품 업종", BLUE)
]):

    values = [
        d.loc[u, "resolved_mean_return"],
        d.loc[u, "retained_mean_return"]
    ]

    bars = ax.bar(
        x+(i-0.5)*0.34,
        values, 0.34,
        label=label, color=color
    )

    ax.bar_label(
        bars,
        labels=[f"{v:+.2f}%" for v in values],
        padding=4
    )

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["저PBR 해소", "저PBR 유지"])
ax.set_ylabel("평균 누적수익률 (%)")
ax.set_ylim(-45, 185)
ax.set_title("저PBR 해소 여부와 누적수익률")
ax.legend()
grid(ax)

note(fig, "화장품 해소 기업은 1개이며 시장과 수익률 산정 방식에 차이가 있음")

save(fig, 3, "market_return_comparison")

# ==========================================
# 04. 기업별 초기 최종 PBR
# ==========================================

d = panel.sort_values("final_pbr")

fig, ax = plt.subplots(figsize=(10, 9))

y = np.arange(len(d))

for i, (_, row) in enumerate(d.iterrows()):

    ax.plot(
        [row.initial_pbr, row.final_pbr],
        [i, i],
        color=status_colors.get(
            row.pbr_status, GRAY
        ),
        linewidth=2, alpha=0.65
    )

ax.scatter(
    d.initial_pbr, y,
    color=GRAY, s=55,
    label="초기 PBR", zorder=3
)

ax.scatter(
    d.final_pbr, y,
    c=d.pbr_status.map(status_colors),
    s=65, label="최종 PBR", zorder=3
)

ax.axvline(
    1, linestyle="--",
    color=RED, label="PBR 1배"
)

ax.set_yticks(y)
ax.set_yticklabels(d.name)
ax.set_xscale("log")
ax.set_xlabel("PBR (배, 로그 눈금)")
ax.set_title("초기 저PBR 16개 기업의 PBR 변화")
ax.legend()
grid(ax, "x")

save(fig, 4, "company_initial_final_pbr")

# ==========================================
# 05. 최종 PBR과 누적수익률
# ==========================================

fig, ax = plt.subplots(figsize=(10, 7))

for _, row in panel.iterrows():

    ax.scatter(
        row.final_pbr,
        row.cumulative_return,
        color=status_colors.get(
            row.pbr_status, GRAY
        ),
        s=75
    )

    if row.code in [
        "032940", "318160", "024720",
        "025620", "082660", "900300"
    ]:
        ax.annotate(
            row["name"],
            (row.final_pbr, row.cumulative_return),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=10
        )

ax.axvline(1, linestyle="--", color=RED)
ax.axhline(0, linestyle="--", color=GRAY)
ax.set_xscale("log")
ax.set_xlabel("최종 PBR (배, 로그 눈금)")
ax.set_ylabel("누적수익률 (%)")
ax.set_title("저PBR 해소와 주가 상승은 일치하는가?")
grid(ax)

save(fig, 5, "final_pbr_return_scatter")

# ==========================================
# 06. 해소율 민감도
# ==========================================

labels = {
    "all": "전체",
    "exclude_cosnine": "코스나인 제외",
    "end_date_traded": "종료일 실제 거래",
    "end_date_matched": "수익률 종료일 일치",
    "exclude_governance": "지배구조·사업 변화 기업 제외",
    "exclude_governance_cosnine": "위 기업 및 코스나인 제외"
}

d = sensitivity.copy()
d["label"] = d.scenario.map(labels)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    d.label,
    d.resolution_pct,
    color=[BLUE]+[GRAY]*(len(d)-1)
)

for bar, (_, row) in zip(bars, d.iterrows()):
    ax.text(
        bar.get_width()+0.25,
        bar.get_y()+bar.get_height()/2,
        f"{row.resolution_pct:.2f}% "
        f"({int(row.resolved)}/{int(row.stocks)})",
        va="center"
    )

ax.invert_yaxis()
ax.set_xlim(0, 17)
ax.set_xlabel("저PBR 해소율 (%)")
ax.set_title("특수 기업 제외에 따른 해소율 민감도")
grid(ax, "x")

note(fig, "기업 제외는 사후 민감도 분석이며 기본 표본을 대체하지 않음")

save(fig, 6, "resolution_sensitivity")

# ==========================================
# 07. 저PBR 해소 경로
# ==========================================

order = [
    "resolved_not_traded",
    "resolved_traded",
    "temporary_resolution",
    "never_resolved"
]

counts = (
    paths.resolution_path.value_counts()
    .reindex(order, fill_value=0)
)

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    [path_labels[x] for x in order],
    counts.values,
    color=[RED, ORANGE, GREEN, BLUE]
)

ax.bar_label(
    bars,
    labels=[
        f"{n}개 ({n/len(panel)*100:.2f}%)"
        for n in counts
    ],
    padding=5
)

ax.invert_yaxis()
ax.set_xlim(0, 10)
ax.set_xlabel("기업 수")
ax.set_title("초기 저PBR 기업의 네 가지 변화 경로")
grid(ax, "x")

save(fig, 7, "resolution_paths")

# ==========================================
# 08. 전체 기업 월별 PBR 히트맵
# ==========================================

monthly["month"] = (
    monthly.date.dt.to_period("M").astype(str)
)

pivot = monthly.pivot(
    index="code",
    columns="month",
    values="pbr"
)

order_codes = (
    panel.sort_values("initial_pbr").code
)

pivot = pivot.reindex(order_codes)

values = pivot.to_numpy(dtype=float)
log_values = np.full_like(values, np.nan)

mask = values > 0
log_values[mask] = np.log2(values[mask])

fig, ax = plt.subplots(figsize=(16, 9))

im = ax.imshow(
    log_values,
    aspect="auto",
    cmap="RdBu_r",
    norm=TwoSlopeNorm(
        vmin=-4, vcenter=0, vmax=4
    )
)

ax.set_yticks(np.arange(len(pivot)))
ax.set_yticklabels(
    [name_map[c] for c in pivot.index]
)

ax.set_xticks(np.arange(len(pivot.columns)))
ax.set_xticklabels(
    pivot.columns,
    rotation=60, ha="right", fontsize=9
)

for i in range(values.shape[0]):
    for j in range(values.shape[1]):
        if np.isfinite(values[i, j]):
            ax.text(
                j, i, f"{values[i,j]:.2f}",
                ha="center", va="center",
                fontsize=6.5,
                color="white"
                if abs(log_values[i,j]) > 2
                else "black"
            )

cb = fig.colorbar(
    im, ax=ax, shrink=0.8,
    ticks=[-4, -2, 0, 2, 4]
)

cb.ax.set_yticklabels([
    "0.0625", "0.25", "1", "4", "16"
])

cb.set_label("PBR (배)")

ax.set_title("초기 저PBR 기업의 월별 PBR 변화")

note(fig, "각 월의 마지막 유효 관측값 사용: 실제 월말과 다를 수 있음")

save(fig, 8, "monthly_pbr_heatmap")

# ==========================================
# 09. 주요 기업 월별 PBR
# ==========================================

selected = [
    "025620", "318160", "032940",
    "024720", "052260", "252500"
]

fig, ax = plt.subplots(figsize=(13, 7))

for c in selected:

    d = monthly.loc[
        monthly.code.eq(c)
    ].sort_values("date")

    ax.plot(
        d.date, d.pbr,
        marker="o", markersize=3,
        linewidth=1.8,
        label=name_map[c]
    )

ax.axhline(
    1, linestyle="--",
    color="black", label="PBR 1배"
)

ax.xaxis.set_major_locator(
    mdates.MonthLocator(interval=3)
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

ax.set_ylabel("PBR (배)")
ax.set_title("주요 기업의 저PBR 해소와 재진입")
ax.legend(ncol=2)
grid(ax)
fig.autofmt_xdate()

save(fig, 9, "selected_monthly_pbr")

# ==========================================
# 10. 코스나인 거래정지 사례
# ==========================================

d = cosnine.sort_values("date")

fig, axes = plt.subplots(
    3, 1, figsize=(12, 10),
    sharex=True
)

for ax, col, label, color in [
    (axes[0], "close", "표시 주가 (원)", BLUE),
    (axes[1], "pbr", "PBR (배)", ORANGE),
    (axes[2], "implied_bps", "역산 BPS (원)", GREEN)
]:

    ax.plot(
        d.date, d[col],
        color=color, linewidth=1.8
    )

    ax.axvspan(
        pd.Timestamp("2024-08-07"),
        d.date.max(),
        color=GRAY, alpha=0.18
    )

    ax.axvline(
        pd.Timestamp("2024-08-07"),
        color=RED, linestyle="--"
    )

    ax.set_ylabel(label)
    grid(ax)

axes[0].set_title(
    "코스나인: 거래정지 이후 주가·PBR·BPS 변화"
)

axes[1].axhline(1, linestyle="--", color=GRAY)

axes[1].annotate(
    "PBR 2.16 → 7.50",
    (pd.Timestamp("2025-05-23"), 7.5),
    xytext=(15, -35),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"}
)

axes[2].xaxis.set_major_locator(
    mdates.MonthLocator(interval=3)
)

axes[2].xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

fig.autofmt_xdate()

note(fig, "회색 구간: 마지막 실제 거래일 이후 / BPS는 주가와 PBR로 역산")

save(fig, 10, "cosnine_suspended_pbr")

# ==========================================
# 11. 코스나인 공시 재무 변화
# ==========================================

# 앞서 조사한 공시의 반올림 수치
# 원문 공시 수치와 산정 범위는 보고서에 명시

periods = ["2025년 1분기", "2025년 2분기", "2025년 3분기"]
equity = [64, 62, 47]
net_income = [-158, -159, -174]

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(3)

b1 = ax.bar(
    x-0.18, equity, 0.36,
    color=BLUE, label="자본총계"
)

b2 = ax.bar(
    x+0.18, net_income, 0.36,
    color=RED, label="누적 당기순이익"
)

ax.bar_label(b1, padding=3)
ax.bar_label(b2, padding=3)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(periods)
ax.set_ylabel("금액 (억원)")
ax.set_ylim(-200, 90)
ax.set_title("코스나인: 자기자본 감소와 누적 순손실")
ax.legend()
grid(ax)

note(fig, "출처: 2025년 분기·반기보고서, 억원 단위 반올림")

save(fig, 11, "cosnine_disclosed_financials")

# ==========================================
# 12. 제이준코스메틱 자본 및 주식 수
# ==========================================

periods = ["2024년 말", "2025년 말", "2026년 반기"]

equity = np.array([322.58, 770.53, 806.99])
shares = np.array([449, 1820, 1820])
bps = equity*10000/shares

fig, axes = plt.subplots(
    1, 3, figsize=(14, 5.5)
)

for ax, values, label, color in [
    (axes[0], equity, "자본총계 (억원)", BLUE),
    (axes[1], shares, "발행주식 수 (만 주)", ORANGE),
    (axes[2], bps, "역산 BPS (원)", RED)
]:

    bars = ax.bar(periods, values, color=color)

    ax.bar_label(
        bars,
        labels=[f"{v:,.1f}" for v in values],
        padding=4
    )

    ax.set_ylim(0, max(values)*1.22)
    ax.set_title(label)
    ax.tick_params(axis="x", rotation=25)
    grid(ax)

fig.suptitle(
    "제이준코스메틱: 자본 증가에도 주당순자산 감소",
    fontsize=16
)

note(fig, "별도재무제표 및 반올림한 발행주식 수 기준 / 분석 시작일과 비교 기간이 다름")

save(fig, 12, "jayjun_equity_dilution")

# ==========================================
# 13. PBR 변화 로그 기여도
# ==========================================

d = decomp.sort_values("log_pbr_change")

fig, ax = plt.subplots(figsize=(11, 9))

y = np.arange(len(d))

ax.barh(
    y-0.17,
    d.return_based_log_price,
    height=0.32,
    color=BLUE,
    label="누적수익률 기반 주가 기여도"
)

ax.barh(
    y+0.17,
    d.return_based_log_bps,
    height=0.32,
    color=ORANGE,
    label="대안적 BPS 기여도"
)

ax.scatter(
    d.log_pbr_change,
    y, marker="D",
    color="black", s=30,
    label="전체 PBR 로그 변화",
    zorder=4
)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(d.name)
ax.set_xlabel("로그 변화 기여도")
ax.set_title("PBR 변화의 주가 및 BPS 기여도 분해")
ax.legend(loc="best")
grid(ax, "x")

note(fig, "대안적 BPS는 누적수익률과 PBR로 역산한 값이며 실제 BPS가 아님")

save(fig, 13, "pbr_log_decomposition")

# ==========================================
# 14. 주가 BPS 변화 사분면
# ==========================================

fig, ax = plt.subplots(figsize=(11, 8))

for _, row in decomp.iterrows():

    x = row.cumulative_return
    y = row.return_based_implied_bps_change_pct

    color = status_colors.get(
        row.pbr_status, GRAY
    )

    ax.scatter(
        x, y, color=color,
        s=75, alpha=0.9
    )

    if row.code in [
        "032940", "318160", "024720",
        "025620", "082660", "900300"
    ]:
        ax.annotate(
            row["name"],
            (x, y),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=10
        )

ax.axhline(0, color=GRAY, linestyle="--")
ax.axvline(0, color=GRAY, linestyle="--")

xmin, xmax = ax.get_xlim()
ymin, ymax = ax.get_ylim()

lo = min(xmin, ymin)
hi = max(xmax, ymax)

ax.plot(
    [lo, hi], [lo, hi],
    linestyle=":", color="black",
    label="PBR 불변 경계"
)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.scatter([], [], color=ORANGE, label="저PBR 해소")
ax.scatter([], [], color=BLUE, label="저PBR 유지")

ax.set_xlabel("누적수익률 (%)")
ax.set_ylabel("대안적 역산 BPS 변화율 (%)")
ax.set_title("주가와 BPS 변화로 구분한 저PBR 해소")
ax.legend()
grid(ax)

save(fig, 14, "price_bps_quadrant")

# ==========================================
# 15. 기업행위 보정 전후 비교
# ==========================================

d = decomp.copy()

d["absolute_gap"] = (
    d.raw_price_change_pct-d.cumulative_return
).abs()

d = d.sort_values("absolute_gap", ascending=False)

fig, axes = plt.subplots(
    1, 2, figsize=(15, 9),
    sharey=True
)

y = np.arange(len(d))

for ax, c1, c2, l1, l2, title in [
    (
        axes[0],
        "raw_price_change_pct",
        "cumulative_return",
        "단순 주가 변화",
        "일별 누적수익률",
        "주가 변화 비교"
    ),
    (
        axes[1],
        "implied_bps_change_pct",
        "return_based_implied_bps_change_pct",
        "단순 역산 BPS",
        "대안적 역산 BPS",
        "BPS 변화 비교"
    )
]:

    ax.barh(
        y-0.17, d[c1],
        height=0.32,
        color=GRAY, label=l1
    )

    ax.barh(
        y+0.17, d[c2],
        height=0.32,
        color=BLUE, label=l2
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("변화율 (%)")
    ax.set_title(title)
    ax.legend()
    grid(ax, "x")

axes[0].set_yticks(y)
axes[0].set_yticklabels(d.name)
axes[0].invert_yaxis()

fig.suptitle(
    "가격 단위 변화에 따른 PBR 분해 민감도",
    fontsize=16
)

note(fig, "현대바이오랜드 무상증자 확인 / 다른 차이 발생 기업은 추가 검증 필요")

save(fig, 15, "price_unit_sensitivity")

# ==========================================
# 16. 일시적 해소와 지속적 저PBR
# ==========================================

groups = [
    "temporary_resolution",
    "never_resolved"
]

d = paths.loc[
    paths.resolution_path.isin(groups)
]

metrics = [
    ("initial_pbr", "초기 PBR (배)"),
    ("initial_roe", "초기 ROE (%)"),
    ("initial_margin", "초기 영업이익률 (%)"),
    ("roe_change", "ROE 변화 (%p)"),
    ("margin_change", "영업이익률 변화 (%p)"),
    ("cumulative_return", "누적수익률 (%)")
]

fig, axes = plt.subplots(
    2, 3, figsize=(14, 9)
)

for ax, (col, title) in zip(axes.flat, metrics):

    values = [
        d.loc[
            d.resolution_path.eq(g), col
        ].dropna().to_numpy()
        for g in groups
    ]

    bp = ax.boxplot(
        values,
        positions=[1, 2],
        widths=0.45,
        patch_artist=True,
        showfliers=False
    )

    for patch, color in zip(
        bp["boxes"], [GREEN, BLUE]
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)

    rng = np.random.default_rng(42)

    for i, v in enumerate(values):
        ax.scatter(
            i+1+rng.uniform(-0.08, 0.08, len(v)),
            v, color=[GREEN, BLUE][i],
            s=30, alpha=0.8
        )

    ax.set_xticks([1, 2])
    ax.set_xticklabels([
        "일시적 해소", "지속적 저PBR"
    ], fontsize=9)

    ax.set_title(title)
    grid(ax)

fig.suptitle(
    "일시적 해소 기업과 지속적 저PBR 기업 비교",
    fontsize=16
)

note(fig, "각 집단 7개 기업 / 초기 PBR Welch Holm 보정 p=0.0428")

save(fig, 16, "temporary_vs_never")

# ==========================================
# 17. PBR 1배 이상 지속 기간
# ==========================================

d = persistence.sort_values("all_above_one")

fig, ax = plt.subplots(figsize=(10, 9))

y = np.arange(len(d))

ax.barh(
    y, d.all_above_one,
    color=GRAY,
    label="전체 관측일 중 1배 이상"
)

ax.barh(
    y, d.traded_above_one,
    color=BLUE,
    label="실제 거래일 중 1배 이상"
)

ax.set_yticks(y)
ax.set_yticklabels(d.name)
ax.set_xlabel("관측일 수")
ax.set_title("PBR 1배 이상 관측일과 실제 거래일 비교")
ax.legend()
grid(ax, "x")

note(fig, "관측일 수는 달력상 연속 기간을 의미하지 않음")

save(fig, 17, "pbr_persistence_trading")

# ==========================================
# 18. 재무지표 PBR 변화 상관관계
# ==========================================

metric_labels = {
    "initial_pbr": "초기 PBR",
    "initial_roe": "초기 ROE",
    "initial_margin": "초기 영업이익률",
    "initial_debt_ratio": "초기 부채비율",
    "roe_change": "ROE 변화",
    "margin_change": "영업이익률 변화",
    "cumulative_return": "누적수익률"
}

scenario_labels = {
    "all": "전체",
    "end_date_traded": "종료일 거래",
    "exclude_governance_cosnine": "특수 기업 제외"
}

fig, axes = plt.subplots(
    1, 2, figsize=(13, 7)
)

for ax, metric in zip(
    axes, ["pearson", "spearman"]
):

    p = corr.pivot(
        index="metric",
        columns="scenario",
        values=metric
    ).reindex(
        index=list(metric_labels),
        columns=list(scenario_labels)
    )

    im = ax.imshow(
        p.values,
        cmap="RdBu",
        vmin=-1, vmax=1,
        aspect="auto"
    )

    ax.set_xticks(np.arange(len(p.columns)))
    ax.set_xticklabels(
        [scenario_labels[c] for c in p.columns],
        rotation=20, ha="right"
    )

    ax.set_yticks(np.arange(len(p.index)))
    ax.set_yticklabels(
        [metric_labels[c] for c in p.index]
    )

    for i in range(len(p.index)):
        for j in range(len(p.columns)):
            v = p.iloc[i, j]

            if pd.notna(v):
                ax.text(
                    j, i, f"{v:.3f}",
                    ha="center", va="center",
                    color="white"
                    if abs(v)>0.65 else "black"
                )

    ax.set_title(metric.capitalize())

fig.colorbar(
    im, ax=axes.tolist(),
    shrink=0.75, label="상관계수"
)

fig.suptitle(
    "재무지표와 PBR 변화의 상관관계 민감도",
    fontsize=16
)

note(fig, "탐색적 상관관계이며 인과관계 또는 투자 예측력을 의미하지 않음")

save(fig, 18, "pbr_change_correlations")

# ==========================================
# 19. 셀바이오휴먼텍 저PBR 재진입
# ==========================================

d = history.loc[
    history.code.eq("318160")
    & history.date.between(
        "2026-04-01", "2026-06-30"
    )
].sort_values("date").copy()

d["implied_bps"] = d.close/d.pbr

fig, axes = plt.subplots(
    3, 1, figsize=(11, 9),
    sharex=True
)

for ax, col, label, color in [
    (axes[0], "close", "종가 (원)", BLUE),
    (axes[1], "pbr", "PBR (배)", ORANGE),
    (axes[2], "implied_bps", "역산 BPS (원)", GREEN)
]:

    ax.plot(
        d.date, d[col],
        marker="o", markersize=3,
        color=color
    )

    ax.axvline(
        pd.Timestamp("2026-05-14"),
        color=GRAY, linestyle="--"
    )

    ax.axvline(
        pd.Timestamp("2026-05-15"),
        color=RED, linestyle="--"
    )

    ax.set_ylabel(label)
    grid(ax)

axes[0].set_title(
    "셀바이오휴먼텍: 실적 발표 전후 저PBR 재진입"
)

axes[1].axhline(1, color="black", linestyle=":")

axes[0].annotate(
    "5월 15일 주가 -21.20%",
    (pd.Timestamp("2026-05-15"), 6280),
    xytext=(15, 30),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"}
)

axes[1].annotate(
    "1.18배 → 0.93배",
    (pd.Timestamp("2026-05-15"), 0.93),
    xytext=(15, 20),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"}
)

axes[2].xaxis.set_major_formatter(
    mdates.DateFormatter("%m-%d")
)

fig.autofmt_xdate()

note(fig, "5월 14일 분기보고서 제출 / 주가 하락의 직접 원인은 확인되지 않음")

save(fig, 19, "cellbio_pbr_reentry")

# ==========================================
# 20. 결과 확인
# ==========================================

print("\n===== F5-3 시각화 완료 =====")
print("저장 위치:", F)
print("이번 생성 그래프 수:", len(saved))

for path in saved:
    print(
        path.name,
        f"({path.stat().st_size/1024:.1f} KB)"
    )

print("\n===== 그래프 저장 검사 =====")
print(
    "정상 저장:",
    sum(p.exists() and p.stat().st_size > 0
        for p in saved)
)

print(
    "누락:",
    sum(not p.exists() for p in saved)
)
