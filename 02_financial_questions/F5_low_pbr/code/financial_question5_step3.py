from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question5"

OUT.mkdir(parents=True, exist_ok=True)

fonts = font_manager.fontManager.ttflist

for candidate in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Malgun Gothic",
    "NanumBarunGothic"
]:
    if any(f.name == candidate for f in fonts):
        plt.rcParams["font.family"] = candidate
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150


def save_csv(df, filename):
    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


print("===== 1. 기존 분석 데이터 읽기 =====")

base = pd.read_parquet(
    OUT / "step2_stock_returns_all.parquet"
)

low = base[base["is_low_pbr"]].copy()

print("전체 기준일 종목:", len(base))
print("최초 저PBR 종목:", len(low))


print("\n===== 2. 종료일 PBR 상태 분류 =====")

def classify_pbr(df, threshold=1.0):

    d = df.copy()

    valid = (
        d["end_observed"]
        & np.isfinite(d["end_pbr"])
        & (d["end_pbr"] > 0)
    )

    d["pbr_status"] = np.select(
        [
            ~d["end_observed"],
            ~valid,
            valid & (d["end_pbr"] >= threshold),
            valid & (d["end_pbr"] < threshold)
        ],
        [
            "종료일 미관측",
            "종료일 PBR 비유효",
            "저PBR 해소",
            "저PBR 유지"
        ],
        default="기타"
    )

    return d


low = classify_pbr(low)

status_order = [
    "저PBR 해소",
    "저PBR 유지",
    "종료일 PBR 비유효",
    "종료일 미관측"
]

status = (
    low["pbr_status"]
    .value_counts()
    .reindex(status_order, fill_value=0)
    .rename_axis("pbr_status")
    .reset_index(name="n_stocks")
)

status["share_pct"] = (
    status["n_stocks"] / len(low) * 100
)

print(status.round(4).to_string(index=False))

save_csv(status, "step3_status_summary.csv")

observed = low[
    low["pbr_status"].isin([
        "저PBR 해소", "저PBR 유지"
    ])
].copy()

observed["resolved"] = (
    observed["pbr_status"] == "저PBR 해소"
)

n_resolved = int(observed["resolved"].sum())
n_retained = len(observed) - n_resolved

print("\n종료일 유효 PBR 종목:", len(observed))
print("저PBR 해소:", n_resolved)
print("저PBR 유지:", n_retained)

print(
    "유효 PBR 종목 중 해소율(%):",
    round(observed["resolved"].mean() * 100, 4)
)

print(
    "최초 저PBR 종목 중 확인된 해소 비율(%):",
    round(n_resolved / len(low) * 100, 4)
)

unknown = len(low) - len(observed)

print(
    "미확인 종목을 고려한 해소율 하한(%):",
    round(n_resolved / len(low) * 100, 4)
)

print(
    "미확인 종목을 고려한 해소율 상한(%):",
    round(
        (n_resolved + unknown) / len(low) * 100,
        4
    )
)


print("\n===== 3. 업종별 저PBR 해소율 =====")

initial_sector = (
    low.groupby("sector")
    .agg(
        n_initial=("code", "nunique")
    )
    .reset_index()
)

sector = (
    observed.groupby("sector")
    .agg(
        n_valid=("code", "nunique"),
        n_resolved=("resolved", "sum"),
        start_pbr_median=("start_pbr", "median"),
        end_pbr_median=("end_pbr", "median")
    )
    .reset_index()
)

sector = initial_sector.merge(
    sector, on="sector", how="left"
)

for c in ["n_valid", "n_resolved"]:
    sector[c] = sector[c].fillna(0).astype(int)

sector["n_retained"] = (
    sector["n_valid"] - sector["n_resolved"]
)

sector["n_unknown"] = (
    sector["n_initial"] - sector["n_valid"]
)

sector["resolution_pct"] = (
    sector["n_resolved"]
    / sector["n_valid"].replace(0, np.nan)
    * 100
)

sector["confirmed_resolution_pct"] = (
    sector["n_resolved"]
    / sector["n_initial"] * 100
)

sector = sector.sort_values(
    "n_resolved", ascending=False
)

save_csv(sector, "step3_sector_resolution_all.csv")

main_sector = sector[
    sector["n_valid"] >= 5
].copy()

save_csv(
    main_sector,
    "step3_sector_resolution_main.csv"
)

show = [
    "sector", "n_initial", "n_valid",
    "n_resolved", "n_retained",
    "n_unknown", "resolution_pct"
]

print("\n해소 종목 수 상위 15개 업종:")

print(
    sector[show]
    .head(15)
    .round(4)
    .to_string(index=False)
)

print("\n해소율 상위 15개 업종:")

print(
    main_sector.sort_values(
        "resolution_pct", ascending=False
    )[show]
    .head(15)
    .round(4)
    .to_string(index=False)
)

print("\n해소율 하위 15개 업종:")

print(
    main_sector.sort_values(
        "resolution_pct"
    )[show]
    .head(15)
    .round(4)
    .to_string(index=False)
)


print("\n===== 4. ROE 집단별 저PBR 해소율 =====")

roe_status = pd.crosstab(
    low["roe_group"],
    low["pbr_status"]
).reindex(
    columns=status_order,
    fill_value=0
)

print(roe_status.to_string())

save_csv(
    roe_status.reset_index(),
    "step3_roe_status_counts.csv"
)

roe_resolution = (
    observed.groupby("roe_group")
    .agg(
        n_stocks=("code", "nunique"),
        n_resolved=("resolved", "sum"),
        start_pbr_median=("start_pbr", "median"),
        end_pbr_median=("end_pbr", "median")
    )
    .reset_index()
)

roe_resolution["resolution_pct"] = (
    roe_resolution["n_resolved"]
    / roe_resolution["n_stocks"] * 100
)

print(
    roe_resolution.round(4).to_string(index=False)
)

save_csv(
    roe_resolution,
    "step3_roe_resolution_summary.csv"
)


def resolution_gap(df):

    pos = df[df["roe_group"] == "ROE 양수"]
    neg = df[df["roe_group"] == "ROE 음수"]

    pos_rate = pos["resolved"].mean() * 100
    neg_rate = neg["resolved"].mean() * 100

    return {
        "n_positive": len(pos),
        "n_negative": len(neg),
        "positive_resolution_pct": pos_rate,
        "negative_resolution_pct": neg_rate,
        "resolution_gap": pos_rate - neg_rate
    }


gap = resolution_gap(observed)

print("\nROE 양수 - 음수 해소율 차이:")

for k, v in gap.items():
    print(k, ":", round(v, 4))


print("\n===== 5. 시작 PBR 수준별 해소율 =====")

observed["start_pbr_group"] = pd.cut(
    observed["start_pbr"],
    bins=[0, 0.3, 0.5, 0.7, 1.0],
    labels=[
        "0~0.3 미만",
        "0.3~0.5 미만",
        "0.5~0.7 미만",
        "0.7~1.0 미만"
    ],
    right=False
)

pbr_level = (
    observed.groupby(
        "start_pbr_group",
        observed=True
    )
    .agg(
        n_stocks=("code", "nunique"),
        n_resolved=("resolved", "sum"),
        end_pbr_median=("end_pbr", "median")
    )
    .reset_index()
)

pbr_level["resolution_pct"] = (
    pbr_level["n_resolved"]
    / pbr_level["n_stocks"] * 100
)

print(
    pbr_level.round(4).to_string(index=False)
)

save_csv(
    pbr_level,
    "step3_start_pbr_level_summary.csv"
)


print("\n===== 6. 해소·유지 집단의 특성 비교 =====")

observed["pbr_change"] = (
    observed["end_pbr"]
    - observed["start_pbr"]
)

observed["pbr_change_pct"] = (
    observed["end_pbr"]
    / observed["start_pbr"] - 1
) * 100

characteristics = (
    observed.groupby("pbr_status")
    .agg(
        n_stocks=("code", "nunique"),
        start_pbr_median=("start_pbr", "median"),
        end_pbr_median=("end_pbr", "median"),
        pbr_change_median=("pbr_change", "median"),
        pbr_change_pct_median=(
            "pbr_change_pct", "median"
        ),
        roe_median=("roe", "median"),
        n_valid_roe=("roe", "count"),
        start_mktcap_median=(
            "start_mktcap", "median"
        )
    )
    .reset_index()
)

print(
    characteristics.round(4).to_string(index=False)
)

save_csv(
    characteristics,
    "step3_group_characteristics.csv"
)

# ROE 확보 여부와 관계없이 유효 수익률을 비교
returns = observed[
    (observed["n_days"] >= 60)
    & observed["end_price_valid"]
    & np.isfinite(observed["cumulative_return"])
].copy()

returns["positive_return"] = (
    returns["cumulative_return"] > 0
)

return_summary = (
    returns.groupby("pbr_status")
    .agg(
        n_stocks=("code", "nunique"),
        mean_return=("cumulative_return", "mean"),
        median_return=("cumulative_return", "median"),
        std_return=("cumulative_return", "std"),
        q1_return=(
            "cumulative_return",
            lambda x: x.quantile(0.25)
        ),
        q3_return=(
            "cumulative_return",
            lambda x: x.quantile(0.75)
        ),
        positive_pct=("positive_return", "mean")
    )
    .reset_index()
)

return_summary["positive_pct"] *= 100

print("\n해소·유지 집단 누적수익률:")

print(
    return_summary.round(4).to_string(index=False)
)

save_csv(
    return_summary,
    "step3_group_return_summary.csv"
)


print("\n===== 7. PBR 변화 요인 분해 =====")

decomp = observed[
    observed["end_price_valid"]
    & (observed["start_close"] > 0)
].copy()

# 관측 주가와 PBR로 BPS 역산
decomp["start_bps_implied"] = (
    decomp["start_close"]
    / decomp["start_pbr"]
)

decomp["end_bps_implied"] = (
    decomp["end_close"]
    / decomp["end_pbr"]
)

decomp["log_pbr_change"] = np.log(
    decomp["end_pbr"]
    / decomp["start_pbr"]
)

decomp["log_price_change"] = np.log(
    decomp["end_close"]
    / decomp["start_close"]
)

decomp["log_bps_change"] = np.log(
    decomp["end_bps_implied"]
    / decomp["start_bps_implied"]
)

decomp["bps_contribution"] = (
    -decomp["log_bps_change"]
)

decomp["identity_error"] = (
    decomp["log_pbr_change"]
    - decomp["log_price_change"]
    + decomp["log_bps_change"]
)

print(
    "분해 항등식 최대 계산 오차:",
    decomp["identity_error"].abs().max()
)

decomp["return_method_gap"] = (
    decomp["endpoint_return"]
    - decomp["cumulative_return"]
).abs()

# 직접 주가 수익률과 복리 수익률이
# 비교적 유사한 종목의 보조 표본
stable = decomp[
    (decomp["return_method_gap"] <= 10)
    & (decomp["n_days"] >= 60)
].copy()


def decomposition_summary(df, label):

    s = (
        df.groupby("pbr_status")
        .agg(
            n_stocks=("code", "nunique"),
            mean_log_pbr_change=(
                "log_pbr_change", "mean"
            ),
            mean_price_contribution=(
                "log_price_change", "mean"
            ),
            mean_bps_contribution=(
                "bps_contribution", "mean"
            )
        )
        .reset_index()
    )

    s["sample"] = label

    return s


decomp_summary = pd.concat([
    decomposition_summary(
        decomp, "전체 분해 가능 종목"
    ),
    decomposition_summary(
        stable, "수익률 방식 차이 10%p 이하"
    )
], ignore_index=True)

print(
    decomp_summary.round(4).to_string(index=False)
)

save_csv(
    decomp_summary,
    "step3_pbr_decomposition_summary.csv"
)

save_csv(
    decomp,
    "step3_pbr_decomposition_stocks.csv"
)

resolved_stable = stable[
    stable["resolved"]
].copy()

resolved_stable["change_type"] = np.select(
    [
        (resolved_stable["log_price_change"] > 0)
        & (resolved_stable["bps_contribution"] > 0),

        (resolved_stable["log_price_change"] > 0)
        & (resolved_stable["bps_contribution"] <= 0),

        (resolved_stable["log_price_change"] <= 0)
        & (resolved_stable["bps_contribution"] > 0)
    ],
    [
        "주가 상승 및 BPS 감소",
        "주가 상승",
        "BPS 감소"
    ],
    default="기타"
)

change_types = (
    resolved_stable["change_type"]
    .value_counts()
    .rename_axis("change_type")
    .reset_index(name="n_stocks")
)

change_types["share_pct"] = (
    change_types["n_stocks"]
    / len(resolved_stable) * 100
)

print("\n해소 종목의 PBR 상승 요인 분류:")
print("보조 표본 종목 수:", len(resolved_stable))

print(
    change_types.round(4).to_string(index=False)
)

save_csv(
    change_types,
    "step3_resolution_change_types.csv"
)


print("\n===== 8. 전체 PBR 상태 전환 =====")

transition = classify_pbr(base)

transition["start_status"] = np.where(
    transition["is_low_pbr"],
    "PBR 1 미만",
    "PBR 1 이상"
)

transition["end_status"] = (
    transition["pbr_status"].replace({
        "저PBR 해소": "PBR 1 이상",
        "저PBR 유지": "PBR 1 미만"
    })
)

transition_order = [
    "PBR 1 미만",
    "PBR 1 이상",
    "종료일 PBR 비유효",
    "종료일 미관측"
]

transition_count = pd.crosstab(
    transition["start_status"],
    transition["end_status"]
).reindex(
    index=["PBR 1 미만", "PBR 1 이상"],
    columns=transition_order,
    fill_value=0
)

transition_pct = (
    transition_count.div(
        transition_count.sum(axis=1),
        axis=0
    ) * 100
)

print("\n전환 종목 수:")
print(transition_count.to_string())

print("\n전환 비율(%):")
print(transition_pct.round(4).to_string())

save_csv(
    transition_count.reset_index(),
    "step3_transition_counts.csv"
)

save_csv(
    transition_pct.reset_index(),
    "step3_transition_pct.csv"
)


print("\n===== 9. 민감도 분석 =====")

settings = [
    (
        "기본: PBR 1 미만",
        low,
        1.0
    ),
    (
        "초기 PBR 0.7 미만",
        low[low["start_pbr"] < 0.7],
        1.0
    ),
    (
        "초기·종료 기준 0.7",
        low[low["start_pbr"] < 0.7],
        0.7
    ),
    (
        "금융업종 제외",
        low[~low["is_financial"]],
        1.0
    ),
    (
        "우선주 후보 제외",
        low[~low["is_preferred_candidate"]],
        1.0
    ),
    (
        "종료 PBR 1.05 이상",
        low,
        1.05
    ),
    (
        "종료 PBR 1.1 이상",
        low,
        1.1
    )
]

sensitivity_rows = []

for label, sample, threshold in settings:

    d = classify_pbr(sample, threshold)

    valid = d[
        d["pbr_status"].isin([
            "저PBR 해소", "저PBR 유지"
        ])
    ].copy()

    valid["resolved"] = (
        valid["pbr_status"] == "저PBR 해소"
    )

    c = resolution_gap(valid)

    c["definition"] = label
    c["n_initial"] = len(sample)
    c["n_valid"] = len(valid)
    c["n_resolved"] = int(valid["resolved"].sum())

    c["resolution_pct"] = (
        valid["resolved"].mean() * 100
    )

    sensitivity_rows.append(c)

sensitivity = pd.DataFrame(sensitivity_rows)

print(
    sensitivity[[
        "definition",
        "n_initial",
        "n_valid",
        "n_resolved",
        "resolution_pct",
        "positive_resolution_pct",
        "negative_resolution_pct",
        "resolution_gap"
    ]].round(4).to_string(index=False)
)

save_csv(
    sensitivity,
    "step3_sensitivity.csv"
)

# 종목별 최종 상태 저장
low = low.merge(
    observed[[
        "code",
        "pbr_change",
        "pbr_change_pct"
    ]],
    on="code",
    how="left"
)

save_csv(low, "step3_stock_status_all.csv")

low.to_parquet(
    OUT / "step3_stock_status_all.parquet",
    index=False
)


# 그림 1. 최초 저PBR 종목의 종료일 상태
fig, ax = plt.subplots(figsize=(9, 6))

colors = [
    "#5684AE",
    "#91B8A5",
    "#C8B79F",
    "#B8BDC5"
]

wedges, texts, autotexts = ax.pie(
    status["n_stocks"],
    colors=colors,
    startangle=90,
    autopct=lambda p: f"{p:.1f}%" if p >= 2 else "",
    wedgeprops={
        "width": 0.42,
        "edgecolor": "white"
    }
)

ax.text(
    0, 0.06,
    f"{len(low):,}개",
    ha="center",
    fontsize=18,
    fontweight="bold"
)

ax.text(
    0, -0.12,
    "최초 저PBR 종목",
    ha="center",
    fontsize=10
)

ax.legend(
    wedges,
    [
        f"{r.pbr_status}: {r.n_stocks:,}개"
        for r in status.itertuples()
    ],
    loc="center left",
    bbox_to_anchor=(0.95, 0.5)
)

ax.set_title("최초 저PBR 종목의 종료일 상태")

fig.tight_layout()
fig.savefig(
    OUT / "step3_resolution_status.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 2. 업종별 해소율
top = (
    main_sector.sort_values(
        "resolution_pct",
        ascending=False
    )
    .head(15)
    .sort_values("resolution_pct")
)

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    top["sector"],
    top["resolution_pct"],
    color="#5684AE"
)

overall = observed["resolved"].mean() * 100

ax.axvline(
    overall,
    color="#C44E52",
    linestyle="--",
    label=f"전체 해소율: {overall:.1f}%"
)

for i, (_, row) in enumerate(top.iterrows()):
    ax.text(
        row["resolution_pct"],
        i,
        f" {row['resolution_pct']:.1f}%"
        f" ({int(row['n_resolved'])}/"
        f"{int(row['n_valid'])})",
        va="center",
        fontsize=9
    )

ax.set_xlim(0, 120)
ax.set_xlabel("저PBR 해소율 (%)")
ax.set_title("저PBR 해소율 상위 15개 업종")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_sector_resolution.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 3. ROE 집단별 해소율
groups = ["ROE 양수", "ROE 음수"]

d = (
    roe_resolution.set_index("roe_group")
    .reindex(groups)
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    groups,
    d["resolution_pct"],
    color=["#5684AE", "#91B8A5"],
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3
)

ax.set_ylim(0, 110)
ax.set_ylabel("저PBR 해소율 (%)")
ax.set_title("ROE 집단별 저PBR 해소율")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_roe_resolution.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 4. 시작 PBR 수준별 해소율
fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    pbr_level["start_pbr_group"].astype(str),
    pbr_level["resolution_pct"],
    color="#5684AE"
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3
)

ax.set_ylim(0, 110)
ax.set_xlabel("시작 PBR 구간")
ax.set_ylabel("저PBR 해소율 (%)")
ax.set_title("시작 PBR 수준별 저PBR 해소율")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_start_pbr_resolution.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 5. 해소·유지 집단의 누적수익률
groups = ["저PBR 해소", "저PBR 유지"]

values = [
    returns.loc[
        returns["pbr_status"] == g,
        "cumulative_return"
    ].dropna().values
    for g in groups
]

fig, ax = plt.subplots(figsize=(9, 6))

bp = ax.boxplot(
    values,
    tick_labels=[
        f"{g}\n(n={len(v)})"
        for g, v in zip(groups, values)
    ],
    showfliers=False,
    patch_artist=True,
    medianprops={
        "color": "#C44E52",
        "linewidth": 2
    }
)

for patch, color in zip(
    bp["boxes"], ["#5684AE", "#91B8A5"]
):
    patch.set_facecolor(color)

ax.axhline(0, color="gray", linestyle="--")
ax.set_ylabel("누적수익률 (%)")
ax.set_title("저PBR 해소·유지 집단의 수익률 분포")

ax.text(
    0.02, 0.02,
    "가독성을 위해 이상치 점만 표시하지 않음",
    transform=ax.transAxes,
    fontsize=9
)

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_group_return_boxplot.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 6. PBR 변화 요인 분해
d = decomp_summary[
    decomp_summary["sample"]
    == "수익률 방식 차이 10%p 이하"
].set_index("pbr_status").reindex(groups)

x = np.arange(len(groups))

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - 0.25,
    d["mean_price_contribution"],
    width=0.25,
    color="#5684AE",
    label="주가 변화 기여"
)

ax.bar(
    x,
    d["mean_bps_contribution"],
    width=0.25,
    color="#91B8A5",
    label="BPS 변화 기여"
)

ax.bar(
    x + 0.25,
    d["mean_log_pbr_change"],
    width=0.25,
    color="#C8B79F",
    label="전체 PBR 변화"
)

ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_ylabel("평균 로그 변화")
ax.set_title("PBR 변화 요인 분해: 보조 표본")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_pbr_decomposition.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 7. PBR 상태 전환 행렬
fig, ax = plt.subplots(figsize=(10, 4.5))

matrix = transition_pct.values

im = ax.imshow(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    range(len(transition_pct.columns))
)

ax.set_xticklabels([
    "PBR 1 미만",
    "PBR 1 이상",
    "PBR 비유효",
    "미관측"
])

ax.set_yticks(
    range(len(transition_pct.index))
)

ax.set_yticklabels(transition_pct.index)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        v = matrix[i, j]
        n = transition_count.iloc[i, j]

        ax.text(
            j, i,
            f"{v:.1f}%\n({n:,}개)",
            ha="center",
            va="center",
            color="white" if v > 55 else "black"
        )

ax.set_xlabel("종료일 PBR 상태")
ax.set_ylabel("시작일 PBR 상태")
ax.set_title("시작일과 종료일의 PBR 상태 전환")

fig.colorbar(
    im, ax=ax,
    label="시작 집단 내 비율 (%)"
)

fig.tight_layout()
fig.savefig(
    OUT / "step3_pbr_transition.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 8. 민감도 분석
fig, ax = plt.subplots(figsize=(11, 6))

y = np.arange(len(sensitivity))

ax.scatter(
    sensitivity["positive_resolution_pct"],
    y - 0.12,
    color="#5684AE",
    s=55,
    label="ROE 양수"
)

ax.scatter(
    sensitivity["negative_resolution_pct"],
    y + 0.12,
    color="#C44E52",
    s=55,
    label="ROE 음수"
)

ax.set_yticks(y)
ax.set_yticklabels(sensitivity["definition"])
ax.invert_yaxis()

ax.set_xlim(0, 100)
ax.set_xlabel("저PBR 해소율 (%)")
ax.set_title("저PBR 해소율의 민감도 분석")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step3_sensitivity.png",
    bbox_inches="tight"
)
plt.close(fig)


print("\n===== 분석 완료 =====")
print("저장 위치:", OUT)

for p in sorted(OUT.glob("step3_*")):
    print(p.name)

