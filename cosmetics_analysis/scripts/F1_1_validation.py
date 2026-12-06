
import pandas as pd
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"

# 1. 기존 분석 결과 불러오기
df = pd.read_csv(
    OUT / "results/F1_1_stock_margin_return.csv",
    dtype={"code": str}
)

df["code"] = df["code"].str.zfill(6)
df["period"] = pd.to_datetime(df["period"])
df["last_valid_date"] = pd.to_datetime(df["last_valid_date"])

# 2. 우선주 제외
preferred = ["002795", "00279K", "051905", "090435"]

df = df[~df["code"].isin(preferred)].copy()

X = "operating_margin"
Y = "cumulative_return_pct"

END = pd.Timestamp("2026-09-02")

# 3. 영업이익률 중앙값 및 집단 재설정
median_margin = df[X].median()

df["margin_group"] = "저영업이익률"

df.loc[
    df[X] >= median_margin,
    "margin_group"
] = "고영업이익률"

print("===== 최종 분석 표본 =====")
print("종목 수:", len(df))
print("영업이익률 중앙값:", round(median_margin, 4))

print("\n===== 재무제표 기준 연도 =====")
print(df["period"].dt.year.value_counts().sort_index())

# 4. 전체 표본 상관관계
print("\n===== 전체 표본 상관관계 =====")
print("Pearson:", round(df[X].corr(df[Y]), 4))
print("Spearman:", round(df[X].corr(df[Y], method="spearman"), 4))

# 5. 영업이익률 집단별 수익률 비교
group = df.groupby("margin_group").agg(
    stocks=("code", "count"),
    mean_margin=(X, "mean"),
    median_margin=(X, "median"),
    mean_return=(Y, "mean"),
    median_return=(Y, "median"),
    std_return=(Y, "std"),
    positive_rate=(Y, lambda x: (x > 0).mean() * 100)
)

print("\n===== 영업이익률 집단별 비교 =====")
print(group.round(4).to_string())

# 6. 민감도 분석
samples = {
    "전체 표본": df,

    "에이피알 제외":
        df[df["code"] != "278470"],

    "올리패스 제외":
        df[df["code"] != "244460"],

    "에이피알·올리패스 제외":
        df[~df["code"].isin(["278470", "244460"])],

    "2023년 재무제표만":
        df[df["period"].dt.year == 2023],

    "유효 거래일 400일 이상":
        df[df["valid_days"] >= 400],

    "종료일까지 유효 수익률 관측":
        df[df["last_valid_date"] == END],

    "2023년 재무·종료일까지 관측":
        df[
            (df["period"].dt.year == 2023) &
            (df["last_valid_date"] == END)
        ],

    "동일 연도·종료일·극단값 제외":
        df[
            (df["period"].dt.year == 2023) &
            (df["last_valid_date"] == END) &
            (~df["code"].isin(["278470", "244460"]))
        ]
}

records = []

for label, sample in samples.items():

    cutoff = sample[X].median()

    high = sample[sample[X] >= cutoff]
    low = sample[sample[X] < cutoff]

    records.append({
        "sample": label,
        "stocks": len(sample),
        "pearson": sample[X].corr(sample[Y]),
        "spearman": sample[X].corr(
            sample[Y], method="spearman"
        ),
        "high_mean_return": high[Y].mean(),
        "low_mean_return": low[Y].mean(),
        "mean_gap": high[Y].mean() - low[Y].mean(),
        "high_median_return": high[Y].median(),
        "low_median_return": low[Y].median(),
        "median_gap": high[Y].median() - low[Y].median()
    })

sensitivity = pd.DataFrame(records)

print("\n===== 민감도 분석 =====")
print(sensitivity.round(4).to_string(index=False))

# 7. 주요 종목 확인
print("\n===== 영업이익률 상위 5개 =====")
print(
    df.nlargest(5, X)[["code", "name", X, Y]]
    .round(4).to_string(index=False)
)

print("\n===== 누적수익률 상위 5개 =====")
print(
    df.nlargest(5, Y)[["code", "name", X, Y]]
    .round(4).to_string(index=False)
)

print("\n===== 누적수익률 하위 5개 =====")
print(
    df.nsmallest(5, Y)[["code", "name", X, Y]]
    .round(4).to_string(index=False)
)

# 8. 분석 결과 저장
df.to_csv(
    OUT / "results/F1_1_final_stock_results.csv",
    index=False,
    encoding="utf-8-sig"
)

group.to_csv(
    OUT / "results/F1_1_final_group_comparison.csv",
    encoding="utf-8-sig"
)

sensitivity.to_csv(
    OUT / "results/F1_1_sensitivity.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== F1-1 최종 통계 분석 저장 완료 =====")
