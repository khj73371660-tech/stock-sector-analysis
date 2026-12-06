
import pandas as pd
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"

# 1. 직접 크롤링 자료 불러오기
path = OUT / "data/화장품_상세업종분석보고서_2026-10-14.csv"

try:
    own = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
except UnicodeDecodeError:
    own = pd.read_csv(path, dtype=str, encoding="cp949")

own.columns = own.columns.str.strip()

own = own[["3. 종목코드", "2. 종목명"]].rename(
    columns={
        "3. 종목코드": "code",
        "2. 종목명": "name"
    }
)

own = own.dropna(subset=["code"])

own["code"] = own["code"].str.strip().str.upper().str.zfill(6)
own["name"] = own["name"].str.strip()

own = own.drop_duplicates("code")

# 2. 교수님 자료 불러오기
price = pd.read_parquet(
    OUT / "data/cosmetics_price.parquet"
)

price["code"] = price["code"].astype(str).str.strip().str.upper().str.zfill(6)
price["date"] = pd.to_datetime(price["date"])

# 3. F1-1 분석 표본 불러오기
f1 = pd.read_csv(
    OUT / "results/F1_1_stock_margin_return.csv",
    dtype={"code": str}
)

f1["code"] = f1["code"].str.zfill(6)

# 우선주 4개 제외
preferred_codes = [
    "002795", "00279K", "051905", "090435"
]

f1 = f1[~f1["code"].isin(preferred_codes)].copy()

# 4. 비교 대상 설정
samples = {
    "교수님 자료 전체 기간": price,

    "교수님 자료 기준일 2024-04-16":
        price[price["date"] == "2024-04-16"],

    "교수님 자료 종료일 2026-09-02":
        price[price["date"] == "2026-09-02"],

    "F1-1 최종 보정 표본":
        f1
}

own_codes = set(own["code"])

print("===== 직접 크롤링 자료 =====")
print("수집일: 2026-10-14")
print("고유 종목 수:", len(own_codes))

all_comparisons = []
summary = []

# 5. 종목코드 기준 대조
for label, sample in samples.items():

    if "date" in sample.columns:
        sample = sample.sort_values("date")

    archive = (
        sample.drop_duplicates("code", keep="last")
        [["code", "name"]]
    )

    archive_codes = set(archive["code"])

    common = archive_codes & own_codes
    archive_only = archive_codes - own_codes
    own_only = own_codes - archive_codes

    print(f"\n===== {label} =====")
    print("비교 대상 종목 수:", len(archive_codes))
    print("공통 종목 수:", len(common))
    print("비교 대상에만 존재:", len(archive_only))
    print("직접 크롤링에만 존재:", len(own_only))

    print("\n[비교 대상에만 있는 종목]")
    print(
        archive[archive["code"].isin(archive_only)]
        .sort_values("code")
        .to_string(index=False)
    )

    print("\n[직접 크롤링에만 있는 종목]")
    print(
        own[own["code"].isin(own_only)]
        .sort_values("code")
        .to_string(index=False)
    )

    comparison = archive.merge(
        own,
        on="code",
        how="outer",
        suffixes=("_archive", "_own"),
        indicator=True
    )

    comparison["comparison_period"] = label

    changed = comparison[
        (comparison["_merge"] == "both") &
        (comparison["name_archive"] != comparison["name_own"])
    ]

    print("\n[종목코드는 같지만 이름이 다른 종목]")
    print(
        changed[["code", "name_archive", "name_own"]]
        .to_string(index=False)
    )

    all_comparisons.append(comparison)

    summary.append({
        "comparison_period": label,
        "archive_stocks": len(archive_codes),
        "own_stocks": len(own_codes),
        "common_stocks": len(common),
        "archive_only": len(archive_only),
        "own_only": len(own_only)
    })

# 6. 대조 결과 저장
pd.concat(
    all_comparisons,
    ignore_index=True
).to_csv(
    OUT / "results/stock_universe_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "results/stock_universe_comparison_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 전체 비교 요약 =====")
print(summary_df.to_string(index=False))

print("\n===== 종목 대조 결과 저장 완료 =====")
