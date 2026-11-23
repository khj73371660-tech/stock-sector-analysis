import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common3_analysis"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "name", "market",
        "close", "prev_close", "sector"
    ]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)
df["sector"] = df["sector"].fillna("").str.strip()

# 공통 비교 시작일
df = df[df["date"] >= "2024-04-15"].copy()

# 시장 필터
df = df[df["market"].isin(["코스피", "코스닥", "KOSPI", "KOSDAQ"])]

# 종목 유형 제외
exclude = (
    df["name"].str.contains(
        r"ETF|ETN|스팩|SPAC|리츠|REIT",
        case=False, na=False
    )
    | df["name"].str.endswith("우")
    | df["name"].str.contains(r"우B$|우C$", na=False)
)

df = df[~exclude].copy()

# 업종 누락 제외
df = df[df["sector"] != ""]

# 중복 제거
df = df.sort_values(["code", "date"])
df = df.drop_duplicates(["code", "date"], keep="last")

# 일별 수익률: HTML에 기록된 전일 종가 기준
df["return"] = df["close"] / df["prev_close"] - 1

df = df[
    (df["close"] > 0)
    & (df["prev_close"] > 0)
    & np.isfinite(df["return"])
].copy()

before = len(df)

# 비정상적인 극단 수익률 제외
df = df[df["return"].abs() <= 0.30].copy()

print("극단 수익률 제외:", before - len(df), "건")

# 업종별 동일가중 평균 수익률
sector = (
    df.groupby(["date", "sector"])
    .agg(
        sector_return=("return", "mean"),
        stock_count=("code", "nunique")
    )
    .reset_index()
)

# 업종 내 관측 종목 5개 이상
sector = sector[sector["stock_count"] >= 5].copy()

sector.to_parquet(OUT / "sector_daily_returns.parquet", index=False)

print("\n===== 업종별 수익률 데이터 생성 완료 =====")
print("전체 행 수:", len(sector))
print("거래일 수:", sector["date"].nunique())
print("업종 수:", sector["sector"].nunique())
print("날짜 범위:", sector["date"].min(), "~", sector["date"].max())

print("\n===== 업종별 관측 거래일 수 =====")
coverage = (
    sector.groupby("sector")["date"]
    .nunique()
    .sort_values(ascending=False)
)

print(coverage.describe())
print("\n관측일 400일 이상 업종:", (coverage >= 400).sum())
print("관측일 500일 이상 업종:", (coverage >= 500).sum())

print("\n===== 데이터 예시 =====")
print(sector.head(10).to_string(index=False))
