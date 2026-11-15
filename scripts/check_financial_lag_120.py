from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_lag_sensitivity"
OUT.mkdir(exist_ok=True)

SECTOR_FILE = (
    ROOT / "operating_margin_53sectors"
    / "monthly_sector_53.csv"
)

sectors = set(
    pd.read_csv(SECTOR_FILE)["sector"].unique()
)

def analyze(name, path, financial_col, outcome_col):
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    df = pd.read_csv(path, dtype={"code": str})

    df = df[df["sector"].isin(sectors)].copy()

    df["month"] = df["month"].astype(str)

    # 실제 분석 기준일 사용
    if "anchor_date" in df.columns:
        df["anchor"] = pd.to_datetime(
            df["anchor_date"]
        )
    else:
        # 부채비율 패널에는 기준일이 없으므로
        # 기존 주가 자료에서 월별 첫 거래일을 가져옴
        price = pd.read_parquet(
            ROOT / "corrected/price_trading_days.parquet",
            columns=["date"]
        )

        price["date"] = pd.to_datetime(price["date"])
        price["month"] = (
            price["date"].dt.to_period("M").astype(str)
        )

        anchors = (
            price.groupby("month")["date"]
            .min()
            .rename("anchor")
            .reset_index()
        )

        df = df.merge(anchors, on="month", how="left")

    # 회계기간 종료일
    df["period_date"] = pd.to_datetime(
        df["period"].astype(str).str.extract(
            r"(\d{4}\.\d{2})"
        )[0],
        format="%Y.%m",
        errors="coerce"
    )

    df["period_end"] = (
        df["period_date"] + pd.offsets.MonthEnd(0)
    )

    df["lag_days"] = (
        df["anchor"] - df["period_end"]
    ).dt.days

    df[financial_col] = pd.to_numeric(
        df[financial_col], errors="coerce"
    )

    df[outcome_col] = pd.to_numeric(
        df[outcome_col], errors="coerce"
    )

    df = df[
        np.isfinite(df[financial_col])
        & np.isfinite(df[outcome_col])
        & df["lag_days"].notna()
    ].copy()

    def monthly_correlation(data, label):
        grouped = (
            data.groupby(["month", "sector"])
            .agg(
                companies=("code", "nunique"),
                financial_median=(
                    financial_col, "median"
                ),
                outcome_median=(
                    outcome_col, "median"
                )
            )
            .reset_index()
        )

        grouped = grouped[
            grouped["companies"] >= 5
        ].copy()

        grouped.to_csv(
            OUT / f"{name}_{label}_sector.csv",
            index=False,
            encoding="utf-8-sig"
        )

        rows = []

        for month, g in grouped.groupby("month"):
            if len(g) < 5:
                continue

            rows.append({
                "month": month,
                "sectors": len(g),
                "companies": int(g["companies"].sum()),
                "spearman": g["financial_median"].corr(
                    g["outcome_median"],
                    method="spearman"
                )
            })

        return pd.DataFrame(rows)

    # 기존 자료 기준으로 재계산
    original = monthly_correlation(
        df, "original"
    )

    # 120일 이상 지난 회계자료만 사용
    filtered = df[df["lag_days"] >= 120].copy()

    adjusted = monthly_correlation(
        filtered, "lag120"
    )

    comparison = original.merge(
        adjusted,
        on="month",
        how="outer",
        suffixes=("_original", "_lag120")
    ).sort_values("month")

    comparison.to_csv(
        OUT / f"{name}_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== 관측치 =====")
    print("기존 기업-월:", len(df))
    print("120일 적용 후:", len(filtered))
    print("제외된 관측치:", len(df) - len(filtered))

    print("\n===== 상관관계 비교 =====")
    print(
        comparison[
            [
                "month",
                "sectors_original",
                "sectors_lag120",
                "spearman_original",
                "spearman_lag120"
            ]
        ].round(3).to_string(index=False)
    )

    print("\n===== 요약 =====")
    for label, c in [
        ("기존", original),
        ("120일 적용", adjusted)
    ]:
        print(
            label,
            "| 분석 월:", len(c),
            "| 평균 Spearman:",
            round(c["spearman"].mean(), 3),
            "| 양의 상관 월:",
            int((c["spearman"] > 0).sum()),
            "| 음의 상관 월:",
            int((c["spearman"] < 0).sum())
        )

    return comparison


# 세부질문 2
analyze(
    "operating_margin",
    ROOT / "operating_margin_full_period"
    / "monthly_company_panel.csv",
    "margin",
    "return_pct"
)

# 세부질문 3
analyze(
    "debt_ratio",
    ROOT / "debt_volatility_full_period"
    / "monthly_company_debt_volatility.csv",
    "debt_ratio",
    "volatility"
)

print("\n===== 분석 완료 =====")
print("결과 저장:", OUT)
