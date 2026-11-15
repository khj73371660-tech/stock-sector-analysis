from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path.home() / "stock_project"
SRC = BASE / "corrected" / "price_trading_days.parquet"
EXT = BASE / "sector_analysis_prevclose" / "extreme_returns.csv"
OUT = BASE / "sector_analysis_prevclose"

df = pd.read_parquet(SRC)
ext = pd.read_csv(EXT)

df["date"] = pd.to_datetime(df["date"])
ext["date"] = pd.to_datetime(ext["date"])

for c in ["close", "prev_close", "volume"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

groups = {
    code: g.sort_values("date").reset_index(drop=True)
    for code, g in df.groupby("code")
}

results = []

for _, e in ext.iterrows():
    code = str(e["code"]).zfill(6)
    g = groups.get(code)

    if g is None:
        continue

    hits = g.index[g["date"] == e["date"]].tolist()
    if not hits:
        continue

    i = hits[0]
    r = g.iloc[i]

    before = g.iloc[max(0, i-5):i]
    after = g.iloc[i+1:i+6]

    old_close = before.iloc[-1]["close"] if len(before) else np.nan
    ref_change = (
        r["prev_close"] / old_close - 1
        if pd.notna(old_close) and old_close > 0
        and pd.notna(r["prev_close"]) and r["prev_close"] > 0
        else np.nan
    )

    no_trade_before = int((before["volume"].fillna(0) <= 0).sum())
    flat_before = int(
        (before["close"].pct_change().abs().fillna(0) < 0.001).sum()
    )

    after_flat = int(
        ((after["close"] / r["close"] - 1).abs() < 0.001).sum()
    ) if pd.notna(r["close"]) and r["close"] > 0 else 0

    if pd.notna(ref_change) and abs(ref_change) > 0.05:
        category = "기준가격과직전종가차이_확인"
    elif no_trade_before >= 2:
        category = "직전무거래일다수_확인"
    else:
        category = "큰가격변동_추가확인"

    results.append({
        "date": r["date"],
        "code": code,
        "name": r["name"],
        "sector": r["sector"],
        "prev_close": r["prev_close"],
        "close": r["close"],
        "volume": r["volume"],
        "daily_return_pct": (r["close"] / r["prev_close"] - 1) * 100
            if pd.notna(r["prev_close"]) and r["prev_close"] > 0 else np.nan,
        "previous_observed_close": old_close,
        "prev_close_vs_old_close_pct": ref_change * 100
            if pd.notna(ref_change) else np.nan,
        "no_trade_days_before_5": no_trade_before,
        "flat_days_before_5": flat_before,
        "after_flat_days_5": after_flat,
        "category": category
    })

audit = pd.DataFrame(results)
audit["abs_return"] = audit["daily_return_pct"].abs()
audit = audit.sort_values("abs_return", ascending=False)
audit.to_csv(OUT / "extreme_931_audit.csv", index=False, encoding="utf-8-sig")

print("===== 극단 수익률 점검 결과 =====")
print("점검 대상:", len(ext), "건")
print("점검 완료:", len(audit), "건")

print("\n===== 점검 유형별 건수 =====")
print(audit["category"].value_counts().to_string())

print("\n===== 직전 기준가격 차이가 5% 초과한 사례 =====")
print("건수:", (audit["prev_close_vs_old_close_pct"].abs() > 5).sum())

print("\n===== 수익률 절댓값 상위 30건 =====")
cols = [
    "date", "code", "name", "sector",
    "prev_close", "close", "daily_return_pct",
    "prev_close_vs_old_close_pct",
    "no_trade_days_before_5", "volume", "category"
]
print(audit[cols].head(30).to_string(index=False))

print("\n전체 결과 파일:", OUT / "extreme_931_audit.csv")
