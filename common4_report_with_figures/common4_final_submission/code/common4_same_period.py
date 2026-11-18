from pathlib import Path
import pandas as pd

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common4_volume_analysis"

df = pd.read_csv(
    OUT / "definition_window_events.csv",
    dtype={"code": str},
    parse_dates=["date"]
)

# 세 기준 모두 분석 가능한 기간
start = df.loc[df["window"] == 60, "date"].min()
end = df["date"].max()

print("===== 공통 비교 기간 =====")
print("시작:", start.date())
print("종료:", end.date())

df = df[
    (df["date"] >= start)
    & (df["date"] <= end)
].copy()

rows = []

for window in [10, 20, 60]:
    sub = df[df["window"] == window]

    for h in [5, 10, 20]:
        col = f"after{h}"
        original = sub[col].dropna() * 100

        clean_col = f"clean_after{h}"
        clean = sub[clean_col].dropna() * 100

        rows.append({
            "window": window,
            "horizon": h,
            "events": len(sub),
            "original_n": len(original),
            "original_mean_pct": original.mean(),
            "original_median_pct": original.median(),
            "original_positive_pct": (original > 0).mean() * 100,
            "clean_n": len(clean),
            "clean_median_pct": clean.median()
        })

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "definition_window_same_period.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 동일 기간 기준 비교 =====")
print(
    result[
        ["window", "horizon", "events",
         "original_n", "original_mean_pct",
         "original_median_pct",
         "original_positive_pct",
         "clean_median_pct"]
    ].round(3).to_string(index=False)
)

print("\n저장 완료:")
print(OUT / "definition_window_same_period.csv")
