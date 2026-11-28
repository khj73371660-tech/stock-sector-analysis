from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path.home() / "stock_project/financial_question1"
df = pd.read_csv(OUT / "step2_within_sector.csv")
df = df.sort_values("return_gap").reset_index(drop=True)

# 한글을 지원하는 글꼴을 실제 글리프 기준으로 탐색
korean_font = None
for path in font_manager.findSystemFonts():
    try:
        from matplotlib.ft2font import FT2Font
        font = FT2Font(path)
        if all(ord(c) in font.get_charmap() for c in "가나다라마바사"):
            korean_font = path
            break
    except Exception:
        pass

if korean_font:
    font_manager.fontManager.addfont(korean_font)
    plt.rcParams["font.family"] = (
        font_manager.FontProperties(fname=korean_font).get_name()
    )
    labels = df["sector"].tolist()
    print("한글 글꼴 사용:", korean_font)
else:
    df["sector_code"] = [
        f"S{i:02d}" for i in range(1, len(df) + 1)
    ]
    df[["sector_code", "sector"]].to_csv(
        OUT / "step2_sector_code_mapping.csv",
        index=False,
        encoding="utf-8-sig"
    )
    labels = df["sector_code"].tolist()
    print("한글 글꼴 없음: 영문 코드와 대응표 사용")

fig, ax = plt.subplots(figsize=(12, 13))
colors = [
    "#2878B5" if v >= 0 else "#D17A43"
    for v in df["return_gap"]
]

ax.barh(labels, df["return_gap"], color=colors)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel(
    "High-margin minus low-margin return (percentage points)"
)
ax.set_title(
    "Within-sector operating margin and subsequent return"
)
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    OUT / "step2_within_sector_gap.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

print("그래프 수정 완료:", OUT / "step2_within_sector_gap.png")
