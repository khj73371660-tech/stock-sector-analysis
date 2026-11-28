from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path.home()/"stock_project"/"common4_volume_analysis"
# When using this script outside the original server, change ROOT to the folder holding the tables.
if not (ROOT/"volume_before_day_validation.csv").exists():
    ROOT=Path(__file__).resolve().parent.parent/"tables"
OUT=ROOT if ROOT.name!="tables" else ROOT.parent/"figures"
OUT.mkdir(parents=True,exist_ok=True)
b=pd.read_csv(ROOT/"volume_before_day_validation.csv")
a=pd.read_csv(ROOT/"volume_sensitivity_before_after.csv")
w=pd.read_csv(ROOT/"definition_window_comparison.csv")
labels=["Before 5D", "Spike day", "After 5D", "After 10D", "After 20D"]
sub=a[a.threshold==3].sort_values("horizon")
med=[*b.original_median_pct.tolist(),*sub.original_median_pct.tolist()]
pos=[*b.original_positive_pct.tolist(),*sub.original_positive_pct.tolist()]
fig,axes=plt.subplots(1,2,figsize=(13,5.5))
x=np.arange(5)
for ax,values,title,ylabel in [(axes[0],med,"(A) Median returns","Median return (%)"),(axes[1],pos,"(B) Positive-return share","Positive-return share (%)")]:
    bars=ax.bar(x,values,color=["#477FAD" if v>=0 else "#C9756D" for v in values]);ax.set_xticks(x,labels,rotation=15);ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis="y",alpha=.2)
    for bar,v in zip(bars,values):ax.annotate(f"{v:+.2f}%" if ax is axes[0] else f"{v:.1f}%",(bar.get_x()+bar.get_width()/2,v),xytext=(0,4 if v>=0 else -13),textcoords="offset points",ha="center",fontsize=9)
axes[0].axhline(0,color="black",linewidth=.8);axes[1].axhline(50,color="black",linestyle="--",linewidth=.8);axes[1].set_ylim(0,85)
fig.suptitle("Stock returns around volume spikes (3x prior 20-day average)",fontsize=13,fontweight="bold")
fig.text(.5,.015,"Original close-price returns; event-day absolute return <=30% required for event eligibility.\n13 fixed sectors / 927 stocks / events >20 trading days apart; sample sizes differ by horizon.",ha="center",fontsize=9,color="dimgray")
fig.tight_layout(rect=[0,.09,1,.94]);fig.savefig(OUT/"05_volume_spike_before_after_final.png",dpi=220,bbox_inches="tight");plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5.5));x=np.arange(3)
for i,h in enumerate([5,10,20]):
    vals=w[w.horizon==h].set_index("window").reindex([10,20,60]).original_median_pct.to_numpy()
    bars=ax.bar(x+(i-1)*.24,vals,.24,label=f"After {h}D")
    for bar,v in zip(bars,vals):ax.annotate(f"{v:.2f}%",(bar.get_x()+bar.get_width()/2,v),xytext=(0,-13),textcoords="offset points",ha="center",fontsize=9)
ax.set_xticks(x,["Prior 10D","Prior 20D","Prior 60D"]);ax.axhline(0,color="black",linewidth=.8);ax.set_ylabel("Median return (%)");ax.set_title("Volume spike lookback sensitivity (3x threshold)");ax.legend();ax.grid(axis="y",alpha=.2)
fig.text(.5,.015,"Original close-price returns; different lookbacks have different eligible start dates.\nEvent-day absolute return <=30% required for event eligibility.",ha="center",fontsize=9,color="dimgray")
fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(OUT/"04_volume_window_sensitivity.png",dpi=220,bbox_inches="tight");plt.close(fig)
print("Saved 04 and 05 original-return figures to",OUT)
