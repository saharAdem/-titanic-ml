"""
Generate two additional EDA bar charts for the Titanic dataset:
  1. Survival rate by sex
  2. Survival rate by passenger class (pclass)

Style: matches the existing pair plot and baseline-metrics chart — whitegrid
seaborn theme, dpi=120, bbox_inches='tight'. Bars are coloured green if the
group's survival rate is above the population baseline (38.4 %) and red if
below; a black dashed line marks the baseline; each bar is annotated with
its survival percentage on top and its sample size inside.

Run from the project root:
    code\\.venv\\Scripts\\python.exe code\\extra_eda_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns            # noqa: E402

sns.set_theme(style="whitegrid")

# Resolve output directory (matches existing report/figures/ convention)
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd() / "code" if (Path.cwd() / "code").exists() else Path.cwd()
FIG_DIR = HERE.parent / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GREEN = "#2E7D32"
RED   = "#C62828"

# ---- Load data and compute population baseline -----------------------------
df = sns.load_dataset("titanic")
baseline_pct = df["survived"].mean() * 100  # 38.38


def survival_bar(group_col: str, x_labels: list[str], xlabel: str,
                 title: str, filename: str):
    """Plot survival rate per group as a bar chart and save it."""
    grouped = df.groupby(group_col)["survived"].agg(["mean", "count"]).sort_index()
    rates   = grouped["mean"] * 100
    counts  = grouped["count"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors  = [GREEN if r >= baseline_pct else RED for r in rates]
    bars    = ax.bar(x_labels, rates, color=colors, edgecolor="black", width=0.6)

    # Baseline reference line
    ax.axhline(baseline_pct, color="black", linestyle="--", linewidth=0.9,
               label=f"population baseline ({baseline_pct:.1f}%)")

    # Annotations
    for bar, rate, count in zip(bars, rates, counts):
        x = bar.get_x() + bar.get_width() / 2
        ax.text(x, rate + 1.8, f"{rate:.1f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
        ax.text(x, 3.0, f"n = {count}", ha="center", va="bottom",
                fontsize=9, color="white", fontweight="bold")

    ax.set_ylim(0, 100)
    ax.set_ylabel("Survival rate (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()

    out = FIG_DIR / filename
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    return rates, counts


# ---- Figure: survival by sex ----------------------------------------------
rates_sex, counts_sex = survival_bar(
    group_col="sex",
    x_labels=["female", "male"],
    xlabel="Sex",
    title="Titanic survival rate by sex",
    filename="survival_by_sex.png",
)

# ---- Figure: survival by passenger class ----------------------------------
rates_cls, counts_cls = survival_bar(
    group_col="pclass",
    x_labels=["1st class", "2nd class", "3rd class"],
    xlabel="Passenger class",
    title="Titanic survival rate by passenger class",
    filename="survival_by_pclass.png",
)

# ---- Console summary -------------------------------------------------------
print()
print("Survival by sex:")
for lbl, r, c in zip(["female", "male"], rates_sex, counts_sex):
    print(f"  {lbl:7s}  {r:5.1f}%   (n = {c})")
print("Survival by passenger class:")
for lbl, r, c in zip(["1st", "2nd", "3rd"], rates_cls, counts_cls):
    print(f"  {lbl:7s}  {r:5.1f}%   (n = {c})")
print(f"Population baseline: {baseline_pct:.2f}%")
