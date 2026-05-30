"""
Step 1 — Load and Explore the Titanic Dataset (EDA)

Run cell-by-cell in VS Code: click the "Run Cell" link above each `# %%` marker.
Requires: pandas, numpy, seaborn, matplotlib  (pip install pandas numpy seaborn matplotlib)
"""

# %% [Imports]
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


# %% [1.1] Load the dataset (code snippet from the assignment)
df = sns.load_dataset("titanic")
print("Shape:", df.shape)
df.head()


# %% [1.2] Dataset structure and feature types
df.info()


# %% [1.2b] Quick sample of rows
df.sample(10, random_state=0)


# %% [1.3] Missing values — count and percentage per column
missing = pd.DataFrame({
    "n_missing":   df.isnull().sum(),
    "pct_missing": (df.isnull().mean() * 100).round(2),
})
missing = missing[missing["n_missing"] > 0].sort_values("pct_missing", ascending=False)
print(missing)


# %% [1.3b] Missing-value heatmap (visual)
plt.figure(figsize=(9, 4))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing-value map (yellow = missing)")
plt.tight_layout()
plt.show()


# %% [1.4] Basic statistics — numeric features
df.describe()


# %% [1.4b] Basic statistics — non-numeric features
df.describe(include=["object", "category", "bool"])


# %% [1.4c] Skewness (Pearson's second coefficient — from the course slides)
# S = 3 * (mean - median) / std    →   S > 0 right-skewed, S < 0 left-skewed
print("Pearson median-skewness coefficient:")
for col in ["age", "fare", "sibsp", "parch"]:
    s = 3 * (df[col].mean() - df[col].median()) / df[col].std()
    print(f"  {col:6s}  skew = {s:+.2f}")


# %% [1.5] Class distribution of the target (survived)
counts = df["survived"].value_counts()
props  = df["survived"].value_counts(normalize=True).round(3)
print("Counts:\n", counts, sep="")
print("\nProportions:\n", props, sep="")

plt.figure(figsize=(5, 4))
sns.countplot(x="survived", data=df)
plt.title("Class distribution (0 = died, 1 = survived)")
plt.tight_layout()
plt.show()


# %% [1.6] Survival rate by key categorical features
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.barplot(x="sex",      y="survived", data=df, ax=axes[0]); axes[0].set_title("Survival by sex")
sns.barplot(x="pclass",   y="survived", data=df, ax=axes[1]); axes[1].set_title("Survival by class")
sns.barplot(x="embarked", y="survived", data=df, ax=axes[2]); axes[2].set_title("Survival by port")
plt.tight_layout()
plt.show()


# %% [1.6b] Numeric feature distributions split by target
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="age",  hue="survived", bins=30, kde=True, ax=axes[0])
axes[0].set_title("Age distribution by survival")
sns.histplot(data=df, x="fare", hue="survived", bins=30, kde=True, ax=axes[1])
axes[1].set_title("Fare distribution by survival")
plt.tight_layout()
plt.show()


# %% [1.6c] Correlation heatmap of numeric features (preview for Step 3)
plt.figure(figsize=(7, 5))
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f",
            cmap="coolwarm", center=0)
plt.title("Correlation between numeric features")
plt.tight_layout()
plt.show()


# %% [1.6d] Pair plot of numeric features (visual check for nonlinear dependencies)
from pathlib import Path

try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:  # interactive cell mode
    project_root = Path.cwd() if Path("report").exists() else Path.cwd().parent
fig_dir = project_root / "report" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

pair_features = ["age", "fare", "sibsp", "parch"]
g = sns.pairplot(
    df[pair_features + ["survived"]].dropna(),
    hue="survived",
    diag_kind="hist",
    plot_kws={"alpha": 0.4, "s": 18},
    height=2.0,
)
g.fig.suptitle("Pair plot of numeric features by survival", y=1.02)
g.fig.savefig(fig_dir / "pairplot_numeric.png", dpi=120, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_dir / 'pairplot_numeric.png'}")


# %% [1.7] Notes / takeaways from Step 1 (these decisions feed Step 2)
takeaways = """
TAKEAWAYS — feed these into Step 2 (preprocessing):
  1. Drop columns:
       - 'alive'        : leakage (string version of the target)
       - 'deck'         : ~77% missing
       - 'embark_town', 'class', 'who', 'adult_male', 'alone' : duplicates / derived
  2. Impute:
       - 'age'      -> median (skewed distribution)
       - 'embarked' -> mode (categorical, ~0.2% missing)
  3. Target imbalance ~62/38 -> use F1 (not accuracy) when scoring GridSearch.
  4. 'fare' is heavily right-skewed with outliers -> standardize for SVM.
  5. Strongest visual predictors: sex, pclass, fare, age.
"""
print(takeaways)
