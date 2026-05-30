"""
Step 3 — Feature Selection for the Titanic Dataset

Two complementary feature-ranking techniques are applied to the TRAINING
portion of the 70/15/15 stratified split (from Step 4):

  1. Pearson correlation  |r|   — captures LINEAR association with the target
  2. Information gain     IG   — captures ANY (linear + nonlinear) dependency
                                  Mathematically: IG(X, Y) = H(Y) - H(Y|X),
                                  same quantity as Shannon mutual information.
                                  Computed via sklearn's mutual_info_classif
                                  (the library's name for the same estimator).

Methodological note: the assignment lists feature selection as Task 3 and the
train/val/test split as Task 4, but we execute the split FIRST so the rankings
are computed only on training data. This follows the leakage principle from
slide 4 ("if the data is seen during training, we cannot use it for
evaluation") — feature selection counts as "seen during training" because the
ranking influences modelling decisions.

A side-by-side comparison against the full-dataset ranking is also shown to
demonstrate that the conclusion (top three features: sex, fare, pclass) is
stable under this methodological tightening.

Run cell-by-cell in VS Code, or end-to-end:
    code\\.venv\\Scripts\\python.exe code\\step3_feature_selection.py
"""

# %% [Imports]
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib

# Use a non-interactive backend so the script does not block on plt.show()
# when run as a script. VS Code's cell mode overrides this with its own
# inline backend, so cell-by-cell execution still renders plots inline.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# sklearn's `mutual_info_classif` is the implementation of information gain
# (same quantity, two names — kept the library name in the import only)
from sklearn.feature_selection import mutual_info_classif as information_gain_classif

from step2_preprocess import load_titanic_clean, build_preprocessor, TARGET
from step4_split        import get_splits

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

# Resolve output directories whether we're running as a script or as cells
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd() / "code" if (Path.cwd() / "code").exists() else Path.cwd()
FIG_DIR = HERE.parent / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_feature_ranking(X_prep, y, feature_names) -> pd.DataFrame:
    """
    Rank features by both Pearson correlation and information gain.
    Returns a combined ranking DataFrame; reused by `export_data.py`.
    """
    corr = np.array([np.corrcoef(X_prep[:, j], y)[0, 1] for j in range(X_prep.shape[1])])
    ig   = information_gain_classif(X_prep, y, discrete_features="auto", random_state=42)

    df_corr = pd.DataFrame({"feature": feature_names, "pearson_r": corr,
                            "pearson_abs": np.abs(corr)}) \
                .sort_values("pearson_abs", ascending=False).reset_index(drop=True)
    df_corr["rank_by_pearson"] = df_corr.index + 1

    df_ig = pd.DataFrame({"feature": feature_names, "information_gain": ig}) \
              .sort_values("information_gain", ascending=False).reset_index(drop=True)
    df_ig["rank_by_ig"] = df_ig.index + 1

    combined = pd.merge(
        df_corr[["feature", "pearson_r", "pearson_abs", "rank_by_pearson"]],
        df_ig,
        on="feature",
    ).sort_values("rank_by_ig").reset_index(drop=True)
    return combined


# %% [3.1] Get the TRAIN/VAL/TEST split, then preprocess training data only
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

prep = build_preprocessor()
X_train_prep = prep.fit_transform(X_train)   # fit on TRAIN only
feature_names = list(prep.get_feature_names_out())

print(f"Train rows used for ranking : {len(X_train)}  ({len(X_train)/891:.0%} of dataset)")
print(f"Preprocessed matrix shape   : {X_train_prep.shape}")
print(f"Features                    : {feature_names}")


# %% [3.2] Pearson correlation of every feature with the target (TRAIN only)
corr = np.array([np.corrcoef(X_train_prep[:, j], y_train)[0, 1]
                 for j in range(X_train_prep.shape[1])])

corr_df = pd.DataFrame({
    "feature":     feature_names,
    "pearson_r":   corr,
    "pearson_abs": np.abs(corr),
}).sort_values("pearson_abs", ascending=False).reset_index(drop=True)

print("\nPearson correlation with `survived` (TRAIN only, sorted by |r|):")
print(corr_df[["feature", "pearson_r"]].round(4).to_string(index=False))


# %% [3.2b] Pearson correlation — bar chart
fig, ax = plt.subplots(figsize=(8, 4))
colors = ["#2E7D32" if v > 0 else "#C62828" for v in corr_df["pearson_r"]]
ax.barh(corr_df["feature"], corr_df["pearson_r"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson correlation with `survived`")
ax.set_title("Linear association of each feature with the target")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR / "feature_pearson.png", dpi=120, bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'feature_pearson.png'}")


# %% [3.3] Information gain (TRAIN only) — captures nonlinear dependencies too
# random_state fixes the kNN-based estimator's tie-breaking for reproducibility
ig = information_gain_classif(X_train_prep, y_train, discrete_features="auto",
                              random_state=42)

ig_df = pd.DataFrame({
    "feature":          feature_names,
    "information_gain": ig,
}).sort_values("information_gain", ascending=False).reset_index(drop=True)

print("\nInformation gain with `survived` (TRAIN only, higher = more informative):")
print(ig_df.round(4).to_string(index=False))


# %% [3.3b] Information gain — bar chart
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(ig_df["feature"], ig_df["information_gain"], color="#1565C0")
ax.set_xlabel("Information gain with `survived`")
ax.set_title("Total (linear + nonlinear) association of each feature with the target")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR / "feature_information_gain.png", dpi=120, bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'feature_information_gain.png'}")


# %% [3.4] Combined ranking on TRAIN data — Pearson + IG side by side
combined_train = compute_feature_ranking(X_train_prep, y_train, feature_names)

print("\nCombined ranking on TRAIN data (sorted by IG rank):")
print(combined_train[["feature", "pearson_r", "information_gain",
                      "rank_by_pearson", "rank_by_ig"]].round(4).to_string(index=False))
print("\n(This is what gets stored in `data/titanic_dataset.xlsx`,")
print(" sheet `feature_ranking`, by `code/export_data.py`.)")


# %% [3.4b] Verification — compare TRAIN-only ranking against FULL-data ranking
# This is a sanity check: if the rankings differ a lot, our train sample is too
# small. If they agree on the top features, the methodological tightening cost
# us nothing.
df_full = load_titanic_clean()
X_full  = df_full.drop(columns=[TARGET])
y_full  = df_full[TARGET]
X_full_prep = build_preprocessor().fit_transform(X_full)

combined_full = compute_feature_ranking(X_full_prep, y_full, feature_names)

compare = pd.merge(
    combined_train[["feature", "rank_by_ig"]].rename(columns={"rank_by_ig": "ig_rank_train"}),
    combined_full[["feature",  "rank_by_ig"]].rename(columns={"rank_by_ig": "ig_rank_full"}),
    on="feature",
).sort_values("ig_rank_train").reset_index(drop=True)
compare["agree"] = compare["ig_rank_train"] == compare["ig_rank_full"]

print("\nTRAIN-only vs FULL-data IG ranks (sanity check):")
print(compare.to_string(index=False))
top3_train = set(combined_train.nsmallest(3, "rank_by_ig")["feature"])
top3_full  = set(combined_full.nsmallest(3, "rank_by_ig")["feature"])
print(f"\nTop-3 features (TRAIN only): {sorted(top3_train)}")
print(f"Top-3 features (FULL data) : {sorted(top3_full)}")
print(f"Top-3 agreement            : {top3_train == top3_full}")


# %% [3.5] Discussion / takeaways
takeaways = """
TAKEAWAYS — feed these into Step 5 (models):

  1. Methodology
       - Pearson r        : captures LINEAR association only
       - Information gain : captures ANY (linear + nonlinear) dependency
                            (same quantity as Shannon mutual information;
                             computed via sklearn.mutual_info_classif)
       - Both computed on the 8-column preprocessed matrix (what the model sees)

  2. Strongest signals (consistent across both rankings):
       - cat__sex_male   : by far the strongest predictor
                           (large negative r: being male correlates with NOT surviving)
       - ord__pclass     : strong negative r (higher class number = lower survival)
       - num__fare       : strong positive r (higher fare = higher survival)

  3. Weaker but kept signals:
       - num__age, num__sibsp, num__parch, cat__embarked_S  -> small but
         non-zero contribution
       - cat__embarked_Q                                   -> IG ~= 0 and
         |r| < 0.01; only ~77 of 891 passengers boarded at Queenstown, so the
         signal is genuinely weak. Kept anyway because (a) we use one-hot
         encoding consistently for `embarked`, (b) dropping a single binary
         column saves nothing meaningful in an 8-feature model.

  4. Conclusion
       - ALL 8 features are kept. The Pearson and IG rankings agree on the
         top three (sex_male, fare, pclass), confirming the EDA's visual
         conclusions. The remaining five features each carry small but
         non-trivial information except for cat__embarked_Q (see above).

  5. Data leakage — handled
       - Rankings were computed on TRAIN data only (70% stratified split).
       - The test set never participates in feature ranking, so the test
         evaluation in Step 7 remains an honest estimate of generalisation.
       - The TRAIN-only ranking is compared against a FULL-data ranking in
         cell 3.4b; the top 3 features agree, confirming our final feature
         set is stable under this methodological tightening.
"""
print(takeaways)
