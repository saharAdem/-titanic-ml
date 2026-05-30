"""
Export the Titanic dataset (raw, cleaned, preprocessed) to a single Excel file.

Produces `data/titanic_dataset.xlsx` with the following sheets:
  - README           short description of every sheet and column
  - raw              the 891 x 15 dataset as loaded from seaborn
  - cleaned          after dropping leakage / duplicate / mostly-missing columns
  - preprocessed     after the Step-2 pipeline (imputed, encoded, scaled)
  - feature_ranking  Pearson + information-gain ranking from Step 3
  - missing_summary  missing-value counts and percentages per column
  - dtypes           feature types of the raw dataset
  - descriptive      describe() of the cleaned numeric features

Run from the project root:
    code\\.venv\\Scripts\\python.exe code\\export_data.py
"""

from pathlib import Path

import pandas as pd
import seaborn as sns

from step2_preprocess import load_titanic_clean, build_preprocessor, TARGET
from step3_feature_selection import compute_feature_ranking
from step4_split        import get_splits


# --- Output location ---------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "titanic_dataset.xlsx"


# --- 1. Build every view of the data ----------------------------------------
raw = sns.load_dataset("titanic")
cleaned = load_titanic_clean()

X = cleaned.drop(columns=[TARGET])
y = cleaned[TARGET]

prep = build_preprocessor()
X_prep = prep.fit_transform(X)
feature_names = prep.get_feature_names_out()
preprocessed = pd.DataFrame(X_prep, columns=feature_names)
preprocessed[TARGET] = y.values

# Step-3 feature ranking — computed on TRAINING data only (Step-4 split)
# to avoid test-set leakage. See `step3_feature_selection.py` for details.
X_train, _, _, y_train, _, _ = get_splits()
prep_train = build_preprocessor()
X_train_prep = prep_train.fit_transform(X_train)
feature_ranking = compute_feature_ranking(
    X_train_prep, y_train, list(prep_train.get_feature_names_out())
).round(4)


# --- 2. Summary / metadata sheets -------------------------------------------
missing_summary = pd.DataFrame({
    "n_missing":   raw.isnull().sum(),
    "pct_missing": (raw.isnull().mean() * 100).round(2),
}).sort_values("pct_missing", ascending=False)

dtypes = pd.DataFrame({"dtype": raw.dtypes.astype(str)})

descriptive = cleaned.describe(include="all").round(3)


# --- 3. README sheet ---------------------------------------------------------
readme_rows = [
    ("Sheet",            "Description"),
    ("raw",              "Original Titanic dataset from seaborn (891 rows x 15 columns)."),
    ("cleaned",          "After dropping 7 columns: alive (leakage), deck (~77% NaN), "
                         "embark_town/class/who/adult_male/alone (duplicates/derived). "
                         "Shape: 891 x 8 (7 features + survived target)."),
    ("preprocessed",     "Output of the Step-2 pipeline: median imputation for numerics, "
                         "mode imputation + one-hot for sex/embarked, StandardScaler on "
                         "age/fare/sibsp/parch, pclass kept ordinal. 8 features + target."),
    ("feature_ranking",  "Step-3 feature ranking, computed on TRAINING data only "
                         "(70% stratified split, Step 4). Each row gives a feature's "
                         "Pearson correlation with survived, information gain with "
                         "survived, and its rank under each metric. Information gain "
                         "is computed via sklearn's mutual_info_classif (same quantity, "
                         "two names). Computed on train only to avoid test-set leakage "
                         "influencing feature selection."),
    ("missing_summary",  "Per-column missing-value count and percentage for the raw dataset."),
    ("dtypes",           "Data type of every column in the raw dataset."),
    ("descriptive",      "describe() statistics of the cleaned dataset "
                         "(numeric and categorical columns)."),
]
readme = pd.DataFrame(readme_rows[1:], columns=readme_rows[0])


# --- 4. Write everything to a single .xlsx ----------------------------------
with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as xl:
    readme.to_excel(xl,           sheet_name="README",          index=False)
    raw.to_excel(xl,              sheet_name="raw",             index=True, index_label="row")
    cleaned.to_excel(xl,          sheet_name="cleaned",         index=True, index_label="row")
    preprocessed.to_excel(xl,     sheet_name="preprocessed",    index=True, index_label="row")
    feature_ranking.to_excel(xl,  sheet_name="feature_ranking", index=False)
    missing_summary.to_excel(xl,  sheet_name="missing_summary", index=True, index_label="column")
    dtypes.to_excel(xl,           sheet_name="dtypes",          index=True, index_label="column")
    descriptive.to_excel(xl,      sheet_name="descriptive",     index=True, index_label="stat")

print(f"Saved: {OUT_FILE}")
print(f"  raw             : {raw.shape}")
print(f"  cleaned         : {cleaned.shape}")
print(f"  preprocessed    : {preprocessed.shape}  (last column is the target)")
print(f"  feature_ranking : {feature_ranking.shape}")
