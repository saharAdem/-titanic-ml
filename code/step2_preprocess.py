"""
Step 2 — Data Preprocessing for the Titanic Dataset

Builds a reusable preprocessing pipeline that Steps 3–7 will import:
  - drop leakage / duplicate / mostly-missing columns
  - impute missing values  (median for numeric, mode for categorical)
  - encode categorical features  (one-hot, drop='first')
  - standardize numeric features  (needed for SVM)

The pipeline is wrapped in a sklearn ColumnTransformer so it can be plugged
into model pipelines later and fit ONLY on the training fold (no leakage).

Run cell-by-cell in VS Code: click the "Run Cell" link above each `# %%` marker.
Requires: pandas, numpy, seaborn, scikit-learn>=1.2
"""

# %% [Imports]
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# %% [2.1] Load Titanic and drop columns flagged in Step 1
def load_titanic_clean() -> pd.DataFrame:
    """Load Titanic and drop the columns identified in Step 1's EDA."""
    df = sns.load_dataset("titanic")

    # 'alive'                                  -> string version of the target (leakage)
    # 'deck'                                   -> ~77% missing
    # 'embark_town','class','who','adult_male','alone' -> duplicates / derived
    drop_cols = ["alive", "deck", "embark_town", "class", "who", "adult_male", "alone"]
    return df.drop(columns=drop_cols)


df = load_titanic_clean()
print("Shape after dropping leakage / duplicate columns:", df.shape)
df.head()


# %% [2.2] Separate features and target, declare column roles
TARGET = "survived"

X = df.drop(columns=[TARGET])
y = df[TARGET]

NUMERIC = ["age", "fare", "sibsp", "parch"]  # standardize for SVM
CATEG   = ["sex", "embarked"]                # one-hot encode
PASS    = ["pclass"]                         # already ordinal 1/2/3 -> keep as-is

print(f"Numeric  : {NUMERIC}")
print(f"Categ.   : {CATEG}")
print(f"Pass-thr : {PASS}")
print(f"Target   : {TARGET}  (n={len(y)})")


# %% [2.3] Build the preprocessor (the function Steps 3-7 will import)
def build_preprocessor() -> ColumnTransformer:
    """Return an UNFITTED preprocessing ColumnTransformer."""

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
    ])

    categ_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe",    OneHotEncoder(drop="first",
                                 handle_unknown="ignore",
                                 sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC),
            ("cat", categ_pipe,   CATEG),
            # 'ord' names the passthrough transformer that handles `pclass`
            # so the output column is `ord__pclass` — self-documenting that
            # pclass is kept as an ordinal feature (1 > 2 > 3).
            ("ord", "passthrough", PASS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


preprocessor = build_preprocessor()
print(preprocessor)


# %% [2.4] Demo fit_transform on the full dataset (Step 4 will fit on train only)
X_demo = preprocessor.fit_transform(X)
feature_names = preprocessor.get_feature_names_out()

print("Transformed shape :", X_demo.shape)
print("Output features   :", list(feature_names))

pd.DataFrame(X_demo, columns=feature_names).head()


# %% [2.5] Sanity check: no missing values remain
n_missing = int(pd.isna(X_demo).sum())
print(f"Missing values after preprocessing: {n_missing}")
assert n_missing == 0, "Preprocessing should leave zero NaNs"


# %% [2.6] Sanity check: numeric features are standardized
demo_df = pd.DataFrame(X_demo, columns=feature_names)
print("Standardized numeric features (should have mean~0, std~1):")
print(demo_df.filter(like="num__").describe().round(3).T[["mean", "std", "min", "max"]])


# %% [2.7] Side-by-side: a few rows before vs after preprocessing
sample_idx = [0, 1, 5, 10, 100]
print("BEFORE preprocessing:")
print(X.iloc[sample_idx][NUMERIC + CATEG + PASS])
print("\nAFTER preprocessing:")
print(demo_df.iloc[sample_idx].round(3))


# %% [2.8] Notes / takeaways from Step 2
takeaways = """
TAKEAWAYS — feed these into Step 3 (feature selection) and Step 5 (models):

  1. Dropped 7 columns:
        leakage          -> 'alive'
        too-missing      -> 'deck'  (~77% NaN)
        duplicates/deriv -> 'embark_town','class','who','adult_male','alone'

  2. Missing values handled inside the pipeline:
        age, fare, sibsp, parch  -> SimpleImputer(strategy='median')
        sex, embarked            -> SimpleImputer(strategy='most_frequent')

  3. Encoding:
        sex       -> OneHot drop='first'  -> 1 column  (cat__sex_male)
        embarked  -> OneHot drop='first'  -> 2 columns (cat__embarked_Q, _S)
        pclass    -> passthrough          (already ordinal 1/2/3)

  4. Scaling: StandardScaler on the 4 numeric features
        - REQUIRED for SVM (margin geometry depends on feature scale)
        - Harmless for Random Forest (tree splits are scale-invariant)

  5. Output feature matrix has shape (n_samples, 8):
        num__age, num__fare, num__sibsp, num__parch,
        cat__sex_male, cat__embarked_Q, cat__embarked_S,
        ord__pclass

  6. The preprocessor is UNFITTED when returned. Step 5 wraps it in a
     model pipeline:
            Pipeline([('prep', build_preprocessor()),
                      ('clf',  SVC())])
     so the imputer/scaler/encoder are fit only on the training fold.
"""
print(takeaways)
