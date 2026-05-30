"""
Step 5 — Baseline Classification Models

Trains SVM and Random Forest with DEFAULT hyperparameters in four
configurations to support the "before vs after preprocessing" comparison
required by Task 7:

  1. SVM, raw input         (minimal preprocessing — ordinal encoding only)
  2. SVM, preprocessed      (Step-2 full pipeline)
  3. Random Forest, raw     (minimal preprocessing)
  4. Random Forest, preprocessed

All training uses the TRAINING fold from Step 4 only. Evaluation here is on
the VALIDATION fold; the test fold stays untouched until Step 7. The
preprocessor is wrapped INSIDE every model pipeline so it gets fit on the
training fold only — no leakage into validation or test.

Run cell-by-cell in VS Code, or end-to-end:
    code\\.venv\\Scripts\\python.exe code\\step5_models_baseline.py
"""

# %% [Imports]
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.compose       import ColumnTransformer
from sklearn.impute        import SimpleImputer
from sklearn.pipeline      import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.svm           import SVC
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import (accuracy_score, precision_score,
                                   recall_score, f1_score)

from step2_preprocess import build_preprocessor, NUMERIC, CATEG, PASS
from step4_split      import get_splits


# Output directories
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd() / "code" if (Path.cwd() / "code").exists() else Path.cwd()
MODEL_DIR = HERE.parent / "data" / "models"
FIG_DIR   = HERE.parent / "report" / "figures"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# %% [5.1] Load the 70/15/15 splits from Step 4
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
print(f"Train: {len(X_train)} | Val: {len(X_val)} | "
      f"Test: {len(X_test)} (untouched until Step 7)")


# %% [5.2] Build the MINIMAL "raw" preprocessor (for the before/after comparison)
def build_raw_preprocessor() -> ColumnTransformer:
    """
    Bare-minimum preprocessing required for sklearn to accept the input.

    Differences from the full Step-2 preprocessor:
      - mean imputation (not median)
      - ORDINAL encoding for categoricals (not one-hot)
      - NO standard scaling on the numeric features

    Represents what a naive student might do before learning about scaling,
    one-hot encoding, and skew-robust imputation. The Step-2 full pipeline
    is the "after preprocessing" comparison.
    """
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ord",    OrdinalEncoder(handle_unknown="use_encoded_value",
                                      unknown_value=-1)),
        ]), CATEG),
        ("pas", "passthrough", PASS),
    ])


# %% [5.3] Define the four baseline pipelines (preprocessor INSIDE the pipeline)
configs = {
    "SVM (raw)":          Pipeline([("prep", build_raw_preprocessor()),
                                    ("clf",  SVC(random_state=42))]),
    "SVM (preprocessed)": Pipeline([("prep", build_preprocessor()),
                                    ("clf",  SVC(random_state=42))]),
    "RF (raw)":           Pipeline([("prep", build_raw_preprocessor()),
                                    ("clf",  RandomForestClassifier(random_state=42))]),
    "RF (preprocessed)":  Pipeline([("prep", build_preprocessor()),
                                    ("clf",  RandomForestClassifier(random_state=42))]),
}

print("Default hyperparameters used:")
print("  SVM : kernel='rbf', C=1.0, gamma='scale'")
print("  RF  : n_estimators=100, max_depth=None, min_samples_split=2")


# %% [5.4] Fit each pipeline on the training fold only
for name, pipeline in configs.items():
    pipeline.fit(X_train, y_train)
    print(f"Trained: {name}")


# %% [5.5] Evaluate on the VALIDATION fold
def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy":  accuracy_score(y_true,  y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true,    y_pred, zero_division=0),
        "f1":        f1_score(y_true,        y_pred, zero_division=0),
    }

rows = []
for name, pipeline in configs.items():
    y_pred = pipeline.predict(X_val)
    rows.append({"config": name, **metrics(y_val, y_pred)})

baseline_val = pd.DataFrame(rows)
print("\nBaseline metrics on VALIDATION fold (default hyperparameters):")
print(baseline_val.round(4).to_string(index=False))


# %% [5.6] Save trained pipelines for reuse in Step 6 (tuning) and Step 7 (final)
for name, pipeline in configs.items():
    safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    with open(MODEL_DIR / f"baseline_{safe}.pkl", "wb") as f:
        pickle.dump(pipeline, f)
print(f"\nSaved 4 trained baselines to {MODEL_DIR}")


# %% [5.7] Bar chart — 4 configs × 4 metrics
fig, ax = plt.subplots(figsize=(10, 5))
m_df = baseline_val.set_index("config")[["accuracy", "precision", "recall", "f1"]]
m_df.plot.bar(ax=ax, edgecolor="black", width=0.78)
ax.axhline(0.62, color="red", linestyle="--", linewidth=0.9,
           label="majority-class accuracy (62%)")
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Baseline (default-hyperparameter) performance on the validation fold")
ax.set_xticklabels(m_df.index, rotation=15, ha="right")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "baseline_metrics.png", dpi=120, bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'baseline_metrics.png'}")


# %% [5.8] Quick interpretation printed to console (NOT extra report theory)
print("\nQUICK READ:")
top = baseline_val.loc[baseline_val["f1"].idxmax()]
print(f"  Highest validation F1: {top['config']} ({top['f1']:.4f})")

svm_gain = (baseline_val.set_index("config").loc["SVM (preprocessed)", "f1"]
            - baseline_val.set_index("config").loc["SVM (raw)", "f1"])
rf_gain  = (baseline_val.set_index("config").loc["RF (preprocessed)", "f1"]
            - baseline_val.set_index("config").loc["RF (raw)", "f1"])
print(f"  SVM F1 gain from preprocessing: {svm_gain:+.4f}")
print(f"  RF  F1 gain from preprocessing: {rf_gain:+.4f}")
print("\n(Test-set numbers will be computed once, in Step 7.)")
