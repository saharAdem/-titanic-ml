"""
Step 6 — Hyperparameter Tuning via GridSearchCV

For both SVM and Random Forest:
  - Build a FRESH pipeline (preprocessor INSIDE)
  - Run 5-fold cross-validated grid search on the TRAINING fold ONLY
  - scoring='f1' because of the 62/38 class imbalance
  - Verify the best estimator once on the held-out VALIDATION fold

Why fresh pipelines (not the pickled baselines from Step 5):
  - GridSearchCV calls .fit(...) on each candidate, so any prior fitted state
    would be discarded anyway.
  - Using fresh pipelines makes the leakage story unambiguous: the imputer,
    scaler and encoder are re-fit inside every CV fold on that fold's
    training subset only.

The TEST fold is NEVER read by this step.

Run cell-by-cell in VS Code, or end-to-end:
    code\\.venv\\Scripts\\python.exe code\\step6_tuning.py
"""

# %% [Imports]
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline        import Pipeline
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score)

from step2_preprocess import build_preprocessor
from step4_split      import get_splits


# Output directories
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd() / "code" if (Path.cwd() / "code").exists() else Path.cwd()
MODEL_DIR = HERE.parent / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# %% [6.1] Load splits (test fold is loaded but NEVER touched here)
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
print(f"Train: {len(X_train)} | Val: {len(X_val)} | "
      f"Test: {len(X_test)} (untouched)")


# %% [6.2] Fresh pipeline factories — preprocessor goes INSIDE
def make_svm_pipeline() -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf",  SVC(random_state=42)),
    ])

def make_rf_pipeline() -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf",  RandomForestClassifier(random_state=42)),
    ])


# %% [6.3] SVM grid search
# List-of-dicts: linear kernel does not use gamma, so we keep the two
# kernel families in separate sub-grids (12 combinations total instead of 18).
svm_grid = [
    {"clf__kernel": ["linear"],
     "clf__C":      [0.1, 1, 10]},
    {"clf__kernel": ["rbf"],
     "clf__C":      [0.1, 1, 10],
     "clf__gamma":  ["scale", 0.01, 0.1]},
]

t0 = time.time()
svm_search = GridSearchCV(
    estimator=make_svm_pipeline(),
    param_grid=svm_grid,
    scoring="f1",
    cv=5,                          # stratified by default for classifiers
    n_jobs=-1,
    refit=True,
)
svm_search.fit(X_train, y_train)
print(f"\nSVM grid search done in {time.time()-t0:.1f}s "
      f"({len(svm_search.cv_results_['params'])} combinations × 5 folds)")
print(f"  best params : {svm_search.best_params_}")
print(f"  best CV F1  : {svm_search.best_score_:.4f}")


# %% [6.4] Random Forest grid search
rf_grid = {
    "clf__n_estimators":      [100, 300, 500],
    "clf__max_depth":         [None, 5, 10],
    "clf__min_samples_split": [2, 5, 10],
}

t0 = time.time()
rf_search = GridSearchCV(
    estimator=make_rf_pipeline(),
    param_grid=rf_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    refit=True,
)
rf_search.fit(X_train, y_train)
print(f"\nRF grid search done in {time.time()-t0:.1f}s "
      f"({len(rf_search.cv_results_['params'])} combinations × 5 folds)")
print(f"  best params : {rf_search.best_params_}")
print(f"  best CV F1  : {rf_search.best_score_:.4f}")


# %% [6.5] One-shot verification on the held-out VALIDATION fold
def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy":  accuracy_score(y_true,  y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true,    y_pred, zero_division=0),
        "f1":        f1_score(y_true,        y_pred, zero_division=0),
    }

verification = pd.DataFrame({
    "SVM (tuned)": metrics(y_val, svm_search.predict(X_val)),
    "RF  (tuned)": metrics(y_val, rf_search.predict(X_val)),
}).T.round(4)

print("\nTuned models — VALIDATION-fold metrics (sanity check):")
print(verification.to_string())


# %% [6.6] Save best estimators for Step 7
with open(MODEL_DIR / "tuned_svm.pkl", "wb") as f:
    pickle.dump(svm_search.best_estimator_, f)
with open(MODEL_DIR / "tuned_rf.pkl", "wb") as f:
    pickle.dump(rf_search.best_estimator_, f)
print(f"\nSaved tuned models to {MODEL_DIR}")


# %% [6.7] Default-vs-tuned comparison on the validation fold
# Load Step-5 baselines and compare F1
with open(MODEL_DIR / "baseline_svm_preprocessed.pkl", "rb") as f:
    svm_default = pickle.load(f)
with open(MODEL_DIR / "baseline_rf_preprocessed.pkl", "rb") as f:
    rf_default = pickle.load(f)

default_svm_f1 = f1_score(y_val, svm_default.predict(X_val), zero_division=0)
default_rf_f1  = f1_score(y_val, rf_default.predict(X_val), zero_division=0)
tuned_svm_f1   = verification.loc["SVM (tuned)", "f1"]
tuned_rf_f1    = verification.loc["RF  (tuned)", "f1"]

print("\nValidation F1 — default vs tuned (preprocessed pipelines):")
print(f"  SVM : {default_svm_f1:.4f}  ->  {tuned_svm_f1:.4f}  "
      f"(delta {tuned_svm_f1 - default_svm_f1:+.4f})")
print(f"  RF  : {default_rf_f1:.4f}  ->  {tuned_rf_f1:.4f}  "
      f"(delta {tuned_rf_f1 - default_rf_f1:+.4f})")
print("\n(Test-set numbers come in Step 7 — the test fold has not been touched.)")
