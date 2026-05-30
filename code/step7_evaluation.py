"""
Step 7 — Final Model Evaluation and Comparison

Loads the pickled models from Steps 5 (4 baselines) and 6 (2 tuned) and
evaluates each ONCE on the held-out TEST fold.

Outputs:
  - Final test-metrics table (Accuracy / Precision / Recall / F1 / ROC-AUC)
    for the two TUNED models.
  - Three-way comparison table (raw / preprocessed / tuned) on test F1,
    one row per model — satisfies the assignment's required comparisons.
  - Confusion matrices for both tuned models.
  - ROC curves overlaid for both tuned models.
  - Random Forest feature importance bar chart.
  - Discussion lines printed to console for the report.

The test fold is touched ONCE per model — after these predictions run, the
experiment is frozen. No retuning, no parameter changes.
"""

# %% [Imports]
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay,
)

from step4_split import get_splits


# Output directories
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd() / "code" if (Path.cwd() / "code").exists() else Path.cwd()
MODEL_DIR = HERE.parent / "data" / "models"
FIG_DIR   = HERE.parent / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# %% [7.1] Load splits and pickled models
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
print(f"Train: {len(X_train)} | Val: {len(X_val)} | "
      f"Test: {len(X_test)} (about to be touched once per model)")

def load_model(name: str):
    with open(MODEL_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)

models = {
    "SVM (raw)":          load_model("baseline_svm_raw"),
    "SVM (preprocessed)": load_model("baseline_svm_preprocessed"),
    "RF (raw)":           load_model("baseline_rf_raw"),
    "RF (preprocessed)":  load_model("baseline_rf_preprocessed"),
    "SVM (tuned)":        load_model("tuned_svm"),
    "RF (tuned)":         load_model("tuned_rf"),
}
print(f"Loaded {len(models)} pickled models from {MODEL_DIR}")


# %% [7.2] Evaluate every model on the TEST fold — ONE predict per model
def model_scores(model, X):
    """For ROC-AUC: probabilities if available, else decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

results = {}
for name, model in models.items():
    y_pred  = model.predict(X_test)
    y_score = model_scores(model, X_test)
    results[name] = {
        "y_pred":   y_pred,
        "y_score":  y_score,
        "accuracy":  accuracy_score(y_test,  y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test,    y_pred, zero_division=0),
        "f1":        f1_score(y_test,        y_pred, zero_division=0),
        "auc":       roc_auc_score(y_test,   y_score),
    }
print("Test-set predictions complete. The test set is now FROZEN.\n")


# %% [7.3] Final test-metrics table — the two TUNED models
def row(name):
    r = results[name]
    return {k: r[k] for k in ["accuracy", "precision", "recall", "f1", "auc"]}

final_table = pd.DataFrame({
    "Tuned SVM": row("SVM (tuned)"),
    "Tuned RF":  row("RF  (tuned)" if "RF  (tuned)" in results else "RF (tuned)"),
}).T

print("FINAL TEST-SET METRICS (tuned models):")
print(final_table.round(4).to_string())


# %% [7.4] Required comparison — raw vs preprocessed vs tuned (test F1)
comparison = pd.DataFrame({
    "Raw":          [results["SVM (raw)"]["f1"],          results["RF (raw)"]["f1"]],
    "Preprocessed": [results["SVM (preprocessed)"]["f1"], results["RF (preprocessed)"]["f1"]],
    "Tuned":        [results["SVM (tuned)"]["f1"],        results["RF (tuned)"]["f1"]],
}, index=["SVM", "RF"])

print("\nCOMPARISON (test F1):  raw  ->  preprocessed  ->  tuned")
print(comparison.round(4).to_string())


# %% [7.5] Confusion matrices for the two tuned models
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, name in zip(axes, ["SVM (tuned)", "RF (tuned)"]):
    cm = confusion_matrix(y_test, results[name]["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["died", "survived"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
    ax.grid(False)
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=120, bbox_inches="tight")
print(f"\nSaved: {FIG_DIR / 'confusion_matrices.png'}")


# %% [7.6] ROC curves — both tuned models on the same axes
fig, ax = plt.subplots(figsize=(6, 5.5))
for name, color in [("SVM (tuned)", "#1565C0"), ("RF (tuned)", "#2E7D32")]:
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_score"])
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{name} (AUC = {results[name]['auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random (AUC = 0.5)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves — tuned models on the test fold")
ax.legend(loc="lower right")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "roc_curves.png", dpi=120, bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'roc_curves.png'}")


# %% [7.7] Random Forest feature importance (from the tuned RF)
tuned_rf      = models["RF (tuned)"]
preproc       = tuned_rf.named_steps["prep"]
feature_names = list(preproc.get_feature_names_out())
importances   = tuned_rf.named_steps["clf"].feature_importances_

importance_df = pd.DataFrame({
    "feature":    feature_names,
    "importance": importances,
}).sort_values("importance", ascending=False).reset_index(drop=True)

print("\nTuned RF feature importance:")
print(importance_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(importance_df["feature"], importance_df["importance"],
        color="#2E7D32", edgecolor="black")
ax.set_xlabel("Feature importance")
ax.set_title("Tuned RF feature importance (mean decrease in impurity)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_feature_importance.png", dpi=120, bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'rf_feature_importance.png'}")


# %% [7.8] Discussion summary — printed for transcription into the report
best_name = final_table["f1"].idxmax()
best_f1   = final_table["f1"].max()
best_auc  = final_table.loc[best_name, "auc"]

svm_raw, svm_prep, svm_tune = (results["SVM (raw)"]["f1"],
                                results["SVM (preprocessed)"]["f1"],
                                results["SVM (tuned)"]["f1"])
rf_raw,  rf_prep,  rf_tune  = (results["RF (raw)"]["f1"],
                                results["RF (preprocessed)"]["f1"],
                                results["RF (tuned)"]["f1"])

print("\n" + "=" * 60)
print("DISCUSSION (test fold, single evaluation per model)")
print("=" * 60)
print(f"  Best model       : {best_name}  (F1 = {best_f1:.4f}, AUC = {best_auc:.3f})")
print(f"  SVM preprocessing: F1 {svm_raw:.4f} -> {svm_prep:.4f}  (delta {svm_prep-svm_raw:+.4f})")
print(f"  RF  preprocessing: F1 {rf_raw:.4f} -> {rf_prep:.4f}  (delta {rf_prep-rf_raw:+.4f})")
print(f"  SVM tuning impact: F1 {svm_prep:.4f} -> {svm_tune:.4f}  (delta {svm_tune-svm_prep:+.4f})")
print(f"  RF  tuning impact: F1 {rf_prep:.4f} -> {rf_tune:.4f}  (delta {rf_tune-rf_prep:+.4f})")
print()
print("Top-3 features by RF importance:")
for _, r in importance_df.head(3).iterrows():
    print(f"  {r['feature']:25s}  {r['importance']:.4f}")
