"""
Step 4 — Train / Validation / Test Split for the Titanic Dataset

Implements the 3-way split required by the assignment brief and matches the
"Train-Validation-Test" diagram from the course slides (Model Selection &
Regularization, slide 5):

  - Train  (70%) : used to fit the model AND to run 5-fold GridSearchCV
                   (the slides' upgrade over a single validation set)
  - Val    (15%) : independent sanity check on the tuned model BEFORE we
                   touch test
  - Test   (15%) : held out, touched only once in Step 7 for final reporting

All three splits are STRATIFIED on `survived` so the 62 / 38 class ratio is
preserved in each.

Run cell-by-cell in VS Code, or end-to-end:
    code\\.venv\\Scripts\\python.exe code\\step4_split.py
"""

# %% [Imports]
from sklearn.model_selection import train_test_split

from step2_preprocess import load_titanic_clean, TARGET


# %% [4.1] The reusable split helper (imported by Steps 3, 5, 6, 7)
def get_splits(
    test_size:    float = 0.15,
    val_size:     float = 0.15,
    random_state: int   = 42,
):
    """
    Return a stratified 70/15/15 train / val / test split.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
        Pandas DataFrames / Series with the original (un-preprocessed) features.
        Preprocessing happens later, inside model pipelines, so the imputer /
        scaler / encoder are fit only on X_train.
    """
    df = load_titanic_clean()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stage 1: carve out the test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Stage 2: split the remainder into train and validation
    # val_size is a fraction of the FULL dataset, so rescale it relative
    # to the trainval portion before passing to train_test_split
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_ratio,
        stratify=y_trainval,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# %% [4.2] Sanity check: sizes and class balance per fold
if __name__ == "__main__" or "X_train" not in dir():
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

    print("Split sizes (rows):")
    print(f"  train : {len(X_train):4d}  ({len(X_train)/891:.0%})")
    print(f"  val   : {len(X_val):4d}  ({len(X_val)/891:.0%})")
    print(f"  test  : {len(X_test):4d}  ({len(X_test)/891:.0%})")

    print("\nClass balance (proportion of `survived = 1`):")
    print(f"  full  : {(load_titanic_clean()[TARGET].mean()):.4f}")
    print(f"  train : {y_train.mean():.4f}")
    print(f"  val   : {y_val.mean():.4f}")
    print(f"  test  : {y_test.mean():.4f}")
    print("\n(All three folds should be ~0.384 — that is what stratify=y guarantees.)")
