# Titanic Survival Classification

Predict passenger survival on the classic Titanic dataset using SVM and
Random Forest, with a clear preprocessing pipeline, train/val/test split,
grid-search tuning, and a comparison of all configurations on a held-out
test fold.

## Structure

```
code/                       Python scripts, one per task
  step1_eda.py              exploratory data analysis
  step2_preprocess.py       preprocessing pipeline (build_preprocessor)
  step3_feature_selection.py  Pearson + information gain ranking
  step4_split.py            70/15/15 data split 
  step5_models_baseline.py  4 baseline pipelines (raw vs preprocessed)
  step6_tuning.py           GridSearchCV(cv=5) for SVM and RF
  step7_evaluation.py       final test evaluation + 3 figures
  export_data.py            writes data/titanic_dataset.xlsx
data/                       generated artefacts
  titanic_dataset.xlsx      raw, cleaned, preprocessed, ranking, summaries
  models/                   pickled baseline + tuned pipelines
```

## How to run

1. Activate the project venv: `code\.venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install pandas numpy seaborn matplotlib scikit-learn openpyxl`
3. Run the steps in order: `python code\step1_eda.py`, then `step2`, ... through `step7`.

Each script is also cell-by-cell runnable in VS Code via the `# %%` markers.

## Result

Best test-fold result: **Tuned SVM** with F1 = 0.7292 and ROC-AUC = 0.8072.
Random Forest achieved similar ROC-AUC performance. The preprocessing pipeline solved most of the problem, and the default SVM was already close to optimal for this datase