# Home Credit Default Risk – Thesis Project

## Explainable AI in Machine Learning-Based Credit Risk Assessment

## 1. Project Overview

This repository contains the thesis project based on the Home Credit Default Risk competition. It investigates how machine-learning models can support credit-risk assessment by predicting which loan applicants may experience payment difficulties.

Predictive performance alone is not sufficient for responsible credit-risk assessment. The project therefore also examines how the models reach their predictions (SHAP), whether their errors differ across applicant groups (fairness), whether their probabilities can be trusted (calibration), and what the predictions mean for a lending decision (business analysis).

## 2. Workflow

The project is split into three notebooks, run in order. Reusable code is kept in `src/` and imported by the notebooks.

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_data_audit.ipynb` | Structure, distributions, missing values, special values and data quality of the raw data. The raw data is not modified. | `outputs/data_audit/` |
| `02_data_preparation.ipynb` | Placeholder handling, feature engineering, selection of the 19 model inputs, stratified 80/10/10 split, preprocessing fitted on the training set only. | `data/processed/`, `models/preprocessor.joblib` |
| `03_model_training_and_comparison.ipynb` | Tuning, 5-fold cross-validation and test evaluation of a Dummy Classifier, Logistic Regression, Random Forest and XGBoost; business decision analysis, fairness audit, calibration, statistical tests and SHAP explanations. | `models/`, `outputs/model_training/` |

## 3. Dataset

The project uses `application_train.csv` from the Home Credit Default Risk competition (307,511 applications, 122 columns).

**Source:** Home Credit Group (2018), *Home Credit Default Risk*.
https://www.kaggle.com/competitions/home-credit-default-risk/data

The dataset is not included in this repository. Download it from Kaggle and place it in `data/raw/`.

## 4. Project Structure

```text
home-credit-default-risk/
│
├── data/
│   ├── raw/                 # Original, unmodified dataset (not in Git)
│   └── processed/           # Prepared datasets from notebook 02
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_model_training_and_comparison.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_audit.py        # Loading, file hash and audit report
│   ├── data_prep.py         # Placeholder handling and feature engineering
│   ├── preprocessing.py     # Feature list, stratified split, preprocessing pipeline
│   ├── models.py            # Model definitions and hyper-parameter tuning
│   ├── evaluation.py        # CV, test metrics, business analysis, fairness, calibration, statistical tests
│   ├── explainability.py    # SHAP explanations
│   └── visualization.py     # Plots
│
├── models/                  # Fitted preprocessor and model pipelines
├── outputs/
│   ├── data_audit/          # Audit reports and figures
│   ├── data_preparation/    # Preparation figures
│   └── model_training/      # Result tables, figures and run manifest
│
├── config.yaml              # Paths, random seed and analysis settings
├── requirements.txt         # Pinned Python dependencies
├── .gitignore
└── README.md
```

## 5. Setup and Running

1. Create and activate a Python environment (Python 3.10), then install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `application_train.csv` from Kaggle and place it in `data/raw/`.
3. Check the paths and settings in `config.yaml`.
4. Run the notebooks in order (01 → 02 → 03), each with **Restart & Run All**.

Each notebook checks that its inputs match the previous stage (for example, the data file hash and the split sizes) before continuing.

## 6. Configuration

All paths and settings are kept in `config.yaml`, so nothing is hard-coded in the notebooks:

- `data`: location of the raw data file.
- `random_state`: seed used for the split, the models and the bootstrap (42).
- `analysis`: number of CV folds (5), bootstrap resamples (500), SHAP sample size (1,000), business assumptions (LGD 45%, margin 5%) and fairness thresholds (minimum group size 100, gap tolerance 5 points).

## 7. Reproducibility

- The raw data is never modified; prepared data and outputs are stored separately.
- The SHA-256 hash of the data file is recorded and checked in every notebook.
- Preprocessing is fitted on the training data only and refitted inside every cross-validation fold.
- The test set is used once, for the final evaluation; tuning and the operating point use the validation set.
- Each run saves a manifest with the seed, data hash, selected hyper-parameters, cost assumptions, operating points and package versions.

## 8. Technologies

Python 3.10 with pandas and NumPy (data handling), scikit-learn 1.7.2 (preprocessing, models, evaluation), XGBoost 3.2.0 (gradient-boosted trees), SHAP 0.49.1 (explainability), SciPy (statistical tests), Matplotlib and Seaborn (visualisation), and Jupyter notebooks. These versions are pinned in requirements.txt; all SHAP explanations passed the additivity check under this combination.

## 9. Limitations

The results describe these models on this dataset only. Labels exist only for approved applicants, TARGET marks payment difficulty rather than a realised loss, the cost figures are illustrative assumptions, the data have no application dates, and no bias-mitigation method was applied. See Chapter 6 of the thesis for details.
