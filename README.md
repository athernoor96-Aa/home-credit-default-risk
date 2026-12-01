# Home Credit Default Risk - Thesis Project

## Explainable AI in Machine Learning-Based ON Credit Risk Assessment

## 1. Project Overview

This repository contains the thesis project based on the Home Credit Default Risk competition. The project investigates how machine-learning models can support credit-risk assessment by predicting which loan applicants may experience payment difficulties.

Using applicant information, including income, credit amount, age, education and family circumstances, the models estimate the likelihood of payment difficulties.

Predictive performance alone is not sufficient for responsible credit-risk assessment. Understanding how models produce their predictions and whether their errors differ across applicant groups is also important when considering transparency and fairness.

## 2. Project Objectives and Scope

The project follows four main stages:

1. **Data audit:** Examine the dataset structure, distributions, missing values, unusual observations and overall data quality.
2. **Data preparation:** Handle missing and unusual values, engineer relevant features and prepare the model inputs.
3. **Model development:** Train and compare a Dummy Classifier, Logistic Regression, Random Forest and XGBoost using stratified cross-validation.
4. **Evaluation and explainability:** Assess predictive performance, examine SHAP explanations, investigate differences in errors across applicant groups and evaluate probability calibration.

The analysis also includes statistical comparisons of model performance.

## 3. Dataset

The project uses `application_train.csv` from the Home Credit Default Risk competition.

The original dataset is not included in this repository and must be downloaded separately from Kaggle.

**Dataset source:** Home Credit Group (2018), *Home Credit Default Risk*.  
https://www.kaggle.com/competitions/home-credit-default-risk/data

After downloading the dataset, place `application_train.csv` in `data/raw/`.

## 4. Project Structure

```text
home-credit-default-risk/
│
├── data/
│   ├── raw/                 # Original, unmodified datasets
│   ├── interim/             # Intermediate data during preparation
│   └── processed/           # Prepared datasets and modelling outputs
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation_and_explainability.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_audit.py        # Reusable data audit functions
│   ├── data_prep.py         # Data preparation and feature engineering
│   ├── models.py            # Model and training functions
│   └── visualization.py     # Reusable visualisation functions
│
├── outputs/
│   ├── data_audit/          # Data audit reports
│   └── thesis/              # Figures, results and experiment outputs
│
├── models/                  # Saved model pipelines
├── tests/                   # Automated tests
│
├── config.yaml              # Central project configuration
├── requirements.txt         # Python dependencies
├── .gitignore               # Files excluded from version control
└── README.md                # Project documentation

```

*Note: The structure describes the planned project organisation. Additional modules and folders will be added as the refactoring progresses.*

## 5. Reproducibility

The project uses reusable Python modules, centralised configuration and consistent preprocessing pipelines to support reproducibility.

The original dataset is retained separately from intermediate and processed data. Preprocessing transformations are fitted on training data only and refitted within cross-validation folds to reduce the risk of data leakage.

Trained model pipelines, result tables, figures and experiment outputs are stored separately from the source code.

## 6. Technologies

The project uses Python and relevant data science and machine-learning libraries, including:

- pandas and NumPy for data manipulation.
- scikit-learn for preprocessing, model development and evaluation.
- XGBoost for gradient-boosted decision trees.
- SHAP for model explainability.
- Matplotlib and Seaborn for data visualisation.
- Jupyter Notebook for analysis and documentation.

## 7. Dataset Setup

1. Download `application_train.csv` from the [Home Credit Default Risk Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk/data).
2. Place the file in the project's `data/raw/` directory.
3. Check the dataset path in `config.yaml`.
4. Install the project dependencies listed in `requirements.txt`.
5. Run the notebooks in numerical order.

The raw dataset is excluded from version control and must be obtained separately.
