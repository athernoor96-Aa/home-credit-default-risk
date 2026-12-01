# Home Credit Default Risk - Thesis Project

This repository contains the thesis project for the **Home Credit Default Risk** competition, focusing on robust data auditing, feature engineering, and predictive modeling for financial credit scoring.

## Project Structure

```text
home-credit-default-risk/
│
├── data/
│   ├── raw/                 # Ignored by git (place Kaggle CSVs here)
│   └── processed/           # Processed datasets and intermediate features
│
├── notebooks/
│   └── 01_data_audit.ipynb  # Comprehensive initial data audit and missingness analysis
│
├── src/
│   ├── __init__.py
│   └── data_audit.py        # Modular helper scripts for auditing
│
├── config.yaml              # Project configuration and paths
├── requirements.txt         # Python dependencies
└── README.md
