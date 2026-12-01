<<<<<<< HEAD
# Home Credit thesis — data audit refactor

This starter implements the **data-audit stage only**. It preserves the audit checks in the original notebook and writes machine-readable CSV/JSON reports. It does not modify the raw CSV.

## Add the raw dataset
Download `application_train.csv` from the Home Credit Default Risk Kaggle competition and place it at:
`data/raw/application_train.csv`

The raw dataset is intentionally not included in this package.

## Run
From the repository root:
```bash
python -m pip install -r requirements.txt
jupyter notebook
```
Open `notebooks/01_data_audit.ipynb` and run all cells.

## Important
The audit does not delete extreme values, recode placeholders, impute missing values, or select model features. Those are later, documented preparation decisions. The original thesis says the 365243 employment sentinel and `ORGANIZATION_TYPE = XNA` coincide and were retained during the initial audit.

The project dataset has no absolute application dates. The thesis therefore uses stratified splitting rather than an artificial chronological split. Keep that limitation explicit.
=======
# home-credit-default-risk
Home Credit Default Risk  - Thesis Project
>>>>>>> 64ad71c40882c3aee63126d01371f23dbac25a90
