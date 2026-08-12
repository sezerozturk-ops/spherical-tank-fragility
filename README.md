# Seismic Fragility Assessment of Spherical Storage Tanks Using a Benchmarked Random Forest Surrogate Model

This repository contains the dataset and analysis code supporting the manuscript
submitted to the *Journal of Loss Prevention in the Process Industries*
(Manuscript ID: JLP-D-26-01047).

## Repository Structure

```
├── data/
│   └── dataset.csv              # 720 nonlinear FE analyses (see column description below)
├── code/
│   ├── 01_multicollinearity_analysis.py   # Section 3.1 — VIF analysis
│   ├── 02_model_benchmarking.py           # Section 3.2 / Table 4 — classifier benchmarking
│   ├── 03_feature_importance.py           # Section 3.4 / 4.3 — Gini/Permutation/SHAP
│   └── 04_fragility_curve_estimation.py   # Section 3.3 / 4.4 — MLE fragility curves
└── README.md
```

## Dataset (`data/dataset.csv`)

720 rows, one per nonlinear finite-element analysis, spanning six spherical
tank configurations (Table 1) subjected to 120 ground motion records.

| Column | Description |
|---|---|
| `Data_No` | Record index (1–720) |
| `Model_No` | Tank configuration identifier (Model 1–6, see Table 1) |
| `Number_of_Columns` | Number of support columns (7 or 8) |
| `Fill_Level` | Liquid fill level (%) (50 or 90) |
| `Bracing` | Bracing condition (Yes/No) |
| `Period` | Fundamental vibration period of the tank (s) |
| `Earthquake_Type` | Ground motion category (Near-Field FD, Near-Field No-FD, Far-Fault, Fling-Effect, Kahramanmaras) |
| `PGA` | Peak ground acceleration of the record (g) |
| `Max_Plastic_Strain` | Maximum plastic strain from the FE analysis (used to derive `Damage_State`, see Table 2) |
| `Max_Displacement` | Maximum displacement from the FE analysis (m) |
| `Damage_State` | Target variable: damage state DS1–DS5 (1–5), per the thresholds in Table 2 |

## Reproducing the Results

Each script is self-contained and can be run independently (in numeric order,
from the `code/` directory) with a fixed random seed (`RANDOM_STATE = 42`
throughout) to ensure exact reproducibility of the reported results.

### Requirements

```
python >= 3.9
pandas
numpy
scikit-learn
xgboost
mord
shap
scipy
statsmodels
numdifftools
```

Install with:
```bash
pip install pandas numpy scikit-learn xgboost mord shap scipy statsmodels numdifftools
```

### Running the analysis

```bash
cd code
python 01_multicollinearity_analysis.py    # VIF analysis (Table 3)
python 02_model_benchmarking.py            # Classifier benchmarking (Table 4) + AUROC/MCC (Table 5)
python 03_feature_importance.py            # Feature importance (Table 6, Figure 4)
python 04_fragility_curve_estimation.py    # Fragility curve parameters (Table 7)
python 05_mle_confidence_intervals.py      # 95% CI for theta/beta (Table 7)
```

All four scripts read `../data/dataset.csv` and print their results to stdout
(script 4 additionally writes `../data/fragility_mle_results.csv`).

## Methodology Notes

- **Stratified train/test split (80/20)** and **5-fold stratified cross-validation**
  for hyperparameter tuning are used throughout, with all reported test-set
  metrics computed exclusively on data withheld from model training.
- **Fragility curve parameters** are estimated via maximum-likelihood estimation
  (MLE) on **10-fold cross-validated out-of-fold (OOF)** Random Forest
  predictions, so that no record's own outcome is used to generate its own
  prediction.
- The tank-configuration identifier (`Model_No`) is deliberately **excluded**
  from the feature set used for model training (see `01_multicollinearity_analysis.py`
  and Section 3.1 of the manuscript) due to near-exact collinearity with the
  physical structural parameters.

## Citation

If you use this dataset or code, please cite:

> Öztürk, S. (2026). Seismic Fragility Assessment of Spherical Storage Tanks
> Using a Benchmarked Random Forest Surrogate Model. *Journal of Loss
> Prevention in the Process Industries* (under review).

## License

This dataset and code are shared for the purposes of reproducibility and
academic reuse. Please contact the corresponding author for licensing
inquiries regarding commercial use.

## Contact

Dr. Sezer Öztürk — Department of Civil Engineering, Fatih Sultan Mehmet Vakıf
University, Istanbul, Türkiye — sezer.ozturk@fsm.edu.tr
