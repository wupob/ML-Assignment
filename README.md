# Predicting Formula 1 podium finishes from pre-race information

Course assignment for **Machine Learning** - Task 1 (tabular data).

| | |
|---|---|
| Course | Machine Learning - CO3117 |
| Semester | Semester I, academic year 2026-2027 |
| University | Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (VNU-HCM) |
| Instructor | Trương Vĩnh Lân |
| Class | CC02 |

## Group members

| Full name | Student ID | Email | Share of tasks | Participation |
|---|---|---|---|---|
| Lê Minh Đức (team leader) | 2452273 | duc.lewubip666@hcmut.edu.vn | 50% | 100% |
| Trịnh Minh Huy | 1952730 | huy.trinh2001@hcmut.edu.vn | 50% | 100% |

## Objectives

* Build a complete, **configurable traditional machine-learning pipeline** for tabular data: EDA, preprocessing
  (imputation, missing indicators, scaling, one-hot encoding), feature extraction/selection (mutual information, PCA,
  ablation), model training (Logistic Regression, SVM, Random Forest) and evaluation.
* Compare preprocessing configurations, feature sets and hyperparameters, and explain the results.
* **Bonus:** build a deep-learning pipeline (MLP) and compare it with the traditional pipeline.

**Problem.** Using only information known before the race starts (qualifying, starting grid, recent form of the driver
and the team, driver/team attributes), predict whether a driver finishes on the podium (top 3).

## Main results (test set 2018-2024, scored once)

| method | ROC-AUC | F1 (top-3 per race) |
|---|---|---|
| baseline: grid positions 1-3 | 0.916 | 0.683 |
| Logistic Regression | 0.926 | 0.655 |
| SVM (RBF) | 0.913 | 0.586 |
| **Random Forest** | **0.935** | 0.673 |
| MLP (deep learning, 5 seeds) | 0.927 | 0.669 |

The models rank drivers significantly better than the grid position (Random Forest +0.020 ROC-AUC, 95% cluster-bootstrap
CI [+0.010, +0.029]) but do not pick the three podium finishers better than "the top three on the grid". Details and
analysis are in the report.

## Links

* Report (PDF): [`reports/report.pdf`](reports/report.pdf)
* Colab notebook: [open in Colab](https://colab.research.google.com/github/wupob/ML-Assignment/blob/main/notebooks/F1_Podium_Prediction.ipynb)
  - [`notebooks/F1_Podium_Prediction.ipynb`](notebooks/F1_Podium_Prediction.ipynb)
* Dataset: [Formula 1 World Championship (1950-2024), Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)

## How to run the notebook

**On Google Colab (recommended)**

1. Open the notebook with the Colab link above.
2. `Runtime -> Run all`. Nothing else is needed:
   * the first cell clones this repository (`git clone`), so the code in `modules/` and the data in `data/raw/` are
     available - no Google Drive or Kaggle account is required;
   * all libraries (pandas, numpy, scikit-learn, matplotlib, seaborn) are pre-installed on Colab;
   * the full run takes about 5-8 minutes on a CPU runtime (no GPU needed).

**Locally**

```bash
git clone https://github.com/wupob/ML-Assignment.git
cd ML-Assignment
pip install -r requirements.txt
jupyter notebook notebooks/F1_Podium_Prediction.ipynb     # then "Run all"
```

**Data.** The 7 CSV files used (Kaggle version of January 2025, seasons 1950-2024) are stored in `data/raw/` and in
`data/f1_raw.zip`, so every run uses the same version. `modules/f1data.get_data_dir()` uses, in order: `data/raw/`, the
public zip in this repository, then `kagglehub` (latest Kaggle version) as a last fallback.

**Report.** `reports/report.pdf` is built from the LaTeX project in `reports/latex/` (`main.tex` + `BTL/*.tex`,
compiled on Overleaf or with `pdflatex main.tex` twice; the Vietnamese template needs the `vntex` package).
`python reports/make_tables.py` regenerates the tables in `reports/latex/tables/` from the CSV results of the notebook.

## Project structure

```
ML-Assignment/
├── README.md
├── requirements.txt
├── notebooks/
│   └── F1_Podium_Prediction.ipynb   # Colab front-end: EDA -> preprocessing -> features -> training -> DL -> evaluation
├── modules/
│   ├── f1data.py                    # download, joins, label, pre-race features, temporal split, feature sets
│   ├── pipeline.py                  # configurable pipeline: imputer, scaler, one-hot, PCA, model (LR/SVM/RF/MLP)
│   └── evaluation.py                # metrics, threshold tuning, top-3-per-race rule, cluster bootstrap
├── data/
│   ├── raw/                         # 7 CSV files from Kaggle
│   └── f1_raw.zip
├── features/                        # saved feature matrices (.npy)
│   ├── X_{train,val,test}.npy       # preprocessed matrices (99 columns)
│   ├── y_{train,val,test}.npy
│   ├── feature_names.npy
│   └── mlp_hidden_{train,val,test}.npy   # 32-d hidden representation learned by the MLP
└── reports/
    ├── report.pdf
    ├── latex/                       # LaTeX source of the report: main.tex, BTL/ (sections), figures/, tables/
    ├── make_tables.py               # CSV results -> latex/tables/*.tex
    ├── figures/                     # all figures produced by the notebook
    └── *.csv                        # config_results, ablation_results, tuning_results, mlp_results, test_results
```

## Pipeline configuration

| step | options compared |
|---|---|
| imputation | median, constant (10 s), KNN (k = 5); with / without missing indicators |
| scaling | StandardScaler, MinMaxScaler (0, 1), MinMaxScaler (-1, 1) |
| encoding | one-hot (`handle_unknown="ignore"`) |
| dimensionality reduction | none, PCA 90%, PCA 95% of variance |
| feature sets | all / without race-level / without categorical / without form / grid + qualifying only |
| models | Logistic Regression (C), SVM (kernel, C), Random Forest (depth, min leaf), MLP (layers, L2, learning rate) |
| decision rule | tuned threshold, top-3 per race |
