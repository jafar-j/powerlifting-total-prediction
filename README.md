# Predicting Powerlifting Totals from a Lifter's Meet History

Final project for STA-370 Machine Learning (Grinnell College, Fall 2026) by Jafar Jarrar.

The goal is to predict a powerlifter's total (squat + bench + deadlift) at their next meet using only their earlier meets. Every meet after a lifter's first is a prediction target, so most lifters contribute several rows. Lifters are split into training and test sets **by lifter**, so no lifter appears in both.

Models:
- Two baselines: the lifter's last total, and the last total plus the average meet-to-meet gain
- XGBoost, tuned following Lab 7 (randomized search with grouped cross-validation, then learning rate with early stopping)
- A fully connected neural network (PyTorch), with its size chosen on a validation set

## Repository contents

| File | What it does |
|---|---|
| `01_data_preparation.ipynb` | Loads the data, filters and cleans it, builds the 11 features, and splits lifters into training and test sets |
| `02_baselines_xgboost.ipynb` | Scores the two baselines, tunes and scores XGBoost, and computes permutation importance |
| `03_neural_network.ipynb` | Compares two network sizes on a validation set, then trains and scores the final network |
| `04_results_analysis.ipynb` | Final model comparison, predicted vs. actual totals, error spread, and error by experience and age |
| `figures/` | Every figure in the report, saved by the notebooks |
| `outputs/` | Test-set predictions and score tables saved by notebooks 02 and 03 and read by notebook 04 |
| `requirements.txt` | Python packages used |

## Where each result comes from

| Result in the report | Notebook | Section |
|---|---|---|
| Rows and lifters after each filtering step | 01 | Filtering, Cleaning, Summary of cleaned data |
| Training and test set sizes | 01 | Train-test split |
| Baseline scores | 02 | Part 1: Baselines |
| XGBoost tuning results and chosen settings | 02 | Part 2: XGBoost, Steps 1 and 2 |
| XGBoost learning curve (`figures/fig_xgb_learning_curve.png`) | 02 | Learning curve |
| XGBoost test score | 02 | Score on the test set |
| Permutation importance (`figures/fig_permutation_importance.png`) | 02 | Part 3: Permutation importance |
| Network size comparison (`figures/fig_nn_architectures.png`) | 03 | Step 1: choosing the architecture |
| Neural network test score | 03 | Score on the test set |
| Final comparison table (`figures/fig_model_comparison.png`) | 04 | Final comparison |
| Predicted vs. actual (`figures/fig_pred_vs_actual.png`) | 04 | Part 1 |
| Error distribution (`figures/fig_error_hist.png`) | 04 | Part 2 |
| Error by experience and age (`figures/fig_error_by_experience.png`) | 04 | Part 3 |

## How to reproduce the results

1. **Get the data.** Download the OpenIPF bulk CSV from OpenPowerlifting (https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html, file `openipf-latest.zip`). Unzip it and put the CSV in the main folder of this repository. The project used the version dated 2026-12-05 (`openipf-2026-12-05-80016dd6.csv`). If you download a newer version, rename the file to that name or change the file name in the second cell of notebook 01. A newer version adds recent meets, so the numbers will differ slightly. The data file is not included here because it is larger than GitHub's 100 MB file limit.

2. **Install the packages** (Python 3.11 or newer):
   ```
   pip install -r requirements.txt
   ```

3. **Run the notebooks in order: 01, 02, 03, 04.** Open each one in Jupyter and choose *Run All*. Notebook 01 must run first. 02 and 03 each only need 01, and 04 needs 02 and 03. Or run them all from a terminal:
   ```
   jupyter nbconvert --to notebook --execute --inplace 01_data_preparation.ipynb
   jupyter nbconvert --to notebook --execute --inplace 02_baselines_xgboost.ipynb
   jupyter nbconvert --to notebook --execute --inplace 03_neural_network.ipynb
   jupyter nbconvert --to notebook --execute --inplace 04_results_analysis.ipynb
   ```
   This runs each notebook and saves the results inside it. The full run takes about 20 to 25 minutes on a laptop, mostly notebooks 02 and 03.

All random steps use a fixed `random_state` or `torch.manual_seed`, so rerunning gives the same splits and models. The neural network can differ very slightly on different hardware.
