# Predicting Powerlifting Totals from a Lifter's Meet History

Final project for STA-370 Machine Learning (Grinnell College, Fall 2026) by Jafar Jarrar.

Abstract

I predicted a powerlifter's total at their next meet using only their earlier meets. Using 294,339 meet results from 94,167 raw lifters in the OpenIPF database, I compared two simple baselines, a gradient-boosted tree model (XGBoost) and a fully connected neural network. The data were split into training and test sets by lifter, so all of a lifter's results were in one set or the other and no lifter appeared in both. On the test lifters, XGBoost had a mean absolute error of 17.1 kg, compared with 24.7 kg for the baseline model of just predicting the lifter's last total and 21.5 kg for the other baseline model of adding the average gain to the last total. The neural network was close behind at 17.3 kg. The model helped most for lifters early in their careers and for younger lifters, whose totals change the most between meets.

### Repository contents

`1_data_preparation.ipynb` Loads the data, filters and cleans it, builds the 11 features, and splits lifters into training and test sets
`2_baselines_xgboost.ipynb` Scores the two baselines, tunes and scores XGBoost, and computes permutation importance
`3_neural_network.ipynb` Compares two network sizes on a validation set, then trains and scores the final network
`4_results_analysis.ipynb` Final model comparison, predicted vs. actual totals, and error by experience and age
`figures/` The figures saved by the notebooks
`outputs/` Test-set predictions and score tables saved by notebooks 2 and 3 and read by notebook 4
`requirements.txt` Python packages used


### How to reproduce the results

1. Install the packages
   pip install -r requirements.txt
   
2. Run the notebooks in order: 1, 2, 3, 4. 

All random steps use a fixed `random_state` or `torch.manual_seed`, so rerunning gives the same splits. XGBoost and PyTorch results can still differ slightly between computers (for example, the number of trees chosen by early stopping), but the test scores match to about 0.01 kg. Notebook 3 limits PyTorch to one thread to avoid a hang that happens on some Mac setups.
