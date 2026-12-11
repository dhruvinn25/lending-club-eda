# Final phase: model results, explainability and dashboards

The model is the team's logistic regression (PCA, balanced class weights), tuned by GPU grid search. Three settings were kept for three goals: lowest cost (conservative, cut-off 0.70), a middle ground (0.60) and catching at least 80% of defaults (high recall, 0.40).

| Path | What it is |
|---|---|
| `teammate_classification/load_clean_data.ipynb` | Drops 23 columns from the cleaned data: 776,276 loans, 52 predictors known at application (no LendingClub grade or interest rate) |
| `teammate_classification/logistic_regression.ipynb` | Manual logistic-regression experiments on the development split (5-fold CV): baseline, class weights, cut-offs, regularization C, log income and PCA. Reads `loans_model.parquet` from `load_clean_data.ipynb` |
| `teammate_classification/grid_search_gpu.ipynb` | cuML grid search on a Colab GPU: 180 settings × 5 folds × 19 cut-offs; results in `grid_search_results.csv` |
| `teammate_classification/classification_oof_scores/` | Out-of-fold risk scores for the 621,020 development loans from the three chosen models |
| `teammate_classification/streamlit_dashboard/` | Dashboard 1 (Streamlit, Diljot Singh): the three models, cost by cut-off, and model performance (ROC, precision–recall, confusion matrix, score distribution) |
| `notebooks/11_test_explain_benchmark.ipynb` | Rebuilds the team's pipeline on CPU and checks it against the GPU scores; test-set results on the 155,256 held-back loans; feature importance; per-applicant explanations; benchmark against LendingClub's grade. Figures in `figures/ml/final01`–`final06` |
| `outputs/results_final.json` | The numbers from notebook 11 |
| `outputs/test_predictions_final.parquet` | Test loans with risk score, outcome, key features and reasons (feeds dashboard 2) |
| `outputs/final_feature_importance.csv`, `outputs/final_odds_ratio_per_sd.csv` | Permutation importance and odds ratios per standard deviation |
| `outputs/saving_by_purpose_term.md` / `.csv` | Saving vs. approving everyone for every loan purpose × term (dashboard 2's KPI at cut-off 0.70) |
| `dash_dashboard/app.py` | Dashboard 2 (Plotly Dash, Dhruvin Patel): loan risk explorer with a cut-off slider, purpose / term / grade filters, cost curve, outcomes per 1,000 applicants, risk groups, grade comparison and the riskiest loans |
| `notebooks/12_gpu_vs_cpu_eda_colab.ipynb` | Colab notebook timing the same EDA in pandas (CPU) and RAPIDS cuDF (GPU) |
| `../midterm.twb`, `../midterm_workbook.twbx` | Dashboard 3 (Tableau, Jabez Williams): portfolio risk overview with KPIs, state map, charge-off by grade, FICO × DTI and purpose |
| `slides/Final_Recap_Slides.pptx` | Opening recap slides (problem, data, cleaning, EDA); built by `slides/build_recap_slides.py` |

## Run

The cleaned input is `loans_clean.parquet` (776,276 finished loans × 76 columns), which the Part A notebook `lending_club_1st_draft.ipynb` saves at the repo root. It is not in git; run Part A first, or point to the file with `LC_CLEAN_PARQUET`. The Streamlit and Dash dashboards need only the files already in `final/`; the Tableau dashboard opens in Tableau Desktop or Tableau Public. Run everything from the repo root.

```bash
jupyter nbconvert --to notebook --execute --inplace final/notebooks/11_test_explain_benchmark.ipynb
```

```bash
python final/dash_dashboard/app.py
```

```bash
python -m streamlit run final/teammate_classification/streamlit_dashboard/app.py
```

Requires pandas, pyarrow, scikit-learn, matplotlib, plotly, dash and streamlit. The grid search and out-of-fold notebooks need a GPU with RAPIDS cuML (Colab T4).
