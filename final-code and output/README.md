# Final phase: model results, explainability and dashboards

The model is the team's logistic regression (PCA, balanced class weights), tuned by GPU grid search. Three settings were kept for three goals: lowest cost (conservative, cut-off 0.70), a middle ground (0.60) and catching at least 80% of defaults (high recall, 0.40).

| Path (inside `final-code and output/`) | What it is |
|---|---|
| `notebooks/load_clean_data.ipynb` | Drops 23 columns from the cleaned data: 776,276 loans, 52 predictors known at application (no LendingClub grade or interest rate) |
| `notebooks/logistic_regression.ipynb` | Manual logistic-regression experiments on the development split (5-fold CV): baseline, class weights, cut-offs, regularization C, log income and PCA. Reads `loans_model.parquet` from `load_clean_data.ipynb` |
| `notebooks/grid_search_gpu.ipynb` | cuML grid search on a Colab GPU: 180 settings × 5 folds × 19 cut-offs; results in `teammate_classification/grid_search_results.csv` |
| `teammate_classification/classification_oof_scores/` | Out-of-fold risk scores for the 621,020 development loans from the three chosen models, and the notebook that made them |
| `teammate_classification/streamlit_dashboard/` | Dashboard 1 (Streamlit, Diljot Singh): the three models, cost by cut-off, and model performance (ROC, precision–recall, confusion matrix, score distribution). `borrower_classification.html` is the standalone interactive export |
| `notebooks/11_test_explain_benchmark.ipynb` | Rebuilds the team's pipeline on CPU and checks it against the GPU scores; test-set results on the 155,256 held-back loans; feature importance; per-applicant explanations; benchmark against LendingClub's grade. Figures in `ml_vizs_images/final01`–`final06` |
| `outputs/results_final.json` | The numbers from notebook 11 |
| `outputs/test_predictions_final.parquet` | Test loans with risk score, outcome, key features and reasons (feeds dashboard 2) |
| `outputs/final_feature_importance.csv`, `outputs/final_odds_ratio_per_sd.csv` | Permutation importance and odds ratios per standard deviation |
| `outputs/saving_by_purpose_term.md` / `.csv` | Saving vs. approving everyone for every loan purpose × term (dashboard 2's KPI at cut-off 0.70) |
| `dash_dashboard/app.py` | Dashboard 2 (Plotly Dash, Dhruvin Patel): loan risk explorer with a cut-off slider, purpose / term / grade filters, cost curve, outcomes per 1,000 applicants, risk groups, grade comparison and the riskiest loans. `loan_risk_explorer.html` is the standalone interactive export |
| `ml_vizs_images/` | ML figures used in the report and slides |

Elsewhere in the repo: Dashboard 3 (Tableau, Jabez Williams) is in `midterm-code and output/tableau_dashboard/`; the GPU vs CPU EDA is in `midterm-code and output/gpu_vs_cpu_eda/`; the report and recap slides are in `final-report and presentation/`.

## Run

The cleaned input is `loans_clean.parquet` (776,276 finished loans × 76 columns), made by the midterm notebook `midterm-code and output/lending_club_1st_draft.ipynb`. It is not in git; put it at the repo root or point to it with `LC_CLEAN_PARQUET`. The Streamlit and Dash dashboards need only the files already in this folder. Run everything from the repo root.

```bash
jupyter nbconvert --to notebook --execute --inplace "final-code and output/notebooks/11_test_explain_benchmark.ipynb"
python "final-code and output/dash_dashboard/app.py"
python -m streamlit run "final-code and output/teammate_classification/streamlit_dashboard/app.py"
python "final-code and output/dash_dashboard/export_html.py"                               # rebuilds loan_risk_explorer.html
python "final-code and output/teammate_classification/streamlit_dashboard/export_html.py"  # rebuilds borrower_classification.html
```

Requires pandas, pyarrow, scikit-learn, matplotlib, plotly, dash and streamlit. The grid search and out-of-fold notebooks need a GPU with RAPIDS cuML (Colab T4).
