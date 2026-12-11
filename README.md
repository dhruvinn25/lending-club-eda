# LendingClub: predicting charge-off risk

DATA 230 · Fall 2026 · Dhruvin Patel, Diljot Singh, Jabez Williams

Cleaning and exploratory analysis of LendingClub accepted loans, followed by logistic-regression experiments, GPU tuning, model explanations and interactive dashboards. The cleaned cohort contains 776,276 completed loans.

## Start here

- **Read the report:** [IEEE technical report](final-report%20and%20presentation/LendingClub_Technical_Report.pdf).
- **View the dashboards:** download the HTML files in [Three dashboards](Three%20dashboards), then double-click to open them in a browser. They work offline without Python or a server. GitHub's file preview does not run them.
- **View Tableau:** open [midterm_workbook.twbx](midterm-code%20and%20output/tableau_dashboard/midterm_workbook.twbx) in Tableau. The workbook's dashboard is named “Dashboard 1”.

## Folder guide

| Folder | Contents |
|---|---|
| [midterm-code and output](midterm-code%20and%20output) | Cleaning/EDA notebook, Tableau workbooks, and `gpu_vs_cpu_eda/` with the RAPIDS-versus-pandas notebook and saved results. |
| [midterm-report and presentation](midterm-report%20and%20presentation) | Midterm presentation, insights log (`log.md`) and cleaning decision log (`decision_log.pdf`). |
| [final-code and output](final-code%20and%20output) | `notebooks/` for modeling; `outputs/` for held-out results and predictions; `ml_vizs_images/` for charts; dashboard source code and development scores. |
| [final-report and presentation](final-report%20and%20presentation) | Final IEEE report. |
| [Three dashboards](Three%20dashboards) | Browser-ready HTML copies of the Streamlit model comparison (Diljot Singh) and Plotly Dash Loan Risk Explorer (Dhruvin Patel). The third dashboard is Tableau (Jabez Williams), linked above. |
| [src](src) | Shared configuration and chart styling. |

## Finding the code

Within `final-code and output/notebooks/`, follow this order:
1. `load_clean_data.ipynb` — prepare the model dataset.
2. `logistic_regression.ipynb` — baseline and manual experiments.
3. `grid_search_gpu.ipynb` — GPU hyperparameter search.
4. `11_test_explain_benchmark.ipynb` — held-out evaluation, explanations and comparison with LendingClub grades.

`final-code and output/teammate_classification/` holds `grid_search_results.csv`, the Streamlit source (`streamlit_dashboard/`), and `classification_oof_scores (for ROC curves)/`. That last folder contains the GPU scoring notebook and five-fold development predictions for all three models, used for ROC/precision–recall curves and threshold comparisons. The Dash source is in `final-code and output/dash_dashboard/`.

The raw CSV and cleaned/model input Parquet files are not included. Obtain the raw LendingClub CSV and run the cleaning/preparation notebooks to recreate them; `LC_CLEAN_PARQUET` can point to an existing cleaned file for the final evaluation. Saved outputs and the HTML dashboards can be inspected without retraining.
