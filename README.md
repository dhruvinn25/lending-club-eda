# Who gets charged off? Predicting LendingClub loan charge-off

DATA 230 group project, Fall 2026 · Dhruvin Patel, Diljot Singh, Jabez Williams

**Question.** Using only what is known when a loan is issued, can we predict whether it will be charged off, and where does that save a lender money?

**Data.** LendingClub accepted loans, 2007 to 2018 Q4 (Kaggle, “Lending Club” dataset by wordsforthewise): 2,260,701 loans × 151 columns. After cleaning: 776,276 finished loans, 15.2% charged off.

## Part A: cleaning and EDA (mid-presentation)

| File | What it is |
|---|---|
| `lending_club_1st_draft.ipynb` | Cleaning, EDA and decision table. Saves `loans_clean.parquet` and the Tableau extract |
| `log.md`, `decision_log.pdf` | Insights log and the reason for every cleaning decision |
| `midterm_workbook.twbx`, `midterm.twb` | Tableau dashboard ("Dashboard 1"), also the final project's Dashboard 3 |
| `LendingClub_Mid_Presentation.pptx` | Mid-presentation slides |

## Final: machine learning and dashboards

Everything is in [`final/`](final/README.md):

- **Model:** logistic regression (PCA, balanced class weights), tuned by GPU grid search. Three settings were kept for three goals: lowest cost, a middle ground, and catching at least 80% of defaults.
- **Manual experiments (baseline, class weights, cut-offs, C, log income, PCA):** `final/teammate_classification/logistic_regression.ipynb`
- **Test-set results, feature importance, explanations and the grade benchmark:** `final/notebooks/11_test_explain_benchmark.ipynb`
- **Technical report (IEEE format):** `LendingClub_Technical_Report.pdf`

### The three dashboards

| Dashboard | Tool | Built and presented by | Location |
|---|---|---|---|
| 1. Model comparison: three tuned models, cost by cut-off, ROC / precision–recall, confusion matrix | Streamlit | Diljot Singh | `final/teammate_classification/streamlit_dashboard/` |
| 2. Loan Risk Explorer: held-out test loans, cut-off slider, purpose / term / grade filters | Plotly Dash | Dhruvin Patel | `final/dash_dashboard/` |
| 3. Portfolio risk overview: KPIs, state map, charge-off by grade, FICO × DTI, purpose | Tableau | Jabez Williams | `midterm.twb`, `midterm_workbook.twbx` ("Dashboard 1") |
- **GPU vs CPU EDA (RAPIDS cuDF vs pandas, Colab):** `final/notebooks/12_gpu_vs_cpu_eda_colab.ipynb`
- **ML figures:** `figures/ml/`

## Run

The raw CSV (`accepted_2007_to_2018Q4.csv`, 1.6 GB) and `loans_clean.parquet` are not in git. Download the CSV from Kaggle into the repo root and run the Part A notebook to create `loans_clean.parquet`. Then, from the repo root:

```bash
python final/dash_dashboard/app.py                                         # http://127.0.0.1:8050
python -m streamlit run final/teammate_classification/streamlit_dashboard/app.py   # http://localhost:8501
```

Requires pandas, pyarrow, scikit-learn, matplotlib, seaborn, plotly, dash and streamlit.
