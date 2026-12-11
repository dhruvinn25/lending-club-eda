# LendingClub classification — no input datasets; saved GPU results included

This is a COPY of the main Data-230 classification workflow, not the full project or a final submission. It contains exactly three notebooks, the existing Streamlit dashboard source/dependency/config files, the original GPU grid-search CSV, and the complete original charged-off OOF results run. **No input datasets are included; saved GPU results are included.** The OOF CSV/Parquet and checkpoint tables are generated results, not training-input feature datasets; they do contain row positions, target labels and scores. No affordability experiment, grade-comparison analysis, forecasting workflow, exploratory logistic-regression notebook, EDA notebook, fitted models, environments, caches or duplicate downloaded result ZIPs are included.

**Start here:** to view the existing dashboard, install its dependencies and follow the dashboard command below: its original CSV is already included, so no data supply or GPU rerun is needed. To build later score-based charts, use the included OOF CSV or Parquet directly without rerunning training. Only rerunning the preparation/GPU notebooks requires external input datasets described in `INPUTS_REQUIRED.md`. No result is synthesized. All paths below are relative to this extracted folder, not to the original project.

## Files and roles

1. `ML/load_clean_data.ipynb`: local selected-column preparation. Reads `../loans_clean.parquet` from working directory `ML`; excludes the agreed 23 columns and exports `ML/loans_model.parquet` (historical output: 776,276 rows, 52 predictors plus `charged_off`). It does not create the cleaned source dataset, scale, encode or fit a model.
2. `ML/grid_search_gpu.ipynb`: one self-contained Colab GPU code cell for cuML logistic-regression search, numeric PCA and threshold comparison. Downloads `grid_search_results.csv`.
3. `ML/classification_oof_scores/charged_off_oof_gpu.ipynb`: two Colab GPU code cells, setup then score generation; five-fold development OOF scores for three frozen configurations of the SAME algorithm. It does not load the grid CSV at runtime.
4. `ML/streamlit_dashboard/app.py`: classification chart, saved CV metrics table and hypothetical error-cost chart with a cost-only default-rate slider. Reads only `ML/grid_search_results.csv`; no fitting or OOF input. Original plotting-builder scripts are NOT needed at runtime.
5. `docs/DATA230_Lecture13_DimensionReduction_PCA.pdf`: copied requirement/rubric reference. See physical PDF pages 3–15.

`FILES.md` lists every shipped file. `COPY_MANIFEST.json` records source/copy SHA-256 hashes and the one output-only sanitization. No original file was edited.

## Included original saved GPU results

- `ML/grid_search_results.csv`: **3,420 candidate/threshold rows**, from 180 configurations × 19 thresholds (900 five-fold fits, not 3,420 separate fitted models). Columns retain settings, mean CV metrics, cost and fit diagnostics; original row order is preserved. The dashboard uses rows 117 / 1997 / 2520 (zero-based).
- `ML/classification_oof_scores/charged_off_oof_20261127T030506Z_2d889fed/`: **57 files total**: all 56 files listed in its original `manifest.json`, plus that manifest itself. Includes `oof_scores.csv`, `oof_scores.parquet`, `metadata.json`, `fits.json`, `preprocessing.json`, `progress.json`, 30 checkpoint tables and 20 native/preprocessing logs. No duplicate external ZIP is shipped.
- The two main OOF files represent the same **621,020 development rows × 7 columns**: `model_dataset_position` (position in the model dataset, not a borrower account ID), `training_order_id` (development order), `charged_off` (observed target), `fold`, `conservative_score`, `middle_score`, `high_recall_score`. Each development row has one held-out score per configuration across five folds; the **155,256 reserved holdout rows are not exported or evaluated**. No input feature matrix is shipped.

### Three frozen logistic-regression configurations

| Result label / dashboard label | C | tol | Provenance cutoff | Original CSV row |
|---|---:|---:|---:|---:|
| conservative / 2.5:1 cost winner | 1 | 1e-6 | 0.70 | 117 |
| middle / middle ground | 0.1 | 0.001 | 0.60 | 1997 |
| high_recall / high recall | 10 | 1e-6 | 0.40 | 2520 |

All three use L2, balanced class weights and numeric PCA variance 0.99. They are configurations of one algorithm, not three algorithms. OOF cutoffs are historical provenance: the files contain continuous positive-class scores, not thresholded prediction labels. `charged_off` is the observed target, so the original metadata phrase “No labels” must not be read as absence of ground truth. Balanced-weight scores are **uncalibrated**, not certified population default probabilities. No fitted estimator, fitted preprocessing objects, full-development refit or new-borrower prediction pipeline is included. The saved evidence permits score-based analysis, not feature-level explanations by itself; no new curves have been generated in this update.

## Prerequisites

### Local preparation

Use a project-local Python environment and Jupyter kernel. The instructions below are **Windows PowerShell** commands, not Git Bash commands. Use an available supported Python installation; no absolute interpreter path or pre-existing `.venv` is assumed. Commands are setup instructions, not installations performed for this handoff. Local preparation package versions are not pinned or newly runtime-tested here.

From the extracted bundle root:

```powershell
python -m venv .venv-prep
& .\.venv-prep\Scripts\python.exe -m pip install pandas pyarrow scikit-learn jupyterlab ipykernel
& .\.venv-prep\Scripts\python.exe -m ipykernel install --sys-prefix --name lending-prep --display-name "LendingClub preparation"
Set-Location .\ML
& ..\.venv-prep\Scripts\python.exe -m jupyterlab
```

Choose **LendingClub preparation** as the loader's notebook kernel. Its working directory must be `ML` (the notebook's own directory); a root-directory kernel would resolve `../loans_clean.parquet` incorrectly. Jupyter provides `display`; pandas styling also needs Jinja2 (provided by the Jupyter installation). Have enough RAM/disk for the full dataset and model export; no measured minimum is claimed.

### GPU notebooks

Open each notebook in a fresh Google Colab runtime with an NVIDIA GPU selected. Upload data only if you have permission to send it to Colab; nothing in this handoff uploads local files automatically. Follow the notebook's own setup checks rather than trying to install Windows cuML locally.

The embedded setup explicitly checks Python 3.11–3.14, CUDA toolkit 12.2+ or 13, GPU compute capability >=7.0, and installs the matching `cuml-cu12`/`cuml-cu13` 26.10 package if needed. This describes copied code, not a newly verified claim about today's Colab service. NumPy, pandas, scikit-learn, PyArrow, CuPy, matplotlib (grid chart), IPython and Colab support are needed. The cell installs pandas/scikit-learn/PyArrow only if missing and relies on the standard Colab environment for other support packages. A saved successful source run used Python 3.13.16, cuML 26.10, CuPy 14.0.1, pandas 3.0.6 and scikit-learn 1.6.1 on a T4. Runtime/library changes can affect reproduction.

If setup asks for a restart, restart that Colab session and rerun setup before computation. A different already-imported cuML requires a restart. Stop on any setup, input-hash, class-order or coverage guard; do not disable safeguards. No CPU model fallback is supplied. Dense preprocessing and PCA run on CPU and can require substantial host RAM even with a GPU. Timing estimates in notebook prose are not guarantees.

## Optional expensive notebook rerun order — not needed to use saved results

1. **Supply cleaned input locally.** Put the separately obtained original `loans_clean.parquet` at the bundle root. It must match the loader's expected schema, engineered columns and row order. This bundle does not implement raw-data cleaning. If you already have the exact original `loans_model.parquet`, preserve it separately before generating anything.
2. **Run loader locally.** Open `ML/load_clean_data.ipynb` with working directory `ML`, then run its nonempty cells top to bottom. Check the selected-column export and target. Output is `ML/loans_model.parquet`; the source cleaned file remains unchanged. Running the preview cells now will display real example values locally.
3. **Run grid search on Colab GPU.** Open `ML/grid_search_gpu.ipynb`; run its single nonempty code cell and upload `loans_model.parquet` when prompted. Exact Colab destination: `/content/loans_model.parquet`. In a reused runtime the grid cell reuses an existing file without the OOF notebook's hash guard, so use a fresh session and verify the file you upload. Save the completed CSV download as `ML/grid_search_results.csv` in the local extracted bundle. Do not sort or rewrite its row order. There are 180 fitted configurations, five folds (900 fits), and 19 scored thresholds per configuration (3,420 CSV combinations). A threshold is not another fit.
4. **Preserve search identity.** Back up the included original CSV before saving any rerun output.  The copied dashboard freezes an original shortlist and asserts the middle configuration is at zero-based CSV row 1997; its table reads rows 117/1997/2520. The OOF shortlist is also frozen, not chosen afresh from your new CSV. For exact historical presentation, retain the included original CSV. A fresh search may change rankings/numerics/order and fail dashboard assertions; do not relabel a changed shortlist as the original. Reconciliation would require a separately reviewed code change, not disabling assertions.
5. **Generate raw OOF scores on Colab GPU.** Open `ML/classification_oof_scores/charged_off_oof_gpu.ipynb` in a fresh GPU session. Run setup first, then the score-generation cell. Upload the SAME model file to `/content/loans_model.parquet`. No companion `.py`, config JSON or grid CSV upload is required. **Exact file SHA-256 is mandatory:**

   `161cfeeab8db7c1c6b790874ec776266936ce4ff2153f1f31bdc1baab2af35a2`

   A logically identical Parquet regenerated with another writer/version may have different bytes and fail. Exact OOF reproduction therefore requires obtaining the original matching `loans_model.parquet` externally if step 2 does not recreate these bytes. Do not bypass the guard or claim that any clean export will work. To check in PowerShell: `Get-FileHash .\ML\loans_model.parquet -Algorithm SHA256`.
6. **Keep downloaded OOF evidence separate.** The cell creates a unique `/content/classification_oof_results/charged_off_oof_<run>/` and downloads its ZIP. Save/extract it under `ML/classification_oof_scores/` in a uniquely named run folder, without overwriting the notebook or original evidence. The logical table has development row positions, training order, target, fold and three continuous scores; CSV/Parquet contain the same table. Checkpoints, metadata, native logs and a result manifest accompany it. Reruns do not resume. Inspect native optimizer logs, not just Python warnings. The complete original run is already shipped at `ML/classification_oof_scores/charged_off_oof_20261127T030506Z_2d889fed/`; use its scores for later curve/threshold chart work without another GPU run. New runs must remain separate. OOF files are not consumed by the current dashboard.
7. **Run the dashboard locally using the included CSV (independent of steps 1–6).** Neither input datasets nor OOF generation are prerequisites for this dashboard. In PowerShell, return to the extracted bundle root and run:

```powershell
Set-Location .\ML\streamlit_dashboard
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

   Open `http://127.0.0.1:8501`. Start from the dashboard directory so `.streamlit/config.toml` is found. The app locates its CSV using `__file__`, one directory above, independent of the shell working directory. Stop with Ctrl+C. If port 8501 is occupied, choose another free port explicitly. No public deployment/tunnel is included. `requirements.txt` pins direct Streamlit/Plotly dependencies; `requirements-lock.txt` preserves the source environment's full pinned list. Neither was reinstalled or tested on a new machine for this packaging task. If pins are unavailable/incompatible, record the error and agree on an environment change instead of silently substituting versions.

## Experiment meaning and limitations

- Target: `charged_off=1` versus `0=Fully Paid`. Seed-42 stratified 80/20 split; five shuffled seed-42 development folds. Historical split: 621,020 development and 155,256 reserved-test rows. Test rows are not evaluated by these notebooks. Freeze selection and thresholds before a separately authorized final-development refit and one final holdout evaluation.
- Numeric preprocessing applies income log10, scaling and numeric-only PCA; categorical all-category one-hot indicators bypass PCA. Learned preprocessing is fold-local. This does not repair inherited full-data EDA imputation/feature-selection limitations. The loader's recommendation Markdown is historical context; its export code is the implemented selection and does NOT itself log-transform income.
- Grid objective uses $4,977.14 per missed default and $2,296.85 per rejected good borrower. These constants are embedded in source; the Markdown reference to `ML/cost_analysis/cost_parameters.json` is provenance, not a runtime file dependency. That directory is intentionally absent.
- The dashboard re-ranks using a 2.5:1 assumed-cost ratio ($5,742.125 versus $2,296.85), not the original grid's loss ratio. Its slider changes only a hypothetical population mix, not the trained model or first chart. This is a cost scenario, NOT forecasting, validated population drift, affordability or net profit.
- OOF configurations: conservative C=1/tol=1e-6/cutoff .70, middle C=.1/tol=.001/cutoff .60, high-recall C=10/tol=1e-6/cutoff .40; all L2/balanced/numeric PCA .99. Cutoffs are provenance only in OOF generation. These are three configurations of logistic regression, not three algorithms. Weighted scores are not automatically calibrated population default probabilities. Further selection on already-selected development OOF evidence is not independent test evaluation.
- No persisted fitted estimator/preprocessing pipeline is included or exported by these runs. Raw OOF scores support future score-based plots, not new-borrower inference or feature perturbation/explainability by themselves.

## Historical saved outputs versus this verification

The two GPU notebook files are byte-identical copies, including saved summary output and plots. Their Markdown still contains stale authoring-time statements such as “not yet run”; saved source outputs show a completed 3,420-row grid export and a completed 15-fit OOF run. Included OOF `metadata.json`/`fits.json` record completion of 15 fits and 10 native line-search attention warnings; convergence is not certified. The grid's saved logs also contain optimizer warnings. Saved evidence is not a fresh run.

The loader copy differs only by clearing saved example-value displays/execution counts in zero-based cells 1 and 6, so observed field values are not carried in its saved previews. All notebook cell sources and computation are unchanged; its saved export-count summary remains. Notebook summary metrics, plots, configuration constants and runtime logs are retained alongside the explicitly included standalone GPU results. All previously shipped notebook/dashboard/config/dependency/rubric bytes are unchanged, including the loader preview clearing. Originals are unchanged. No model training, package installation, public upload or GPU computation was performed for this update. A focused Streamlit AppTest using an existing local environment rendered both charts and exercised the default-rate slider at 25%, with no app exceptions. This is not a fresh-machine install or browser/server test. CSV/Parquet logical equality, OOF dimensions and fold coverage were checked; all 56 OOF manifest-listed hashes/byte counts and the additional manifest file were verified. Packaging checks cover the explicit allowlist, protected source hashes, copy hashes, ZIP CRC and every archived byte hash.

## Course requirements and remaining submission work

Source: included Lecture 13 PDF, physical pages 3–15 (November 13, Fall 2026). This is a scoped handoff, **not certification that the full rubric is met**.

- **Page 3:** December 4, 2026 in-class presentation, 20 minutes plus 5 minutes Q&A. Slides, technical report, code and everything else due on Canvas December 4 at 11:59 pm; the slide does not specify a timezone. Presentation component: 70 points (20 submission/dashboards + 50 quality).
- **Pages 4 and 6:** at least one predictive analysis, at least six meaningful ML-result visuals, interpretation and goal-related insights; full-credit rubric includes feature importance and AI/model explainability. Classification is the selected predictive task; neither forecasting nor multiple algorithms is mandated here. This bundle provides a classification workflow, NOT a complete six-visual/explainability deliverable. OOF curve generation is deferred; feature importance/explainability is not implemented here.
- **Pages 5 and 7:** two final interactive dashboards/web apps, different course-covered tools, neither reused from the midterm. Two final presenters must differ from the midterm-dashboard presenter. Across midterm plus final: three dashboards, three tools, three presenters; each visualizes ML results. This bundle contains ONE Streamlit app with two charts, not two dashboards. Confirm the group's midterm tool/presenter and produce the other final dashboard separately.
- **Pages 9–11:** IEEE journal-format report using the provided Word/LaTeX template; 250-word abstract; introduction/references; dataset/processing with before/after-cleaning visuals; EDA with at least six meaningful goal-related visuals and how it informed ML; methods/rationale, metrics and at least six ML visuals including performance, feature importance and explainability; strengths/limits/insights; all three dashboard screenshots and decision/storytelling role; conclusion/future work; references and AI-use acknowledgement; appendix with collaborative-writing version-history/contribution/revision screenshots. None of that report, EDA or collaboration evidence is bundled.
- **Pages 6–8 presentation-quality points:** complexity 10, ML/insights 15, dashboard design 15, storytelling/presentation 5, Q&A 5. Prepare a defensible story and answers; code alone cannot satisfy delivery/Q&A.
- **Pages 12–14 report points:** dataset/problem complexity 10, processing/EDA 15, ML/explainability 15, dashboard integration 10, quality/professionalism 10 (60 total). Full-credit EDA explicitly includes RAPIDS GPU EDA compared against CPU EDA; GPU classifier training does NOT establish that comparison. That EDA evidence is outside this bundle. Complexity's full-credit example is >=50K rows AND >=20 features plus meaningful messy-data cleaning/problem motivation; saved row/column counts alone do not establish the rest.
- **Page 15:** original work, meaningful goal-linked visuals, professional reproducibility and attribution; unattributed copying can earn zero for the section. Retain dataset/library/online-resource references and disclose AI help according to course instructions. No submission or public upload has occurred.
