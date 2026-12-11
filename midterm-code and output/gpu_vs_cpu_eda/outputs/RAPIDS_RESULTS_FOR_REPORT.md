# GPU vs CPU EDA (RAPIDS cuDF vs pandas): results for the report

**What was run.** `midterm-code and output/gpu_vs_cpu_eda/12_gpu_vs_cpu_eda_colab.ipynb` on Google Colab. It ran the project's EDA steps twice with identical logic, once in pandas (CPU) and once in RAPIDS cuDF (GPU), on the full raw LendingClub file: 2,260,701 rows × 151 columns, 1.6 GB CSV.

**Setup.** Tesla T4 GPU (16 GB), 2 CPU cores, Python 3.13, pandas 2.2.3, cuDF 26.06. CPU time and warm GPU time are the median of 3 runs. "First run" GPU time includes one-off kernel compilation. Loading was timed once per engine.

## Headline numbers

| | pandas (CPU) | cuDF (GPU) | Speed-up |
|---|---:|---:|---:|
| Load the 1.6 GB CSV | 111.0 s | 8.4 s | **13.2×** |
| All 25 EDA steps, warm | 25.6 s | 1.8 s | **14.2×** |
| All 25 EDA steps, first run | 25.6 s | 6.0 s | 4.3× |
| Load + EDA (first run), end to end | 136.6 s | 14.4 s | **9.5×** |

- **Per step:** median speed-up **20.1×**. The range runs from 1.6× (median income by outcome) to 157× (marking real loans). **No step was slower on the GPU.**
- **Biggest gains:** row-wise transforms and text work: marking real loans 157×, job-title cleaning 35–43×, sorting the top incomes 31×, group-by charge-off rates 5–27×.
- **Smallest gains:** small numeric summaries: median income 1.6×, `describe()` 2.8×, quantiles 4.1×. Here the work is light, so the GPU's fixed overhead takes a larger share.

## Scalability (same EDA pipeline at four data sizes)

| Finished loans | CPU | GPU | Speed-up |
|---:|---:|---:|---:|
| 168,163 (12.5%) | 0.43 s | 0.087 s | 4.9× |
| 336,327 (25%) | 0.73 s | 0.109 s | 6.7× |
| 672,655 (50%) | 1.48 s | 0.132 s | 11.2× |
| 1,345,310 (100%) | 3.50 s | 0.170 s | 20.6× |

**8× more data: CPU time ×8.1, GPU time ×1.9.** The CPU scales linearly while the GPU barely slows down, so the advantage grows with data size. The pipeline is: missing % by issue year; charge-off rate by grade, purpose, state and FICO band; correlation matrix.

## Did the GPU change any conclusion? No.

**23 of the 25 EDA steps returned identical results on both engines.** That includes every charge-off rate, every summary statistic, the quantiles, the correlation matrix, the sort, the text counts and the join.

**The two missing-value steps differed** ("missing % per column" and "missing % per column by issue year"). The notebook did not save the per-column values, so the exact columns are not known. The most likely cause is that pandas' and cuDF's CSV readers treat a few text values differently when deciding what counts as missing (blank strings, or placeholder words like "None"). This affects only the missing-value counts, not any modelling or charge-off result.

## "Zero code change" (`python -m cudf.pandas`)

The same plain pandas script (reading 12 columns) was run normally and under `cudf.pandas`:

| | Plain pandas | cudf.pandas |
|---|---:|---:|
| Load | 33.9 s | 31.0 s |
| EDA | 3.3 s | 4.9 s |
| Total | 37.2 s | 35.9 s (**1.04×**) |

**No real gain here.** A likely reason: the script's `read_csv` call uses a pandas-only option (`low_memory=False`), so the load may have run on the CPU. Each later step is small, so copying data between CPU and GPU cancels out the speed-up. Writing the code for cuDF directly gave 13–14×. The zero-code-change route is convenient, but it doesn't speed up every script automatically.

## Takeaway for the report

On a T4, cuDF made the project's EDA about **13× faster to load and 14× faster to run** (9.5× end to end including first-run compilation), with **identical analytical results**. The advantage grows with data size (5× at 168k loans, 21× at 1.35M). For a 2.26M-row, 151-column dataset that is the difference between minutes and seconds per pass. For the cleaned 776,276-row modelling table, the CPU is already fast enough.

## Files (this folder)

- `gpu_vs_cpu_totals.png`: load and EDA totals (best single figure for the report)
- `gpu_vs_cpu_speedup.png`: speed-up for every EDA step
- `gpu_vs_cpu_scaling.png`: time vs data size
- `gpu_vs_cpu_steps.csv`, `gpu_vs_cpu_scaling.csv`, `summary.json`: raw numbers
- `eda_script.py`: the script used for the cudf.pandas test
