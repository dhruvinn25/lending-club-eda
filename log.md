# Insights log: LendingClub loan default project

A running record of what each step of the analysis found and what it means for the next step. Decisions and the options behind them are kept separately in `decision_log.pdf`.

- **Notebook:** `lending_club_1st_draft.ipynb`
- **Data:** `accepted_2007_to_2018Q4.csv` (LendingClub accepted loans, 2007 to 2018)
- **Goal:** predict whether a loan ends up Charged Off or Fully Paid, using only what was known at application
- **Last updated:** October 9, 2026, after Stage 6, Steps 12 and 13 (all six EDA stages done: 776,276 loans, 76 columns, 52 features)

---

## Stage 1, Step 1: Inspect the raw data

**What we did:** looked at the shape, first and last rows, column types, non-null counts and the numeric summary.

| Fact | Value |
|---|---|
| Rows | 2,260,701 |
| Columns | 151 |
| Numeric columns | 113 |
| Text columns | 38 |

**Insights**

- **`describe()` hides nothing.** It returns 113 columns, the same as the number of numeric columns, so no numeric column is being silently skipped.
- **The file contains rows that are not loans.** The last two rows are summary lines ("Total amount funded in policy code..."), and most columns have 2,260,668 values, 33 fewer than the row count.
- **`id` is stored as text.** The non-loan rows put text into a column of numbers.
- **`member_id` is completely empty** and `policy_code` has the same value on every loan.
- **`funded_amnt` nearly duplicates `loan_amnt`.** Their averages are $15,041.66 and $15,046.93.
- **Several text columns are really numbers or dates:** `term`, `emp_length`, `issue_d`, `earliest_cr_line`, `last_pymnt_d`, `next_pymnt_d`, `last_credit_pull_d`.
- **A block of columns is filled on only 1,394,539 loans,** all by the same amount, which pointed to fields added to the data partway through (confirmed in Step 3).

**What it means for later steps:** every item above became a check in Step 2.

---

## Stage 1, Step 2: What is broken?

**What we did:** ran six checks on the raw data without changing it.

| Check | Result |
|---|---|
| Junk rows | 33 rows that are not loans; only `id` holds a value |
| Columns with no information | `member_id` (empty); `policy_code`, `hardship_type`, `deferral_term`, `hardship_length` (one value each) |
| Duplicates | 0 repeated ids; 0 identical loans once `id` and `url` are ignored |
| Numbers and dates stored as text | `term` has two values with a leading space; `emp_length` has 11 text levels; all five date columns are in `Mon-YYYY` form with 0 exceptions |
| Stand-in values in text columns | `home_ownership` has ANY (996), OTHER (182), NONE (54) |
| Impossible numbers | `dti` of 999 (135 loans) and -1 (2 loans); `dti` above 100 (2,561); zero income (1,667); `revol_util` above 100% (7,343) |

**Insights**

- **The junk rows are scattered through the file, not only at the bottom.** They sit at 16 places, each a pair of "Total amount funded" lines, plus one "Loans that do not meet the credit policy" header. The file is several LendingClub exports stacked together, so looking at the last rows alone finds only 2 of the 33.
- **`emp_length` is missing on 146,907 loans (6.5%).** That is in the "impute carefully" band.
- **Placeholder values hide a little missing data in `dti`.** The reported missing rate is 0.077%; counting 999 and -1 as missing makes it 0.083%. The effect is real but small.
- **Most "suspicious" dollar values are legitimate.** A balance of exactly $999 or $9,999 is a normal amount.
- **Two columns top out at 999 months** (`mo_sin_old_il_acct`, `mo_sin_old_rev_tl_op`), which looks like a placeholder on 3 loans.

### Follow-up: zero income and very high `dti`

| Group | Loans | Application type |
|---|---|---|
| `dti` above 100 | 2,561 | all Joint App |
| Zero annual income | 1,667 | all Joint App |
| Both at once | 0 | n/a |

- **These are not errors.** Every one is a joint application, where the individual applicant's income and `dti` are not the figures the loan was judged on.
- **Zero income explains the missing `dti`:** 1,659 of the 1,667 zero-income loans have no `dti`.
- **Action (decision D3):** for joint applications, use `annual_inc_joint` and `dti_joint` in place of the individual figures, and keep `application_type` as a feature.
- **Consequence:** the joint columns are about 95% empty but must not be dropped until the combined columns are built.

### Follow-up: `home_ownership` small groups

| Value | Loans | Years they appear | Finished loans |
|---|---|---|---|
| ANY | 996 | 2014 to 2018, almost all 2016 to 2018 | 286 |
| OTHER | 182 | 2008 to 2012 | 144 |
| NONE | 54 | 2007, 2008, 2012, 2017 | 48 |

- **They are artifacts of the application form changing over time,** and together they are only 478 finished loans.
- **Proposed action (not yet confirmed):** merge them into a single OTHER category.

---

## Stage 1, Step 3: Pre-cleaning visuals

**What we did:** drew the missing rate per column (in detail and grouped by family) and the loan-status distribution, all on the raw data.

### Missing values

| Columns with | Count |
|---|---|
| No missing values | 38 |
| Under 5% missing | 50 |
| 5% to 30% missing | 5 |
| Over 30% missing | 58 |

| Family of columns | Columns | Missing | Why it is empty |
|---|---|---|---|
| Hardship plan fields | 14 | 99.5% | Only filled for borrowers on a hardship plan |
| Debt settlement fields | 6 | 98.5% | Only filled for settled loans |
| Empty identifier and optional free text | 2 | 94% to 100% | `member_id` is empty; `desc` is optional |
| Second applicant and joint fields | 16 | 95% to 98% | Only filled for joint applications |
| Months since last delinquency or record | 5 | 51% to 84% | Blank means the event never happened |
| Next payment date | 1 | 59.5% | Finished loans have no next payment |
| Newer credit-bureau fields | 14 | 38% to 47% | Not collected in the early years |
| Other borrower and credit fields | 5 | 6% to 13% | Ordinary missing values |

**Insights**

- **58 of 151 columns are more than 30% empty, almost all for structural reasons.** The field does not apply to that loan; the data is not randomly lost.
- **The "newer fields" explanation is confirmed.** `open_acc_6m` is 100% missing for every issue year from 2007 to 2014, 94.9% in 2015, and 0% from 2016 on.
- **Different reasons call for different treatment.** "The event never happened" is information; "not collected yet" is not.
- **The 63-bar chart is the detailed evidence; the grouped chart is the one for the slides.**

### Loan status

| Status | Loans | Share |
|---|---|---|
| Fully Paid | 1,076,751 | 47.6% |
| Current | 878,317 | 38.9% |
| Charged Off | 268,559 | 11.9% |
| Late (31-120 days) | 21,467 | 0.9% |
| In Grace Period | 8,436 | 0.4% |
| Late (16-30 days) | 4,349 | 0.2% |
| Does not meet the credit policy: Fully Paid | 1,988 | 0.1% |
| Does not meet the credit policy: Charged Off | 761 | 0.0% |
| Default | 40 | 0.0% |

**Insights**

- **Only two statuses are a final outcome for a normal loan:** Fully Paid and Charged Off.
- **Current, Late and In Grace Period loans are still open.** Their status is a snapshot at the time the data was captured, and they can still go either way.
- **Among finished loans the charge-off rate is 20.0%,** a class imbalance of about 4 to 1.

Status meanings are from general knowledge of LendingClub reporting and should be confirmed against the data dictionary.

---

## Stage 1, Step 4: Define the target

**What we did:** kept only Fully Paid and Charged Off loans in a new data frame (`loans`), created the 0/1 target column `charged_off`, rechecked missing rates, and looked at the effect year by year. The raw data frame (`df`) is untouched. This applies decision D4.

### The target

| | Loans |
|---|---|
| Rows before (raw data) | 2,260,701 |
| Rows after (finished loans) | 1,345,310 |
| Rows removed | 915,391 |

| `charged_off` | Loans | Share of finished loans |
|---|---|---|
| 0 = Fully Paid | 1,076,751 | 80.0% |
| 1 = Charged Off | 268,559 | 20.0% |

### Missing rates after the filter

| Columns with | Raw data | Finished loans |
|---|---|---|
| No missing values | 38 | 46 |
| Under 5% missing | 50 | 21 |
| 5% to 30% missing | 5 | 26 |
| Over 30% missing | 58 | 58 |

**Insights**

- **`next_pymnt_d` is now 100% empty.** Drop it.
- **The 14 newer credit-bureau fields went from about 38% to about 60% empty** (`il_util` to 65%), because finished loans are mostly older loans. Drop them.
- **Joint columns are 98.1% empty among finished loans.** Only about 1.9% of the loans we keep are joint applications, so decision D3 affects a small slice.
- **The 5% to 30% band grew from 5 columns to 26, and all 21 new arrivals are detailed credit-bureau fields** (balances, credit limits, account counts and account ages such as `tot_cur_bal`, `total_rev_hi_lim`, `num_*`, `mo_sin_*`). They were under 5% missing in the raw data and now need careful imputation.
- **Eight columns became complete:** seven core credit-history columns and one borrower column went from under 5% missing to no missing values.
- **The over-30% band did not change:** the same 58 columns, none in and none out.

### Year by year

Share of each year's loans that are finished, and the charge-off rate among those finished loans:

| Issue year | All loans | Finished | Finished (%) | Charged off (% of finished) |
|---|---|---|---|---|
| 2007 | 603 | 251 | 41.6 | 17.9 |
| 2008 | 2,393 | 1,562 | 65.3 | 15.8 |
| 2009 | 5,281 | 4,716 | 89.3 | 12.6 |
| 2010 | 12,537 | 11,536 | 92.0 | 12.9 |
| 2011 | 21,721 | 21,721 | 100.0 | 15.2 |
| 2012 | 53,367 | 53,367 | 100.0 | 16.2 |
| 2013 | 134,814 | 134,804 | 100.0 | 15.6 |
| 2014 | 235,629 | 223,102 | 94.7 | 18.4 |
| 2015 | 421,095 | 375,545 | 89.2 | 20.2 |
| 2016 | 434,407 | 293,095 | 67.5 | 23.3 |
| 2017 | 443,579 | 169,300 | 38.2 | 23.1 |
| 2018 | 495,242 | 56,311 | 11.4 | 15.7 |

The same two rates split by loan term:

| Issue year | Finished (%), 36 months | Finished (%), 60 months | Charged off (%), 36 months | Charged off (%), 60 months |
|---|---|---|---|---|
| 2007 | 41.6 | n/a | 17.9 | n/a |
| 2008 | 65.3 | n/a | 15.8 | n/a |
| 2009 | 89.3 | n/a | 12.6 | n/a |
| 2010 | 92.5 | 90.8 | 9.9 | 21.0 |
| 2011 | 100.0 | 100.0 | 10.6 | 23.6 |
| 2012 | 100.0 | 100.0 | 13.6 | 27.7 |
| 2013 | 100.0 | 100.0 | 12.3 | 25.1 |
| 2014 | 100.0 | 82.9 | 13.7 | 31.1 |
| 2015 | 99.9 | 67.1 | 14.9 | 36.4 |
| 2016 | 71.8 | 54.8 | 19.8 | 36.4 |
| 2017 | 40.1 | 33.1 | 20.0 | 32.9 |
| 2018 | 12.0 | 10.0 | 13.2 | 22.6 |

"n/a" means no 60-month loans were issued that year.

**Insights**

- **60-month loans charge off about twice as often as 36-month loans** in the complete years (23.6% to 27.7% against 10.6% to 13.6%). Term is a strong candidate feature.
- **36-month loans are complete through 2015; 60-month loans are complete through 2013.** After that, a growing share is still open.
- **The incomplete years are biased.** A recent loan that is already "finished" either defaulted early or was paid off early. The 36.4% charge-off rate for 60-month loans from 2015 and 2016 is not a real default rate.
- **The 2007 to 2010 gaps are a different issue.** The missing loans there are almost certainly the "does not meet the credit policy" loans removed by decision D4 (about 2,750 by arithmetic, against 2,749 in the file). Not yet checked directly.

### Keep only loans old enough to have finished (decision D5)

**What we did:** added a rule on top of the status filter. A loan is kept only if its full term (36 or 60 months) had passed by the time the data was captured. This removes the biased recent years found above.

| Fact | Value |
|---|---|
| Data captured | March 2019 (the latest payment date in the file; 853,003 loans have a last payment in that month) |
| Latest loan issued | December 2018 |
| Finished loans before the rule | 1,345,310 |
| Loans kept | 776,276 (57.7%) |
| Loans removed | 569,034 |

| Loan term | Finished loans before | Kept | Removed | Last issue month kept | Charged off before | Charged off after |
|---|---|---|---|---|---|---|
| 36 months | 1,020,743 | 708,368 | 312,375 | March 2016 | 16.0% | 14.2% |
| 60 months | 324,567 | 67,908 | 256,659 | March 2014 | 32.4% | 25.3% |

| `charged_off` | Loans | Share of loans kept |
|---|---|---|
| 0 = Fully Paid | 658,666 | 84.8% |
| 1 = Charged Off | 117,610 | 15.2% |

**Insights**

- **The real charge-off rate is 15.2%, not 20.0%.** The 20% figure was inflated by recent loans that only counted as finished because they ended early. Every earlier mention of "20%" as the class imbalance should now read 15.2% (about 5.6 fully paid loans for each charged-off one).
- **The bias was strongest for 60-month loans:** their charge-off rate falls from 32.4% to 25.3% once the incomplete years are removed.
- **60-month loans are now a small part of the data:** 67,908 loans, 8.7% of what is kept, all issued between 2010 and March 2014.
- **The rule works.** Of all 785,915 loans in the kept age range, 98.8% are finished. The rest are the 2,749 "does not meet the credit policy" loans removed by decision D4 and about 6,900 loans still open past their original term.
- **60-month loans still charge off nearly twice as often** as 36-month loans (25.3% against 14.2%), so term remains a strong candidate feature.

**What it means for later steps**

- Missing rates have to be rechecked on the 776,276 loans before cleaning, because the kept loans are older and the bureau fields are emptier for older loans.
- Joint applications started late in the period, so very few are left. The effect of decision D3 should be recounted.
- Loans issued in the first quarter of 2016 sit right at the cutoff. Their charge-off rate (16.1%) is slightly above 2015's (14.9%), which may be a small leftover of the same bias.

These numbers were computed directly from the CSV with the same code that is in the notebook cell.

---

## Stage 1, Step 5: Clean the data

### Free-text and location columns (decision D6)

**What we did:** looked at the four text columns with many distinct values, on the 776,276 loans kept, and dropped two of them.

| Column | Distinct values | Values that appear once | Missing | Most common value | Decision |
|---|---|---|---|---|---|
| `emp_title` | 272,023 | 224,000 | 6.6% | Teacher (11,258) | Drop |
| `title` | 61,678 | 52,638 | 0.9% | Debt consolidation (330,469) | Drop |
| `zip_code` | 924 | 32 | 0% | 945xx (8,859) | Keep |
| `addr_state` | 51 | 0 | 0% | CA (118,049) | Keep |

**Insights**

- **`emp_title` is hand-typed and unusable as it stands.** The same job appears as "Registered Nurse", "RN", "Registered nurse", "registered nurse", "Rn", "rn" and "REGISTERED NURSE".
- **`title` repeats `purpose`.** The most common title for each purpose is that purpose in words ("Car financing" for `car`, "Medical expenses" for `medical`).
- **`zip_code` holds only the first three digits** (for example `945xx`), which is a postal area named after a city or region, not a full ZIP code.
- **Location carries signal.** Among the 402 ZIP areas with at least 500 loans, the charge-off rate runs from 8.7% to 21.3%, against 15.2% overall.
- **Charge-off rate by state** runs from 9.6% (Maine) and 9.7% (DC) to 18.9% (Mississippi) and 19.6% (Nebraska).
- **Count before comparing places.** Iowa has 7 loans and Idaho 214; 168 of the 924 ZIP areas have fewer than 100 loans.

**What it means for later steps**

- A map of charge-off rate by state works directly in Tableau and is a strong dashboard candidate.
- A three-digit ZIP map needs an outside lookup file joined to the data. It is optional, for the end if time allows, and would also count as a merge.

### Combined income and `dti` for joint applications (decision D3)

**What we did:** built `annual_inc_combined` and `dti_combined`, which take the joint figure for joint applications and the individual figure otherwise.

| | Loans | Share of loans kept |
|---|---|---|
| All loans kept | 776,276 | 100% |
| Joint applications | 1,627 | 0.21% |
| Income taken from the joint figure | 1,627 | 0.21% |
| `dti` taken from the joint figure | 1,624 | 0.21% |

| Problem | Using individual figures | Using combined figures |
|---|---|---|
| Loans with an income of zero | 8 | 0 |
| Loans with `dti` missing | 9 | 0 |
| Loans with `dti` above 100 | 22 | 0 |

**Insights**

- **Joint applications are now a tiny slice: 1,627 loans, 0.21% of the data.** They started late in the period, and the loan-age rule removed most of them (they were 5.3% of the raw file).
- **The fix still removes every problem value:** no zero incomes, no missing `dti`, no `dti` above 100 once the combined figures are used.
- **This decision now matters much less than it looked in Step 2.** It is worth one line in the presentation, not a slide.

### Columns more than 30% empty (decision D7)

**What we did:** recalculated missing rates on the 776,276 loans and dropped every column over 30%.

| Kind of column | Columns dropped | Missing on the loans kept |
|---|---|---|
| Second applicant and joint fields | 16 | 99.8% to 100% |
| Hardship plan fields | 14 | 99.8% |
| Debt settlement fields | 6 | 98.3% |
| Newer credit-bureau fields | 14 | 86.5% to 88.4% |
| Months since last delinquency or record | 5 | 51.3% to 84.2% |
| Empty identifier and optional free text (`member_id`, `desc`) | 2 | 84.1% to 100% |
| Next payment date | 1 | 100% |
| **Total** | **58** | |

**Insights**

- **The same 58 columns as in the raw data, but emptier.** The newer credit-bureau fields went from about 38% missing in the raw file to about 87% here, because the loans kept are mostly older than those fields.
- **Dropping the "months since" columns gives up some information.** A blank there means the event never happened. Other columns (`delinq_2yrs`, `pub_rec`) still record whether it did.

### Leakage columns (decision D8)

**What we did:** dropped the 17 columns recorded after the loan was issued.

| Evidence | Fully Paid | Charged Off |
|---|---|---|
| Loans with money recovered after charge-off | 0.0% | 78.7% |
| Average share of the loan amount repaid | 99.9% | 39.8% |
| Average latest FICO score (after issue) | 700.9 | 573.9 |
| Average FICO score at application | 701.1 | 690.7 |

**Insights**

- **These columns give the outcome away.** A model using them would look excellent and be useless, because none of this is known when an application comes in.
- **The FICO comparison is the clearest example.** At application the two groups were only 10 points apart (701.1 against 690.7). The latest score shows a 127-point gap, which opened after the loans went bad.
- **FICO at application is a real but modest signal,** and it stays in the data.

### Missing values in numeric columns (decision D9)

**What we did:** filled the 39 numeric columns that still had missing values. A skewed column is filled with its median; a roughly symmetric column (skew between -0.5 and 0.5) is filled with its mean. A new yes/no column, `bureau_not_collected`, marks the loans whose credit-bureau fields were never collected.

**Why the values were missing**

| Fields | Missing | First collected |
|---|---|---|
| `mths_since_recent_inq` | 16.1% | March 2012 |
| `num_tl_120dpd_2m` | 12.1% | August 2012 |
| `mo_sin_old_il_acct` | 11.9% | August 2012 |
| 21 balance, limit, account-count and account-age fields | 8.7% | August 2012 |
| `num_sats`, `num_bc_sats` | 7.2% | June 2012 |
| `bc_util`, `percent_bc_gt_75`, `bc_open_to_buy`, `mths_since_recent_bc` | 6.9% to 7.1% | March 2012 |
| `mort_acc`, `acc_open_past_24mths`, `total_bal_ex_mort`, `total_bc_limit` | 6.1% | March 2012 |
| `pub_rec_bankruptcies`, `revol_util`, `chargeoff_within_12_mths`, `collections_12_mths_ex_med`, `tax_liens` | under 0.1% | n/a |

**How they were filled**

| Fill | Columns | Which |
|---|---|---|
| Median (skewed) | 35 | All the rest, for example `tot_cur_bal` (skew 3.2, filled with $69,424) and `avg_cur_bal` (skew 4.3, filled with $6,653) |
| Mean (roughly symmetric) | 4 | `mo_sin_old_il_acct` (skew 0.36, filled with 125.47), `bc_util` (-0.46, 62.67), `percent_bc_gt_75` (0.09, 48.24), `revol_util` (-0.08, 53.88) |

The full list, with each column's skew and fill value, is Table 14 in the notebook.

**Insights**

- **The missing values are an era, not random gaps.** Every credit-bureau field is 100% missing for loans issued from 2007 to 2011 and nearly complete (31 of 34 under 1.4%) once it started being collected in 2012.
- **Most of these fields are strongly skewed:** 29 of the 34 have a skew above 1. For the balance and limit fields the mean is up to twice the median (`tot_cur_bal`: mean $132,392, median $69,424).
- **The early loans behave like the rest.** Loans issued before September 2012 charged off at 15.3%, against 15.1% for later loans, so a typical fill value does not create a false pattern.
- **67,527 loans are marked `bureau_not_collected`.** Any chart of a credit-bureau field should leave them out, or it will show an artificial spike at the fill value.
- **Some fields are almost all zeros** and are drop candidates at feature selection: `num_tl_120dpd_2m` (99.93% zero), `num_tl_30dpd` (99.67%), `chargeoff_within_12_mths` (99.2%), `collections_12_mths_ex_med` (98.6%), `tax_liens` (97.0%).

**What the before/after chart shows**

The notebook draws each filled column as a small panel: real values in blue, the same column after filling as a red outline, with the median (solid line) and mean (dashed line) of the real values. There is a 12-panel version for the slides and a 39-panel version for the record.

- **Filling changes exactly one bar per column.** The red outline rises above the blue only at the fill value. For `tot_cur_bal` that jump is 67,527 loans at $69,424; for `mths_since_recent_inq` it is 124,713 loans at 5 months.
- **The chart justifies the rule.** In the skewed panels the dashed mean line sits well to the right of the solid median line (`tot_cur_bal`: mean $132,392, median $69,424). In `revol_util` and `mo_sin_old_il_acct` the two lines nearly coincide.
- **"Roughly symmetric" by skew is not the same as bell-shaped.** `percent_bc_gt_75` has a skew of 0.09 but is not a bell: its values pile up at 0, 50 and 100. Its mean (48.24) lands next to the common value 50, so the fill is reasonable, but the column should be described as balanced, not normal. `bc_util` (skew -0.46) leans left, and its mean (62.67) sits a little below its median (66.6).
- **Several skewed columns are a single bar:** `num_tl_120dpd_2m`, `num_tl_30dpd`, `tax_liens`, `collections_12_mths_ex_med`, `chargeoff_within_12_mths` and `pub_rec_bankruptcies` are almost all zeros.

**Caveats**

- **`mths_since_recent_inq` is filled with its median of 5 months, which is not quite right.** A blank there means no inquiry in about two years (74,666 of 74,677 blanks have zero inquiries in the last six months), and those borrowers charged off at 10.5% against 15.7%. The median fill hides that. A "no recent inquiry" flag would keep it.
- **For the model, fill values should be recalculated on the training data only.** Filling before a train/test split lets test data influence the values.
- **Still missing after this step:** `emp_length` (44,755 loans, 5.8%; it is text) and the individual `dti` (9 loans; replaced by `dti_combined`).

### Identifiers, single-value columns, near-copies and replaced columns (decision D10)

**What we did:** dropped seven columns that carry no usable information of their own.

| Column | Evidence | Why it is dropped |
|---|---|---|
| `id` | 776,276 distinct values on 776,276 loans | Identifier |
| `url` | 776,276 distinct values on 776,276 loans | Identifier |
| `policy_code` | 1 distinct value | Same on every loan |
| `funded_amnt` | Equal to `loan_amnt` on 99.75% of loans | Near-copy of `loan_amnt` |
| `funded_amnt_inv` | Equal to `loan_amnt` on 89.23% of loans; correlation 0.9972 | Near-copy of `loan_amnt` |
| `annual_inc` | Differs from `annual_inc_combined` on 1,611 loans | Replaced by the combined figure |
| `dti` | Differs from `dti_combined` on 1,623 loans | Replaced by the combined figure |

**Insight:** none of these would add anything to a model, and `id` would be actively harmful, since a model can memorise an identifier.

### Text converted to numbers and dates (decision D11)

**What we did:** turned `term` into a number, built a numeric employment length, labelled missing employment length as its own group, and turned the two date columns into real dates.

| Column | What changed | Values now |
|---|---|---|
| `term` | Text to a number of months | 36: 708,368 loans; 60: 67,908 loans |
| `emp_length` | Missing values labelled "Not provided"; kept as text for charts | 12 groups |
| `emp_length_years` (new) | Employment length as a number ("10+ years" is 10, "< 1 year" is 0) | 0 to 10, median 6 |
| `emp_length_not_provided` (new) | 1 if no employment length was given | 44,755 loans marked |
| `issue_d` | Text to a date | June 2007 to March 2016 |
| `earliest_cr_line` | Text to a date | January 1944 to February 2013 |

Charge-off rate by employment length:

| Employment length | Loans | Charged off |
|---|---|---|
| < 1 year | 62,861 | 15.4% |
| 1 year | 51,145 | 15.4% |
| 2 years | 70,216 | 14.9% |
| 3 years | 62,520 | 15.0% |
| 4 years | 46,565 | 15.0% |
| 5 years | 49,775 | 15.1% |
| 6 years | 37,820 | 15.2% |
| 7 years | 37,804 | 15.2% |
| 8 years | 37,606 | 15.3% |
| 9 years | 29,574 | 15.3% |
| 10+ years | 245,635 | 14.0% |
| Not provided | 44,755 | 21.4% |

**Insights**

- **"Not provided" is the riskiest group by a wide margin: 21.4% charged off, against about 15% for everyone else.** Not stating an employment length is itself a warning sign. Filling these blanks with a typical value would have erased the strongest signal in the column, so keeping them as their own group was the right call.
- **Among borrowers who did answer, employment length barely matters.** The rate sits between 14.9% and 15.4% from under one year to nine years, and drops only slightly to 14.0% at ten or more years.
- **In `emp_length_years` the "Not provided" loans carry the median, 6 years,** so the column has no gaps. The marker column tells them apart; use `emp_length` (text) for charts.

### Placeholder values and small category groups (decision D12)

**What we did:** treated the stand-in values in `dti_combined` as missing and filled them, and merged the three tiny `home_ownership` groups into OTHER.

| `dti_combined` | Loans |
|---|---|
| Equal to 999 | 0 |
| Equal to -1 | 1 |
| Already missing | 0 |

- **Only one loan was affected.** The 135 loans with a `dti` of 999 seen in the raw data in Step 2 are gone: they were removed by the earlier filters or replaced by the joint figure.
- **That one value was filled with the mean, 17.71,** following the rule from decision D9: the real values of `dti_combined` have a skew of 0.27, which counts as roughly symmetric.
- **`dti_combined` now runs from 0.00 to 63.66,** with no impossible values.

| `home_ownership` | Loans before | Charged off before | Loans after | Charged off after |
|---|---|---|---|---|
| MORTGAGE | 371,066 | 12.9% | 371,066 | 12.9% |
| RENT | 325,861 | 17.6% | 325,861 | 17.6% |
| OWN | 79,158 | 15.8% | 79,158 | 15.8% |
| OTHER | 144 | 18.8% | 191 | 17.8% |
| NONE | 45 | 15.6% | merged into OTHER | |
| ANY | 2 | 0.0% | merged into OTHER | |

- **The three small groups total 191 loans** out of 776,276 (0.02%), so merging them changes nothing that can be measured.
- **Home ownership separates the outcomes.** Borrowers with a mortgage charged off at 12.9%, owners at 15.8% and renters at 17.6%. This is a candidate for a Stage 4 chart.
- **Checked and left alone:** 3 loans sit at the 9,999,999 ceiling of `total_rev_hi_lim` and 8 at the ceiling of `tot_hi_cred_lim`. Eleven loans cannot affect anything.

### Derived features (decision D13)

**What we did:** built three new columns from existing ones.

| New column | What it is | Min | Median | Mean | Max |
|---|---|---|---|---|---|
| `credit_history_years` | Years between the borrower's earliest credit line and the loan's issue date | 3.0 | 14.7 | 16.2 | 71.0 |
| `fico_avg` | Middle of the FICO range reported at application | 627.0 | 692.0 | 697.5 | 847.5 |
| `issue_year` | Year the loan was issued | 2007 | 2014 | 2014.1 | 2016 |

| Outcome | Average credit history | Average FICO |
|---|---|---|
| Fully Paid | 16.3 years | 699.1 |
| Charged Off | 15.5 years | 688.7 |

**Insights**

- **Both features point the expected way, but modestly.** Charged-off borrowers have about 0.8 years less credit history and a FICO score about 10 points lower on average.
- **The FICO range is 4 points wide on 776,182 loans and 5 points wide on 94,** so `fico_avg` carries everything the two range columns do. `fico_range_low` and `fico_range_high` are now redundant and can go at feature selection.
- **No loan has a negative credit history,** so the two date columns are consistent with each other.

### Where the data stands at the end of Step 5

| | Columns |
|---|---|
| Start of Step 5 (151 original, plus the target) | 152 |
| Added: combined income and `dti` | +2 |
| Dropped: free text | -2 |
| Dropped: more than 30% empty | -58 |
| Dropped: leakage | -17 |
| Added: `bureau_not_collected` marker | +1 |
| Dropped: identifiers, single-value, near-copies, replaced | -7 |
| Added: `emp_length_years`, `emp_length_not_provided` | +2 |
| Added: `credit_history_years`, `fico_avg`, `issue_year` | +3 |
| **End of Step 5** | **76** |

| | Value |
|---|---|
| Loans | 776,276 |
| Columns | 76 |
| Columns dropped in Step 5 | 84 |
| Columns with missing values | 0 |

Why the 84 columns were dropped: 58 more than 30% empty, 17 leakage, 2 identifiers, 2 near-copies of the loan amount, 2 free text, 2 replaced by combined figures, 1 single-value.

Left for feature selection (Step 11), not cleaning problems:

- `loan_status` duplicates the target; it is kept only for chart labels.
- `fico_range_low` and `fico_range_high` are covered by `fico_avg`.
- `emp_length` (text), `emp_length_years` and `emp_length_not_provided` describe the same thing three ways.
- `issue_d` and `earliest_cr_line` are covered by `issue_year` and `credit_history_years`.
- The lender's rating columns (`grade`, `sub_grade`, `int_rate`, `installment`) are still in the data; excluding them from the model is still a proposal.
- Several columns are almost all zeros (`num_tl_120dpd_2m`, `num_tl_30dpd`, `tax_liens` and others).

---

## Stage 1, Step 6: Before versus after cleaning

**What we did:** summarised the whole cleaning stage in two charts and one table, and saved the cleaned data to a file. Nothing in the data was changed in this step.

### Rows: from the raw file to the loans analysed

| Stage | Rows remaining | Rows removed | What was removed | Share of the raw file |
|---|---|---|---|---|
| Rows in the raw file | 2,260,701 | | | 100.0% |
| Real loans | 2,260,668 | 33 | Junk rows that are not loans | 100.0% |
| Loans that have ended | 1,348,059 | 912,609 | Loans still open, with no outcome to predict | 59.6% |
| Approved under the current credit policy | 1,345,310 | 2,749 | Loans approved under older credit rules | 59.5% |
| Old enough to have finished | 776,276 | 569,034 | Finished loans too young to be a fair sample | 34.3% |

**Insights**

- **Most of the shrinkage was not a choice.** 912,609 loans, 40% of the file, are still open and have no outcome, so no model predicting an outcome could use them.
- **Of the 1,345,310 loans with a known outcome, 57.7% are kept.** This is the figure to quote, not 34.3% of the file.
- **The one large choice is the loan-age rule** (569,034 loans), and its evidence is that keeping those loans inflated the charge-off rate from 15.2% to 20.0%.
- **The funnel chart is the slide to show before anyone asks "why did you remove so much?"**

### Columns: from 151 to 76

| Change | Columns |
|---|---|
| Raw data | 151 |
| More than 30% empty | -58 |
| Leakage: recorded after the loan was issued | -17 |
| Hand-typed free text | -2 |
| Identifiers | -2 |
| Near-copies of the loan amount | -2 |
| Replaced by the combined figures | -2 |
| Single value on every loan | -1 |
| New columns added | +9 |
| **Cleaned data** | **76** |

The nine new columns: `charged_off` (the target), `annual_inc_combined`, `dti_combined`, `bureau_not_collected`, `emp_length_not_provided`, `emp_length_years`, `credit_history_years`, `fico_avg`, `issue_year`.

**Insight:** 75 of the 84 dropped columns went for two reasons, emptiness and leakage. Both are properties of the data, not preferences.

### The data before and after cleaning

| Measure | Raw data | Cleaned data |
|---|---|---|
| Rows | 2,260,701 | 776,276 |
| Columns | 151 | 76 |
| Rows that are not loans | 33 | 0 |
| Columns with missing values | 113 | 0 |
| Columns more than 30% empty | 58 | 0 |
| Text columns | 38 | 12 |
| Loans with a placeholder debt-to-income value | 137 | 0 |
| Charge-off rate among loans with an outcome | 20.0% | 15.2% |

### Saved file

The cleaned data is written to `loans_clean.parquet` (776,276 rows, 76 columns, about 53 MB). It keeps the column types and reloads in seconds with `pd.read_parquet('loans_clean.parquet')`, so later stages do not need the cleaning cells re-run. The file should stay out of the GitHub repository along with the raw CSV.

---

## Stage 2, Step 7: Univariate, categorical columns

**What we did:** counted the categories of every categorical column on the 776,276 loans kept, and charted the main ones. This is a counting step: nothing is compared with the outcome yet, and nothing in the data was changed.

### Every categorical column

| Column | Categories | Largest category | Smallest category | Categories under 1,000 loans |
|---|---|---|---|---|
| `charged_off` (the target) | 2 | Fully Paid (84.8%) | Charged Off (117,610) | 0 |
| `term` | 2 | 36 months (91.3%) | 60 months (67,908) | 0 |
| `grade` | 7 | B (32.4%) | G (2,350) | 0 |
| `sub_grade` | 35 | B3 (7.1%) | G5 (198) | 5 |
| `emp_length` | 12 | 10+ years (31.6%) | 9 years (29,574) | 0 |
| `home_ownership` | 4 | MORTGAGE (47.8%) | OTHER (191) | 1 |
| `verification_status` | 3 | Source Verified (35.5%) | Not Verified (247,578) | 0 |
| `purpose` | 14 | debt_consolidation (57.1%) | educational (326) | 2 |
| `application_type` | 2 | Individual (99.8%) | Joint App (1,627) | 0 |
| `initial_list_status` | 2 | f (53.6%) | w (360,495) | 0 |
| `disbursement_method` | 2 | Cash (99.9%) | DirectPay (1,094) | 0 |
| `addr_state` | 51 | CA (15.2%) | IA (7) | 4 |
| `zip_code` | 924 | 945xx (1.1%) | 340xx (1) | 688 |
| `issue_year` | 10 | 2015 (36.5%) | 2007 (251) | 1 |

### The main columns

| Outcome | Loans | Share |
|---|---|---|
| Fully Paid | 658,666 | 84.8% |
| Charged Off | 117,610 | 15.2% |

| Grade | Loans | Share |
|---|---|---|
| A | 167,019 | 21.5% |
| B | 251,718 | 32.4% |
| C | 206,840 | 26.6% |
| D | 99,764 | 12.9% |
| E | 36,920 | 4.8% |
| F | 11,665 | 1.5% |
| G | 2,350 | 0.3% |

| Purpose (largest and smallest) | Loans | Share |
|---|---|---|
| debt_consolidation | 443,597 | 57.1% |
| credit_card | 184,201 | 23.7% |
| home_improvement | 45,716 | 5.9% |
| other | 42,181 | 5.4% |
| The next seven purposes combined | 57,393 | 7.4% |
| wedding | 2,290 | 0.3% |
| renewable_energy | 572 | 0.1% |
| educational | 326 | 0.0% |

| Issue year | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loans | 251 | 1,562 | 4,716 | 11,536 | 21,721 | 53,367 | 134,804 | 175,509 | 283,026 | 89,784 |

**Insights**

- **The target is imbalanced about 5.6 to 1:** 84.8% fully paid, 15.2% charged off. This is the count that justifies handling class imbalance in the ML direction.
- **Two columns are nearly one value and cannot tell loans apart:** `application_type` (99.8% Individual) and `disbursement_method` (99.9% Cash). Both are drop candidates at feature selection.
- **`term` is lopsided:** 91.3% of loans are 36-month. The 60-month group is still large enough to compare (67,908 loans).
- **Four in five loans are for refinancing debt:** debt consolidation and credit cards together are 80.9% of loans. The small purposes need care in Stage 4: `educational` has 326 loans and `renewable_energy` 572.
- **Grades A to D hold 93.4% of loans.** Grade G has 2,350 loans, and the five G sub-grades each have under 1,000, so `sub_grade` is too fine to compare at the bottom end.
- **The data is concentrated in recent years:** 76.4% of the loans kept were issued from 2013 to 2015. The 2016 count is low only because the loan-age rule keeps loans through March 2016.
- **Location columns have many tiny groups:** 688 of the 924 ZIP areas and 4 of the 51 states have under 1,000 loans (Iowa has 7).
- **`verification_status` and `initial_list_status` are evenly spread,** so every category is large enough to compare.

**The six charts**

Each chart has its own cell, states the question it answers, and carries its finding in the title.

| # | Question | Chart type | Finding in the title |
|---|---|---|---|
| 1 | Out of every 100 loans, how many were charged off? | 10 by 10 grid of squares | About 1 loan in 7 was charged off (15.2%) |
| 2 | How are the loans divided by term, home ownership and income verification? | One 100% bar per column | 91% of loans run for 36 months; income verification is split almost evenly three ways |
| 3 | How are the loans spread across the lender's grades? | Columns in grade order | Grades B and C hold 59% of loans; F and G together hold under 2% |
| 4 | How long have borrowers been in their job, and how many did not say? | Columns in order, grouped into five bins, "Not provided" in grey | Borrowers cluster at both ends: 0 to 3 years (31.8%) and 10+ years (31.6%) |
| 5 | What are borrowers using the loans for? | Bars sorted largest first | Two purposes, both refinancing existing debt, account for 80.9% of loans |
| 6 | How did the number of loans change from year to year? | Line | Lending grew every year, from 251 loans in 2007 to 283,026 in 2015 |

Chart 4 groups the eleven stated employment lengths into bins for display only; the data columns are unchanged:

| Bin | Includes | Loans | Share |
|---|---|---|---|
| 0 to 3 years | Under 1 year, 1, 2 and 3 years | 246,742 | 31.8% |
| 4 to 7 years | 4, 5, 6 and 7 years | 171,964 | 22.2% |
| 8 to 9 years | 8 and 9 years | 67,180 | 8.7% |
| 10+ years | Ten years or more; the highest value the data records | 245,635 | 31.6% |
| Not provided | No answer | 44,755 | 5.8% |

The bins are reasonable because the charge-off rate barely differs between single years (14.9% to 15.4% from under 1 year to 9 years).

A caution on chart 6: it counts the loans kept, not all loans issued. From April 2014 on the kept loans are 36-month only, and 2016 covers January to March only, so the line understates recent lending.

**What it means for later steps**

- No cleaning decision changes. As the lecture says, this act is orientation.
- Stage 4 should show group sizes next to any charge-off rate, and leave out or grey out categories under 1,000 loans.
- `application_type` being 99.8% one value means the planned chart of charge-off by `dti` split by application type would rest on only 1,627 joint loans. A different conditioned view (for example by term or grade) is a better choice for Stage 5.

---

## Stage 3, Step 8: Univariate, numeric columns

**What we did:** measured the centre, spread, shape and outliers of the ten main numeric columns on the 776,276 loans kept, and charted four of them. Still one column at a time; nothing is compared with the outcome and nothing in the data was changed.

### The main numeric columns

| Column | Min | Median | Mean | Max | Skew | Shape | Outside the fences |
|---|---|---|---|---|---|---|---|
| `loan_amnt` | 500 | 11,100 | 13,248 | 40,000 | 0.91 | Right-skewed | 3.2% |
| `annual_inc_combined` | 3,000 | 62,000 | 73,904 | 9,000,000 | 42.65 | Right-skewed | 4.5% |
| `dti_combined` | 0.0 | 17.2 | 17.7 | 63.7 | 0.27 | Roughly symmetric | 0.1% |
| `fico_avg` | 627 | 692 | 697.5 | 847.5 | 1.30 | Right-skewed | 3.2% |
| `revol_util` | 0.0 | 54.5 | 53.9 | 892.3 | -0.08 | Roughly symmetric | 0.0% |
| `revol_bal` | 0 | 11,044 | 16,033 | 2,904,836 | 16.77 | Right-skewed | 5.8% |
| `credit_history_years` | 3.0 | 14.7 | 16.2 | 71.0 | 1.08 | Right-skewed | 3.2% |
| `open_acc` | 0 | 10 | 11.3 | 84 | 1.25 | Right-skewed | 2.8% |
| `total_acc` | 2 | 23 | 24.7 | 176 | 0.90 | Right-skewed | 2.1% |
| `inq_last_6mths` | 0 | 0 | 0.7 | 8 | 1.66 | Right-skewed | 6.0% |

"Outside the fences" is the lecture's outlier rule: below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR.

### The five charts

| # | Question | Chart type | Finding in the title |
|---|---|---|---|
| 1 | How much do borrowers ask for? | Histogram, 1,000-dollar bins | Borrowers ask for round amounts: 10,000 dollars is the most common, and 29% of loans are a multiple of 5,000 |
| 2 | What credit scores do borrowers have when they apply? | Histogram, 5-point bins | Credit scores start abruptly at 660: only 2 of 776,276 loans are below it |
| 3 | How much of their income do borrowers already spend on debt payments? | Histogram with mean and median lines | Debt-to-income is roughly symmetric: the mean (17.7) and median (17.2) nearly coincide |
| 4 | What does the spread of income look like, and does a log scale make it readable? | Two histograms, plain scale and log scale | Income has a long right tail (mean 74K against median 62K); a log scale makes it nearly symmetric |
| 5 | Does taking the log of income bring it close to a normal distribution? | Two QQ plots, before and after | Raw income bends far from the normal line; log income stays close to it except in the tails |

**Insights**

- **Income is the most skewed column by far: skew 42.65 on the plain scale and 0.21 after a log.** Incomes run from 3,000 to 9,000,000 dollars, 148 loans report over 1 million, and the mean (73,904) sits 19% above the median (62,000). The QQ plot is the evidence: raw income leaves the normal line early; log income follows it except at the extremes.
- **Decision this supports:** use log income, not raw income, in charts and in any model that expects a roughly normal input. The extreme incomes do not need to be removed; the log brings them in.
- **Credit scores are cut off at 660.** Only 2 loans (both from 2007) are below it. The distribution is the right-hand side of a bell: the lender does not approve lower scores, so the data cannot say anything about borrowers below 660.
- **Loan amounts are chosen, not measured.** 64% are an exact multiple of 1,000 dollars and 29% a multiple of 5,000; the most common amount is exactly 10,000. The column behaves partly like a set of categories.
- **Debt-to-income is the well-behaved column:** skew 0.27, mean and median half a point apart, and only 0.1% of loans outside the fences. Its mean is safe to use.
- **`revol_util` is symmetric but has impossible-looking highs** (maximum 892%). Values above 100% are borrowers over their credit limit; they were left in, and they have not been counted on the loans kept.
- **Most count columns are right-skewed** (`open_acc`, `total_acc`, `inq_last_6mths`), as counts with a floor of zero usually are. At least half of all borrowers had no credit inquiry in the last six months (the median is 0).
- **Following the lecture's "target or predictor" point:** these are all predictors, so their skew does not by itself require a transform. Income gets a log because its skew is extreme enough to distort charts and linear models, not because skew is a problem in principle.

**What it means for later steps**

- Stage 4 should plot income on a log scale when comparing fully paid and charged-off loans.
- `log_income` is a candidate derived feature for the model; it has not been added to the data yet.
- Because FICO is cut off at 660, any FICO effect seen in Stage 4 is an effect within approved borrowers only.

---

## Stage 4, Step 9: Bivariate, each feature against the outcome

**What we did:** for every candidate feature, split the 776,276 loans into groups and compared the charge-off rate of each group with the overall rate of 15.2%. Categorical columns use their own categories; numeric columns are cut into up to five equal-sized value ranges. Groups under 1,000 loans are left out of comparisons. Nothing in the data was changed.

### How much each feature separates the outcomes

Spread is the highest group rate minus the lowest, in percentage points. Strength is Cramer's V for categorical columns and the absolute correlation with the outcome for numeric ones (0 = no relationship, 1 = perfect).

| Feature | Lowest rate (group) | Highest rate (group) | Spread | Strength |
|---|---|---|---|---|
| `sub_grade` | 2.8% (A1) | 41.0% (F5) | 38.1 | 0.218 |
| `grade` | 5.5% (A) | 39.0% (G) | 33.5 | 0.212 |
| `int_rate` | 5.5% (lowest fifth) | 26.7% (highest fifth) | 21.2 | 0.210 |
| `purpose` | 12.0% (car) | 24.3% (small business) | 12.3 | 0.055 |
| `fico_avg` | 8.3% (highest fifth) | 20.0% (lowest fifth) | 11.7 | 0.119 |
| `term` | 14.2% (36 months) | 25.3% (60 months) | 11.1 | 0.088 |
| `addr_state` | 9.7% (DC) | 19.6% (NE) | 9.8 | 0.042 |
| `acc_open_past_24mths` | 11.1% (0 to 2 accounts) | 20.8% (more than 6) | 9.7 | 0.098 |
| `annual_inc_combined` | 11.1% (highest fifth) | 19.4% (lowest fifth) | 8.3 | 0.048 |
| `dti_combined` | 11.7% (lowest fifth) | 19.9% (highest fifth) | 8.2 | 0.083 |
| `emp_length` | 14.0% (10+ years) | 21.4% (Not provided) | 7.4 | 0.046 |
| `verification_status` | 11.7% (Not Verified) | 18.2% (Verified) | 6.6 | 0.074 |
| `inq_last_6mths` | 14.2% (0 or 1) | 20.0% (2 or more) | 5.8 | 0.073 |
| `revol_util` | 12.1% (lowest fifth) | 17.3% (highest fifth) | 5.1 | 0.051 |
| `mort_acc` | 11.7% (more than 3) | 16.8% (0 or 1) | 5.0 | 0.059 |
| `home_ownership` | 12.9% (Mortgage) | 17.6% (Rent) | 4.7 | 0.062 |
| `credit_history_years` | 13.0% (longest fifth) | 17.3% (shortest fifth) | 4.4 | 0.040 |
| `revol_bal` | 12.9% (highest fifth) | 16.2% (lowest fifth) | 3.3 | 0.029 |
| `emp_length_years` | 14.1% | 17.0% | 2.8 | 0.011 |
| `initial_list_status` | 13.9% (w) | 16.3% (f) | 2.4 | 0.033 |
| `open_acc` | 14.4% | 15.8% | 1.4 | 0.014 |
| `loan_amnt` | 14.5% (smallest fifth) | 15.6% (largest fifth) | 1.1 | 0.010 |
| `application_type` | 15.1% (Individual) | 16.0% (Joint App) | 0.8 | 0.001 |

### The eight charts

| # | Question | Finding in the title |
|---|---|---|
| 1 | Do the lender's own grades line up with how the loans ended? | Charge-off rate rises with every grade, from 5.5% for A to 39.0% for G |
| 2 | Do longer loans end in charge-off more often? | 60-month loans are charged off 1.8 times as often as 36-month loans |
| 3 | Does the borrower's housing situation relate to the outcome? | Borrowers with a mortgage are charged off least (12.9%) and renters most (17.6%) |
| 4 | Does time in the job relate to the outcome, and what about those who gave no answer? | Length of employment barely matters (14.0% to 15.3%); giving no answer does (21.4%) |
| 5 | Are some loan purposes riskier than others? | Small business loans are charged off most often (24.3%); car loans least (12.0%) |
| 6 | Does a higher credit score mean fewer charge-offs? | Charge-off rate falls steadily as the credit score rises, from 19.6% to 4.7% |
| 7 | Are borrowers with more debt relative to income charged off more often? | Charge-off rate climbs with debt-to-income, from 11.2% (under 5) to 23.7% (35 and over) |
| 8 | Do charged-off borrowers earn less? | Charged-off borrowers earn less (median 56K against 64K dollars), but the two groups overlap heavily |

Charge-off rate by grade, credit score and debt-to-income:

| Grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Charged off | 5.5% | 11.5% | 18.7% | 24.5% | 30.4% | 35.3% | 39.0% |

| FICO band | 660-679 | 680-699 | 700-719 | 720-739 | 740-759 | 760-779 | 780+ |
|---|---|---|---|---|---|---|---|
| Charged off | 19.6% | 16.2% | 12.7% | 9.9% | 8.0% | 6.3% | 4.7% |

| Debt-to-income | 0-5 | 5-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30-35 | 35+ |
|---|---|---|---|---|---|---|---|---|
| Charged off | 11.2% | 11.8% | 12.9% | 14.8% | 16.8% | 18.8% | 20.6% | 23.7% |

**Insights**

- **The lender's own rating is the strongest signal in the data.** `grade`, `sub_grade` and `int_rate` have the three largest spreads (21 to 38 points) and are the only features with a strength above 0.2. The grade works: every step from A to G raises the charge-off rate. This is the benchmark a model without these columns has to be measured against.
- **Outside the lender's rating, credit score is the strongest single feature** (strength 0.119), with a clean, steady fall from 19.6% at 660-679 to 4.7% at 780 and above.
- **Term and debt-to-income are the next clearest.** 60-month loans charge off at 25.3% against 14.2%. Debt-to-income rises in every band without exception, from 11.2% to 23.7%.
- **Recent borrowing matters.** Borrowers who opened more than 6 accounts in the past two years charge off at 20.8%, against 11.1% for those who opened 2 or fewer; 2 or more recent inquiries gives 20.0% against 14.2%.
- **Purpose separates a few groups, not most loans.** Small business loans stand out at 24.3%, but they are only 9,779 loans. The two dominant purposes sit close to the average (debt consolidation 16.0%, credit card 12.6%), which is why purpose has a large spread but a low strength (0.055).
- **Income matters less than expected.** Charged-off borrowers have a median income of about 56,000 dollars against 64,000, but the boxes overlap almost entirely. Income alone cannot separate the outcomes.
- **Loan amount and number of open accounts show almost nothing** (spread about 1 point), and `application_type` shows nothing at all. These are weak candidates.
- **Employment length barely matters; not answering does.** Stated lengths run from 14.0% to 15.3%, while "Not provided" is 21.4%. The useful feature is the marker column, not the number of years.
- **A counter-intuitive result: verified income goes with more charge-offs.** Verified 18.2%, Source Verified 15.4%, Not Verified 11.7%. The likely reason is that the lender verifies the applications it is least sure about, so verification marks riskier borrowers; that explanation is an inference, not something the data shows directly.
- **State differences (9.7% to 19.6%) are real but spread thinly** across 47 comparable states; strength is only 0.042.

**What it means for later steps**

- **ML direction:** the outcome is predictable from application-time information, but no single feature is strong. The signal is spread across credit score, term, debt-to-income, recent borrowing and several weaker features, which is the case for a model that combines them.
- **Feature selection (Step 11):** the lender's rating columns carry far more signal than anything else. Leaving them out is still a proposal; if they are left out, a lower model score is expected and the grade chart is the benchmark.
- **Stage 5 questions raised here:** does term still matter once grade is held constant, and is the verification result explained by grade?
- **A reading note for Table 26 in the notebook:** numeric ranges are "above the first value, up to and including the second".

---

## Stage 5, Steps 10 and 11: Multivariate views and feature selection

**What we did:** looked at how features relate to each other, held the lender's grade constant to see what is left of two Stage 4 findings, combined the two strongest outside features, and assigned every column a role for the model. Nothing in the data was changed.

### The four charts

| # | Question | Chart type | Finding in the title |
|---|---|---|---|
| 1 | Which numeric features move together, and which move with the outcome? | Correlation heatmap, diverging palette centred on zero, outcome column outlined | No feature is strongly tied to charge-off: the strongest is interest rate (+0.21) |
| 2 | Do longer loans still fail more often once grade is held constant? | Grouped columns, one pair per grade | Most of the term gap is a grade gap: 11.1 points overall, 3.2 within a grade |
| 3 | Is the verified-income result still true among loans of the same grade? | One line per verification status across grades | Most of the verification gap is a grade gap: 6.6 points overall, 2.4 within a grade |
| 4 | How do credit score and debt-to-income combine? | Heatmap of charge-off rate | Charge-off runs from 3.8% (score 780+, debt-to-income 5-10) to 28.7% (score 660-679, debt-to-income 35+) |

Correlation of each feature with the outcome (from chart 1):

| Feature | Correlation |
|---|---|
| Interest rate | +0.21 |
| FICO score | -0.12 |
| Accounts opened in 24 months | +0.10 |
| Term | +0.09 |
| Debt-to-income | +0.08 |
| Income (log) | -0.08 |
| Inquiries in 6 months | +0.07 |
| Mortgage accounts | -0.06 |
| Revolving utilization | +0.05 |
| Loan amount, open accounts, total accounts | about 0.01 |

Term within grade (chart 2):

| Grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| 36-month loans charged off | 5.5% | 11.4% | 18.3% | 24.0% | 29.8% | 34.3% | 42.4% |
| 60-month loans charged off | 8.3% | 15.3% | 21.5% | 27.2% | 31.8% | 36.0% | 37.4% |

**Insights**

- **No single number predicts charge-off well.** The strongest correlation with the outcome is 0.21 (interest rate, which is the lender's own pricing); outside the lender's rating the strongest is FICO at -0.12. This matches Stage 4: the signal is spread thin across many features.
- **Small correlations here do not mean small effects.** The outcome is yes or no and only 15.2% of loans are a yes, so no column can follow it closely in a straight line. The interest rate tracks the lender's grade, and charge-offs run from 5.5% for grade A to 39.0% for grade G, a sevenfold difference, yet its correlation is only 0.21. The rate charts in Stage 4 show the real size of each effect (credit score: 4.7% to 19.6%; score and debt-to-income together: 3.8% to 28.7%).
- **How the heatmap is drawn:** 15 features plus the outcome, every correlation printed, red for pairs that rise together and blue for pairs that move against each other, with a border around the outcome column.
- **Two Stage 4 findings were mostly the grade in disguise.**
  - Term: 60-month loans fail 11.1 points more often overall, but only 3.2 points more among loans of the same grade. Longer loans get worse grades, and that explains most of the gap. A real term effect remains in grades A to F (1.7 to 3.9 points each); grade G reverses, but it has few loans.
  - Verification: the 6.6-point gap between Verified and Not Verified shrinks to 2.4 points within a grade. Verified and Source Verified are almost identical within every grade; Not Verified stays a few points lower. The lender verifies riskier applications, which is why verification looked harmful.
- **This is the lecture's point about holding something constant:** a bivariate chart can credit one feature with another feature's effect.
- **Credit score and debt-to-income each matter with the other held fixed.** In the heatmap the rate rises along every row (more debt) and falls down every column (higher score). Together they span 3.8% to 28.7%, a wider range than either alone (4.7% to 19.6% for score, 11.2% to 23.7% for debt-to-income).
- **Features that duplicate each other:** monthly payment and loan amount (0.98), total and open accounts (0.69), income with loan amount and payment (about 0.5). Credit score and revolving utilization move in opposite directions (-0.45).

### Feature selection (Step 11)

Every one of the 76 columns was given a role: 1 target, 52 features, 23 left out.

| Why a column is left out | Columns | Which |
|---|---|---|
| Nearly one value (98% or more of loans share it) | 8 | `application_type`, `disbursement_method`, `acc_now_delinq`, `delinq_amnt`, `chargeoff_within_12_mths`, `collections_12_mths_ex_med`, `num_tl_120dpd_2m`, `num_tl_30dpd` |
| Replaced by a derived column | 5 | `issue_d`, `earliest_cr_line`, `fico_range_low`, `fico_range_high`, `emp_length` |
| Lender's rating: benchmark, not an input (proposal) | 4 | `grade`, `sub_grade`, `int_rate`, `installment` |
| Near-duplicate of another column (correlation above 0.90) | 3 | `num_actv_rev_tl` (0.98 with `num_rev_tl_bal_gt_0`), `open_acc` (0.97 with `num_sats`), `tot_cur_bal` (0.97 with `tot_hi_cred_lim`) |
| Repeats the target | 1 | `loan_status` |
| Too many categories for a first model | 1 | `zip_code` (924; kept for a map) |
| Not known in advance for a future loan | 1 | `issue_year` |

**Insights**

- **52 features remain,** all known at application: loan amount, term, purpose, home ownership, income, debt-to-income, credit score, employment length and its marker, state, and the credit-bureau detail.
- **The near-duplicate rule keeps the column more related to the outcome** in each pair.
- **Leaving out the lender's rating is still a proposal.** It is applied in the notebook through one switch (`use_lender_rating = False`); setting it to True puts the four columns back and gives 56 features. With them out, the grade chart from Stage 4 is the benchmark to beat.
- **Since term and verification are partly stand-ins for grade,** they become more useful, not less, in a model that does not see the grade.

**What it means for later steps**

- The feature list is ready for the decision table (Step 12) and the ML direction (Step 13).
- Income should enter a model on a log scale; that transform belongs in the model pipeline.
- The lender's-rating question needs a yes or no before the ML direction is written up.

---

## Stage 6, Steps 12 and 13: Decision table and ML direction

**What we did:** collected every decision from the EDA into one table in the lecture's format (column or issue, decision, because), and wrote the preliminary ML direction with the EDA evidence behind each choice. No model was trained and nothing in the data was changed.

### The decision table (Table 30 in the notebook)

24 rows, grouped by what they act on:

| Group | Rows | Examples |
|---|---|---|
| Rows | 4 | Junk rows, loans still open, credit-policy loans, loans too young to have finished |
| Target | 1 | `charged_off` built from `loan_status` |
| Columns | 6 | Over 30% empty, leakage, free text, identifiers, near-copies; location columns kept |
| Values | 6 | Joint-application figures, filling by median or mean, employment length "Not provided", text to numbers and dates, placeholders, small home-ownership groups |
| Features | 6 | Derived features, log income, nearly-one-value columns, near-duplicates, columns left out, the lender's rating |
| Model | 1 | Treat as an imbalanced classification problem |

One row is marked PROPOSED: leaving the lender's rating out of the model.

### The ML direction

| Choice | Direction | EDA evidence |
|---|---|---|
| Task | Binary classification: Charged Off (1) or Fully Paid (0), from application-time information | The outcome is yes or no: 658,666 against 117,610 |
| Why a model at all | Combine many weak signals | Best single correlation outside the lender's rating is -0.12, yet credit score and debt-to-income together span 3.8% to 28.7% |
| Features | The 52 selected in Step 11 | 17 leakage columns excluded; income on a log scale |
| Imbalance | Class weights as the baseline; compare with undersampling and SMOTE-NC on training data only; tune the threshold | 15.2% charged off, about 5.6 to 1 |
| Models to compare | Logistic regression (readable baseline) and gradient-boosted trees (interactions) | Term and verification effects change once grade is held constant; score and debt-to-income interact |
| Judged by | Recall, precision and F1 on charged-off loans, the precision-recall curve, the confusion matrix | Predicting "fully paid" for everyone is 84.8% accurate and useless |
| Split | Stratified; also by issue year (train on earlier, test on later) | Lending volume and mix change by year |
| Benchmark | The lender's grade alone | 5.5% charged off for A, 39.0% for G |

**Limitations stated with it**

- The model describes older lending: 36-month loans through March 2016 and 60-month loans through March 2014.
- Every borrower was approved and almost none has a credit score under 660, so it says nothing about rejected applicants.
- Credit-bureau fields are filled, not real, for 67,527 early loans.
- Expected performance is moderate, not near-perfect. That is an expectation from published work on this dataset, not a result.

**Insight:** the EDA changed the ML framing in two ways. The class imbalance to quote is 15.2%, not the 20% first assumed, and the case for a model rests on the combination of weak features, not on any one strong predictor.

---

## Step 15: Export for the Tableau dashboard

**What we did:** wrote `tableau_loans.csv`, one row per loan, with only the columns a dashboard needs, readable names and ready-made bands. The cleaned data itself was not changed.

| | Value |
|---|---|
| Rows | 776,276 (every loan kept) |
| Columns | 26 |
| Size | 128 MB |
| Missing values | 0 |
| Charge-off rate | 15.2%, matching the cleaned data |

| Column | What it is | Suggested use in Tableau |
|---|---|---|
| `outcome` | Fully Paid or Charged Off | Colour, filter |
| `charged_off` | 1 or 0 | `AVG([charged_off])` gives the charge-off rate of any group |
| `issue_date`, `issue_year` | When the loan was issued | Time axis, filter |
| `term_months` | 36 or 60 | Filter |
| `grade`, `sub_grade`, `interest_rate` | The lender's rating and pricing | Benchmark views |
| `loan_amount`, `purpose`, `home_ownership` | The loan and the borrower's housing | Bars, filters |
| `employment_length`, `employment_group` | Stated length, and the five bins used in the charts | Bars |
| `income_verification` | Not Verified, Source Verified, Verified | Filter |
| `annual_income`, `debt_to_income`, `fico_score` | The main numeric features | Scatter, histograms |
| `debt_to_income_band`, `fico_band` | Ready-made bands matching the notebook charts | Heatmap of charge-off rate |
| `state`, `zip3` | Two-letter state, three-digit ZIP area | Map (state works directly) |
| `revolving_utilization`, `inquiries_6_months`, `accounts_opened_24_months`, `mortgage_accounts`, `credit_history_years` | Supporting credit features | Detail views |

**Notes**

- The file is over GitHub's 100 MB limit, so it is listed in `.gitignore` together with the raw CSV.
- `zip3` must be read as text in Tableau, or areas such as `070` lose their leading zero.
- Views should show the number of loans next to any rate, and hide or grey out groups with few loans, as in the notebook.

---

## Open items

| Item | Status |
|---|---|
| The six EDA stages (Steps 1 to 13) | Done |
| Step 14: GPU-accelerated EDA (RAPIDS) timing and explanation, required by the rubric | Next; not started |
| Step 15: Tableau export | Done: `tableau_loans.csv` |
| Step 16: interactive Tableau dashboard, built by one student | To do |
| Steps 17 to 19: repository, slide deck with the contribution slide, submission | To do |
| Add `log_income` as a column if the model needs it | Open |
| Decide whether `mths_since_recent_inq` gets a "no recent inquiry" flag | Open |
| Replace "20%" with "15.2%" wherever the class imbalance is quoted (slides, ML direction) | To do |
| Exclude the lender's rating columns (`grade`, `sub_grade`, `int_rate`, `installment`) from the model | Proposed, not confirmed; needed at Step 11 |
| Three-digit ZIP map in Tableau | Optional, if time allows |
| Confirm column and status meanings against LendingClub's data dictionary | To do |
| GPU-accelerated EDA line in the rubric | Not addressed |
| Remove the Colab leftover cells at the top of the notebook | To do |
