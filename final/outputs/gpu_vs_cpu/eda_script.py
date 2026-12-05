import time
import pandas as pd
start = time.perf_counter()
df = pd.read_csv('/content/drive/MyDrive/lending-club/accepted_2007_to_2018Q4.csv', usecols=['id', 'issue_d', 'loan_status', 'grade', 'purpose', 'addr_state', 'fico_range_low', 'loan_amnt', 'int_rate', 'annual_inc', 'dti', 'revol_util'], low_memory=False, nrows=None)
loaded = time.perf_counter()
loans = df["id"].fillna("").astype(str).str.isdigit()          # mask, not a copy
year = df["issue_d"][loans].str.slice(4, 8).astype("int32")
missing = df.isna().astype("int8")[loans].assign(issue_year=year).groupby("issue_year").mean()
fin = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
fin["charged_off"] = (fin["loan_status"] == "Charged Off").astype("int8")
fin["fico_band"] = (fin["fico_range_low"] // 20) * 20
rates = [fin.groupby(c)["charged_off"].agg(["mean", "count"]) for c in ["grade", "purpose", "addr_state", "fico_band"]]
corr = fin[["charged_off", "loan_amnt", "int_rate", "annual_inc", "dti", "fico_range_low", "revol_util"]].corr()
done = time.perf_counter()
print(f"LOAD {loaded - start:.3f} EDA {done - loaded:.3f} TOTAL {done - start:.3f} ROWS {int(loans.sum())}")
