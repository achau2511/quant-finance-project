import time

import pandas as pd

import fp_engine as fe
import data_layer as dl

start = time.time()
data = dl.load()
print(f"Loaded in {time.time() - start:.1f}s")

print(f"Benchmark check, max abs difference: {dl.check_benchmark(data):.2e}")

raw = data["fundamentals"].sort_values(["company_id", "fiscal_period_end"]).reset_index(drop=True)
start = time.time()
clean = dl.clean_fundamentals(raw)
print(f"Cleaned fundamentals in {time.time() - start:.1f}s")
for col in dl.LEVELS + dl.FLOWS:
    changed = ((raw[col] - clean[col]).abs() > 1e-9).sum()
    print(f"  {col:22s} values fixed: {changed}")

for d in pd.to_datetime(["2005-06-30", "2012-12-31", "2020-11-30"]):
    via_engine = dl.clean_fundamentals(fe.cut_data(data, d)["fundamentals"])
    via_full = clean.loc[clean["report_date"] <= d]
    a = dl.fundamentals_asof(via_engine, d)
    b = dl.fundamentals_asof(via_full, d)
    same = a.drop(columns=["fiscal_period_end", "report_date"]).equals(b.drop(columns=["fiscal_period_end", "report_date"]))
    print(f"  point-in-time match at {d.date()}: {same}")

dates = sorted(data["benchmark"]["date"].unique())
start = time.time()
fp = dl.fundamentals_panel(clean, dates)
print(f"Fundamentals panel built in {time.time() - start:.1f}s, rows: {len(fp)}")

bench = data["benchmark"].set_index(["date", "company_id"])
fpm = fp.reindex(bench.index)
print("Coverage among benchmark members:")
print(fpm[["book_equity", "earnings_ttm", "sales_ttm", "operating_cash_flow_ttm"]].notna().mean().round(3).to_string())

cm = dl.cost_model()
inputs = dl.cost_inputs(data)
d = pd.Timestamp("2010-06-30")
w = dl.members(data, d)
dw = 0.01 * (w / w.sum())
print(f"Cost of trading 1% of the fund pro rata on $1bn at {d.date()}: {dl.trade_cost(dw, d, 1e9, inputs, cm) * 1e4:.3f} bp of the fund")