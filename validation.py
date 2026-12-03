"""
validation.py - the ONE look at the validation period (signals Dec 2014 - Nov 2020, returns 2015-2020).

    python validation.py

Run once, after the alpha model is final. It tests the final equal-weight composite (alpha.py) and its
five component signals on the validation period, exactly as alpha_model_prep.py / signals.py test them
on the research period, and logs every result to signal_log.csv with period = "validation".
After this, the signals and alpha model must not change: the validation years are no longer unseen.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pandas as pd

import fp_engine as fe
import signals
import alpha as am
import alpha_model_prep as prep


def validation_dates(data):
    start, end = signals.PERIODS["validation"]
    dates = sorted(data["benchmark"]["date"].unique())
    return [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]


if __name__ == "__main__":
    log = pd.read_csv(os.path.join(HERE, "signal_log.csv"))
    if (log["period"] == "validation").any():
        sys.exit("signal_log.csv already has validation rows: the validation period has been looked at. Not running again.")

    pd.set_option("display.width", 200)
    data = fe.load_data(os.path.join(HERE, "data"))
    panels = am.signal_panels(data)                 # point-in-time; row t uses only data known at t
    dates = validation_dates(data)
    z = prep.build_scores(data, panels, dates)

    rows = []
    composite = prep.composite_panel(z, dates, am.WEIGHTS)
    res, _ = signals.evaluate("alpha_equal", composite, data, period="validation", variant="final",
                              note="final composite, one look")
    rows.append(res)
    for name in am.SIGNALS:
        res, _ = signals.evaluate(name, panels[name], data, period="validation", variant="final",
                                  note="component of final composite, one look")
        rows.append(res)

    val = pd.DataFrame(rows).set_index("signal")
    research = log[log["period"] == "research"].drop_duplicates("signal", keep="last").set_index("signal")
    cols = ["mean_ic", "ic_t", "spread_ann", "spread_t"]
    table = val[cols].join(research[cols], rsuffix="_research")
    table = table[["mean_ic_research", "mean_ic", "ic_t_research", "ic_t",
                   "spread_ann_research", "spread_ann", "spread_t_research", "spread_t"]]
    print("\nResearch (2001-2014) vs validation (2015-2020):")
    print(table.round(3).to_string())
    table.to_csv(os.path.join(HERE, "validation_summary.csv"))
    print("\nLogged to signal_log.csv; table saved to validation_summary.csv")
