"""Run the chronological validation for the baselines, LightGBM and the structured model.

    python src/run_validation.py
"""
from __future__ import annotations

import pandas as pd

from data import load_all
from features import daily_market_table
from models import LaneMedianBaseline, LGBMModel, RPMBaseline
from structured_model import StructuredRateModel, make_daily
from validate import FOLDS, HOLDOUT, breakdown, evaluate

pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def main() -> None:
    train, val = load_all()
    daily = daily_market_table(train, val)   # label-free date-level market table
    sdaily = make_daily(train, val)

    candidates = {
        "rate-card (equip x distance bin)": lambda: RPMBaseline(),
        "lane median": lambda: LaneMedianBaseline(),
        "LGBM trimmed, no-market": lambda: LGBMModel(daily, market=False, trim=True),
        "LGBM trimmed, market-lookup": lambda: LGBMModel(daily, market=True, trim=True),
        "Structured linear": lambda: StructuredRateModel(sdaily, time_mode="linear"),
        "Structured quad": lambda: StructuredRateModel(sdaily, time_mode="quad"),
        "Structured blend": lambda: StructuredRateModel(sdaily, time_mode="blend"),
    }
    # de-bias sweep: a single multiplicative factor on the dollar prediction (1.0 = median/MAE-optimal)
    for sc in (1.003, 1.006, 1.011):
        candidates[f"Structured blend x{sc}"] = (lambda sc=sc: StructuredRateModel(sdaily, time_mode="blend", scale=sc))

    summary, last = [], {}
    for name, factory in candidates.items():
        table, preds = evaluate(factory, train, FOLDS, keep_predictions=True)
        print(f"\n### {name}\n{table[['n_train', 'n_test', 'MAE', 'RMSE', 'MAPE%', 'medAPE%', 'WAPE%', 'R2', 'bias$', 'MAE_excl_outliers']].to_string()}")
        summary.append({"model": name,
                        "holdout MAE": table.loc[HOLDOUT.name, "MAE"], "holdout MAPE%": table.loc[HOLDOUT.name, "MAPE%"],
                        "holdout RMSE": table.loc[HOLDOUT.name, "RMSE"], "holdout bias$": table.loc[HOLDOUT.name, "bias$"],
                        "4f MAE": table["MAE"].mean(), "4f MAPE%": table["MAPE%"].mean(),
                        "4f RMSE": table["RMSE"].mean(), "4f bias$": table["bias$"].mean(),
                        "worst fold MAE": table["MAE"].max()})
        last[name] = preds[HOLDOUT.name]

    print("\n=== Summary ===")
    summ = pd.DataFrame(summary).set_index("model")
    print(summ.to_string())
    summ.to_csv("../reports/validation_summary.csv")

    best = "Structured blend"
    print(f"\n=== Holdout breakdown: {best} ===")
    for col, tab in breakdown(last[best]).items():
        print(f"\nby {col}\n{tab.to_string()}")


if __name__ == "__main__":
    main()
