"""Run the chronological validation for the baselines and an untuned LightGBM.

    python src/run_validation.py
"""
from __future__ import annotations

import pandas as pd

from data import load_all
from features import daily_market_table
from models import LaneMedianBaseline, LGBMModel, RPMBaseline
from validate import FOLDS, HOLDOUT, breakdown, evaluate

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def main() -> None:
    train, val = load_all()
    daily = daily_market_table(train, val)  # feature columns only, no labels

    candidates = {
        "rate-card (equip x distance bin)": lambda: RPMBaseline(),
        "lane median": lambda: LaneMedianBaseline(),
        "LGBM no-market, no-lane": lambda: LGBMModel(daily, market=False, lane_enc=False),
        "LGBM no-market + lane enc": lambda: LGBMModel(daily, market=False, lane_enc=True),
        "LGBM market (daily) + lane enc": lambda: LGBMModel(daily, market=True, lane_enc=True),
    }
    summary, last = [], {}
    for name, factory in candidates.items():
        table, preds = evaluate(factory, train, FOLDS, keep_predictions=True)
        print(f"\n### {name}\n{table[['n_train', 'n_test', 'MAE', 'RMSE', 'MAPE%', 'medAPE%', 'WAPE%', 'R2', 'MAE_excl_outliers']].to_string()}")
        summary.append({"model": name, "holdout MAE": table.loc[HOLDOUT.name, "MAE"],
                        "holdout MAPE%": table.loc[HOLDOUT.name, "MAPE%"],
                        "holdout R2": table.loc[HOLDOUT.name, "R2"],
                        "mean MAE (4 folds)": table["MAE"].mean(), "mean MAPE% (4 folds)": table["MAPE%"].mean()})
        last[name] = preds[HOLDOUT.name]

    print("\n=== Summary ===")
    print(pd.DataFrame(summary).set_index("model").to_string())

    best = "LGBM market (daily) + lane enc"
    print(f"\n=== Holdout breakdown: {best} ===")
    for col, tab in breakdown(last[best]).items():
        print(f"\nby {col}\n{tab.to_string()}")


if __name__ == "__main__":
    main()
