"""Loading and cleaning of the freight-rate data.

Cleaning is deliberately non-destructive: suspicious values are flagged (and, where the fix is
unambiguous, repaired) but rows are never dropped, because the 12,000 validation loads must all
receive a prediction. NaNs are left in place for tree models; linear baselines impute downstream.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Sentinel values discovered during EDA (see src/eda.py)
DISTANCE_FLOOR = 70.0  # 69 loads sit exactly at 70 mi -> the distance column was floored
WEIGHT_MIN, WEIGHT_MAX = 5_000.0, 47_500.0  # |weight| is clipped to this range


def load_raw(name: str) -> pd.DataFrame:
    parse = ["date"] if name != "december_chart_inputs.csv" else ["date"]
    return pd.read_csv(DATA / name, parse_dates=parse)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with repair + flag columns. Works on train, validation and December inputs."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    if "weight" in out:
        # ~0.6% of loads carry a negative sign (sign error; magnitudes look like normal weights)
        out["weight_neg_flag"] = (out["weight"] < 0).astype(int)
        out["weight"] = out["weight"].abs()
        out["weight_missing_flag"] = out["weight"].isna().astype(int)
        out["weight_clipped_flag"] = out["weight"].isin([WEIGHT_MIN, WEIGHT_MAX]).astype(int)

    if "distance" in out:
        out["distance_floored_flag"] = (out["distance"] <= DISTANCE_FLOOR).astype(int)

    if "market_index" in out:
        out["market_index_missing_flag"] = out["market_index"].isna().astype(int)
    return out


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = clean(load_raw("train_test.csv")).sort_values(["date", "load_id"]).reset_index(drop=True)
    val = clean(load_raw("validation.csv"))
    return train, val
