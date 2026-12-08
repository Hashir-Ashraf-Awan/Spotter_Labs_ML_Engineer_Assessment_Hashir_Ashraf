"""Fit the final model on ALL labelled data and write the submission files.

    python src/predict.py [--time-mode blend|linear|quad] [--scale 1.0]

Outputs (repo root):
    validation_predictions.csv   load_id,predicted_rate for the 12,000 validation loads
    december_predictions.csv     data/december_chart_inputs.csv with predicted_rate filled (input left untouched)

Then:  python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from data import DATA, ROOT, clean, load_all
from structured_model import StructuredRateModel, make_daily


def city_coords(*frames: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """City -> (lat, lon) from every frame that carries them; used for cities with no training loads."""
    out: dict[str, tuple[float, float]] = {}
    for f in frames:
        for side in ("pickup", "delivery"):
            for city, lat, lon in f[[side, f"{side}_lat", f"{side}_lon"]].drop_duplicates(side).itertuples(index=False):
                out.setdefault(city, (lat, lon))
    return out


def check_predictions(pred: np.ndarray, name: str) -> None:
    if len(pred) == 0 or not np.isfinite(pred).all() or (pred <= 0).any():
        raise SystemExit(f"{name}: predictions must be finite and positive")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-mode", default="blend", choices=["blend", "linear", "quad"])
    ap.add_argument("--scale", type=float, default=1.0, help="multiplicative de-bias factor (1.0 = MAE-optimal)")
    args = ap.parse_args()

    train, val = load_all()
    daily = make_daily(train, val)  # date-level market_index from FEATURE columns only; covers all of December
    model = StructuredRateModel(daily, time_mode=args.time_mode, scale=args.scale,
                                coords=city_coords(train, val)).fit(train)
    print(f"Fitted on {len(train):,} labelled loads ({args.time_mode}, scale={args.scale}).")

    # ---- validation predictions, in template order
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    val_pred = pd.Series(model.predict(val), index=val["load_id"].values)
    check_predictions(val_pred.to_numpy(), "validation")
    out = pd.DataFrame({"load_id": template["load_id"],
                        "predicted_rate": val_pred.reindex(template["load_id"]).round(2).to_numpy()})
    assert out["predicted_rate"].notna().all() and len(out) == 12_000 and out["load_id"].is_unique
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"validation_predictions.csv: {len(out):,} rows, "
          f"rate ${out.predicted_rate.min():,.0f} - ${out.predicted_rate.max():,.0f}, mean ${out.predicted_rate.mean():,.0f}")

    # ---- December chart predictions (only the date varies; market state is looked up by date)
    dec_raw = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec = clean(dec_raw.drop(columns="predicted_rate"))
    dec_pred = model.predict(dec)
    check_predictions(dec_pred, "december")
    dec_raw["predicted_rate"] = np.round(dec_pred, 2)
    dec_raw.to_csv(ROOT / "december_predictions.csv", index=False)
    print(f"december_predictions.csv: Dec 1 ${dec_pred[0]:,.0f}, Dec 15 ${dec_pred[14]:,.0f}, Dec 31 ${dec_pred[-1]:,.0f}")


if __name__ == "__main__":
    main()
