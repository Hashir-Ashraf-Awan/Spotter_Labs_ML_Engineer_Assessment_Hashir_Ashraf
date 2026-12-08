"""Chronological validation: split definition, metrics and the evaluation loop.

Split rationale
---------------
The labelled data covers Jan-Oct 2025 and the final predictions are for Nov-Dec 2025, so the task is a
*forecast two months ahead*. A random K-fold would let the model interpolate between neighbouring days of
the same market regime and would overstate accuracy. Instead we use **rolling-origin (expanding window)**
folds whose test window is the next two months, mirroring the real horizon:

    fold 1: train Jan-Feb          -> test Mar-Apr
    fold 2: train Jan-Apr          -> test May-Jun
    fold 3: train Jan-Jun          -> test Jul-Aug
    fold 4: train Jan-Aug          -> test Sep-Oct   <- "holdout": most recent / closest to production

Fold 4 is the headline number; the other folds show stability across market regimes.
Labels have no reporting lag, so no embargo gap is needed; encodings are always fitted inside the fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import pandas as pd


class Model(Protocol):
    def fit(self, train: pd.DataFrame) -> "Model": ...
    def predict(self, df: pd.DataFrame) -> np.ndarray: ...  # predicted posted_rate in dollars


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: str   # inclusive, month start of last training month
    test_start: str
    test_end: str    # inclusive


FOLDS = [
    Fold("F1 Mar-Apr", "2025-02-28", "2025-03-01", "2025-04-30"),
    Fold("F2 May-Jun", "2025-04-30", "2025-05-01", "2025-06-30"),
    Fold("F3 Jul-Aug", "2025-06-30", "2025-07-01", "2025-08-31"),
    Fold("F4 Sep-Oct (holdout)", "2025-08-31", "2025-09-01", "2025-10-31"),
]
HOLDOUT = FOLDS[-1]


def split(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = df[df["date"] <= pd.Timestamp(fold.train_end)]
    te = df[(df["date"] >= pd.Timestamp(fold.test_start)) & (df["date"] <= pd.Timestamp(fold.test_end))]
    assert tr["date"].max() < te["date"].min(), "temporal leakage: train must end before test starts"
    return tr.copy(), te.copy()


# --------------------------------------------------------------------------- metrics
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    ss_res, ss_tot = np.sum(err**2), np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE%": float(100 * np.mean(ape)),
        "medAPE%": float(100 * np.median(ape)),
        "WAPE%": float(100 * np.abs(err).sum() / y_true.sum()),
        "R2": float(1 - ss_res / ss_tot),
        "bias$": float(np.mean(err)),
    }


def is_outlier(df: pd.DataFrame) -> np.ndarray:
    """Loads whose $/mile is implausible (<1 or >5); reported separately because they cap achievable error."""
    rpm = df["posted_rate"] / df["distance"]
    return ((rpm < 1) | (rpm > 5)).to_numpy()


def evaluate(make_model: Callable[[], Model], data: pd.DataFrame, folds: list[Fold] = FOLDS,
             keep_predictions: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit a fresh model per fold; return a per-fold metric table (+ predictions per fold if requested)."""
    rows, preds = [], {}
    for fold in folds:
        tr, te = split(data, fold)
        pred = make_model().fit(tr).predict(te)
        y = te["posted_rate"].to_numpy()
        clean = ~is_outlier(te)
        m = metrics(y, pred)
        m_clean = metrics(y[clean], pred[clean])
        rows.append({"fold": fold.name, "n_train": len(tr), "n_test": len(te), **m,
                     "MAE_excl_outliers": m_clean["MAE"], "MAPE%_excl_outliers": m_clean["MAPE%"]})
        if keep_predictions:
            preds[fold.name] = te.assign(pred=pred)
    table = pd.DataFrame(rows).set_index("fold")
    return table, preds


def breakdown(pred_frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Metrics by equipment, distance bucket and month for one fold's predictions."""
    f = pred_frame.assign(
        dist_bucket=pd.cut(pred_frame["distance"], [0, 300, 600, 1000, 2000, 4000]).astype(str),
        month=pred_frame["date"].dt.strftime("%Y-%m"),
    )
    out = {}
    for col in ("equipment", "dist_bucket", "month"):
        out[col] = pd.DataFrame({k: metrics(g["posted_rate"].to_numpy(), g["pred"].to_numpy())
                                 for k, g in f.groupby(col)}).T[["MAE", "MAPE%", "WAPE%", "bias$"]].assign(
            n=f.groupby(col).size())
    return out
