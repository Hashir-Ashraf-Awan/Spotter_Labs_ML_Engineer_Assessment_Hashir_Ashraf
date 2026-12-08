"""Feature engineering.

Design rules
- Target is log($/mile): ``y = log(posted_rate / distance)``; a prediction maps back with ``exp(y) * distance``.
  This removes the dominant distance effect and keeps errors proportional.
- Features are *stateless* functions of a row plus a date-level market table, except the lane/city
  target encodings, which are fitted on training rows only (out-of-fold on the training rows themselves).
- Two feature sets: ``market=False`` (usable for the December chart inputs, which carry no market columns
  unless looked up by date) and ``market=True``.
- No city-identity features: 8 cities in validation never occur in train, so geography enters through the
  per-city lat/lon constants and distance. City/lane *residual* encodings fall back to 0 for unseen keys.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
QUOTE_CENTER = 2.05  # quote_signal is U-shaped around this value (EDA)


# --------------------------------------------------------------------------- target
def target(df: pd.DataFrame) -> np.ndarray:
    return np.log(df["posted_rate"].to_numpy() / df["distance"].to_numpy())


def to_rate(pred_log_rpm: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.exp(pred_log_rpm) * df["distance"].to_numpy()


# --------------------------------------------------------------------------- market table
def daily_market_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Date -> daily mean market_index / quote_signal, built from *feature* columns only (no labels).

    market_index barely varies within a day (std 0.025 vs 0.167 between days), so the daily mean is a
    denoised date-level covariate. Built from train+validation features, it also covers every December
    date, which lets the December chart inputs look up their market state by date.
    """
    allrows = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames if "market_index" in f])
    daily = allrows.groupby("date").agg(mi_daily=("market_index", "mean"), qs_daily=("quote_signal", "mean"))
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    full = full.interpolate(limit_direction="both")
    full["mi_7d"] = full["mi_daily"].rolling(7, center=True, min_periods=1).mean()
    full["mi_28d"] = full["mi_daily"].rolling(28, center=True, min_periods=7).mean()
    full["mi_change_7d"] = full["mi_daily"] - full["mi_daily"].shift(7)
    return full


# --------------------------------------------------------------------------- stateless features
def build_features(df: pd.DataFrame, daily: pd.DataFrame | None = None, market: bool = True) -> pd.DataFrame:
    """Return the numeric feature frame (same index as ``df``). ``df`` must already be cleaned (src/data.py)."""
    d = pd.to_datetime(df["date"])
    X = pd.DataFrame(index=df.index)

    # load
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["weight"] = df["weight"]  # NaN kept for the GBM
    X["weight_missing"] = df["weight"].isna().astype(int)
    X["weight_clipped"] = df["weight"].isin([5_000.0, 47_500.0]).astype(int)
    X["distance_floored"] = (df["distance"] <= 70.0).astype(int)
    X["equipment"] = df["equipment"].map(EQUIPMENT_CODES).astype(int)

    # geography (per-city constants; see EDA)
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[c] = df[c] if c in df else np.nan
    X["dlat"] = X["delivery_lat"] - X["pickup_lat"]
    X["dlon"] = X["delivery_lon"] - X["pickup_lon"]
    X["coord_dist"] = np.hypot(X["dlat"], X["dlon"])

    # calendar (no holiday features: EDA found no holiday effect)
    X["dow"] = d.dt.dayofweek
    X["month"] = d.dt.month
    X["day_of_month"] = d.dt.day
    X["day_of_year"] = d.dt.dayofyear

    if market:
        if daily is None:
            raise ValueError("market=True requires the daily market table")
        look = daily.reindex(d.values)
        look.index = df.index
        X["mi_daily"] = look["mi_daily"]
        X["mi_7d"] = look["mi_7d"]
        X["mi_28d"] = look["mi_28d"]
        X["mi_change_7d"] = look["mi_change_7d"]
        X["qs_daily"] = look["qs_daily"]
        if "market_index" in df:
            X["market_index"] = df["market_index"].fillna(look["mi_daily"])
            X["market_index_missing"] = df["market_index"].isna().astype(int)
        else:  # December chart inputs: only the date-level state is known
            X["market_index"] = look["mi_daily"]
            X["market_index_missing"] = 1
        if "quote_signal" in df:
            X["quote_signal"] = df["quote_signal"]
            X["quote_dev"] = (df["quote_signal"] - QUOTE_CENTER).abs()
        else:
            X["quote_signal"] = look["qs_daily"]
            X["quote_dev"] = (look["qs_daily"] - QUOTE_CENTER).abs()
    return X


# --------------------------------------------------------------------------- stateful lane/city encodings
class LaneEncoder:
    """Shrunken mean *residual* of log-$/mile for pickup city, delivery city and lane.

    Residual = y - mean(y | equipment, distance quantile bin), so the encoding captures geography beyond what
    distance and equipment already explain. Unseen keys (e.g. the 8 validation-only cities) get 0.
    Training rows use K-fold out-of-fold encodings so a row never sees its own label.
    """

    KEYS = {
        "enc_pickup": ("pickup",),
        "enc_delivery": ("delivery",),
        "enc_lane": ("pickup", "delivery"),
    }
    SHRINK = {"enc_pickup": 50.0, "enc_delivery": 50.0, "enc_lane": 20.0}
    CLIP = 0.5  # winsorise residuals so label outliers (rpm 0.3 / 14) do not drive the encodings

    def __init__(self, n_bins: int = 20, n_splits: int = 5, seed: int = 0):
        self.n_bins, self.n_splits, self.seed = n_bins, n_splits, seed

    # -- baseline residuals
    def _residual(self, df: pd.DataFrame, y: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self.edges_ = np.unique(np.quantile(df["distance"], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        bins = np.digitize(df["distance"], self.edges_)
        frame = pd.DataFrame({"eq": df["equipment"].to_numpy(), "bin": bins, "y": np.clip(y, -1, 3)})
        if fit:
            self.base_ = frame.groupby(["eq", "bin"])["y"].mean()
            self.base_default_ = float(frame["y"].mean())
        base = pd.Series(list(zip(frame["eq"], frame["bin"]))).map(self.base_.to_dict()).fillna(self.base_default_)
        return np.clip(frame["y"].to_numpy() - base.to_numpy(), -self.CLIP, self.CLIP)

    @staticmethod
    def _key(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
        return df[list(cols)].astype(str).agg("|".join, axis=1) if len(cols) > 1 else df[cols[0]].astype(str)

    def _tables(self, df: pd.DataFrame, resid: np.ndarray) -> dict[str, pd.DataFrame]:
        out = {}
        for name, cols in self.KEYS.items():
            g = pd.DataFrame({"k": self._key(df, cols).to_numpy(), "r": resid}).groupby("k")["r"].agg(["sum", "count"])
            out[name] = g
        return out

    def _apply(self, df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        enc = pd.DataFrame(index=df.index)
        for name, cols in self.KEYS.items():
            g = tables[name].reindex(self._key(df, cols).to_numpy())
            s, n = g["sum"].fillna(0).to_numpy(), g["count"].fillna(0).to_numpy()
            enc[name] = s / (n + self.SHRINK[name])
        enc["lane_count"] = tables["enc_lane"].reindex(self._key(df, self.KEYS["enc_lane"]).to_numpy())["count"].fillna(0).to_numpy()
        return enc

    # -- public API
    def fit_transform(self, df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Fit on ``df`` and return out-of-fold encodings for ``df`` itself."""
        resid = self._residual(df, y, fit=True)
        self.tables_ = self._tables(df, resid)
        oof = pd.DataFrame(index=df.index, columns=["enc_pickup", "enc_delivery", "enc_lane", "lane_count"], dtype=float)
        for tr, te in KFold(self.n_splits, shuffle=True, random_state=self.seed).split(df):
            tables = self._tables(df.iloc[tr], resid[tr])
            oof.iloc[te] = self._apply(df.iloc[te], tables).to_numpy()
        # OOF counts see (K-1)/K of the data; rescale so train/test lane_count are comparable
        oof["lane_count"] = oof["lane_count"] * self.n_splits / (self.n_splits - 1)
        return oof

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, self.tables_)


def build_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    daily: pd.DataFrame | None,
    market: bool = True,
    lane_enc: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Feature matrices for a (train, test) pair. Only ``train`` labels are used (encodings fit on train)."""
    y = target(train)
    X_tr, X_te = build_features(train, daily, market), build_features(test, daily, market)
    if lane_enc:
        enc = LaneEncoder()
        X_tr = X_tr.join(enc.fit_transform(train, y))
        X_te = X_te.join(enc.transform(test))
    return X_tr, X_te, y
