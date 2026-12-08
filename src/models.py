"""Baseline and GBM models sharing the ``fit(train_df) / predict(df) -> $ rate`` interface used by validate.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import LaneEncoder, build_features, target, to_rate


class RPMBaseline:
    """Median $/mile by equipment x distance quantile bin (the 'rate card' baseline)."""

    def __init__(self, n_bins: int = 20):
        self.n_bins = n_bins

    def fit(self, train: pd.DataFrame) -> "RPMBaseline":
        self.edges_ = np.unique(np.quantile(train["distance"], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        f = pd.DataFrame({"eq": train["equipment"], "bin": np.digitize(train["distance"], self.edges_),
                          "y": train["posted_rate"] / train["distance"]})
        self.table_ = f.groupby(["eq", "bin"])["y"].median()
        self.default_ = float(f["y"].median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(df["equipment"], np.digitize(df["distance"], self.edges_)))
        rpm = pd.Series(keys).map(self.table_.to_dict()).fillna(self.default_).to_numpy()
        return rpm * df["distance"].to_numpy()


class LaneMedianBaseline(RPMBaseline):
    """Lane x equipment median $/mile where available (>=5 loads), otherwise the rate-card baseline."""

    def fit(self, train: pd.DataFrame) -> "LaneMedianBaseline":
        super().fit(train)
        f = train.assign(rpm=train["posted_rate"] / train["distance"])
        g = f.groupby(["pickup", "delivery", "equipment"])["rpm"].agg(["median", "count"])
        self.lane_ = g[g["count"] >= 5]["median"]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        base = super().predict(df) / df["distance"].to_numpy()
        keys = pd.MultiIndex.from_frame(df[["pickup", "delivery", "equipment"]])
        lane = self.lane_.reindex(keys).to_numpy()
        return np.where(np.isnan(lane), base, lane) * df["distance"].to_numpy()


class LGBMModel:
    """LightGBM on log($/mile) with outlier-trimmed training. Comparison model; the structured model is the main one."""

    DEFAULTS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    objective="regression", verbose=-1, n_jobs=-1, random_state=0)

    def __init__(self, daily: pd.DataFrame | None, market: bool = True, lane_enc: bool = True,
                 trim: bool = True, **params):
        self.daily, self.market, self.lane_enc, self.trim = daily, market, lane_enc, trim
        self.params = {**self.DEFAULTS, **params}

    def fit(self, train: pd.DataFrame) -> "LGBMModel":
        import lightgbm as lgb

        if self.trim:  # drop implausible labels (rpm <1 or >5) from TRAINING only; test rows are never dropped
            rpm = train["posted_rate"] / train["distance"]
            train = train[(rpm >= 1) & (rpm <= 5)]
        y = target(train)
        X = build_features(train, self.daily, self.market)
        if self.lane_enc:
            self.encoder_ = LaneEncoder()
            X = X.join(self.encoder_.fit_transform(train, y))  # out-of-fold on train; tables kept for predict
        self.columns_ = list(X.columns)
        self.model_ = lgb.LGBMRegressor(**self.params).fit(X, y, categorical_feature=["equipment"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = build_features(df, self.daily, self.market)
        if self.lane_enc:
            X = X.join(self.encoder_.transform(df))
        return to_rate(self.model_.predict(X[self.columns_]), df)
