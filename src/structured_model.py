"""Structured (near-parametric) freight-rate model discovered from residual analysis.

Self-contained (numpy / pandas / scikit-learn only).  Interface used by src/validate.py:
    model = StructuredRateModel(daily).fit(train_df);  model.predict(df) -> dollars

Target: y = log(posted_rate / distance).  Discovered structure (all fitted in-fold, see report):
  y = f_eq(log distance)                      equipment x cubic-spline curve in log distance
    + 0.0395 * tanh((weight - 29600)/8300)    weight sigmoid (identical across equipment/distance/time)
    + b_mi * market_index                     per-load market_index (NOT lagged / smoothed: same day is right)
    + b_t * t/300                             LINEAR time trend (~ +2% per 100 days)  <- needs extrapolation
    + A_eq * max(0, 30 - days_to_quarter_end)/30   quarter-end surge, A = .024 DryVan / .048 Reefer / .077 Flatbed
    + u[pickup_city] + u[delivery_city]       one SYMMETRIC city effect (ridge); unseen cities -> lat/lon kernel
    + lane effect (ordered lane, shrunken)    idiosyncratic, direction-specific, stable over time
    + noise ~ N(0, 0.015)   (homoscedastic) + 1.4% label outliers (x e^{+-1.1}), unpredictable
quote_signal is intentionally NOT used: it is 91% explained by non-label features (distance/equipment/calendar
regime) and carries no label information once quarter-end and trend are modelled.

time_mode:
  "linear"  : mi + linear trend                       (robust extrapolation, recommended default)
  "quad"    : mi + trend + trend^2 + day-of-week      (better in all of F2-F4, but extrapolates curvature)
  "blend"   : average of the two in log space         (hedge)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

EQ = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
T0 = pd.Timestamp("2025-01-01")
RAMP_AMP = np.array([0.0241, 0.048, 0.0769])      # log-uplift at quarter end by equipment (Dry Van, Reefer, Flatbed)
W_CENTER, W_SCALE, W_AMP = 29600.0, 8300.0, 0.0395


# ----------------------------------------------------------------------------- daily table (no labels)
def make_daily(*frames: pd.DataFrame) -> pd.DataFrame:
    """date -> mi_daily (mean of market_index over loads that day), interpolated over missing dates."""
    allrows = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f])
    d = allrows.groupby("date").agg(mi_daily=("market_index", "mean"))
    full = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D")).interpolate(limit_direction="both")
    return full


# ----------------------------------------------------------------------------- stateless extra features
def time_parts(dates) -> tuple[np.ndarray, np.ndarray]:
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    t = (d - T0).dt.days.values.astype(float)
    qe = d.dt.to_period("Q").dt.end_time.dt.normalize()
    dtq = (qe - d).dt.days.values.astype(float)
    return t, dtq


def build_extra_features(df: pd.DataFrame, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stateless discovered features (same index as df). `daily` = make_daily(...) table (for the market columns).

    t_days            days since 2025-01-01  (GBMs cannot extrapolate it: use it only in a linear/ridge part)
    dtq, ramp30       days to quarter end; clip((30-dtq)/30, 0, 1)  -> quarter-end surge shape
    ramp30_eq         ramp30 * amplitude by equipment (.024/.048/.077): expected log uplift of the surge
    weight_tanh       tanh((weight-29600)/8300)  (0 if missing); weight_eff = 0.0395 * weight_tanh
    mi_load           per-load market_index (daily mean if missing / not provided)
    mi_daily, mi_dev  daily mean, and load minus daily mean (within-day noise, still informative: slope ~0.12)
    mi_dev7           daily mi minus centred 7-day mean (weekly cycle of the index; Thursday peak, Sunday trough)
    dow, t2           weekday; (t/300)^2
    """
    X = pd.DataFrame(index=df.index)
    t, dtq = time_parts(df["date"])
    eq = df["equipment"].map(EQ).values
    X["t_days"] = t
    X["dtq"] = dtq
    X["ramp30"] = np.clip((30 - dtq) / 30, 0, 1)
    X["ramp30_eq"] = X["ramp30"].values * RAMP_AMP[eq]
    w = df["weight"].abs().values.astype(float)
    X["weight_tanh"] = np.where(np.isnan(w), 0.0, np.tanh((w - W_CENTER) / W_SCALE))
    X["weight_eff"] = W_AMP * X["weight_tanh"]
    X["dow"] = pd.to_datetime(df["date"]).dt.dayofweek.values
    X["t2"] = (t / 300.0) ** 2
    if daily is not None:
        look = daily.reindex(pd.to_datetime(df["date"]).values)["mi_daily"].values
        X["mi_daily"] = look
        m = df["market_index"].values.astype(float) if "market_index" in df else look
        X["mi_load"] = np.where(np.isnan(m), look, m)
        X["mi_dev"] = X["mi_load"] - look
        cen7 = daily["mi_daily"].rolling(7, center=True, min_periods=1).mean()
        X["mi_dev7"] = (daily["mi_daily"] - cen7).reindex(pd.to_datetime(df["date"]).values).values
    return X


# ----------------------------------------------------------------------------- model
class _Core:
    def __init__(self, daily, time_mode, ramp_H, city_ridge, lane_shrink, bw, n_knots, ridge, trim2, coords,
                 use_city, use_lane, eq_ramp, use_ramp, use_trend, use_mi, use_weight):
        self.daily, self.time_mode, self.ramp_H = daily, time_mode, ramp_H
        self.city_ridge, self.lane_shrink, self.bw, self.nk, self.ridge, self.trim2 = city_ridge, lane_shrink, bw, n_knots, ridge, trim2
        self.coords, self.use_city, self.use_lane, self.eq_ramp = coords, use_city, use_lane, eq_ramp
        self.use_ramp, self.use_trend, self.use_mi, self.use_weight = use_ramp, use_trend, use_mi, use_weight

    def _design(self, df, fit):
        eq = df["equipment"].map(EQ).values
        ld = np.log(df["distance"].values)
        if fit:
            self.sp_ = SplineTransformer(n_knots=self.nk, degree=3, knots="quantile", extrapolation="linear").fit(ld.reshape(-1, 1))
        B = self.sp_.transform(ld.reshape(-1, 1))
        e1, e2 = (eq == 1)[:, None].astype(float), (eq == 2)[:, None].astype(float)
        cols = [B, B * e1, B * e2, np.c_[eq == 1, eq == 2].astype(float)]
        F = build_extra_features(df, self.daily)
        if self.use_weight:
            cols.append(F["weight_tanh"].values[:, None])
        if self.use_mi:
            cols.append(F["mi_load"].values[:, None])
        if self.use_trend:
            cols.append((F["t_days"].values / 300.0)[:, None])
        if self.use_ramp:
            ramp = np.clip((self.ramp_H - F["dtq"].values) / self.ramp_H, 0, 1)[:, None]
            cols.append(ramp)
            if self.eq_ramp:
                cols += [ramp * e1, ramp * e2]
        if self.time_mode == "quad":
            cols.append(F["t2"].values[:, None])
            dw = F["dow"].values
            cols.append(np.c_[[(dw == k) for k in range(1, 7)]].T.astype(float))
        return np.c_[tuple(cols)]

    def _cmat(self, df):
        n = len(self.cities_)
        Z = np.zeros((len(df), n))
        for side in ("pickup", "delivery"):
            ix = df[side].map(self.cix_).values
            ok = ~np.isnan(ix)
            Z[np.where(ok)[0], ix[ok].astype(int)] += 1
        return Z

    def fit(self, train):
        y = np.log(train["posted_rate"].values / train["distance"].values)
        rpm = train["posted_rate"].values / train["distance"].values
        keep = (rpm >= 1) & (rpm <= 5)
        tr, y = train[keep], y[keep]
        X = np.c_[np.ones(len(tr)), self._design(tr, True)]
        self.k_ = X.shape[1]
        pen = np.r_[0.0, np.full(self.k_ - 1, self.ridge)]
        if self.use_city:
            self.cities_ = sorted(set(tr["pickup"]) | set(tr["delivery"]))
            self.cix_ = {c: i for i, c in enumerate(self.cities_)}
            Z = self._cmat(tr)
            X = np.c_[X, Z]
            pen = np.r_[pen, np.full(Z.shape[1], self.city_ridge)]
        coef = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
        res = y - X @ coef
        if self.trim2 is not None:  # drop the ~30 label outliers that the rpm rule misses (|resid| > 0.2)
            ok = np.abs(res) < self.trim2
            X, y, tr = X[ok], y[ok], tr[ok]
            coef = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
            res = y - X @ coef
        self.coef_, self.sigma_ = coef, res.std()
        if self.use_city:
            self.u_ = pd.Series(coef[self.k_:], index=self.cities_)
            cc = {}
            for side in ("pickup", "delivery"):
                if side + "_lat" in tr:
                    for r in tr[[side, side + "_lat", side + "_lon"]].drop_duplicates(side).itertuples(index=False):
                        cc[r[0]] = (r[1], r[2])
            if self.coords is not None:
                cc.update({k: v for k, v in self.coords.items() if k not in cc})
            self.cc_ = cc
            self.known_ = np.array([cc[c] for c in self.cities_])
        if self.use_lane and self.lane_shrink is not None:
            g = pd.DataFrame({"l": (tr["pickup"] + "|" + tr["delivery"]).values, "r": res}).groupby("l")["r"].agg(["sum", "count"])
            self.lane_ = g["sum"] / (g["count"] + self.lane_shrink)
        return self

    def _city_eff(self, df):
        out = np.zeros(len(df))
        for side in ("pickup", "delivery"):
            e = df[side].map(self.u_).values.astype(float)
            unk = np.isnan(e)
            if unk.any():
                if side + "_lat" in df:
                    lat, lon = df[side + "_lat"].values[unk], df[side + "_lon"].values[unk]
                else:
                    ll = np.array([self.cc_.get(c, (np.nan, np.nan)) for c in df[side].values[unk]])
                    lat, lon = ll[:, 0], ll[:, 1]
                d2 = (lat[:, None] - self.known_[None, :, 0]) ** 2 + (lon[:, None] - self.known_[None, :, 1]) ** 2
                w = np.exp(-d2 / (2 * self.bw ** 2)) + 1e-12
                est = (w * self.u_.values[None, :]).sum(1) / w.sum(1)
                e[unk] = np.where(np.isnan(est), 0.0, est)
            out += e
        return out

    def predict_log(self, df):
        X = np.c_[np.ones(len(df)), self._design(df, False)]
        p = X @ self.coef_[: self.k_]
        if self.use_city:
            p = p + self._city_eff(df)
        if self.use_lane and self.lane_shrink is not None:
            p = p + pd.Series((df["pickup"] + "|" + df["delivery"]).values).map(self.lane_).fillna(0.0).values
        return p


class StructuredRateModel:
    """fit(train_df) / predict(df) -> dollars.  See module docstring.  `scale` multiplies the final dollar
    prediction (1.0 = median-optimal for MAE; ~1.011 is the mean-optimal factor because of the 1.4% outliers)."""

    def __init__(self, daily, time_mode="linear", ramp_H=30, city_ridge=3.0, lane_shrink=3.0, bw=2.0, n_knots=8,
                 ridge=1e-3, trim2=0.2, coords=None, use_city=True, use_lane=True, eq_ramp=True, scale=1.0,
                 use_ramp=True, use_trend=True, use_mi=True, use_weight=True):
        self.time_mode, self.scale = time_mode, scale
        kw = dict(daily=daily, ramp_H=ramp_H, city_ridge=city_ridge, lane_shrink=lane_shrink, bw=bw, n_knots=n_knots,
                  ridge=ridge, trim2=trim2, coords=coords, use_city=use_city, use_lane=use_lane, eq_ramp=eq_ramp,
                  use_ramp=use_ramp, use_trend=use_trend, use_mi=use_mi, use_weight=use_weight)
        modes = ["linear", "quad"] if time_mode == "blend" else [time_mode]
        self.cores = [_Core(time_mode=m, **kw) for m in modes]

    def fit(self, train):
        for c in self.cores:
            c.fit(train)
        return self

    def predict_log(self, df):
        return np.mean([c.predict_log(df) for c in self.cores], axis=0)

    def predict(self, df):
        return self.scale * np.exp(self.predict_log(df)) * df["distance"].values
