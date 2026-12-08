"""Exploratory analysis. Run: python src/eda.py  ->  prints findings, saves figures to reports/figures/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT, load_raw

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COLORS = {"Dry Van": "#064A56", "Reefer": "#2E86AB", "Flatbed": "#E07A5F"}


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    t, v = load_raw("train_test.csv"), load_raw("validation.csv")
    t["rpm"] = t.posted_rate / t.distance
    t["month"] = t.date.dt.to_period("M")
    outlier = (t.rpm > 5) | (t.rpm < 1)

    section("Shape / ranges")
    print(f"train {t.shape} {t.date.min():%F}..{t.date.max():%F} | validation {v.shape} {v.date.min():%F}..{v.date.max():%F}")
    print("missing train:", t.isna().sum()[lambda s: s > 0].to_dict(), "| val:", v.isna().sum()[lambda s: s > 0].to_dict())

    section("Data quality")
    for name, d in (("train", t), ("val", v)):
        print(f"{name}: neg weight={int((d.weight < 0).sum())}, |w|==47500={int((d.weight.abs() == 47500).sum())}, "
              f"|w|==5000={int((d.weight.abs() == 5000).sum())}, distance==70={int((d.distance == 70).sum())}")
    cities = pd.concat([
        t[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
        t[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1),
    ])
    print(f"{cities.c.nunique()} cities; distinct coords per city: {cities.groupby('c')[['lat', 'lon']].nunique().max().max()} "
          "-> lat/lon are a fixed per-city constant (clipped at lat 25.5 / lon -69.5), not independent information")
    lane = t.groupby(["pickup", "delivery"]).distance.std()
    print(f"distance jitter inside a lane: median std {lane.median():.1f} mi (per-load noise)")
    print("rpm quantiles:", t.rpm.quantile([.001, .01, .5, .99, .999]).round(2).to_dict(),
          f"| rpm>5 or <1: {int(outlier.sum())} ({outlier.mean():.2%})")
    short = t.distance < 150
    print(f"loads <150mi: {int(short.sum())} ({short.mean():.1%}) hold {int((outlier & short).sum())} of {int(outlier.sum())} rpm outliers")

    section("quote_signal leak check")
    cm = t[~outlier].groupby("month").apply(lambda g: g.quote_signal.corr(g.rpm), include_groups=False).round(3)
    print("train corr(quote_signal, $/mile) by month:", {str(k): float(x) for k, x in cm.items()})
    vm = v.groupby(v.date.dt.to_period("M")).apply(lambda g: g.quote_signal.corr(np.log(g.distance)), include_groups=False).round(3)
    print("validation corr(quote_signal, log distance):", {str(k): float(x) for k, x in vm.items()},
          "(train: about -0.8/+0.8 depending on month) -> quote_signal is NOT used")

    section("Lane coverage (validation vs train)")
    tl, vl = set(zip(t.pickup, t.delivery)), set(zip(v.pickup, v.delivery))
    unseen = np.mean([(a, b) not in tl for a, b in zip(v.pickup, v.delivery)])
    print(f"validation lanes unseen in train: {len(vl - tl)}/{len(vl)} lanes = {unseen:.1%} of validation loads")

    section("Drivers of rate")
    lr = t.assign(lr=np.log(t.rpm))[["lr", "market_index", "weight", "distance"]].corr().lr
    print("log-rpm correlations:", lr.round(3).to_dict())
    print("rpm by equipment:", t.groupby("equipment").rpm.mean().round(3).to_dict())
    print("rpm by month:", {str(k): round(x, 3) for k, x in t.groupby("month").rpm.mean().items()})
    print("rpm by day-of-week:", t.groupby(t.date.dt.dayofweek).rpm.mean().round(3).to_dict())
    print("rpm by market_index quintile:", t.groupby(pd.qcut(t.market_index, 5), observed=True).rpm.mean().round(3).values)
    print("market_index monthly mean  train:", t.groupby("month").market_index.mean().round(3).values,
          "| val:", v.groupby(v.date.dt.to_period("M")).market_index.mean().round(3).values)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for eq, g in t.groupby("equipment"):
        ax[0].scatter(g.distance, g.posted_rate, s=2, alpha=.25, color=COLORS[eq], label=eq)
        ax[1].scatter(g.distance, g.rpm, s=2, alpha=.25, color=COLORS[eq], label=eq)
    ax[0].set(xlabel="distance (mi)", ylabel="posted_rate ($)", title="Rate vs distance")
    ax[1].set(xlabel="distance (mi)", ylabel="$/mile", title="$/mile vs distance (short hauls pay more per mile)", ylim=(0, 8))
    ax[0].legend(markerscale=5)
    fig.tight_layout()
    fig.savefig(FIG / "rate_vs_distance.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    daily = pd.concat([t, v]).groupby("date").market_index.mean()
    ax[0].plot(daily.index, daily.values, color="#064A56")
    ax[0].axvline(pd.Timestamp("2025-11-01"), color="#E07A5F", ls="--")
    ax[0].set(title="Daily mean market_index (dashed = validation starts)", ylabel="market_index")
    ax[1].plot(t.groupby("date").rpm.mean(), color="#2E86AB")
    ax[1].set(title="Daily mean $/mile (train)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "time_drift.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].hist(np.log(t.rpm), bins=120, color="#064A56")
    ax[0].set(title="log($/mile)")
    ax[1].hist(t.weight.abs().dropna(), bins=80, color="#064A56")
    ax[1].set(title="|weight| (spikes at 5,000 / 47,500 = clipping)")
    clean_t = t[~outlier]
    by_month = clean_t.groupby("month").apply(lambda g: g.quote_signal.corr(g.rpm), include_groups=False)
    ax[2].bar([str(m)[5:] for m in by_month.index], by_month.values, color=["#064A56" if x > 0 else "#E07A5F" for x in by_month.values])
    ax[2].set(title="corr(quote_signal, $/mile) by month: label leak", xlabel="2025 month", ylim=(-1.05, 1.05))
    ax[2].axhline(0, color="#9DAFB3", lw=.8)
    fig.tight_layout()
    fig.savefig(FIG / "distributions.png", dpi=130)
    plt.close(fig)
    print(f"\nFigures saved to {FIG}")


if __name__ == "__main__":
    main()
