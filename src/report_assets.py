"""Produce the numbers and figures used by the report.

    python src/report_assets.py   ->  reports/metrics.json, reports/figures/cv_folds.png, reports/figures/model_comparison.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT, load_all
from features import daily_market_table
from models import LaneMedianBaseline, LGBMModel, RPMBaseline
from structured_model import StructuredRateModel, make_daily
from validate import FOLDS, HOLDOUT, breakdown, evaluate

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
TEAL, BLUE, ORANGE, GREY = "#064A56", "#2E86AB", "#E07A5F", "#9DAFB3"


def main() -> None:
    train, val = load_all()
    daily, sdaily = daily_market_table(train, val), make_daily(train, val)
    models = {
        "Rate card (equipment x distance bin)": lambda: RPMBaseline(),
        "Lane median": lambda: LaneMedianBaseline(),
        "LightGBM (outliers trimmed)": lambda: LGBMModel(daily, market=False, trim=True),
        "Structured model (final)": lambda: StructuredRateModel(sdaily, time_mode="blend"),
    }
    out: dict = {"folds": {}, "models": {}, "breakdown": {}}
    for f in FOLDS:
        tr = train[train.date <= pd.Timestamp(f.train_end)]
        te = train[(train.date >= pd.Timestamp(f.test_start)) & (train.date <= pd.Timestamp(f.test_end))]
        out["folds"][f.name] = {"train": f"{tr.date.min():%b %d} - {tr.date.max():%b %d}", "n_train": len(tr),
                                "test": f"{te.date.min():%b %d} - {te.date.max():%b %d}", "n_test": len(te)}
    preds = {}
    for name, factory in models.items():
        table, p = evaluate(factory, train, FOLDS, keep_predictions=True)
        out["models"][name] = {"per_fold": table.round(3).reset_index().to_dict("records"),
                               "mean4": table[["MAE", "MAPE%", "RMSE", "bias$", "MAE_excl_outliers"]].mean().round(3).to_dict(),
                               "holdout": table.loc[HOLDOUT.name, ["MAE", "MAPE%", "RMSE", "R2", "WAPE%", "bias$", "MAE_excl_outliers"]].round(3).to_dict()}
        preds[name] = p[HOLDOUT.name]
    out["breakdown"] = {k: v.round(2).reset_index().rename(columns={"index": k}).to_dict("records")
                        for k, v in breakdown(preds["Structured model (final)"]).items()}
    # de-bias scale sweep for the final model
    sweep = {}
    for sc in (1.0, 1.003, 1.006, 1.011):
        t, _ = evaluate(lambda sc=sc: StructuredRateModel(sdaily, time_mode="blend", scale=sc), train, FOLDS)
        sweep[str(sc)] = {"holdout_MAE": round(t.loc[HOLDOUT.name, "MAE"], 2), "holdout_bias": round(t.loc[HOLDOUT.name, "bias$"], 1),
                          "holdout_RMSE": round(t.loc[HOLDOUT.name, "RMSE"], 1), "mean4_MAE": round(t["MAE"].mean(), 2)}
    out["scale_sweep"] = sweep
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=1))

    # ---- figure 1: fold diagram
    fig, ax = plt.subplots(figsize=(9.5, 3.1))
    months = pd.period_range("2025-01", "2025-12", freq="M")
    for i, f in enumerate(FOLDS):
        y = len(FOLDS) - i
        t_end, s0, s1 = pd.Timestamp(f.train_end), pd.Timestamp(f.test_start), pd.Timestamp(f.test_end)
        origin = pd.Timestamp("2025-01-01")
        ax.barh(y, (t_end - origin).days + 1, left=0, color=TEAL, height=.55)
        ax.barh(y, (s1 - s0).days + 1, left=(s0 - origin).days, color=ORANGE, height=.55)
        ax.text(-6, y, f.name.replace(" (holdout)", ""), ha="right", va="center", fontsize=9, fontweight="bold" if f is HOLDOUT else None)
    ax.barh(0, 61, left=(pd.Timestamp("2025-11-01") - pd.Timestamp("2025-01-01")).days, color=BLUE, height=.55)
    ax.text(-6, 0, "Final: Nov-Dec", ha="right", va="center", fontsize=9)
    ax.barh(0, 304, left=0, color=TEAL, height=.55)
    ax.set_xticks([(m.to_timestamp() - pd.Timestamp("2025-01-01")).days for m in months])
    ax.set_xticklabels([m.strftime("%b") for m in months], fontsize=9)
    ax.set_yticks([]); ax.set_xlim(0, 365); ax.set_ylim(-.6, len(FOLDS) + .6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (TEAL, ORANGE, BLUE)],
              labels=["train (expanding window)", "validation fold (next 2 months)", "final predictions (no labels)"],
              loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.17, right=.98, top=.97, bottom=.27)
    fig.savefig(FIG / "cv_folds.png", dpi=170)
    plt.close(fig)

    # ---- figure 2: per-fold MAE by model
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = list(models)
    cols = [GREY, BLUE, ORANGE, TEAL]
    width = .2
    for j, n in enumerate(names):
        vals = [r["MAE"] for r in out["models"][n]["per_fold"]]
        xs = [i + (j - 1.5) * width for i in range(len(FOLDS))]
        ax.bar(xs, vals, width=width, color=cols[j], label=n)
        for x, v in zip(xs, vals):
            ax.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(FOLDS)))
    ax.set_xticklabels([f.name.replace(" (holdout)", "\n(holdout)") for f in FOLDS], fontsize=9)
    ax.set_ylabel("MAE ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9E2E4", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, 260)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=170)
    plt.close(fig)
    print("wrote", REPORTS / "metrics.json", "and figures")


if __name__ == "__main__":
    main()
