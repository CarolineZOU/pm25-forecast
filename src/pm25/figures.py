"""Draw the two README figures from the saved results: python -m pm25.figures"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
MODEL, BASELINE, PERSIST = "#257de0", "#b3b3b3", "#f47230"
BASELINES = {"Persistence", "Monthly average"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def error_by_model() -> None:
    m = pd.read_csv(RESULTS / "metrics.csv")
    order = m[m.horizon_days == 1].sort_values("RMSE", ascending=False).model.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, h in zip(axes, (1, 3)):
        part = m[m.horizon_days == h].set_index("model").loc[order]
        colors = [BASELINE if name in BASELINES else MODEL for name in part.index]
        bars = ax.barh(part.index, part.RMSE, height=0.6, color=colors)
        for bar, value in zip(bars, part.RMSE):
            ax.text(value + 0.6, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center",
                    fontsize=9, color=INK)
        ax.set_title(f"{h}-day-ahead forecast", loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, 50)
        ax.set_xlabel("RMSE on the 2023 test year (µg/m³, lower is better)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASELINE, MODEL)]
    fig.suptitle("Both learned models beat the two simple baselines on the 2023 test year,\n"
                 "one day ahead and three days ahead.",
                 x=0.01, y=0.99, ha="left", fontsize=11, color=INK)
    fig.legend(handles, ["Simple baseline", "Learned model"], loc="upper left", frameon=False,
               ncol=2, bbox_to_anchor=(0.005, 0.89))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.15, top=0.72, wspace=0.08)
    fig.savefig(FIGURES / "error_by_model.png", dpi=200)
    plt.close(fig)


def autumn_forecasts() -> None:
    d = pd.read_csv(RESULTS / "test_predictions_1day.csv", parse_dates=["date"]).set_index("date")
    d = d.asfreq("D").loc["2023-10-01":"2023-12-31"]   # missing rows become gaps, not straight lines
    gap = d.index[d.isna().all(axis=1)]
    cities = ("Beijing", "Tianjin", "Shijiazhuang")
    fig, axes = plt.subplots(len(cities), 1, figsize=(10, 7.2), sharex=True)
    for ax, city in zip(axes, cities):
        if len(gap):
            ax.axvspan(gap[0] - pd.Timedelta("12h"), gap[-1] + pd.Timedelta("12h"), color="#f2f2f2", zorder=0)
            ax.text(gap[len(gap) // 2], 190, "source gap,\nexcluded", fontsize=7.5,
                    color=MUTED, ha="center", va="top")
        ax.axhline(75, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(d.index[0], 79, "daily limit 75", fontsize=8, color=MUTED)
        ax.plot(d.index, d[f"{city}|actual"], color=INK, linewidth=2, label="Observed")
        ax.plot(d.index, d[f"{city}|Persistence"], color=PERSIST, linewidth=1.5, label="Persistence (today's value)")
        ax.plot(d.index, d[f"{city}|Graph network"], color=MODEL, linewidth=2, label="Graph network")
        ax.set_title(city, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 210)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Next-day forecasts, Oct–Dec 2023 (held-out test data)", x=0.01, y=0.99, ha="left",
                 fontsize=12, color=INK)
    fig.legend(handles, labels, loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.005, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "autumn_2023_forecasts.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    error_by_model()
    autumn_forecasts()


if __name__ == "__main__":
    main()
