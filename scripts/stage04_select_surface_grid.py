#!/usr/bin/env python3
"""Step 2: Decide fixed maturity and log-moneyness grids for IV surface forecasting.

Reads cleaned option quotes and produces:
- maturity coverage report per ticker for candidate DTEs
- k-range density stats per ticker
- recommended grid config JSON
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_paths import (
    CORE_FIELDS_INPUT_DEFAULT,
    SURFACE_GRID_CANONICAL,
    SURFACE_GRID_REPORT_CANONICAL,
)

INPUT_DEFAULT = CORE_FIELDS_INPUT_DEFAULT
REPORT_DEFAULT = SURFACE_GRID_REPORT_CANONICAL
GRID_DEFAULT = SURFACE_GRID_CANONICAL


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decide surface grid based on data coverage.")
    p.add_argument("--input", default=INPUT_DEFAULT, help="Input clean core-field CSV")
    p.add_argument("--report", default=REPORT_DEFAULT, help="Output report JSON")
    p.add_argument("--grid", default=GRID_DEFAULT, help="Output chosen grid JSON")
    p.add_argument("--chunksize", type=int, default=1_000_000)
    p.add_argument(
        "--tau-days",
        default="30,60,90",
        help="Candidate maturity days. Re-include archived tenors later via --tau-days if needed.",
    )
    p.add_argument("--windows", default="0,2,5", help="Coverage tolerance windows in days")
    p.add_argument("--k-min", type=float, default=-0.5)
    p.add_argument("--k-max", type=float, default=0.5)
    p.add_argument("--k-points", type=int, default=51)
    p.add_argument("--wider-k-min", type=float, default=-0.6)
    p.add_argument("--wider-k-max", type=float, default=0.6)
    p.add_argument("--wider-k-points", type=int, default=61)
    p.add_argument(
        "--wider-threshold",
        type=float,
        default=0.90,
        help="If any ticker has less than this fraction inside default k-range, use wider range",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    report_path = Path(args.report)
    grid_path = Path(args.grid)
    tau_days = parse_int_list(args.tau_days)
    windows = parse_int_list(args.windows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    grid_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: all trading dates per ticker
    total_date_sets: dict[str, set[int]] = {}
    rows_total = 0
    for chunk in pd.read_csv(input_path, usecols=["ticker", "date"], parse_dates=["date"], chunksize=args.chunksize):
        rows_total += len(chunk)
        chunk["ticker"] = chunk["ticker"].astype(str)
        chunk["date_int"] = chunk["date"].dt.strftime("%Y%m%d").astype("int32")
        dedup = chunk[["ticker", "date_int"]].drop_duplicates()
        for t, grp in dedup.groupby("ticker"):
            total_date_sets.setdefault(t, set()).update(grp["date_int"].tolist())

    tickers = sorted(total_date_sets)
    date_to_idx = {
        t: {d: i for i, d in enumerate(sorted(total_date_sets[t]))}
        for t in tickers
    }
    n_dates = {t: len(total_date_sets[t]) for t in tickers}

    # Coverage masks per ticker / target-day / window
    cov_masks: dict[tuple[str, int, int], np.ndarray] = {}
    for t in tickers:
        for d in tau_days:
            for w in windows:
                cov_masks[(t, d, w)] = np.zeros(n_dates[t], dtype=bool)

    # k coverage stats per ticker
    k_stats = {
        t: {
            "n": 0,
            "in_default": 0,
            "in_wider": 0,
            "k_min": np.inf,
            "k_max": -np.inf,
        }
        for t in tickers
    }

    # Pass 2: maturity coverage + k density
    usecols = ["ticker", "date", "tau", "k"]
    for chunk in pd.read_csv(input_path, usecols=usecols, parse_dates=["date"], chunksize=args.chunksize):
        chunk["ticker"] = chunk["ticker"].astype(str)
        chunk["dte"] = (chunk["tau"].astype(float) * 365.0).round().astype("int32")
        chunk["date_int"] = chunk["date"].dt.strftime("%Y%m%d").astype("int32")

        # k stats
        for t, grp in chunk.groupby("ticker"):
            kv = grp["k"].astype(float).to_numpy()
            finite = np.isfinite(kv)
            kv = kv[finite]
            if kv.size == 0:
                continue
            ks = k_stats[t]
            ks["n"] += int(kv.size)
            ks["in_default"] += int(((kv >= args.k_min) & (kv <= args.k_max)).sum())
            ks["in_wider"] += int(((kv >= args.wider_k_min) & (kv <= args.wider_k_max)).sum())
            ks["k_min"] = float(min(ks["k_min"], kv.min()))
            ks["k_max"] = float(max(ks["k_max"], kv.max()))

        # date-level dedup before mask updates
        dedup = chunk[["ticker", "date_int", "dte"]].drop_duplicates()
        for t, grp in dedup.groupby("ticker"):
            idx_map = date_to_idx[t]
            date_idx = grp["date_int"].map(idx_map).to_numpy(dtype=int)
            dte_vals = grp["dte"].to_numpy(dtype=int)

            for d in tau_days:
                delta = np.abs(dte_vals - d)
                for w in windows:
                    m = delta <= w
                    if m.any():
                        cov_masks[(t, d, w)][date_idx[m]] = True

    total_dates_out = {t: n_dates[t] for t in tickers}

    # Build coverage report
    coverage = {}
    for d in tau_days:
        by_window = {}
        for w in windows:
            per_ticker = {}
            min_rate = 1.0
            for t in tickers:
                rate = float(cov_masks[(t, d, w)].mean()) if n_dates[t] else 0.0
                per_ticker[t] = rate
                min_rate = min(min_rate, rate)
            by_window[str(w)] = {
                "min_across_tickers": min_rate,
                "per_ticker": per_ticker,
            }
        coverage[str(d)] = by_window

    k_coverage = {}
    use_wider = False
    for t in tickers:
        n = max(k_stats[t]["n"], 1)
        default_frac = k_stats[t]["in_default"] / n
        wider_frac = k_stats[t]["in_wider"] / n
        if default_frac < args.wider_threshold:
            use_wider = True
        k_coverage[t] = {
            "rows": int(k_stats[t]["n"]),
            f"frac_in_[{args.k_min},{args.k_max}]": float(default_frac),
            f"frac_in_[{args.wider_k_min},{args.wider_k_max}]": float(wider_frac),
            "k_min": float(k_stats[t]["k_min"]),
            "k_max": float(k_stats[t]["k_max"]),
        }

    chosen_k_min = args.wider_k_min if use_wider else args.k_min
    chosen_k_max = args.wider_k_max if use_wider else args.k_max
    chosen_k_points = args.wider_k_points if use_wider else args.k_points
    k_grid = np.linspace(chosen_k_min, chosen_k_max, chosen_k_points).round(6).tolist()

    report = {
        "input": str(input_path),
        "rows_total": rows_total,
        "tickers": tickers,
        "total_dates_per_ticker": total_dates_out,
        "tau_days_candidates": tau_days,
        "coverage_windows_days": windows,
        "maturity_coverage": coverage,
        "k_coverage": k_coverage,
        "chosen_k_grid": {
            "k_min": chosen_k_min,
            "k_max": chosen_k_max,
            "k_points": chosen_k_points,
            "used_wider_grid": use_wider,
            "wider_threshold": args.wider_threshold,
        },
    }
    tau_years = [round(d / 365.0, 8) for d in tau_days]
    grid = {
        "tau_days": tau_days,
        "tau_years": tau_years,
        "k_grid": k_grid,
        "k_min": chosen_k_min,
        "k_max": chosen_k_max,
        "k_points": chosen_k_points,
        "target": "W_t[k_g, tau_g] = sigma^2(k_g, tau_g) * tau_g",
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(grid_path, "w", encoding="utf-8") as f:
        json.dump(grid, f, indent=2)

    print("Finished grid decision.")
    print(f"Report: {report_path}")
    print(f"Grid:   {grid_path}")
    print(f"Tickers: {tickers}")
    print(f"Chosen k grid: [{chosen_k_min}, {chosen_k_max}] with {chosen_k_points} points")


if __name__ == "__main__":
    main()
