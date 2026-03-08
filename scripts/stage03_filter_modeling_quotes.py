#!/usr/bin/env python3
"""Create a stricter modeling view from model_core_fields and report coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_paths import (
    CORE_FIELDS_CANONICAL,
    MODELING_COVERAGE_CANONICAL,
    MODELING_FIELDS_CANONICAL,
    MODELING_REPORT_CANONICAL,
    MODELING_SUMMARY_CANONICAL,
)

INPUT_DEFAULT = CORE_FIELDS_CANONICAL
OUTPUT_DEFAULT = MODELING_FIELDS_CANONICAL
REPORT_DEFAULT = MODELING_REPORT_CANONICAL
COVERAGE_DEFAULT = MODELING_COVERAGE_CANONICAL
SUMMARY_DEFAULT = MODELING_SUMMARY_CANONICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter model_core_fields to a stricter modeling dataset.")
    p.add_argument("--input", default=INPUT_DEFAULT)
    p.add_argument("--output", default=OUTPUT_DEFAULT)
    p.add_argument("--report", default=REPORT_DEFAULT)
    p.add_argument("--coverage-csv", default=COVERAGE_DEFAULT)
    p.add_argument("--coverage-summary", default=SUMMARY_DEFAULT)
    p.add_argument("--chunksize", type=int, default=1_000_000)
    p.add_argument("--max-abs-k", type=float, default=2.0)
    p.add_argument("--max-sigma", type=float, default=5.0)
    p.add_argument("--max-w", type=float, default=2.0)
    p.add_argument("--drop-zero-bid", action="store_true", default=True)
    p.add_argument("--drop-zero-vega", action="store_true", default=True)
    p.add_argument("--keep-vendor-only", action="store_true", default=True)
    p.add_argument("--grid-k-min", type=float, default=-0.8)
    p.add_argument("--grid-k-max", type=float, default=0.8)
    p.add_argument("--tau-days", default="30,60,90")
    p.add_argument("--train-end-date", default="2018-12-31")
    p.add_argument("--val-end-date", default="2021-12-31")
    return p.parse_args()


def nearest_tau_bucket(tau_days: np.ndarray, targets: np.ndarray, rel_tol: float = 0.30) -> np.ndarray:
    out = np.full(len(tau_days), np.nan, dtype=float)
    for i, td in enumerate(tau_days):
        if not np.isfinite(td):
            continue
        rel = np.abs(targets - td) / np.maximum(targets, 1.0)
        j = int(np.argmin(rel))
        if rel[j] <= rel_tol:
            out[i] = float(targets[j])
    return out


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)
    coverage_csv_path = Path(args.coverage_csv)
    coverage_summary_path = Path(args.coverage_summary)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    tau_targets = np.asarray([int(x) for x in args.tau_days.split(",") if x.strip()], dtype=float)
    k_bins = np.asarray([-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8], dtype=float)

    counters = {
        "rows_total": 0,
        "rows_kept": 0,
        "rows_dropped": 0,
        "dropped_zero_bid": 0,
        "dropped_zero_vega": 0,
        "dropped_abs_k_gt_max": 0,
        "dropped_sigma_gt_max": 0,
        "dropped_w_gt_max": 0,
        "dropped_recomputed_iv": 0,
    }

    coverage_parts: list[pd.DataFrame] = []
    write_header = True

    usecols = [
        "ticker",
        "date",
        "tau",
        "k",
        "sigma_final",
        "w",
        "best_bid",
        "vega",
        "iv_source",
    ]

    for chunk in pd.read_csv(input_path, chunksize=args.chunksize):
        counters["rows_total"] += len(chunk)

        bid = pd.to_numeric(chunk["best_bid"], errors="coerce")
        vega = pd.to_numeric(chunk["vega"], errors="coerce")
        k = pd.to_numeric(chunk["k"], errors="coerce")
        sigma = pd.to_numeric(chunk["sigma_final"], errors="coerce")
        w = pd.to_numeric(chunk["w"], errors="coerce")
        iv_source = chunk["iv_source"].astype(str).str.lower()

        f_zero_bid = bid <= 0 if args.drop_zero_bid else pd.Series(False, index=chunk.index)
        f_zero_vega = vega <= 0 if args.drop_zero_vega else pd.Series(False, index=chunk.index)
        f_k = k.abs() > float(args.max_abs_k)
        f_sigma = sigma > float(args.max_sigma)
        f_w = w > float(args.max_w)
        f_recomputed = iv_source != "dataset" if args.keep_vendor_only else pd.Series(False, index=chunk.index)

        counters["dropped_zero_bid"] += int(f_zero_bid.sum())
        counters["dropped_zero_vega"] += int(f_zero_vega.sum())
        counters["dropped_abs_k_gt_max"] += int(f_k.sum())
        counters["dropped_sigma_gt_max"] += int(f_sigma.sum())
        counters["dropped_w_gt_max"] += int(f_w.sum())
        counters["dropped_recomputed_iv"] += int(f_recomputed.sum())

        drop_mask = f_zero_bid | f_zero_vega | f_k | f_sigma | f_w | f_recomputed
        keep_mask = ~drop_mask

        kept = chunk.loc[keep_mask].copy()
        counters["rows_kept"] += int(keep_mask.sum())
        counters["rows_dropped"] += int(drop_mask.sum())

        kept.to_csv(output_path, mode="w" if write_header else "a", header=write_header, index=False)
        write_header = False

        if kept.empty:
            continue

        cov = kept[["ticker", "date", "tau", "k"]].copy()
        cov["date"] = pd.to_datetime(cov["date"], errors="coerce")
        cov["tau_days"] = np.rint(pd.to_numeric(cov["tau"], errors="coerce") * 365.0)
        cov["tau_bucket"] = nearest_tau_bucket(cov["tau_days"].to_numpy(dtype=float), tau_targets)
        cov["in_grid_domain"] = cov["k"].between(args.grid_k_min, args.grid_k_max)
        cov = cov[cov["tau_bucket"].notna() & cov["in_grid_domain"]].copy()
        if cov.empty:
            continue

        cov["k_bin"] = pd.cut(cov["k"], bins=k_bins, include_lowest=True)
        cov["split"] = np.where(
            cov["date"] <= pd.Timestamp(args.train_end_date),
            "train",
            np.where(cov["date"] <= pd.Timestamp(args.val_end_date), "val", "test"),
        )
        grp = (
            cov.groupby(["ticker", "split", "tau_bucket", "k_bin"], observed=True)
            .size()
            .reset_index(name="n_quotes")
        )
        coverage_parts.append(grp)

    coverage = (
        pd.concat(coverage_parts, ignore_index=True)
        .groupby(["ticker", "split", "tau_bucket", "k_bin"], observed=True)["n_quotes"]
        .sum()
        .reset_index()
        if coverage_parts
        else pd.DataFrame(columns=["ticker", "split", "tau_bucket", "k_bin", "n_quotes"])
    )
    coverage.to_csv(coverage_csv_path, index=False)

    summary: dict[str, object] = {
        "input": str(input_path),
        "output": str(output_path),
        "filters": {
            "drop_zero_bid": bool(args.drop_zero_bid),
            "drop_zero_vega": bool(args.drop_zero_vega),
            "max_abs_k": float(args.max_abs_k),
            "max_sigma": float(args.max_sigma),
            "max_w": float(args.max_w),
            "keep_vendor_only": bool(args.keep_vendor_only),
        },
        "counters": counters,
        "coverage_inputs": {
            "tau_days": tau_targets.astype(int).tolist(),
            "grid_k_min": float(args.grid_k_min),
            "grid_k_max": float(args.grid_k_max),
            "k_bin_edges": k_bins.tolist(),
            "train_end_date": args.train_end_date,
            "val_end_date": args.val_end_date,
        },
    }

    if not coverage.empty:
        piv = coverage.pivot_table(
            index=["ticker", "split"],
            columns=["tau_bucket", "k_bin"],
            values="n_quotes",
            aggfunc="sum",
            fill_value=0,
        )
        min_nonzero = {}
        zero_bins = {}
        total_by_ticker_split = {}
        for idx, row in piv.iterrows():
            vals = row.to_numpy(dtype=int)
            nz = vals[vals > 0]
            key = f"{idx[0]}|{idx[1]}"
            min_nonzero[key] = int(nz.min()) if nz.size else 0
            zero_bins[key] = int((vals == 0).sum())
            total_by_ticker_split[key] = int(vals.sum())
        summary["coverage_summary"] = {
            "ticker_split_total_quotes_in_grid_buckets": total_by_ticker_split,
            "ticker_split_min_nonzero_bucket_count": min_nonzero,
            "ticker_split_zero_bucket_count": zero_bins,
            "n_coverage_rows": int(len(coverage)),
        }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(coverage_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary.get("coverage_summary", {}), f, indent=2)

    print(f"Filtered dataset: {output_path}")
    print(f"Report: {report_path}")
    print(f"Coverage CSV: {coverage_csv_path}")
    print(f"Coverage summary: {coverage_summary_path}")


if __name__ == "__main__":
    main()
