#!/usr/bin/env python3
"""Compute core option fields with explicit data-quality reporting.

Per-row outputs:
- tau = (exdate - date) / 365
- F = forward price for that (secid, date, exdate)
- K = strike in same units as F (supports scale auto-detection)
- k = ln(K / F)
- mid = (best_bid + best_offer) / 2
- sigma_final = impl_volatility or optional Black-76 recomputed IV from mid
- w = sigma_final^2 * tau

Critical missing/invalid inputs are dropped with explicit reject reasons.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from pipeline_paths import (
    CORE_FIELDS_CANONICAL,
    CORE_FIELDS_REJECTS_CANONICAL,
    CORE_FIELDS_REPORT_CANONICAL,
    JOINED_OPTIONS_INPUT_DEFAULT,
)

INPUT_DEFAULT = JOINED_OPTIONS_INPUT_DEFAULT
OUTPUT_DEFAULT = CORE_FIELDS_CANONICAL
REPORT_DEFAULT = CORE_FIELDS_REPORT_CANONICAL
REJECTS_DEFAULT = CORE_FIELDS_REJECTS_CANONICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute core fields and enforce data quality.")
    p.add_argument("--input", default=INPUT_DEFAULT, help="Joined dataset CSV")
    p.add_argument("--output", default=OUTPUT_DEFAULT, help="Clean output CSV")
    p.add_argument("--report", default=REPORT_DEFAULT, help="Quality report JSON")
    p.add_argument("--rejects", default=REJECTS_DEFAULT, help="Sample rejected rows CSV")
    p.add_argument("--chunksize", type=int, default=1_000_000, help="Rows per chunk")
    p.add_argument("--max-chunks", type=int, default=None, help="Optional chunk cap for validation")
    p.add_argument(
        "--strike-scale",
        default="auto",
        help="Strike scale: auto, 1, 10, 100, 1000, ... (K = strike_price / scale)",
    )
    p.add_argument(
        "--require-underlying",
        action="store_true",
        default=True,
        help="Drop rows missing underlying join fields (default true)",
    )
    p.add_argument(
        "--allow-missing-underlying",
        action="store_true",
        help="Keep rows even if underlying columns are missing",
    )
    p.add_argument(
        "--recompute-iv-if-missing",
        action="store_true",
        help="If impl_volatility is missing, recompute IV from mid using Black-76 (discount factor assumed 1)",
    )
    p.add_argument("--iv-max-vol", type=float, default=8.0, help="Maximum implied vol used in Black-76 inversion")
    p.add_argument(
        "--min-extrinsic-ratio",
        type=float,
        default=1e-4,
        help="Reject IV recomputation when extrinsic value is below this fraction of max(F,K)",
    )
    p.add_argument(
        "--max-reject-sample",
        type=int,
        default=200000,
        help="Maximum rejected rows to write into rejects sample",
    )
    return p.parse_args()


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def black76_price(cp: np.ndarray, f: np.ndarray, k: np.ndarray, tau: np.ndarray, vol: np.ndarray, disc: np.ndarray | float = 1.0) -> np.ndarray:
    sqrt_tau = np.sqrt(tau)
    denom = np.maximum(vol * sqrt_tau, 1e-12)
    d1 = (np.log(np.maximum(f, 1e-12) / np.maximum(k, 1e-12)) + 0.5 * vol * vol * tau) / denom
    d2 = d1 - vol * sqrt_tau
    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    is_call = cp == "C"
    call = f * nd1 - k * nd2
    put = k * norm_cdf(-d2) - f * norm_cdf(-d1)
    return np.asarray(disc) * np.where(is_call, call, put)


def resolve_discount_factor(df: pd.DataFrame, tau: pd.Series) -> pd.Series:
    if "discount_factor" in df.columns:
        disc = pd.to_numeric(df["discount_factor"], errors="coerce")
    elif "disc" in df.columns:
        disc = pd.to_numeric(df["disc"], errors="coerce")
    elif "rf" in df.columns:
        disc = np.exp(-pd.to_numeric(df["rf"], errors="coerce") * tau)
    elif "rate" in df.columns:
        disc = np.exp(-pd.to_numeric(df["rate"], errors="coerce") * tau)
    else:
        disc = pd.Series(1.0, index=df.index)
    disc = pd.Series(disc, index=df.index, dtype=float)
    disc = disc.where(np.isfinite(disc) & (disc > 0) & (disc <= 1.5), 1.0)
    return disc.clip(lower=1e-6, upper=1.5)


def implied_vol_black76_bisect(
    cp: np.ndarray,
    f: np.ndarray,
    k: np.ndarray,
    tau: np.ndarray,
    price: np.ndarray,
    disc: np.ndarray,
    max_vol: float,
    min_extrinsic_ratio: float,
) -> np.ndarray:
    n = len(price)
    out = np.full(n, np.nan, dtype=float)

    is_call = cp == "C"
    intrinsic = disc * np.where(is_call, np.maximum(f - k, 0.0), np.maximum(k - f, 0.0))
    upper_bound = disc * np.where(is_call, f, k)
    extrinsic = price - intrinsic
    scale = np.maximum(np.maximum(f, k), 1e-12)
    valid = (
        np.isfinite(price)
        & np.isfinite(f)
        & np.isfinite(k)
        & np.isfinite(tau)
        & np.isfinite(disc)
        & (f > 0)
        & (k > 0)
        & (tau > 0)
        & (disc > 0)
        & (price >= intrinsic - 1e-10)
        & (price <= upper_bound + 1e-10)
        & (extrinsic >= min_extrinsic_ratio * scale)
    )
    if not valid.any():
        return out

    idx = np.where(valid)[0]
    cpv = cp[idx]
    fv = f[idx]
    kv = k[idx]
    tauv = tau[idx]
    discv = disc[idx]
    target = price[idx]

    lo = np.full(len(idx), 1e-6)
    hi = np.full(len(idx), min(1.0, max_vol))
    p_hi = black76_price(cpv, fv, kv, tauv, hi, discv)
    need_expand = p_hi < target
    while need_expand.any():
        hi[need_expand] = np.minimum(hi[need_expand] * 2.0, max_vol)
        p_hi = black76_price(cpv, fv, kv, tauv, hi, discv)
        next_need = (p_hi < target) & (hi < max_vol - 1e-12)
        if np.array_equal(next_need, need_expand):
            break
        need_expand = next_need

    solvable = p_hi >= target
    if not solvable.any():
        return out
    cpv = cpv[solvable]
    fv = fv[solvable]
    kv = kv[solvable]
    tauv = tauv[solvable]
    discv = discv[solvable]
    target = target[solvable]
    lo = lo[solvable]
    hi = hi[solvable]
    idx = idx[solvable]

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pmid = black76_price(cpv, fv, kv, tauv, mid, discv)
        lo = np.where(pmid < target, mid, lo)
        hi = np.where(pmid >= target, mid, hi)

    vol = 0.5 * (lo + hi)
    pfit = black76_price(cpv, fv, kv, tauv, vol, discv)
    ok = np.abs(pfit - target) <= np.maximum(1e-8, 1e-5 * np.maximum(target, 1.0))
    out[idx[ok]] = vol[ok]
    return out


def detect_scale(strikes: pd.Series, forwards: pd.Series) -> float:
    scales = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    s = strikes.to_numpy(dtype=float)
    f = forwards.to_numpy(dtype=float)
    valid = np.isfinite(s) & np.isfinite(f) & (s > 0) & (f > 0)
    if valid.sum() == 0:
        return 1.0

    s = s[valid]
    f = f[valid]

    best_scale = 1.0
    best_score = -1.0
    for scale in scales:
        ratio = (s / scale) / f
        score = ((ratio > 0.25) & (ratio < 4.0)).mean()
        if score > best_score:
            best_score = score
            best_scale = scale
    return best_scale


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)
    rejects_path = Path(args.rejects)

    require_underlying = args.require_underlying and not args.allow_missing_underlying

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rejects_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()
    if rejects_path.exists():
        rejects_path.unlink()

    counters: Dict[str, int] = {
        "rows_total": 0,
        "rows_kept": 0,
        "rows_rejected": 0,
        "forward_from_forward_table": 0,
        "forward_from_chain_fallback": 0,
        "forward_missing_both": 0,
        "forward_disagreement_gt_1pct": 0,
        "underlying_missing": 0,
        "invalid_tau": 0,
        "invalid_strike_or_forward": 0,
        "invalid_mid": 0,
        "iv_missing_no_recompute": 0,
        "iv_recomputed": 0,
        "iv_recompute_failed": 0,
        "iv_recompute_outside_bounds": 0,
        "iv_recompute_low_extrinsic": 0,
        "invalid_w": 0,
    }

    reject_reason_counts: Dict[str, int] = {}
    reject_sample_written = 0
    strike_scale_fixed = None if args.strike_scale == "auto" else float(args.strike_scale)

    iterator = pd.read_csv(input_path, parse_dates=["date", "exdate"], chunksize=args.chunksize)

    for chunk_idx, df in enumerate(iterator, start=1):
        counters["rows_total"] += len(df)

        if strike_scale_fixed is None:
            strike_scale = detect_scale(df["strike_price"], df["forward_price_final"])
            strike_scale_fixed = strike_scale
        else:
            strike_scale = strike_scale_fixed

        has_fp = df["forward_price_fp"].notna() if "forward_price_fp" in df.columns else pd.Series(False, index=df.index)
        has_chain_fwd = df["forward_price"].notna() if "forward_price" in df.columns else pd.Series(False, index=df.index)

        both_fwd = has_fp & has_chain_fwd
        if both_fwd.any():
            fp = df.loc[both_fwd, "forward_price_fp"].astype(float)
            ch = df.loc[both_fwd, "forward_price"].astype(float)
            rel = (fp - ch).abs() / np.maximum(fp.abs(), 1e-12)
            counters["forward_disagreement_gt_1pct"] += int((rel > 0.01).sum())

        counters["forward_from_forward_table"] += int(has_fp.sum())
        counters["forward_from_chain_fallback"] += int((~has_fp & has_chain_fwd).sum())
        counters["forward_missing_both"] += int((~has_fp & ~has_chain_fwd).sum())

        f = df["forward_price_final"].astype(float)
        tau = (df["exdate"] - df["date"]).dt.days.astype(float) / 365.0
        k_raw = df["strike_price"].astype(float)
        k = k_raw / strike_scale
        log_mny = np.log(np.maximum(k, 1e-12) / np.maximum(f, 1e-12))

        bid = df["best_bid"].astype(float)
        ask = df["best_offer"].astype(float)
        mid = (bid + ask) / 2.0

        sigma = df["impl_volatility"].astype(float)
        iv_source = np.where(sigma.notna(), "dataset", "missing")
        disc = resolve_discount_factor(df, tau)

        if args.recompute_iv_if_missing:
            missing_sigma = sigma.isna()
            if missing_sigma.any():
                cp = df.loc[missing_sigma, "cp_flag"].astype(str).str.upper().str[0].to_numpy()
                f_m = f[missing_sigma].to_numpy(dtype=float)
                k_m = k[missing_sigma].to_numpy(dtype=float)
                tau_m = tau[missing_sigma].to_numpy(dtype=float)
                price_m = mid[missing_sigma].to_numpy(dtype=float)
                disc_m = disc[missing_sigma].to_numpy(dtype=float)
                intrinsic_m = disc_m * np.where(cp == "C", np.maximum(f_m - k_m, 0.0), np.maximum(k_m - f_m, 0.0))
                upper_m = disc_m * np.where(cp == "C", f_m, k_m)
                extrinsic_m = price_m - intrinsic_m
                scale_m = np.maximum(np.maximum(f_m, k_m), 1e-12)
                counters["iv_recompute_outside_bounds"] += int(((price_m < intrinsic_m - 1e-10) | (price_m > upper_m + 1e-10)).sum())
                counters["iv_recompute_low_extrinsic"] += int((extrinsic_m < args.min_extrinsic_ratio * scale_m).sum())
                rec = implied_vol_black76_bisect(
                    cp=cp,
                    f=f_m,
                    k=k_m,
                    tau=tau_m,
                    price=price_m,
                    disc=disc_m,
                    max_vol=float(args.iv_max_vol),
                    min_extrinsic_ratio=float(args.min_extrinsic_ratio),
                )
                rec_series = pd.Series(rec, index=df.index[missing_sigma])
                ok = rec_series.notna()
                sigma.loc[ok.index[ok]] = rec_series.loc[ok.index[ok]]
                iv_source = np.where(ok.reindex(df.index, fill_value=False), "recomputed", iv_source)
                counters["iv_recomputed"] += int(ok.sum())
                counters["iv_recompute_failed"] += int((~ok).sum())
        else:
            counters["iv_missing_no_recompute"] += int(sigma.isna().sum())

        w = sigma * sigma * tau

        reject_reasons: List[pd.Series] = []

        reason = (~np.isfinite(f)) | (f <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "missing_or_invalid_forward", ""), index=df.index))
        counters["invalid_strike_or_forward"] += int(reason.sum())

        reason = (~np.isfinite(k)) | (k <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "missing_or_invalid_strike", ""), index=df.index))
        counters["invalid_strike_or_forward"] += int(reason.sum())

        reason = (~np.isfinite(tau)) | (tau <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "invalid_tau", ""), index=df.index))
        counters["invalid_tau"] += int(reason.sum())

        reason = (~np.isfinite(bid)) | (~np.isfinite(ask)) | (bid < 0) | (ask < 0) | (ask < bid) | (~np.isfinite(mid)) | (mid <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "invalid_mid_quote", ""), index=df.index))
        counters["invalid_mid"] += int(reason.sum())

        reason = (~np.isfinite(sigma)) | (sigma <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "missing_or_invalid_sigma", ""), index=df.index))

        reason = (~np.isfinite(w)) | (w <= 0)
        reject_reasons.append(pd.Series(np.where(reason, "invalid_total_variance", ""), index=df.index))
        counters["invalid_w"] += int(reason.sum())

        if require_underlying:
            if "PRC" in df.columns:
                reason = df["PRC"].isna()
            else:
                reason = pd.Series(True, index=df.index)
            reject_reasons.append(pd.Series(np.where(reason, "missing_underlying_join", ""), index=df.index))
            counters["underlying_missing"] += int(reason.sum())

        reject_reason = pd.Series("", index=df.index, dtype="object")
        for rr in reject_reasons:
            reject_reason = np.where(reject_reason == "", rr, np.where(rr == "", reject_reason, reject_reason + ";" + rr))
        reject_reason = pd.Series(reject_reason, index=df.index)

        reject_mask = reject_reason != ""
        keep_mask = ~reject_mask

        counters["rows_rejected"] += int(reject_mask.sum())
        counters["rows_kept"] += int(keep_mask.sum())

        if reject_mask.any():
            for reasons in reject_reason[reject_mask].str.split(";"):
                for r in reasons:
                    reject_reason_counts[r] = reject_reason_counts.get(r, 0) + 1

        out = df.loc[keep_mask].copy()
        out["tau"] = tau[keep_mask]
        out["F"] = f[keep_mask]
        out["K"] = k[keep_mask]
        out["k"] = log_mny[keep_mask]
        out["mid"] = mid[keep_mask]
        out["sigma_final"] = sigma[keep_mask]
        out["iv_source"] = iv_source[keep_mask]
        out["w"] = w[keep_mask]
        out["strike_scale_used"] = strike_scale

        mode = "w" if chunk_idx == 1 else "a"
        header = chunk_idx == 1
        out.to_csv(output_path, mode=mode, header=header, index=False)

        if reject_mask.any() and reject_sample_written < args.max_reject_sample:
            rem = args.max_reject_sample - reject_sample_written
            rej = df.loc[reject_mask].copy().head(rem)
            rej["reject_reason"] = reject_reason[reject_mask].head(rem)
            rmode = "w" if reject_sample_written == 0 else "a"
            rhead = reject_sample_written == 0
            rej.to_csv(rejects_path, mode=rmode, header=rhead, index=False)
            reject_sample_written += len(rej)

        print(
            f"Chunk {chunk_idx}: total={len(df):,}, kept={int(keep_mask.sum()):,}, "
            f"rejected={int(reject_mask.sum()):,}, strike_scale={strike_scale:g}"
        )

        if args.max_chunks and chunk_idx >= args.max_chunks:
            break

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "rejects_sample": str(rejects_path),
        "strike_scale_used": strike_scale_fixed,
        "recompute_iv_if_missing": args.recompute_iv_if_missing,
        "require_underlying": require_underlying,
        "counters": counters,
        "reject_reason_counts": dict(sorted(reject_reason_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "notes": [
            "IV recomputation (if enabled) uses Black-76 bisection with optional discount factor columns when present; otherwise discount defaults to 1.",
            "Rows with near-intrinsic mids or unstable Black-76 inversion are not force-recomputed.",
            "Rows with missing/invalid critical inputs are dropped and counted.",
        ],
    }

    with open(report_path, "w", encoding="utf-8") as fobj:
        json.dump(report, fobj, indent=2)

    print("\nFinished core field computation.")
    print(f"Output: {output_path}")
    print(f"Report: {report_path}")
    print(f"Reject sample: {rejects_path}")
    print(f"Rows kept: {counters['rows_kept']:,} / {counters['rows_total']:,}")


if __name__ == "__main__":
    main()
