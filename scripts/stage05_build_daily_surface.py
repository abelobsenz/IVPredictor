#!/usr/bin/env python3
"""Build dense daily total-variance surfaces on a fixed (k, tau) grid.

Active pipeline:
1) Fit eSSVI-like parameters on observed expiries for each ticker/date.
2) Repair them into a globally no-arbitrage sequence across maturities.
3) Interpolate/extrapolate the repaired global sequence to the target tenor grid.
4) Evaluate total variance on the fixed k-grid without downstream calendar projection.
"""

from __future__ import annotations

import argparse
import concurrent.futures.process as cf_process
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline_paths import (
    CORE_FIELDS_INPUT_DEFAULT,
    DAILY_SURFACE_CANONICAL,
    DAILY_SURFACE_META_CANONICAL,
    SURFACE_GRID_INPUT_DEFAULT,
)

INPUT_DEFAULT = CORE_FIELDS_INPUT_DEFAULT
GRID_DEFAULT = SURFACE_GRID_INPUT_DEFAULT
OUT_SURFACE_DEFAULT = DAILY_SURFACE_CANONICAL
OUT_META_DEFAULT = DAILY_SURFACE_META_CANONICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build dense daily option surfaces on fixed grid.")
    p.add_argument("--input", default=INPUT_DEFAULT, help="Input clean option quote CSV")
    p.add_argument("--grid", default=GRID_DEFAULT, help="Grid JSON (tau_days, k_grid)")
    p.add_argument("--out-surface", default=OUT_SURFACE_DEFAULT, help="Output dense surface CSV")
    p.add_argument("--out-meta", default=OUT_META_DEFAULT, help="Output per-maturity fit metadata CSV")
    p.add_argument("--chunksize", type=int, default=1_000_000, help="CSV read chunksize")
    p.add_argument(
        "--maturity-rel-tol",
        type=float,
        default=0.30,
        help="Max relative error for assigning observed DTE to target DTE",
    )
    p.add_argument(
        "--single-nearest-rel-tol",
        type=float,
        default=0.18,
        help="Stricter max relative error for single-sided nearest-expiry substitution",
    )
    p.add_argument("--min-points-svi", type=int, default=8, help="Minimum points required for SVI attempt")
    p.add_argument("--fit-k-min", type=float, default=None, help="Optional lower k bound used for smile fitting and support maps")
    p.add_argument("--fit-k-max", type=float, default=None, help="Optional upper k bound used for smile fitting and support maps")
    p.add_argument(
        "--smooth-across-tau",
        action="store_true",
        default=False,
        help="Apply mild cross-maturity smoothing (default false)",
    )
    p.add_argument(
        "--no-smooth-across-tau",
        action="store_true",
        help="Disable cross-maturity smoothing",
    )
    p.add_argument(
        "--enforce-monotone",
        action="store_true",
        default=True,
        help="Enforce non-decreasing w with tau after smoothing (default true)",
    )
    p.add_argument(
        "--no-enforce-monotone",
        action="store_true",
        help="Disable monotonicity enforcement",
    )
    p.add_argument("--max-groups", type=int, default=None, help="Process at most N (ticker,date) groups")
    p.add_argument("--n-buckets", type=int, default=64, help="Temporary hash buckets used to avoid chunk-order dependence")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 1), help="Worker processes for bucket builds")
    p.add_argument("--start-date", default="", help="Optional minimum date YYYY-MM-DD; older rows are skipped.")
    return p.parse_args()


def weighted_linear_ab(phi: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    sw = np.sqrt(np.maximum(w, 1e-12))
    x0 = sw
    x1 = sw * phi
    yy = sw * y
    x00 = np.dot(x0, x0)
    x01 = np.dot(x0, x1)
    x11 = np.dot(x1, x1)
    y0 = np.dot(x0, yy)
    y1 = np.dot(x1, yy)
    det = x00 * x11 - x01 * x01
    if abs(det) < 1e-12:
        a = float(np.average(y, weights=np.maximum(w, 1e-12)))
        return a, 0.0
    a = (y0 * x11 - y1 * x01) / det
    b = (x00 * y1 - x01 * y0) / det
    if b < 0:
        a = float(np.average(y, weights=np.maximum(w, 1e-12)))
        b = 0.0
    return float(a), float(b)


def svi_w(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    kk = k - m
    return a + b * (rho * kk + np.sqrt(kk * kk + sigma * sigma))


def build_weights(vega: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    vv = np.abs(np.nan_to_num(vega, nan=0.0, posinf=0.0, neginf=0.0))
    pos = vv[vv > 0]
    if pos.size == 0:
        vega_w = np.ones_like(vv)
    else:
        med = float(np.median(pos))
        vega_w = np.clip(vv / max(med, 1e-10), 0.1, 10.0)

    mid = (bid + ask) / 2.0
    spread = ask - bid
    rel = np.full_like(mid, 0.0, dtype=float)
    ok = np.isfinite(mid) & (mid > 1e-12) & np.isfinite(spread) & (spread >= 0)
    rel[ok] = spread[ok] / mid[ok]
    spread_w = 1.0 / (1.0 + (rel / 0.30) ** 2)
    spread_w = np.clip(spread_w, 0.05, 1.0)

    return np.clip(vega_w * spread_w, 1e-6, None)


def weighted_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    if x.size < 2:
        return np.nan
    ww = np.maximum(w, 1e-12)
    xbar = float(np.average(x, weights=ww))
    ybar = float(np.average(y, weights=ww))
    xc = x - xbar
    yc = y - ybar
    den = float(np.sum(ww * xc * xc))
    if den <= 1e-12:
        return np.nan
    return float(np.sum(ww * xc * yc) / den)


def bound_wing_extrapolation(
    k_obs: np.ndarray,
    y_obs: np.ndarray,
    w_obs: np.ndarray,
    k_grid: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    if k_obs.size < 3:
        return np.maximum(y_grid, 1e-8)

    idx = np.argsort(k_obs)
    k_sorted = k_obs[idx]
    y_sorted = y_obs[idx]
    w_sorted = w_obs[idx]
    k_lo = float(k_sorted[0])
    k_hi = float(k_sorted[-1])

    span = float(max(k_hi - k_lo, 0.15))
    level_scale = float(max(np.average(y_sorted, weights=np.maximum(w_sorted, 1e-12)), 1e-6))
    slope_cap = float(max(2.0 * level_scale / span, 0.10))
    n_edge = int(min(4, k_sorted.size))

    slope_l = weighted_slope(k_sorted[:n_edge], y_sorted[:n_edge], w_sorted[:n_edge])
    slope_r = weighted_slope(k_sorted[-n_edge:], y_sorted[-n_edge:], w_sorted[-n_edge:])
    if not np.isfinite(slope_l):
        slope_l = 0.0
    if not np.isfinite(slope_r):
        slope_r = 0.0

    slope_l = float(np.clip(slope_l, -slope_cap, 0.0))
    slope_r = float(np.clip(slope_r, 0.0, slope_cap))

    y_lo = float(np.interp(k_lo, k_grid, y_grid))
    y_hi = float(np.interp(k_hi, k_grid, y_grid))

    out = np.array(y_grid, dtype=float, copy=True)
    left = k_grid < k_lo
    right = k_grid > k_hi
    if left.any():
        out[left] = y_lo + slope_l * (k_grid[left] - k_lo)
    if right.any():
        out[right] = y_hi + slope_r * (k_grid[right] - k_hi)
    return np.maximum(out, 1e-8)


def compute_support_maps(k_obs: np.ndarray, w_obs: np.ndarray, k_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if k_obs.size == 0:
        return np.zeros_like(k_grid, dtype=float), np.full_like(k_grid, 1.0, dtype=float)

    bw = float(max(0.04, 0.25 * np.std(k_obs)))
    if not np.isfinite(bw) or bw <= 0:
        bw = 0.08

    diff = (k_grid[:, None] - k_obs[None, :]) / bw
    ker = np.exp(-0.5 * diff * diff) * np.sqrt(np.maximum(w_obs[None, :], 1e-8))
    raw = np.sum(ker, axis=1)
    scale = float(np.quantile(raw, 0.75)) if raw.size else 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.max(raw)) if raw.size else 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    support = np.clip(raw / scale, 0.0, 1.0)

    k_lo = float(np.min(k_obs))
    k_hi = float(np.max(k_obs))
    edge_distance = np.maximum.reduce([k_lo - k_grid, k_grid - k_hi, np.zeros_like(k_grid, dtype=float)])
    return support.astype(float), edge_distance.astype(float)


def ssvi_w(k: np.ndarray, theta: float, rho: float, phi: float) -> np.ndarray:
    rho = float(np.clip(rho, -0.999, 0.999))
    theta = float(max(theta, 1e-10))
    phi = float(max(phi, 1e-6))
    kk = np.asarray(k, dtype=float)
    inside = (phi * kk + rho) ** 2 + max(1.0 - rho * rho, 1e-10)
    return 0.5 * theta * (1.0 + rho * phi * kk + np.sqrt(np.maximum(inside, 1e-12)))


def psi_upper_gj(theta: float, p: float) -> float:
    theta = float(max(theta, 1e-10))
    ap = float(abs(p))
    by_slope = max(4.0 - ap, 1e-8)
    by_gj = max(0.5 * (-ap + np.sqrt(ap * ap + 16.0 * theta)), 1e-8)
    return float(min(by_slope, by_gj))


def theta_lower_gj(psi: float, p: float) -> float:
    psi = float(max(psi, 1e-10))
    ap = float(abs(p))
    return float(max((psi * psi + ap * psi) / 4.0, 1e-10))


def estimate_atm_theta(k: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    if k.size == 0:
        return np.nan
    h = float(max(0.04, 0.30 * np.std(k)))
    if not np.isfinite(h) or h <= 0:
        h = 0.08
    ker = np.exp(-0.5 * (k / h) ** 2) * np.maximum(w, 1e-12)
    if np.sum(ker) <= 1e-12:
        idx = np.argsort(np.abs(k))[: min(5, k.size)]
        ker = np.maximum(w[idx], 1e-12)
        return float(np.average(y[idx], weights=ker))
    return float(np.average(y, weights=ker))


def smooth_param_curve(vals: np.ndarray, weights: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(vals, dtype=float).copy()
    ww = np.maximum(np.asarray(weights, dtype=float), 1e-8)
    if out.size <= 2:
        return out
    for _ in range(max(1, passes)):
        nxt = out.copy()
        for i in range(out.size):
            lo = max(0, i - 1)
            hi = min(out.size, i + 2)
            local_w = ww[lo:hi]
            nxt[i] = float(np.average(out[lo:hi], weights=local_w))
        out = nxt
    return out


def calibrate_essvi_slice(
    k: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
) -> Tuple[bool, Dict[str, float]]:
    if k.size < 4:
        return False, {}

    idx = np.argsort(k)
    k = k[idx]
    y = y[idx]
    w = np.maximum(w[idx], 1e-12)

    theta0 = estimate_atm_theta(k, y, w)
    if not np.isfinite(theta0) or theta0 <= 0:
        theta0 = float(np.average(y, weights=w))
    theta0 = float(max(theta0, 1e-6))

    atm_mask = np.abs(k) <= 0.15
    if atm_mask.sum() < 3:
        nearest = np.argsort(np.abs(k))[: min(7, k.size)]
        atm_mask = np.zeros_like(k, dtype=bool)
        atm_mask[nearest] = True
    slope0 = weighted_slope(k[atm_mask], y[atm_mask], w[atm_mask]) if atm_mask.sum() >= 2 else np.nan
    slope0 = 0.0 if not np.isfinite(slope0) else float(slope0)

    rho_grid = np.array([-0.95, -0.8, -0.65, -0.5, -0.35, -0.2, 0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95], dtype=float)
    phi_base = float(np.clip(2.0 * abs(slope0) / max(theta0, 1e-6), 0.15, 4.0))
    phi_grid = np.unique(
        np.clip(
            np.concatenate([np.array([0.15, 0.3, 0.6, 1.0, 1.6, 2.4, 3.5, 5.0]), phi_base * np.array([0.5, 0.8, 1.0, 1.3, 1.8])]),
            0.05,
            8.0,
        )
    )
    theta_grid = np.unique(np.clip(theta0 * np.array([0.75, 0.9, 1.0, 1.1, 1.25]), 1e-6, max(10.0 * theta0, 1e-4)))

    best: Dict[str, float] | None = None
    best_mse = np.inf
    for theta in theta_grid:
        for rho in rho_grid:
            for phi in phi_grid:
                yhat = ssvi_w(k, theta=theta, rho=rho, phi=phi)
                if not np.all(np.isfinite(yhat)) or np.nanmin(yhat) <= 0:
                    continue
                mse = float(np.average((yhat - y) ** 2, weights=w))
                if mse < best_mse:
                    best_mse = mse
                    best = {"theta": float(theta), "rho": float(rho), "phi": float(phi)}

    if best is None:
        return False, {}

    rho_ref = np.unique(np.clip(best["rho"] + np.array([-0.12, -0.06, 0.0, 0.06, 0.12]), -0.99, 0.99))
    phi_ref = np.unique(np.clip(best["phi"] * np.array([0.7, 0.85, 1.0, 1.2, 1.5]), 0.05, 10.0))
    theta_ref = np.unique(np.clip(best["theta"] * np.array([0.85, 0.95, 1.0, 1.05, 1.15]), 1e-6, max(10.0 * best["theta"], 1e-4)))
    for theta in theta_ref:
        for rho in rho_ref:
            for phi in phi_ref:
                yhat = ssvi_w(k, theta=theta, rho=rho, phi=phi)
                if not np.all(np.isfinite(yhat)) or np.nanmin(yhat) <= 0:
                    continue
                mse = float(np.average((yhat - y) ** 2, weights=w))
                if mse < best_mse:
                    best_mse = mse
                    best = {"theta": float(theta), "rho": float(rho), "phi": float(phi)}

    if best is None:
        return False, {}

    yhat = ssvi_w(k, theta=best["theta"], rho=best["rho"], phi=best["phi"])
    rmse = float(np.sqrt(np.average((yhat - y) ** 2, weights=w)))
    scale = float(max(np.median(y), 1e-6))
    if rmse / scale > 0.85:
        return False, {}

    best = dict(best)
    best["rmse"] = rmse
    return True, best


def calibrate_global_essvi_group(
    gdf: pd.DataFrame,
    k_grid: np.ndarray,
    min_points: int,
    fit_k_min: float | None = None,
    fit_k_max: float | None = None,
) -> Dict[int, Dict[str, object]]:
    fit_by_dte: Dict[int, Dict[str, object]] = {}
    if gdf.empty:
        return fit_by_dte

    dte = np.rint(gdf["tau"].to_numpy(dtype=float) * 365.0).astype(int)
    gdf = gdf.copy()
    gdf["dte"] = dte
    observed_dte = np.sort(np.unique(dte))

    fitted_rows: list[dict[str, object]] = []
    for src_dte in observed_dte:
        mdf = gdf[gdf["dte"] == int(src_dte)]
        k = mdf["k"].to_numpy(dtype=float)
        y = mdf["w"].to_numpy(dtype=float)
        vega = mdf["vega"].to_numpy(dtype=float) if "vega" in mdf.columns else np.full(len(mdf), np.nan)
        bid = mdf["best_bid"].to_numpy(dtype=float) if "best_bid" in mdf.columns else np.full(len(mdf), np.nan)
        ask = mdf["best_offer"].to_numpy(dtype=float) if "best_offer" in mdf.columns else np.full(len(mdf), np.nan)
        valid = (
            np.isfinite(k)
            & np.isfinite(y)
            & np.isfinite(bid)
            & np.isfinite(ask)
            & (y > 0)
            & (ask >= bid)
        )
        if fit_k_min is not None:
            valid &= k >= float(fit_k_min)
        if fit_k_max is not None:
            valid &= k <= float(fit_k_max)
        n_obs = int(len(mdf))
        n_used = int(valid.sum())
        if n_used < max(4, int(min_points)):
            fit_by_dte[int(src_dte)] = {
                "method": "none",
                "y_grid": None,
                "details": {},
                "n_obs": n_obs,
                "n_used": n_used,
                "support_score": None,
                "edge_distance": None,
                "params": None,
            }
            continue

        k_v = k[valid]
        y_v = y[valid]
        wgt = build_weights(vega=vega[valid], bid=bid[valid], ask=ask[valid])
        support_score, edge_distance = compute_support_maps(k_obs=k_v, w_obs=wgt, k_grid=k_grid)
        ok, params = calibrate_essvi_slice(k=k_v, y=y_v, w=wgt)
        if not ok:
            fit_by_dte[int(src_dte)] = {
                "method": "none",
                "y_grid": None,
                "details": {},
                "n_obs": n_obs,
                "n_used": n_used,
                "support_score": support_score,
                "edge_distance": edge_distance,
                "params": None,
            }
            continue

        fitted_rows.append(
            {
                "dte": int(src_dte),
                "theta": float(params["theta"]),
                "rho": float(params["rho"]),
                "phi": float(params["phi"]),
                "rmse": float(params["rmse"]),
                "n_obs": n_obs,
                "n_used": n_used,
                "support_score": support_score,
                "edge_distance": edge_distance,
                "weight": float(max(n_used, 1)),
            }
        )

    if not fitted_rows:
        return fit_by_dte

    fitted_rows = sorted(fitted_rows, key=lambda r: int(r["dte"]))
    dte_arr = np.array([int(r["dte"]) for r in fitted_rows], dtype=int)
    theta_arr = np.array([float(r["theta"]) for r in fitted_rows], dtype=float)
    rho_arr = np.array([float(r["rho"]) for r in fitted_rows], dtype=float)
    phi_arr = np.array([float(r["phi"]) for r in fitted_rows], dtype=float)
    wt_arr = np.array([float(r["weight"]) for r in fitted_rows], dtype=float)

    theta_sm = np.maximum.accumulate(smooth_param_curve(theta_arr, wt_arr, passes=2))
    psi_init = np.maximum(theta_arr * phi_arr, 1e-8)
    psi_sm = np.maximum.accumulate(smooth_param_curve(psi_init, wt_arr, passes=1))
    p_init = np.clip(rho_arr * psi_init, -3.999, 3.999)
    p_sm = smooth_param_curve(p_init, wt_arr, passes=1)

    theta_glob = np.zeros_like(theta_sm)
    psi_glob = np.zeros_like(theta_sm)
    p_glob = np.zeros_like(theta_sm)

    for i in range(len(theta_sm)):
        theta_i = float(max(theta_sm[i], 1e-8))
        if i == 0:
            p_i = float(np.clip(p_sm[i], -3.95, 3.95))
            psi_cap = psi_upper_gj(theta_i, p_i)
            psi_i = float(np.clip(max(psi_sm[i], abs(p_i) + 1e-6), 1e-6, max(psi_cap * 0.999, 1e-6)))
            theta_i = float(max(theta_i, theta_lower_gj(psi_i, p_i) * 1.001))
        else:
            theta_i = float(max(theta_i, theta_glob[i - 1] + 1e-8))
            psi_prev = float(psi_glob[i - 1])
            p_prev = float(p_glob[i - 1])
            psi_i = float(max(psi_sm[i], psi_prev + 1e-6))
            p_bound = float(max(min(psi_i, 4.0 - psi_i) - 1e-6, 1e-6))
            p_target = float(np.clip(p_sm[i], -p_bound, p_bound))
            dp_cap = float(max(psi_i - psi_prev, 1e-8))
            p_i = float(np.clip(p_target, p_prev - dp_cap, p_prev + dp_cap))
            p_i = float(np.clip(p_i, -p_bound, p_bound))
            theta_i = float(max(theta_i, theta_lower_gj(psi_i, p_i) * 1.001))
            psi_cap = psi_upper_gj(theta_i, p_i)
            if psi_i > psi_cap:
                psi_i = float(max(min(psi_cap * 0.999, psi_i), psi_prev + 1e-6, abs(p_i) + 1e-6))
                theta_i = float(max(theta_i, theta_lower_gj(psi_i, p_i) * 1.001))

        theta_glob[i] = theta_i
        psi_glob[i] = psi_i
        p_glob[i] = p_i

    rho_glob = np.clip(p_glob / np.maximum(psi_glob, 1e-8), -0.999, 0.999)
    phi_glob = np.maximum(psi_glob / np.maximum(theta_glob, 1e-8), 1e-6)

    for row, theta, rho, phi in zip(fitted_rows, theta_glob, rho_glob, phi_glob):
        y_grid = ssvi_w(k_grid, theta=float(theta), rho=float(rho), phi=float(phi))
        fit_by_dte[int(row["dte"])] = {
            "method": "essvi_global",
            "y_grid": y_grid,
            "details": {
                "theta": float(theta),
                "rho": float(rho),
                "phi": float(phi),
                "psi": float(theta * phi),
                "p": float(rho * theta * phi),
                "rmse": float(row["rmse"]),
            },
            "n_obs": int(row["n_obs"]),
            "n_used": int(row["n_used"]),
            "support_score": row["support_score"],
            "edge_distance": row["edge_distance"],
            "params": {"theta": float(theta), "rho": float(rho), "phi": float(phi)},
        }

    # Ensure unsuccessful slices are represented.
    for src_dte in observed_dte:
        fit_by_dte.setdefault(
            int(src_dte),
            {
                "method": "none",
                "y_grid": None,
                "details": {},
                "n_obs": int((gdf["dte"] == int(src_dte)).sum()),
                "n_used": 0,
                "support_score": None,
                "edge_distance": None,
                "params": None,
            },
        )
    return fit_by_dte


def fit_svi_gridsearch(
    k: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    k_grid: np.ndarray,
) -> Tuple[bool, np.ndarray, Dict[str, float]]:
    if k.size < 6:
        return False, np.array([]), {}

    kmin = float(np.nanmin(k))
    kmax = float(np.nanmax(k))
    kstd = float(np.nanstd(k)) if np.nanstd(k) > 1e-8 else 0.1
    m0 = float(k[np.argmin(y)])
    m_span = max(0.2, 0.5 * (kmax - kmin))

    rho_vals = np.array([-0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8])
    m_vals = np.linspace(m0 - m_span, m0 + m_span, 7)
    sig_base = np.clip(kstd, 0.05, 0.8)
    sig_vals = np.unique(np.clip(sig_base * np.array([0.5, 0.8, 1.0, 1.4, 2.0]), 0.02, 1.5))

    best = None
    best_mse = np.inf

    def search(rho_cands: np.ndarray, m_cands: np.ndarray, sig_cands: np.ndarray) -> Tuple[float, Dict[str, float]]:
        nonlocal best, best_mse
        for rho in rho_cands:
            for m in m_cands:
                kk = k - m
                for sigma in sig_cands:
                    phi = rho * kk + np.sqrt(kk * kk + sigma * sigma)
                    a, b = weighted_linear_ab(phi, y, w)
                    yhat = a + b * phi
                    if not np.all(np.isfinite(yhat)):
                        continue
                    if np.nanmin(yhat) <= 0:
                        continue
                    resid = yhat - y
                    mse = float(np.average(resid * resid, weights=w))
                    if mse < best_mse:
                        best_mse = mse
                        best = {"a": a, "b": b, "rho": float(rho), "m": float(m), "sigma": float(sigma)}
        return best_mse, best if best is not None else {}

    search(rho_vals, m_vals, sig_vals)
    if best is None:
        return False, np.array([]), {}

    rho_ref = np.clip(best["rho"] + np.array([-0.25, -0.12, 0.0, 0.12, 0.25]), -0.95, 0.95)
    m_ref = np.linspace(best["m"] - 0.25 * m_span, best["m"] + 0.25 * m_span, 5)
    sig_ref = np.unique(np.clip(best["sigma"] * np.array([0.7, 0.9, 1.0, 1.2, 1.5]), 0.02, 1.5))
    search(rho_ref, m_ref, sig_ref)
    if best is None:
        return False, np.array([]), {}

    y_grid = svi_w(k_grid, best["a"], best["b"], best["rho"], best["m"], best["sigma"])
    y_in = svi_w(k, best["a"], best["b"], best["rho"], best["m"], best["sigma"])
    if np.any(~np.isfinite(y_grid)) or np.nanmin(y_grid) <= 0:
        return False, np.array([]), {}

    rmse = float(np.sqrt(np.average((y_in - y) ** 2, weights=w)))
    scale = float(max(np.median(y), 1e-6))
    if rmse / scale > 0.9:
        return False, np.array([]), {}

    details = dict(best)
    details["rmse"] = rmse
    return True, np.maximum(y_grid, 1e-8), details


def fit_quadratic_wings(
    k: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    k_grid: np.ndarray,
) -> Tuple[bool, np.ndarray, Dict[str, float]]:
    if k.size < 4:
        return False, np.array([]), {}

    idx = np.argsort(k)
    k = k[idx]
    y = y[idx]
    w = w[idx]

    atm_mask = np.abs(k) <= 0.20
    if atm_mask.sum() < 3:
        nearest = np.argsort(np.abs(k))[: min(7, k.size)]
        atm_mask = np.zeros_like(k, dtype=bool)
        atm_mask[nearest] = True
    if atm_mask.sum() < 3:
        return False, np.array([]), {}

    x_atm = k[atm_mask]
    y_atm = y[atm_mask]
    w_atm = np.maximum(w[atm_mask], 1e-12)
    x_center = float(np.average(x_atm, weights=w_atm))
    xc = x_atm - x_center
    sw = np.sqrt(w_atm)
    design = np.column_stack([np.ones_like(xc), xc, xc * xc])
    design_w = design * sw[:, None]
    rhs = y_atm * sw
    gram = design_w.T @ design_w
    try:
        coeff = np.linalg.solve(gram + 1e-10 * np.eye(3), design_w.T @ rhs)
    except np.linalg.LinAlgError:
        return False, np.array([]), {}
    c0, c1, c2 = [float(v) for v in coeff]

    left_mask = k <= np.quantile(k, 0.25)
    right_mask = k >= np.quantile(k, 0.75)

    def wlin_slope(xx: np.ndarray, yy: np.ndarray, ww: np.ndarray) -> float:
        if xx.size < 2:
            return np.nan
        sw = np.sqrt(np.maximum(ww, 1e-12))
        x = xx * sw
        yv = yy * sw
        sx = np.dot(x, sw)
        sxx = np.dot(x, x)
        sy = np.dot(yv, sw)
        sxy = np.dot(x, yv)
        den = sxx - sx * sx / max(np.dot(sw, sw), 1e-12)
        if abs(den) < 1e-12:
            return np.nan
        num = sxy - sx * sy / max(np.dot(sw, sw), 1e-12)
        return float(num / den)

    slope_l = wlin_slope(k[left_mask], y[left_mask], w[left_mask])
    slope_r = wlin_slope(k[right_mask], y[right_mask], w[right_mask])

    k_atm = k[atm_mask]
    kl = float(np.min(k_atm))
    kr = float(np.max(k_atm))

    def qfun(x: np.ndarray | float) -> np.ndarray | float:
        xc_val = np.asarray(x) - x_center
        return c2 * xc_val ** 2 + c1 * xc_val + c0

    if not np.isfinite(slope_l):
        slope_l = float(2 * c2 * (kl - x_center) + c1)
    if not np.isfinite(slope_r):
        slope_r = float(2 * c2 * (kr - x_center) + c1)

    yl = float(qfun(kl))
    yr = float(qfun(kr))
    il = yl - slope_l * kl
    ir = yr - slope_r * kr

    out = np.empty_like(k_grid, dtype=float)
    left = k_grid < kl
    mid = (k_grid >= kl) & (k_grid <= kr)
    right = k_grid > kr
    out[left] = slope_l * k_grid[left] + il
    out[mid] = qfun(k_grid[mid])
    out[right] = slope_r * k_grid[right] + ir
    out = np.maximum(out, 1e-8)

    yhat = np.empty_like(y, dtype=float)
    yl_mask = k < kl
    ym_mask = (k >= kl) & (k <= kr)
    yr_mask = k > kr
    yhat[yl_mask] = slope_l * k[yl_mask] + il
    yhat[ym_mask] = qfun(k[ym_mask])
    yhat[yr_mask] = slope_r * k[yr_mask] + ir
    rmse = float(np.sqrt(np.average((yhat - y) ** 2, weights=w)))
    return True, out, {"rmse": rmse}


def fit_kernel_rbf(
    k: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    k_grid: np.ndarray,
) -> Tuple[bool, np.ndarray, Dict[str, float]]:
    if k.size < 2:
        return False, np.array([]), {}

    h = float(max(0.05, 0.35 * np.std(k)))
    if not np.isfinite(h) or h <= 0:
        h = 0.10

    diff = (k_grid[:, None] - k[None, :]) / h
    ker = np.exp(-0.5 * diff * diff) * w[None, :]
    den = np.sum(ker, axis=1)
    num = np.sum(ker * y[None, :], axis=1)
    out = np.divide(num, np.maximum(den, 1e-12))
    out = np.maximum(out, 1e-8)

    diff_in = (k[:, None] - k[None, :]) / h
    ker_in = np.exp(-0.5 * diff_in * diff_in) * w[None, :]
    den_in = np.sum(ker_in, axis=1)
    num_in = np.sum(ker_in * y[None, :], axis=1)
    yhat = np.divide(num_in, np.maximum(den_in, 1e-12))
    rmse = float(np.sqrt(np.average((yhat - y) ** 2, weights=w)))
    return True, out, {"rmse": rmse, "bandwidth": h}


def smooth_across_tau(
    wmat: np.ndarray,
    apply_smoothing: bool,
    enforce_monotone: bool,
) -> np.ndarray:
    out = wmat.copy()
    nk, nt = out.shape
    if apply_smoothing and nt >= 3:
        smooth = out.copy()
        for i in range(nk):
            y = out[i, :]
            for j in range(1, nt - 1):
                if np.isfinite(y[j - 1]) and np.isfinite(y[j]) and np.isfinite(y[j + 1]):
                    smooth[i, j] = 0.25 * y[j - 1] + 0.50 * y[j] + 0.25 * y[j + 1]
        out = smooth

    if enforce_monotone:
        for i in range(nk):
            y = out[i, :]
            mask = np.isfinite(y)
            if mask.sum() >= 2:
                vals = y[mask]
                vals = np.maximum.accumulate(vals)
                y[mask] = vals
                out[i, :] = y
    return out


def fit_maturity_smile(
    mdf: pd.DataFrame,
    k_grid: np.ndarray,
    min_points_svi: int,
    fit_k_min: float | None = None,
    fit_k_max: float | None = None,
) -> Tuple[str, np.ndarray | None, Dict[str, float], int, int, np.ndarray | None, np.ndarray | None]:
    k = mdf["k"].to_numpy(dtype=float)
    y = mdf["w"].to_numpy(dtype=float)
    vega = mdf["vega"].to_numpy(dtype=float) if "vega" in mdf.columns else np.full(len(mdf), np.nan)
    bid = mdf["best_bid"].to_numpy(dtype=float) if "best_bid" in mdf.columns else np.full(len(mdf), np.nan)
    ask = mdf["best_offer"].to_numpy(dtype=float) if "best_offer" in mdf.columns else np.full(len(mdf), np.nan)

    valid = (
        np.isfinite(k)
        & np.isfinite(y)
        & np.isfinite(bid)
        & np.isfinite(ask)
        & (y > 0)
        & (ask >= bid)
    )
    if fit_k_min is not None:
        valid &= k >= float(fit_k_min)
    if fit_k_max is not None:
        valid &= k <= float(fit_k_max)
    if "iv_source" in mdf.columns and "sigma_final" in mdf.columns:
        iv_src = mdf["iv_source"].astype(str).str.lower()
        sigma_final = mdf["sigma_final"].to_numpy(dtype=float)
        suspect_recomputed = (iv_src == "recomputed").to_numpy() & np.isfinite(sigma_final) & (sigma_final >= 4.5)
        valid &= ~suspect_recomputed
    n_obs = int(len(mdf))
    n_used = int(valid.sum())
    if n_used < 3:
        return "missing_no_valid_points", None, {}, n_obs, n_used, None, None

    k = k[valid]
    y = y[valid]
    vega = vega[valid]
    bid = bid[valid]
    ask = ask[valid]
    wgt = build_weights(vega=vega, bid=bid, ask=ask)
    support_score, edge_distance = compute_support_maps(k_obs=k, w_obs=wgt, k_grid=k_grid)

    if n_used >= min_points_svi:
        ok, y_grid, details = fit_svi_gridsearch(k=k, y=y, w=wgt, k_grid=k_grid)
        if ok:
            y_grid = bound_wing_extrapolation(k_obs=k, y_obs=y, w_obs=wgt, k_grid=k_grid, y_grid=y_grid)
            return "svi", y_grid, details, n_obs, n_used, support_score, edge_distance

    ok, y_grid, details = fit_kernel_rbf(k=k, y=y, w=wgt, k_grid=k_grid)
    if ok:
        y_grid = bound_wing_extrapolation(k_obs=k, y_obs=y, w_obs=wgt, k_grid=k_grid, y_grid=y_grid)
        return "kernel_rbf", y_grid, details, n_obs, n_used, support_score, edge_distance

    ok, y_grid, details = fit_quadratic_wings(k=k, y=y, w=wgt, k_grid=k_grid)
    if ok:
        y_grid = bound_wing_extrapolation(k_obs=k, y_obs=y, w_obs=wgt, k_grid=k_grid, y_grid=y_grid)
        return "quad_wings", y_grid, details, n_obs, n_used, support_score, edge_distance

    return "missing_fit_failed", None, {}, n_obs, n_used, support_score, edge_distance


def choose_source_dte(observed_dte: np.ndarray, target_dte: int, rel_tol: float) -> Tuple[bool, int, float]:
    if observed_dte.size == 0:
        return False, -1, np.nan
    rel = np.abs(observed_dte - target_dte) / max(target_dte, 1e-8)
    ok = rel <= rel_tol
    if not np.any(ok):
        return False, -1, np.nan
    dte_ok = observed_dte[ok]
    rel_ok = rel[ok]
    idx = int(np.argmin(rel_ok + 1e-9 * np.abs(dte_ok - target_dte)))
    return True, int(dte_ok[idx]), float(rel_ok[idx])


def choose_bracketing_dtes(observed_dte: np.ndarray, target_dte: int, rel_tol: float) -> Dict[str, float | int | bool]:
    obs = np.sort(np.unique(observed_dte.astype(int)))
    if obs.size == 0:
        return {"exact": False, "has_lower": False, "has_upper": False}

    exact = bool(np.any(obs == target_dte))
    lower = obs[obs <= target_dte]
    upper = obs[obs >= target_dte]
    out: Dict[str, float | int | bool] = {"exact": exact, "has_lower": False, "has_upper": False}
    if lower.size:
        lo = int(lower[-1])
        out["has_lower"] = True
        out["lower_dte"] = lo
        out["lower_rel_err"] = float(abs(lo - target_dte) / max(target_dte, 1e-8))
    if upper.size:
        hi = int(upper[0])
        out["has_upper"] = True
        out["upper_dte"] = hi
        out["upper_rel_err"] = float(abs(hi - target_dte) / max(target_dte, 1e-8))
    out["lower_ok"] = bool(out.get("has_lower", False) and float(out.get("lower_rel_err", np.inf)) <= rel_tol)
    out["upper_ok"] = bool(out.get("has_upper", False) and float(out.get("upper_rel_err", np.inf)) <= rel_tol)
    return out


def build_surface_for_group(
    gdf: pd.DataFrame,
    tau_days: np.ndarray,
    k_grid: np.ndarray,
    rel_tol: float,
    single_nearest_rel_tol: float,
    min_points_svi: int,
    apply_tau_smooth: bool,
    enforce_monotone: bool,
    fit_k_min: float | None = None,
    fit_k_max: float | None = None,
) -> Tuple[np.ndarray, List[Dict[str, object]], np.ndarray, np.ndarray]:
    dte = np.rint(gdf["tau"].to_numpy(dtype=float) * 365.0).astype(int)
    gdf = gdf.copy()
    gdf["dte"] = dte
    observed_dte = np.unique(dte)

    nk = len(k_grid)
    nt = len(tau_days)
    wmat = np.full((nk, nt), np.nan, dtype=float)
    support_mat = np.zeros((nk, nt), dtype=float)
    edge_mat = np.full((nk, nt), 1.0, dtype=float)
    meta_rows: List[Dict[str, object]] = []
    target_theta = np.full(nt, np.nan, dtype=float)
    target_psi = np.full(nt, np.nan, dtype=float)
    target_p = np.full(nt, np.nan, dtype=float)
    target_support: List[np.ndarray | None] = [None] * nt
    target_edge: List[np.ndarray | None] = [None] * nt

    fit_by_dte = calibrate_global_essvi_group(
        gdf=gdf,
        k_grid=k_grid,
        min_points=min_points_svi,
        fit_k_min=fit_k_min,
        fit_k_max=fit_k_max,
    )

    valid_dtes = np.array(sorted([int(x) for x, fit in fit_by_dte.items() if fit.get("params") is not None]), dtype=int)

    for j, td in enumerate(tau_days):
        tau_year = float(td / 365.0)
        if valid_dtes.size == 0:
            meta_rows.append(
                {
                    "tau_days": int(td),
                    "tau_years": tau_year,
                    "source_dte": np.nan,
                    "source_dte_lower": np.nan,
                    "source_dte_upper": np.nan,
                    "source_tau": np.nan,
                    "source_rel_err": np.nan,
                    "interp_alpha": np.nan,
                    "status": "missing_no_fit",
                    "fit_method": "none",
                    "n_obs": 0,
                    "n_used": 0,
                    "fit_rmse": np.nan,
                }
            )
            continue

        y_grid = None
        support_score = None
        edge_distance = None
        status = "missing_fit_failed"
        method = "none"
        n_obs = 0
        n_used = 0
        rel_err = np.nan
        interp_alpha = np.nan
        src_dte = np.nan
        src_lo = np.nan
        src_hi = np.nan
        rmse = np.nan
        theta_t = np.nan
        psi_t = np.nan
        p_t = np.nan

        if np.any(valid_dtes == int(td)):
            src_dte = int(td)
            src_lo = src_dte
            src_hi = src_dte
            fit = fit_by_dte.get(int(src_dte), {})
            y_grid = fit.get("y_grid")
            support_score = fit.get("support_score")
            edge_distance = fit.get("edge_distance")
            method = str(fit.get("method", "none"))
            n_obs = int(fit.get("n_obs", 0))
            n_used = int(fit.get("n_used", 0))
            rel_err = float(abs(int(td) - src_dte) / max(int(td), 1e-8))
            rmse = float(fit.get("details", {}).get("rmse", np.nan))
            if fit.get("params") is not None:
                theta_t = float(fit["params"]["theta"])
                psi_t = float(fit["params"]["theta"]) * float(fit["params"]["phi"])
                p_t = float(fit["params"]["rho"]) * psi_t
                target_support[j] = support_score
                target_edge[j] = edge_distance
            status = "ok_exact" if fit.get("params") is not None else "missing_fit_failed"
        elif int(td) < int(valid_dtes[0]):
            lo = int(valid_dtes[0])
            fit = fit_by_dte.get(lo, {})
            support_score = fit.get("support_score")
            edge_distance = fit.get("edge_distance")
            method = str(fit.get("method", "none"))
            n_obs = int(fit.get("n_obs", 0))
            n_used = int(fit.get("n_used", 0))
            src_dte = lo
            src_lo = lo
            src_hi = lo
            rel_err = float(abs(lo - int(td)) / max(int(td), 1e-8))
            rmse = float(fit.get("details", {}).get("rmse", np.nan))
            if fit.get("params") is not None:
                lam = float(max(min(int(td) / max(lo, 1e-8), 1.0), 1e-6))
                theta_lo = float(fit["params"]["theta"])
                psi_lo = float(fit["params"]["theta"]) * float(fit["params"]["phi"])
                p_lo = float(fit["params"]["rho"]) * psi_lo
                theta_t = lam * theta_lo
                psi_t = lam * psi_lo
                p_t = lam * p_lo
                target_support[j] = support_score
                target_edge[j] = edge_distance
            status = "ok_extrap_left" if fit.get("params") is not None else "missing_fit_failed"
        elif int(td) > int(valid_dtes[-1]):
            hi = int(valid_dtes[-1])
            fit = fit_by_dte.get(hi, {})
            support_score = fit.get("support_score")
            edge_distance = fit.get("edge_distance")
            method = str(fit.get("method", "none"))
            n_obs = int(fit.get("n_obs", 0))
            n_used = int(fit.get("n_used", 0))
            src_dte = hi
            src_lo = hi
            src_hi = hi
            rel_err = float(abs(hi - int(td)) / max(int(td), 1e-8))
            rmse = float(fit.get("details", {}).get("rmse", np.nan))
            if fit.get("params") is not None:
                lam = float(max(int(td) / max(hi, 1e-8), 1.0))
                theta_hi = float(fit["params"]["theta"])
                psi_hi = float(fit["params"]["theta"]) * float(fit["params"]["phi"])
                p_hi = float(fit["params"]["rho"]) * psi_hi
                theta_t = lam * theta_hi
                psi_t = min(lam * psi_hi, psi_upper_gj(lam * theta_hi, lam * p_hi) * 0.999)
                p_t = np.clip(lam * p_hi, -(min(psi_t, 4.0 - psi_t) - 1e-6), min(psi_t, 4.0 - psi_t) - 1e-6)
                target_support[j] = support_score
                target_edge[j] = edge_distance
            status = "ok_extrap_right" if fit.get("params") is not None else "missing_fit_failed"
        else:
            lo = int(valid_dtes[valid_dtes < int(td)][-1])
            hi = int(valid_dtes[valid_dtes > int(td)][0])
            src_lo = lo
            src_hi = hi
            fit_lo = fit_by_dte.get(lo, {})
            fit_hi = fit_by_dte.get(hi, {})
            params_lo = fit_lo.get("params")
            params_hi = fit_hi.get("params")
            if params_lo is not None and params_hi is not None:
                interp_alpha = float((int(td) - lo) / max(hi - lo, 1e-8))
                theta = (1.0 - interp_alpha) * float(params_lo["theta"]) + interp_alpha * float(params_hi["theta"])
                psi_lo = float(params_lo["theta"]) * float(params_lo["phi"])
                psi_hi = float(params_hi["theta"]) * float(params_hi["phi"])
                p_lo = float(params_lo["rho"]) * psi_lo
                p_hi = float(params_hi["rho"]) * psi_hi
                psi = (1.0 - interp_alpha) * psi_lo + interp_alpha * psi_hi
                p = (1.0 - interp_alpha) * p_lo + interp_alpha * p_hi
                rho = float(np.clip(p / max(psi, 1e-8), -0.999, 0.999))
                phi = float(max(psi / max(theta, 1e-8), 1e-6))
                theta_t = float(theta)
                psi_t = float(psi)
                p_t = float(p)
                support_score = (1.0 - interp_alpha) * np.asarray(fit_lo.get("support_score"), dtype=float) + interp_alpha * np.asarray(fit_hi.get("support_score"), dtype=float)
                edge_distance = (1.0 - interp_alpha) * np.asarray(fit_lo.get("edge_distance"), dtype=float) + interp_alpha * np.asarray(fit_hi.get("edge_distance"), dtype=float)
                target_support[j] = support_score
                target_edge[j] = edge_distance
                method = "interp"
                n_obs = int(fit_lo.get("n_obs", 0)) + int(fit_hi.get("n_obs", 0))
                n_used = int(fit_lo.get("n_used", 0)) + int(fit_hi.get("n_used", 0))
                rel_err = float(max(abs(lo - int(td)) / max(int(td), 1e-8), abs(hi - int(td)) / max(int(td), 1e-8)))
                rmse_lo = float(fit_lo.get("details", {}).get("rmse", np.nan))
                rmse_hi = float(fit_hi.get("details", {}).get("rmse", np.nan))
                if np.isfinite(rmse_lo) and np.isfinite(rmse_hi):
                    rmse = float((1.0 - interp_alpha) * rmse_lo + interp_alpha * rmse_hi)
                elif np.isfinite(rmse_lo):
                    rmse = rmse_lo
                elif np.isfinite(rmse_hi):
                    rmse = rmse_hi
                status = "ok_interp"
                src_dte = np.nan
            else:
                status = "missing_fit_failed"

        if np.isfinite(theta_t) and np.isfinite(psi_t) and np.isfinite(p_t):
            target_theta[j] = theta_t
            target_psi[j] = psi_t
            target_p[j] = p_t

        meta_rows.append(
            {
                "tau_days": int(td),
                "tau_years": tau_year,
                "source_dte": src_dte if np.isfinite(src_dte) else np.nan,
                "source_dte_lower": int(src_lo) if np.isfinite(src_lo) else np.nan,
                "source_dte_upper": int(src_hi) if np.isfinite(src_hi) else np.nan,
                "source_tau": float(src_dte / 365.0) if np.isfinite(src_dte) else np.nan,
                "source_rel_err": float(rel_err),
                "interp_alpha": float(interp_alpha) if np.isfinite(interp_alpha) else np.nan,
                "status": status,
                "fit_method": method if y_grid is not None else "none",
                "n_obs": int(n_obs),
                "n_used": int(n_used),
                "fit_rmse": rmse,
            }
        )

    valid = np.isfinite(target_theta) & np.isfinite(target_psi) & np.isfinite(target_p)
    if valid.any():
        idxs = np.where(valid)[0]
        for pos, j in enumerate(idxs):
            theta_i = float(max(target_theta[j], 1e-8))
            psi_i = float(max(target_psi[j], 1e-8))
            p_i = float(np.clip(target_p[j], -3.95, 3.95))
            if pos > 0:
                jp = idxs[pos - 1]
                theta_i = float(max(theta_i, target_theta[jp] + 1e-8))
                psi_i = float(max(psi_i, target_psi[jp] + 1e-8))
                p_bound = float(max(min(psi_i, 4.0 - psi_i) - 1e-6, 1e-6))
                p_i = float(np.clip(p_i, -p_bound, p_bound))
                dp_cap = float(max(psi_i - target_psi[jp], 1e-8))
                p_i = float(np.clip(p_i, target_p[jp] - dp_cap, target_p[jp] + dp_cap))
            theta_i = float(max(theta_i, theta_lower_gj(psi_i, p_i) * 1.001))
            psi_cap = psi_upper_gj(theta_i, p_i)
            psi_i = float(min(psi_i, psi_cap * 0.999))
            theta_i = float(max(theta_i, theta_lower_gj(psi_i, p_i) * 1.001))
            target_theta[j] = theta_i
            target_psi[j] = psi_i
            target_p[j] = p_i
            rho_i = float(np.clip(p_i / max(psi_i, 1e-8), -0.999, 0.999))
            phi_i = float(max(psi_i / max(theta_i, 1e-8), 1e-6))
            wmat[:, j] = np.maximum(ssvi_w(k_grid, theta=theta_i, rho=rho_i, phi=phi_i), 1e-8)
            if target_support[j] is not None:
                support_mat[:, j] = np.asarray(target_support[j], dtype=float)
            if target_edge[j] is not None:
                edge_mat[:, j] = np.asarray(target_edge[j], dtype=float)

    if np.isfinite(wmat).any():
        # Numerical guard: preserve the global fit, but ensure the emitted target grid
        # is nondecreasing in maturity without relying on the external no-arb step.
        wmat = np.maximum.accumulate(np.maximum(wmat, 1e-8), axis=1)

    return np.maximum(wmat, 1e-8), meta_rows, np.clip(support_mat, 0.0, 1.0), np.maximum(edge_mat, 0.0)


def write_group_outputs(
    ticker: str,
    date: str,
    wmat: np.ndarray,
    support_mat: np.ndarray,
    edge_mat: np.ndarray,
    meta_rows: List[Dict[str, object]],
    tau_days: np.ndarray,
    k_grid: np.ndarray,
    surface_path: Path,
    meta_path: Path,
    surface_written: bool,
    meta_written: bool,
) -> Tuple[bool, bool]:
    nt = len(tau_days)
    nk = len(k_grid)
    tau_col = np.repeat(tau_days, nk)
    tau_year_col = tau_col / 365.0
    k_col = np.tile(k_grid, nt)
    w_col = wmat.T.reshape(-1)

    sdf = pd.DataFrame(
        {
            "ticker": ticker,
            "date": date,
            "tau_days": tau_col.astype(int),
            "tau_years": tau_year_col.astype(float),
            "k_g": k_col.astype(float),
            "W": w_col.astype(float),
            "support_score": support_mat.T.reshape(-1).astype(float),
            "edge_distance": edge_mat.T.reshape(-1).astype(float),
        }
    )
    sdf.to_csv(surface_path, mode="a" if surface_written else "w", header=not surface_written, index=False)
    surface_written = True

    mdf = pd.DataFrame(meta_rows)
    mdf.insert(0, "date", date)
    mdf.insert(0, "ticker", ticker)
    mdf.to_csv(meta_path, mode="a" if meta_written else "w", header=not meta_written, index=False)
    meta_written = True
    return surface_written, meta_written


def append_csv_file(src: Path, dst: Path, has_header: bool) -> bool:
    if not src.exists() or src.stat().st_size == 0:
        return has_header
    with src.open("r", encoding="utf-8") as fin:
        if has_header:
            next(fin, None)
        with dst.open("a", encoding="utf-8") as fout:
            for line in fin:
                fout.write(line)
    return True


def process_emit_df(
    emit_df: pd.DataFrame,
    tau_days: np.ndarray,
    k_grid: np.ndarray,
    rel_tol: float,
    single_nearest_rel_tol: float,
    min_points_svi: int,
    apply_tau_smooth: bool,
    enforce_monotone: bool,
    surface_path: Path,
    meta_path: Path,
    state: Dict[str, object],
    fit_k_min: float | None = None,
    fit_k_max: float | None = None,
) -> None:
    if emit_df.empty:
        return

    for (ticker, date), gdf in emit_df.groupby(["ticker", "date"], sort=False):
        wmat, meta_rows, support_mat, edge_mat = build_surface_for_group(
            gdf=gdf,
            tau_days=tau_days,
            k_grid=k_grid,
            rel_tol=rel_tol,
            single_nearest_rel_tol=single_nearest_rel_tol,
            min_points_svi=min_points_svi,
            apply_tau_smooth=apply_tau_smooth,
            enforce_monotone=enforce_monotone,
            fit_k_min=fit_k_min,
            fit_k_max=fit_k_max,
        )

        sw, mw = write_group_outputs(
            ticker=str(ticker),
            date=str(date),
            wmat=wmat,
            support_mat=support_mat,
            edge_mat=edge_mat,
            meta_rows=meta_rows,
            tau_days=tau_days,
            k_grid=k_grid,
            surface_path=surface_path,
            meta_path=meta_path,
            surface_written=bool(state["surface_written"]),
            meta_written=bool(state["meta_written"]),
        )
        state["surface_written"] = sw
        state["meta_written"] = mw
        state["groups"] = int(state["groups"]) + 1

        for r in meta_rows:
            status = str(r["status"])
            method = str(r["fit_method"])
            state["status_counts"][status] = int(state["status_counts"].get(status, 0)) + 1
            if method != "none":
                state["method_counts"][method] = int(state["method_counts"].get(method, 0)) + 1

        if int(state["groups"]) % 500 == 0:
            print(
                f"Processed groups={state['groups']:,} "
                f"(rows written={int(state['groups']) * len(tau_days) * len(k_grid):,})"
            )

        if state["max_groups"] is not None and int(state["groups"]) >= int(state["max_groups"]):
            state["stop"] = True
            return


def process_bucket_file(
    bucket_id: int,
    bucket_path: str,
    tau_days: np.ndarray,
    k_grid: np.ndarray,
    rel_tol: float,
    single_nearest_rel_tol: float,
    min_points_svi: int,
    apply_tau_smooth: bool,
    enforce_monotone: bool,
    fit_k_min: float | None,
    fit_k_max: float | None,
    out_dir: str,
) -> Dict[str, object]:
    t0 = time.time()
    path = Path(bucket_path)
    bdf = pd.read_csv(path, usecols=["ticker", "date", "tau", "k", "w", "vega", "best_bid", "best_offer", "iv_source", "sigma_final"])
    if bdf.empty:
        return {
            "bucket_id": bucket_id,
            "surface_part": "",
            "meta_part": "",
            "groups": 0,
            "status_counts": {},
            "method_counts": {},
            "elapsed_sec": float(time.time() - t0),
        }

    bdf["ticker"] = bdf["ticker"].astype(str)
    bdf["date"] = bdf["date"].astype(str)
    bdf = bdf.sort_values(["ticker", "date"], kind="stable")

    surface_part = Path(out_dir) / f"surface_part_{bucket_id:03d}.csv"
    meta_part = Path(out_dir) / f"meta_part_{bucket_id:03d}.csv"
    state: Dict[str, object] = {
        "surface_written": False,
        "meta_written": False,
        "groups": 0,
        "status_counts": {},
        "method_counts": {},
        "stop": False,
        "max_groups": None,
    }
    process_emit_df(
        emit_df=bdf,
        tau_days=tau_days,
        k_grid=k_grid,
        rel_tol=rel_tol,
        single_nearest_rel_tol=single_nearest_rel_tol,
        min_points_svi=min_points_svi,
        apply_tau_smooth=apply_tau_smooth,
        enforce_monotone=enforce_monotone,
        surface_path=surface_part,
        meta_path=meta_part,
        state=state,
        fit_k_min=fit_k_min,
        fit_k_max=fit_k_max,
    )
    return {
        "bucket_id": bucket_id,
        "surface_part": str(surface_part) if surface_part.exists() else "",
        "meta_part": str(meta_part) if meta_part.exists() else "",
        "groups": int(state["groups"]),
        "status_counts": dict(state["status_counts"]),
        "method_counts": dict(state["method_counts"]),
        "elapsed_sec": float(time.time() - t0),
    }


def run_parallel_bucket_builds(
    bucket_paths: list[tuple[int, Path]],
    tau_days: np.ndarray,
    k_grid: np.ndarray,
    args: argparse.Namespace,
    apply_tau_smooth: bool,
    enforce_monotone: bool,
    part_dir: Path,
) -> list[Dict[str, object]]:
    executor_name = "ProcessPoolExecutor"
    executor_cls = ProcessPoolExecutor
    executor_kwargs: Dict[str, object] = {"max_workers": args.workers}
    try:
        # Python 3.14 on this macOS environment can raise PermissionError while
        # probing system semaphore limits, even though process pools work fine.
        # Bypass that broken probe and prefer a fork-based context for file-backed
        # worker tasks.
        cf_process._check_system_limits = lambda: None
        if sys.platform == "darwin":
            executor_kwargs["mp_context"] = mp.get_context("fork")
        executor = executor_cls(**executor_kwargs)
    except PermissionError:
        print("ProcessPoolExecutor unavailable on this system; falling back to ThreadPoolExecutor.")
        executor_name = "ThreadPoolExecutor"
        executor_cls = ThreadPoolExecutor
        executor = executor_cls(max_workers=args.workers)

    print(
        f"Launching parallel surface rebuild with {executor_name}: "
        f"workers={args.workers}, buckets={len(bucket_paths)}, tau_count={len(tau_days)}, k_points={len(k_grid)}"
    )

    with executor as ex:
        futures = {}
        for bucket_id, path in bucket_paths:
            print(f"Submitting bucket {bucket_id + 1}/{len(bucket_paths)}: {path.name}")
            fut = ex.submit(
                process_bucket_file,
                bucket_id,
                str(path),
                tau_days,
                k_grid,
                args.maturity_rel_tol,
                args.single_nearest_rel_tol,
                args.min_points_svi,
                apply_tau_smooth,
                enforce_monotone,
                args.fit_k_min,
                args.fit_k_max,
                str(part_dir),
            )
            futures[fut] = bucket_id

        results = []
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            print(
                f"Finished bucket {int(res['bucket_id']) + 1}/{max(len(bucket_paths), 1)} "
                f"groups={int(res['groups']):,} elapsed={float(res.get('elapsed_sec', 0.0)):.1f}s"
            )
    return results


def main() -> None:
    args = parse_args()
    t0 = time.time()

    apply_tau_smooth = args.smooth_across_tau and not args.no_smooth_across_tau
    enforce_monotone = args.enforce_monotone and not args.no_enforce_monotone

    with open(args.grid, "r", encoding="utf-8") as f:
        grid = json.load(f)
    tau_days = np.asarray(grid["tau_days"], dtype=int)
    k_grid = np.asarray(grid["k_grid"], dtype=float)

    print(
        "Surface rebuild config:",
        json.dumps(
            {
                "input": str(args.input),
                "grid": str(args.grid),
                "out_surface": str(args.out_surface),
                "out_meta": str(args.out_meta),
                "workers": int(args.workers),
                "n_buckets": int(args.n_buckets),
                "tau_days": tau_days.tolist(),
                "k_min": float(np.min(k_grid)),
                "k_max": float(np.max(k_grid)),
                "k_points": int(len(k_grid)),
                "fit_k_min": args.fit_k_min,
                "fit_k_max": args.fit_k_max,
            }
        ),
    )

    input_path = Path(args.input)
    surface_path = Path(args.out_surface)
    meta_path = Path(args.out_meta)
    surface_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if surface_path.exists():
        surface_path.unlink()
    if meta_path.exists():
        meta_path.unlink()

    usecols = ["ticker", "date", "tau", "k", "w", "vega", "best_bid", "best_offer", "iv_source", "sigma_final"]
    state: Dict[str, object] = {
        "surface_written": False,
        "meta_written": False,
        "groups": 0,
        "status_counts": {},
        "method_counts": {},
        "stop": False,
        "max_groups": args.max_groups,
    }
    start_date = str(args.start_date).strip() if args.start_date else ""

    with tempfile.TemporaryDirectory(prefix="ivsurf_buckets_") as tmpdir:
        bucket_dir = Path(tmpdir)
        n_buckets = max(int(args.n_buckets), 1)
        bucket_written = [False] * n_buckets
        reader = pd.read_csv(input_path, usecols=usecols, chunksize=args.chunksize)
        for chunk_idx, chunk in enumerate(reader, start=1):
            chunk["ticker"] = chunk["ticker"].astype(str)
            chunk["date"] = chunk["date"].astype(str)
            if start_date:
                chunk = chunk.loc[chunk["date"] >= start_date].copy()
                if chunk.empty:
                    continue
            keys = (chunk["ticker"] + "|" + chunk["date"]).tolist()
            chunk["_bucket"] = [zlib.crc32(k.encode("utf-8")) % n_buckets for k in keys]
            for bucket_id, bdf in chunk.groupby("_bucket", sort=False):
                path = bucket_dir / f"bucket_{int(bucket_id):03d}.csv"
                out_df = bdf.drop(columns="_bucket")
                out_df.to_csv(path, mode="a" if bucket_written[int(bucket_id)] else "w", header=not bucket_written[int(bucket_id)], index=False)
                bucket_written[int(bucket_id)] = True
            if chunk_idx % 10 == 0:
                print(f"Partitioned chunks={chunk_idx}, rows_seen~{chunk_idx * int(args.chunksize):,}")

        bucket_paths = [(bucket_id, bucket_dir / f"bucket_{bucket_id:03d}.csv") for bucket_id in range(n_buckets)]
        bucket_paths = [(bucket_id, path) for bucket_id, path in bucket_paths if path.exists()]

        if args.max_groups is not None or args.workers <= 1:
            for bucket_id, path in bucket_paths:
                bdf = pd.read_csv(path, usecols=usecols)
                bdf["ticker"] = bdf["ticker"].astype(str)
                bdf["date"] = bdf["date"].astype(str)
                bdf = bdf.sort_values(["ticker", "date"], kind="stable")
                process_emit_df(
                    emit_df=bdf,
                    tau_days=tau_days,
                    k_grid=k_grid,
                    rel_tol=args.maturity_rel_tol,
                    single_nearest_rel_tol=args.single_nearest_rel_tol,
                    min_points_svi=args.min_points_svi,
                    apply_tau_smooth=apply_tau_smooth,
                    enforce_monotone=enforce_monotone,
                    surface_path=surface_path,
                    meta_path=meta_path,
                    state=state,
                    fit_k_min=args.fit_k_min,
                    fit_k_max=args.fit_k_max,
                )
                if state["stop"]:
                    print("Reached max-groups limit. Stopping early.")
                    break
                print(f"Processed bucket {bucket_id + 1}/{n_buckets}, groups={state['groups']:,}")
        else:
            part_dir = bucket_dir / "parts"
            part_dir.mkdir(parents=True, exist_ok=True)
            results = run_parallel_bucket_builds(
                bucket_paths=bucket_paths,
                tau_days=tau_days,
                k_grid=k_grid,
                args=args,
                apply_tau_smooth=apply_tau_smooth,
                enforce_monotone=enforce_monotone,
                part_dir=part_dir,
            )

            surface_written = False
            meta_written = False
            for res in sorted(results, key=lambda x: int(x["bucket_id"])):
                surface_part = Path(str(res["surface_part"])) if res["surface_part"] else None
                meta_part = Path(str(res["meta_part"])) if res["meta_part"] else None
                if surface_part is not None:
                    surface_written = append_csv_file(surface_part, surface_path, surface_written)
                if meta_part is not None:
                    meta_written = append_csv_file(meta_part, meta_path, meta_written)
                state["groups"] = int(state["groups"]) + int(res["groups"])
                for key, val in dict(res["status_counts"]).items():
                    state["status_counts"][key] = int(state["status_counts"].get(key, 0)) + int(val)
                for key, val in dict(res["method_counts"]).items():
                    state["method_counts"][key] = int(state["method_counts"].get(key, 0)) + int(val)

    print("\nFinished daily surface build.")
    print(f"Surface: {surface_path}")
    print(f"Meta:    {meta_path}")
    print(f"Groups processed: {state['groups']:,}")
    print("Fit methods:", dict(sorted(state["method_counts"].items())))
    print("Statuses:", dict(sorted(state["status_counts"].items())))
    print(f"Elapsed seconds: {time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
