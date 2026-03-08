#!/usr/bin/env python3
"""Build minimal context features for surface forecasting samples (Step 6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline_paths import (
    CONTEXT_L5_PREFIX_CANONICAL,
    DAILY_SURFACE_INPUT_DEFAULT,
    RAW_UNDERLYING_INPUT_DEFAULT,
    SUPERVISED_L5_SCALERS_INPUT_DEFAULT,
    SUPERVISED_L5_TEST_INPUT_DEFAULT,
    SUPERVISED_L5_TRAIN_INPUT_DEFAULT,
    VIX_INPUT_DEFAULT,
    ZERO_COUPON_INPUT_DEFAULT,
)

SURFACE_DEFAULT = DAILY_SURFACE_INPUT_DEFAULT
UNDERLYING_DEFAULT = RAW_UNDERLYING_INPUT_DEFAULT
SCALERS_DEFAULT = SUPERVISED_L5_SCALERS_INPUT_DEFAULT
TRAIN_SAMPLES_DEFAULT = SUPERVISED_L5_TRAIN_INPUT_DEFAULT
TEST_SAMPLES_DEFAULT = SUPERVISED_L5_TEST_INPUT_DEFAULT
OUT_PREFIX_DEFAULT = CONTEXT_L5_PREFIX_CANONICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build context features aligned to supervised samples.")
    p.add_argument("--surface", default=SURFACE_DEFAULT, help="No-arb dense surface CSV")
    p.add_argument("--underlying", default=UNDERLYING_DEFAULT, help="Underlying daily CSV")
    p.add_argument("--vix-csv", default=VIX_INPUT_DEFAULT, help="Optional daily VIX CSV")
    p.add_argument("--zero-coupon-csv", default=ZERO_COUPON_INPUT_DEFAULT, help="Optional zero curve CSV")
    p.add_argument("--scalers-json", default=SCALERS_DEFAULT, help="Scaler JSON from supervised dataset build")
    p.add_argument("--samples-train", default=TRAIN_SAMPLES_DEFAULT, help="Train NPZ from supervised dataset")
    p.add_argument("--samples-val", default="", help="Optional validation NPZ from supervised dataset")
    p.add_argument("--samples-test", default=TEST_SAMPLES_DEFAULT, help="Test NPZ from supervised dataset")
    p.add_argument("--out-prefix", default=OUT_PREFIX_DEFAULT, help="Output prefix for context artifacts")
    p.add_argument("--skew-a", type=float, default=0.10, help="Target |k| for skew proxy W(+a)-W(-a)")
    p.add_argument("--term-short-tau", type=int, default=30, help="Short ATM maturity for term slope")
    p.add_argument("--term-mid-tau", type=int, default=90, help="Mid ATM maturity for term slope")
    p.add_argument(
        "--ticker-encoding",
        choices=["id", "onehot", "both"],
        default="both",
        help="Ticker identity representation to emit",
    )
    return p.parse_args()


def nearest_value(values: List[float], target: float) -> float:
    arr = np.array(values, dtype=float)
    return float(arr[np.argmin(np.abs(arr - target))])


def build_underlying_features(underlying_path: str) -> pd.DataFrame:
    und = pd.read_csv(underlying_path, parse_dates=["date"])
    und["ticker"] = und["TICKER"].astype(str).str.upper().str.strip()
    und = und.sort_values(["ticker", "date"], kind="stable")

    ret = und["RETX"] if "RETX" in und.columns else und["RET"]
    und["ret_1d"] = pd.to_numeric(ret, errors="coerce")
    und["ret_1d"] = und["ret_1d"].replace([np.inf, -np.inf], np.nan)

    und["rv_5d"] = (
        und.groupby("ticker", sort=False)["ret_1d"]
        .rolling(window=5, min_periods=5)
        .std()
        .reset_index(level=0, drop=True)
    )
    und["rv_20d"] = (
        und.groupby("ticker", sort=False)["ret_1d"]
        .rolling(window=20, min_periods=20)
        .std()
        .reset_index(level=0, drop=True)
    )

    vol = pd.to_numeric(und["VOL"], errors="coerce")
    und["log_vol"] = np.log(np.clip(vol, 1.0, None))

    ask = pd.to_numeric(und["ASK"], errors="coerce")
    bid = pd.to_numeric(und["BID"], errors="coerce")
    prc = pd.to_numeric(und["PRC"], errors="coerce").abs()
    und["ba_spread"] = (ask - bid) / np.where(prc > 1e-12, prc, np.nan)

    cols = ["ticker", "date", "ret_1d", "rv_5d", "rv_20d", "log_vol", "ba_spread"]
    return und[cols]


def build_vix_features(vix_path: str) -> pd.DataFrame:
    path = Path(vix_path)
    if not path.exists():
        return pd.DataFrame(columns=["date", "vix_close", "vix_log_change_5d"])

    vix = pd.read_csv(path)
    date_col = "date" if "date" in vix.columns else "Date"
    level_col = "vix" if "vix" in vix.columns else None
    if level_col is None:
        raise RuntimeError(f"Expected VIX level column in {vix_path}")

    vix["date"] = pd.to_datetime(vix[date_col])
    vix["vix_close"] = pd.to_numeric(vix[level_col], errors="coerce")
    vix = vix.sort_values("date", kind="stable")
    vix["vix_log_change_5d"] = np.log(np.clip(vix["vix_close"], 1e-8, None)) - np.log(
        np.clip(vix["vix_close"].shift(5), 1e-8, None)
    )
    return vix[["date", "vix_close", "vix_log_change_5d"]]


def _interp_zero_curve(days: np.ndarray, rates: np.ndarray, target_days: list[int]) -> dict[str, float]:
    mask = np.isfinite(days) & np.isfinite(rates)
    days = days[mask]
    rates = rates[mask]
    out: dict[str, float] = {}
    if days.size == 0:
        for td in target_days:
            out[f"zc_rate_tau_{int(td)}"] = np.nan
        return out

    order = np.argsort(days)
    days = days[order]
    rates = rates[order]
    days_u, idx = np.unique(days, return_index=True)
    rates_u = rates[idx]
    for td in target_days:
        out[f"zc_rate_tau_{int(td)}"] = float(np.interp(float(td), days_u, rates_u))
    return out


def build_zero_curve_features(zc_path: str, tau_days: list[int]) -> pd.DataFrame:
    path = Path(zc_path)
    if not path.exists():
        cols = ["date"] + [f"zc_rate_tau_{int(t)}" for t in tau_days]
        if 30 in tau_days and 90 in tau_days:
            cols.append("zc_slope_90_30")
        if 30 in tau_days and 180 in tau_days:
            cols.append("zc_slope_180_30")
        return pd.DataFrame(columns=cols)

    zc = pd.read_csv(path)
    zc["date"] = pd.to_datetime(zc["date"])
    zc["days"] = pd.to_numeric(zc["days"], errors="coerce")
    zc["rate"] = pd.to_numeric(zc["rate"], errors="coerce") / 100.0

    rows = []
    for d, g in zc.groupby("date", sort=True):
        row = {"date": pd.Timestamp(d)}
        row.update(_interp_zero_curve(g["days"].to_numpy(dtype=float), g["rate"].to_numpy(dtype=float), tau_days))
        if 30 in tau_days and 90 in tau_days:
            row["zc_slope_90_30"] = row.get("zc_rate_tau_90", np.nan) - row.get("zc_rate_tau_30", np.nan)
        if 30 in tau_days and 180 in tau_days:
            row["zc_slope_180_30"] = row.get("zc_rate_tau_180", np.nan) - row.get("zc_rate_tau_30", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_surface_summary_features(
    surface_path: str,
    k_grid: List[float],
    tau_days: List[int],
    skew_a: float,
    term_short_tau: int,
    term_mid_tau: int,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    sf = pd.read_csv(surface_path, usecols=["ticker", "date", "tau_days", "k_g", "W"])
    sf["ticker"] = sf["ticker"].astype(str).str.upper().str.strip()
    sf["date"] = pd.to_datetime(sf["date"])
    sf["tau_days"] = sf["tau_days"].astype(int)
    sf["k_g"] = sf["k_g"].astype(float).round(6)

    k0 = nearest_value(k_grid, 0.0)
    kp = nearest_value(k_grid, skew_a)
    km = nearest_value(k_grid, -skew_a)
    short_tau = term_short_tau if term_short_tau in tau_days else min(tau_days, key=lambda x: abs(x - term_short_tau))
    mid_tau = term_mid_tau if term_mid_tau in tau_days else min(tau_days, key=lambda x: abs(x - term_mid_tau))

    sub = sf[sf["k_g"].isin([k0, kp, km])]
    piv = sub.pivot_table(
        index=["ticker", "date", "tau_days"],
        columns="k_g",
        values="W",
        aggfunc="first",
    )

    piv["atm_w"] = piv[k0]
    piv["skew_w"] = piv[kp] - piv[km]

    atm = piv["atm_w"].unstack("tau_days")
    skew = piv["skew_w"].unstack("tau_days")
    atm = atm.reindex(columns=tau_days)
    skew = skew.reindex(columns=tau_days)

    atm.columns = [f"atm_w_tau_{int(t)}" for t in atm.columns]
    skew.columns = [f"skew_w_a{abs(skew_a):.2f}_tau_{int(t)}" for t in skew.columns]

    out = pd.concat([atm, skew], axis=1).reset_index()
    out["term_slope_atm"] = out[f"atm_w_tau_{short_tau}"] - out[f"atm_w_tau_{mid_tau}"]

    meta = {
        "k_atm_used": k0,
        "k_plus_used": kp,
        "k_minus_used": km,
        "term_short_tau_used": int(short_tau),
        "term_mid_tau_used": int(mid_tau),
    }
    return out, meta


def align_context_to_samples(
    samples_npz_path: str,
    context_daily: pd.DataFrame,
    id_to_ticker: Dict[int, str],
    feature_names: List[str],
) -> Dict[str, np.ndarray]:
    data = np.load(samples_npz_path, allow_pickle=True)
    tid = data["ticker_id"].astype(np.int32)
    in_end_date = pd.to_datetime(data["input_end_date"])
    target_date = np.asarray(data["target_date"])

    tickers = np.array([id_to_ticker[int(i)] for i in tid], dtype=object)
    key = pd.DataFrame({"ticker": tickers, "date": in_end_date})
    merged = key.merge(context_daily, on=["ticker", "date"], how="left", sort=False)

    C_raw = merged[feature_names].to_numpy(dtype=np.float64)
    return {
        "C_raw": C_raw,
        "ticker_id": tid,
        "input_end_date": np.asarray(data["input_end_date"]),
        "target_date": target_date,
    }


def main() -> None:
    args = parse_args()
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    with open(args.scalers_json, "r", encoding="utf-8") as f:
        scal = json.load(f)
    ticker_to_id = {k: int(v) for k, v in scal["ticker_to_id"].items()}
    id_to_ticker = {v: k for k, v in ticker_to_id.items()}
    tau_days = [int(x) for x in scal["tau_days"]]
    k_grid = [round(float(x), 6) for x in scal["k_grid"]]
    n_tickers = len(ticker_to_id)

    und_feat = build_underlying_features(args.underlying)
    surf_feat, surf_meta = build_surface_summary_features(
        surface_path=args.surface,
        k_grid=k_grid,
        tau_days=tau_days,
        skew_a=args.skew_a,
        term_short_tau=args.term_short_tau,
        term_mid_tau=args.term_mid_tau,
    )
    vix_feat = build_vix_features(args.vix_csv)
    zc_feat = build_zero_curve_features(args.zero_coupon_csv, tau_days=tau_days)
    context_daily = surf_feat.merge(und_feat, on=["ticker", "date"], how="left", sort=False)
    if not vix_feat.empty:
        context_daily = context_daily.merge(vix_feat, on="date", how="left", sort=False)
    if not zc_feat.empty:
        context_daily = context_daily.merge(zc_feat, on="date", how="left", sort=False)
    context_daily = context_daily.sort_values(["ticker", "date"], kind="stable")

    feature_names = [
        "ret_1d",
        "rv_5d",
        "rv_20d",
        "log_vol",
        "ba_spread",
    ]
    if not vix_feat.empty:
        feature_names += ["vix_close", "vix_log_change_5d"]
    if not zc_feat.empty:
        feature_names += [f"zc_rate_tau_{t}" for t in tau_days]
        if 30 in tau_days and 90 in tau_days and "zc_slope_90_30" in zc_feat.columns:
            feature_names += ["zc_slope_90_30"]
        if 30 in tau_days and 180 in tau_days and "zc_slope_180_30" in zc_feat.columns:
            feature_names += ["zc_slope_180_30"]
    feature_names += [f"atm_w_tau_{t}" for t in tau_days]
    feature_names += [f"skew_w_a{abs(args.skew_a):.2f}_tau_{t}" for t in tau_days]
    feature_names += ["term_slope_atm"]

    missing_cols = [c for c in feature_names if c not in context_daily.columns]
    if missing_cols:
        raise RuntimeError(f"Missing expected context columns: {missing_cols}")

    train_aligned = align_context_to_samples(
        samples_npz_path=args.samples_train,
        context_daily=context_daily,
        id_to_ticker=id_to_ticker,
        feature_names=feature_names,
    )
    val_aligned = None
    if args.samples_val:
        val_aligned = align_context_to_samples(
            samples_npz_path=args.samples_val,
            context_daily=context_daily,
            id_to_ticker=id_to_ticker,
            feature_names=feature_names,
        )
    test_aligned = align_context_to_samples(
        samples_npz_path=args.samples_test,
        context_daily=context_daily,
        id_to_ticker=id_to_ticker,
        feature_names=feature_names,
    )

    C_train_raw = train_aligned["C_raw"]
    C_val_raw = val_aligned["C_raw"] if val_aligned is not None else None
    C_test_raw = test_aligned["C_raw"]

    train_mean = np.nanmean(C_train_raw, axis=0)
    train_std = np.nanstd(C_train_raw, axis=0)
    train_std = np.where(train_std < 1e-8, 1.0, train_std)

    # Fill missing with train means, then z-score using train-only stats.
    C_train_filled = np.where(np.isfinite(C_train_raw), C_train_raw, train_mean[None, :])
    C_val_filled = (
        np.where(np.isfinite(C_val_raw), C_val_raw, train_mean[None, :]) if C_val_raw is not None else None
    )
    C_test_filled = np.where(np.isfinite(C_test_raw), C_test_raw, train_mean[None, :])
    C_train = (C_train_filled - train_mean[None, :]) / train_std[None, :]
    C_val = (C_val_filled - train_mean[None, :]) / train_std[None, :] if C_val_filled is not None else None
    C_test = (C_test_filled - train_mean[None, :]) / train_std[None, :]

    ticker_id_train = train_aligned["ticker_id"].astype(np.int32)
    ticker_id_val = val_aligned["ticker_id"].astype(np.int32) if val_aligned is not None else None
    ticker_id_test = test_aligned["ticker_id"].astype(np.int32)

    onehot_train = np.eye(n_tickers, dtype=np.float32)[ticker_id_train]
    onehot_val = np.eye(n_tickers, dtype=np.float32)[ticker_id_val] if ticker_id_val is not None else None
    onehot_test = np.eye(n_tickers, dtype=np.float32)[ticker_id_test]

    out_train = f"{out_prefix}_train.npz"
    out_val = f"{out_prefix}_val.npz"
    out_test = f"{out_prefix}_test.npz"
    out_scaler = f"{out_prefix}_scaler.json"
    out_meta = f"{out_prefix}_meta.json"
    out_daily = f"{out_prefix}_daily.csv"

    train_payload = {
        "C": C_train.astype(np.float32),
        "C_raw": C_train_raw.astype(np.float32),
        "feature_names": np.asarray(feature_names),
        "ticker_id": ticker_id_train,
        "input_end_date": train_aligned["input_end_date"],
        "target_date": train_aligned["target_date"],
    }
    val_payload = None
    if val_aligned is not None and C_val is not None and ticker_id_val is not None:
        val_payload = {
            "C": C_val.astype(np.float32),
            "C_raw": C_val_raw.astype(np.float32),
            "feature_names": np.asarray(feature_names),
            "ticker_id": ticker_id_val,
            "input_end_date": val_aligned["input_end_date"],
            "target_date": val_aligned["target_date"],
        }
    test_payload = {
        "C": C_test.astype(np.float32),
        "C_raw": C_test_raw.astype(np.float32),
        "feature_names": np.asarray(feature_names),
        "ticker_id": ticker_id_test,
        "input_end_date": test_aligned["input_end_date"],
        "target_date": test_aligned["target_date"],
    }
    if args.ticker_encoding in ("onehot", "both"):
        train_payload["ticker_onehot"] = onehot_train
        if val_payload is not None and onehot_val is not None:
            val_payload["ticker_onehot"] = onehot_val
        test_payload["ticker_onehot"] = onehot_test
    if args.ticker_encoding in ("id", "both"):
        train_payload["ticker_id"] = ticker_id_train
        if val_payload is not None and ticker_id_val is not None:
            val_payload["ticker_id"] = ticker_id_val
        test_payload["ticker_id"] = ticker_id_test

    np.savez_compressed(out_train, **train_payload)
    if val_payload is not None:
        np.savez_compressed(out_val, **val_payload)
    np.savez_compressed(out_test, **test_payload)

    scaler_payload = {
        "feature_names": feature_names,
        "mean_train": train_mean.tolist(),
        "std_train": train_std.tolist(),
        "fill_missing_with_train_mean": True,
        "ticker_to_id": ticker_to_id,
    }
    with open(out_scaler, "w", encoding="utf-8") as f:
        json.dump(scaler_payload, f, indent=2)

    missing_train = np.isnan(C_train_raw).sum(axis=0)
    missing_test = np.isnan(C_test_raw).sum(axis=0)
    meta = {
        "inputs": {
            "surface": args.surface,
            "underlying": args.underlying,
            "vix_csv": args.vix_csv if Path(args.vix_csv).exists() else None,
            "zero_coupon_csv": args.zero_coupon_csv if Path(args.zero_coupon_csv).exists() else None,
            "samples_train": args.samples_train,
            "samples_val": args.samples_val if args.samples_val else None,
            "samples_test": args.samples_test,
            "scalers_json": args.scalers_json,
        },
        "outputs": {
            "train_npz": out_train,
            "val_npz": out_val if val_payload is not None else None,
            "test_npz": out_test,
            "scaler_json": out_scaler,
            "meta_json": out_meta,
            "daily_context_csv": out_daily,
        },
        "surface_summary_meta": surf_meta,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "n_train_samples": int(C_train.shape[0]),
        "n_test_samples": int(C_test.shape[0]),
        "missing_count_train_by_feature": {f: int(missing_train[i]) for i, f in enumerate(feature_names)},
        "missing_count_test_by_feature": {f: int(missing_test[i]) for i, f in enumerate(feature_names)},
        "ticker_encoding": args.ticker_encoding,
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    context_daily.to_csv(out_daily, index=False)

    print("Finished context feature build.")
    print(f"Train context NPZ: {out_train}")
    print(f"Test context NPZ:  {out_test}")
    print(f"Scaler JSON:       {out_scaler}")
    print(f"Meta JSON:         {out_meta}")
    print(f"Daily context CSV: {out_daily}")
    print(f"Features: {len(feature_names)}")


if __name__ == "__main__":
    main()
