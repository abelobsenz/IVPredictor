#!/usr/bin/env python3
"""Build supervised next-day surface forecasting datasets.

Step 5:
1) Per ticker, split dates by time:
   - first ~train_years calendar years -> train
   - last ~test_years calendar years  -> test
   - middle period (if any) is kept as gap/holdout
2) Build rolling sequences:
   X_t = [W_{t-L+1}, ..., W_t], Y_t = W_{t+1}
3) Fit scalers using train-only dates, then scale X/Y.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline_paths import (
    DAILY_SURFACE_INPUT_DEFAULT,
    SUPERVISED_L5_PREFIX_CANONICAL,
    SURFACE_GRID_INPUT_DEFAULT,
)

SURFACE_DEFAULT = DAILY_SURFACE_INPUT_DEFAULT
GRID_DEFAULT = SURFACE_GRID_INPUT_DEFAULT
OUT_PREFIX_DEFAULT = SUPERVISED_L5_PREFIX_CANONICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build supervised train/test examples for next-day W surfaces.")
    p.add_argument("--surface", default=SURFACE_DEFAULT, help="Input dense no-arb surface CSV")
    p.add_argument("--grid", default=GRID_DEFAULT, help="Grid JSON (tau_days, k_grid)")
    p.add_argument("--out-prefix", default=OUT_PREFIX_DEFAULT, help="Output file prefix")
    p.add_argument("--lookback", type=int, default=5, help="History length L")
    p.add_argument("--train-years", type=int, default=3, help="Train window from start date (calendar years)")
    p.add_argument("--test-years", type=int, default=1, help="Test window at end date (calendar years)")
    p.add_argument("--start-date", default="", help="Optional global minimum date YYYY-MM-DD for all tickers")
    p.add_argument("--train-end-date", default="", help="Explicit global train end date YYYY-MM-DD")
    p.add_argument("--val-start-date", default="", help="Explicit global validation start date YYYY-MM-DD")
    p.add_argument("--test-start-date", default="", help="Explicit global test start date YYYY-MM-DD")
    p.add_argument(
        "--emit-gap-as-val",
        action="store_true",
        help="Write the middle holdout window as an explicit validation split",
    )
    p.add_argument(
        "--scaler-mode",
        choices=["per_maturity", "per_grid"],
        default="per_maturity",
        help="Scaling shape",
    )
    p.add_argument(
        "--scaler-scope",
        choices=["per_ticker", "global"],
        default="per_ticker",
        help="Scaler sharing across tickers",
    )
    p.add_argument(
        "--allow-cross-split-history",
        action="store_true",
        default=True,
        help="Allow test sequences to use history from earlier periods (default true).",
    )
    p.add_argument(
        "--no-allow-cross-split-history",
        action="store_true",
        help="Require all history dates to be in same split as target.",
    )
    p.add_argument(
        "--target-transform",
        choices=["none", "log_w"],
        default="log_w",
        help="Transform to apply to W before scaling.",
    )
    p.add_argument("--transform-floor", type=float, default=1e-8, help="Positive floor used by target transforms.")
    return p.parse_args()


def compute_stats(vals: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """vals shape: [N, K, M]."""
    if vals.size == 0:
        raise ValueError("No train values available to fit scaler.")
    if mode == "per_maturity":
        mean = vals.mean(axis=(0, 1))  # [M]
        std = vals.std(axis=(0, 1))
    elif mode == "per_grid":
        mean = vals.mean(axis=0)  # [K, M]
        std = vals.std(axis=0)
    else:
        raise ValueError(f"Unknown scaler mode: {mode}")
    std = np.maximum(std, 1e-8)
    return mean, std


def apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray, mode: str) -> np.ndarray:
    if mode == "per_maturity":
        # x shape [..., K, M], mean/std [M]
        return (x - mean[None, None, :]) / std[None, None, :]
    if mode == "per_grid":
        # x shape [..., K, M], mean/std [K, M]
        return (x - mean[None, :, :]) / std[None, :, :]
    raise ValueError(f"Unknown scaler mode: {mode}")


def transform_surface(x: np.ndarray, transform: str, floor: float) -> np.ndarray:
    if transform == "none":
        return x
    if transform == "log_w":
        return np.log(np.maximum(x, floor))
    raise ValueError(f"Unknown target transform: {transform}")


def main() -> None:
    args = parse_args()
    allow_cross_split_history = args.allow_cross_split_history and not args.no_allow_cross_split_history
    explicit_date_split = bool(args.train_end_date or args.val_start_date or args.test_start_date)
    start_date_global = pd.Timestamp(args.start_date) if args.start_date else None
    if explicit_date_split:
        if not args.train_end_date or not args.val_start_date or not args.test_start_date:
            raise ValueError(
                "Explicit date split requires --train-end-date, --val-start-date, and --test-start-date."
            )
        train_end_global = pd.Timestamp(args.train_end_date)
        val_start_global = pd.Timestamp(args.val_start_date)
        test_start_global = pd.Timestamp(args.test_start_date)
        if not (train_end_global < val_start_global < test_start_global):
            raise ValueError("Expected train_end_date < val_start_date < test_start_date.")
        if not args.emit_gap_as_val:
            raise ValueError("Explicit date split requires --emit-gap-as-val so validation is retained explicitly.")

    with open(args.grid, "r", encoding="utf-8") as f:
        grid = json.load(f)
    tau_days = [int(x) for x in grid["tau_days"]]
    k_grid = [round(float(x), 6) for x in grid["k_grid"]]
    M = len(tau_days)
    K = len(k_grid)
    L = int(args.lookback)
    if L < 1:
        raise ValueError("--lookback must be >= 1")

    header_cols = pd.read_csv(args.surface, nrows=0).columns.tolist()
    extra_cols = [c for c in ["support_score", "edge_distance"] if c in header_cols]
    df = pd.read_csv(args.surface, usecols=["ticker", "date", "tau_days", "k_g", "W"] + extra_cols)
    df["date"] = pd.to_datetime(df["date"])
    df["tau_days"] = df["tau_days"].astype(int)
    df["k_g"] = df["k_g"].astype(float).round(6)

    # Build daily tensors per ticker/date
    piv = df.pivot_table(
        index=["ticker", "date", "k_g"],
        columns="tau_days",
        values="W",
        aggfunc="first",
    ).reindex(columns=tau_days)
    support_piv = None
    edge_piv = None
    if "support_score" in extra_cols:
        support_piv = df.pivot_table(
            index=["ticker", "date", "k_g"],
            columns="tau_days",
            values="support_score",
            aggfunc="first",
        ).reindex(columns=tau_days)
    if "edge_distance" in extra_cols:
        edge_piv = df.pivot_table(
            index=["ticker", "date", "k_g"],
            columns="tau_days",
            values="edge_distance",
            aggfunc="first",
        ).reindex(columns=tau_days)

    ticker_data: Dict[str, Dict[str, object]] = {}
    for ticker in sorted(df["ticker"].unique()):
        t_slice = piv.loc[ticker]  # index: (date, k_g)
        support_slice = support_piv.loc[ticker] if support_piv is not None else None
        edge_slice = edge_piv.loc[ticker] if edge_piv is not None else None
        date_list: List[pd.Timestamp] = []
        surf_list: List[np.ndarray] = []
        aux_list: List[np.ndarray] = []

        for d, g in t_slice.groupby(level=0, sort=True):
            g2 = g.droplevel(0).reindex(k_grid)
            arr = g2.to_numpy(dtype=float)  # [K, M]
            if arr.shape != (K, M) or np.isnan(arr).any():
                # Surface should be dense by Step 4; skip malformed days.
                continue

            if support_slice is not None:
                s2 = support_slice.loc[d].reindex(k_grid).to_numpy(dtype=float)
            else:
                s2 = np.ones((K, M), dtype=float)
            if edge_slice is not None:
                e2 = edge_slice.loc[d].reindex(k_grid).to_numpy(dtype=float)
            else:
                e2 = np.zeros((K, M), dtype=float)
            if s2.shape != (K, M) or e2.shape != (K, M):
                continue
            s2 = np.where(np.isfinite(s2), np.clip(s2, 0.0, 1.0), 0.0)
            e2 = np.where(np.isfinite(e2), np.maximum(e2, 0.0), 1.0)
            edge_proximity = np.exp(-e2 / 0.08)
            aux = np.stack([s2, edge_proximity], axis=0)

            date_list.append(pd.Timestamp(d))
            surf_list.append(arr)
            aux_list.append(aux)

        if not date_list:
            continue

        dates = np.array(date_list, dtype="datetime64[ns]")
        surfaces = np.stack(surf_list, axis=0)  # [T, K, M]
        aux_maps = np.stack(aux_list, axis=0).astype(np.float32)  # [T, A, K, M]
        ticker_data[ticker] = {"dates": dates, "surfaces": surfaces, "aux_maps": aux_maps}

    if not ticker_data:
        raise RuntimeError("No ticker/day surfaces available after tensor assembly.")

    # Time splits
    split_meta: Dict[str, Dict[str, object]] = {}
    for t, obj in ticker_data.items():
        dates = pd.to_datetime(obj["dates"])
        if start_date_global is not None:
            keep_dates = dates >= start_date_global
            if not keep_dates.any():
                continue
            keep_idx = np.asarray(keep_dates, dtype=bool)
            obj["dates"] = obj["dates"][keep_idx]
            obj["surfaces"] = obj["surfaces"][keep_idx]
            obj["aux_maps"] = obj["aux_maps"][keep_idx]
            dates = pd.to_datetime(obj["dates"])
        dmin = dates.min()
        dmax = dates.max()
        if explicit_date_split:
            train_end = train_end_global
            val_start = val_start_global
            test_start = test_start_global
        else:
            train_end = dmin + pd.DateOffset(years=args.train_years)
            test_start = (dmax - pd.DateOffset(years=args.test_years)) + pd.Timedelta(days=1)
            val_start = train_end + pd.Timedelta(days=1)
        split_meta[t] = {
            "min_date": str(dmin.date()),
            "max_date": str(dmax.date()),
            "train_end": str(train_end.date()),
            "val_start": str(val_start.date()),
            "test_start": str(test_start.date()),
            "n_dates_total": int(len(dates)),
            "n_dates_train": int((dates <= train_end).sum()),
            "n_dates_val": int(((dates >= val_start) & (dates < test_start)).sum()),
            "n_dates_test": int((dates >= test_start).sum()),
            "n_dates_gap": int(((dates > train_end) & (dates < val_start)).sum()),
        }

    # Build scaler(s) on train-only dates
    scaler_map: Dict[str, Dict[str, np.ndarray]] = {}
    if args.scaler_scope == "global":
        train_blocks = []
        for t, obj in ticker_data.items():
            dates = pd.to_datetime(obj["dates"])
            train_end = pd.Timestamp(split_meta[t]["train_end"])
            mask = dates <= train_end
            if mask.any():
                train_blocks.append(
                    transform_surface(obj["surfaces"][mask], transform=args.target_transform, floor=args.transform_floor)
                )
        if not train_blocks:
            raise RuntimeError("No train dates available to fit global scaler.")
        vals = np.concatenate(train_blocks, axis=0)
        mean, std = compute_stats(vals, mode=args.scaler_mode)
        scaler_map["__global__"] = {"mean": mean, "std": std}
    else:
        for t, obj in ticker_data.items():
            dates = pd.to_datetime(obj["dates"])
            train_end = pd.Timestamp(split_meta[t]["train_end"])
            mask = dates <= train_end
            vals = transform_surface(obj["surfaces"][mask], transform=args.target_transform, floor=args.transform_floor)
            if vals.size == 0:
                continue
            mean, std = compute_stats(vals, mode=args.scaler_mode)
            scaler_map[t] = {"mean": mean, "std": std}

    ticker_list = sorted(ticker_data.keys())
    ticker_to_id = {t: i for i, t in enumerate(ticker_list)}

    X_train: List[np.ndarray] = []
    y_train: List[np.ndarray] = []
    aux_train: List[np.ndarray] = []
    tid_train: List[int] = []
    in_date_train: List[str] = []
    y_date_train: List[str] = []

    X_test: List[np.ndarray] = []
    y_test: List[np.ndarray] = []
    aux_test: List[np.ndarray] = []
    tid_test: List[int] = []
    in_date_test: List[str] = []
    y_date_test: List[str] = []

    X_val: List[np.ndarray] = []
    y_val: List[np.ndarray] = []
    aux_val: List[np.ndarray] = []
    tid_val: List[int] = []
    in_date_val: List[str] = []
    y_date_val: List[str] = []

    skipped_for_history = 0
    seq_meta: Dict[str, Dict[str, int]] = {}

    # Sequence generation
    for t in ticker_list:
        obj = ticker_data[t]
        dates = pd.to_datetime(obj["dates"])
        surfaces = obj["surfaces"]  # [T, K, M]
        aux_maps = obj["aux_maps"]  # [T, A, K, M]
        T = surfaces.shape[0]
        if T < L + 1:
            seq_meta[t] = {"train": 0, "test": 0, "gap": 0}
            continue

        train_end = pd.Timestamp(split_meta[t]["train_end"])
        val_start = pd.Timestamp(split_meta[t]["val_start"])
        test_start = pd.Timestamp(split_meta[t]["test_start"])

        scaler_key = "__global__" if args.scaler_scope == "global" else t
        if scaler_key not in scaler_map:
            seq_meta[t] = {"train": 0, "test": 0, "gap": 0}
            continue
        mean = scaler_map[scaler_key]["mean"]
        std = scaler_map[scaler_key]["std"]

        c_train = c_test = c_val = c_gap = 0
        for i in range(L - 1, T - 1):
            x = surfaces[i - L + 1 : i + 1]  # [L, K, M]
            y = surfaces[i + 1]  # [K, M]
            aux = aux_maps[i]  # [A, K, M]
            x_dates = dates[i - L + 1 : i + 1]
            in_end = dates[i]
            y_date = dates[i + 1]

            if y_date <= train_end:
                split = "train"
            elif y_date >= test_start:
                split = "test"
            elif y_date >= val_start:
                split = "val"
            else:
                split = "gap"

            if not allow_cross_split_history:
                if split == "train":
                    ok_hist = (x_dates <= train_end).all()
                elif split == "test":
                    ok_hist = (x_dates >= test_start).all()
                elif split == "val":
                    ok_hist = ((x_dates >= val_start) & (x_dates < test_start)).all()
                else:
                    ok_hist = False
                if not ok_hist:
                    skipped_for_history += 1
                    continue

            x_t = transform_surface(x, transform=args.target_transform, floor=args.transform_floor)
            y_t = transform_surface(y[None, :, :], transform=args.target_transform, floor=args.transform_floor)[0]
            x_s = apply_scaler(x_t, mean=mean, std=std, mode=args.scaler_mode)
            y_s = apply_scaler(y_t[None, :, :], mean=mean, std=std, mode=args.scaler_mode)[0]

            if split == "train":
                X_train.append(x_s.astype(np.float32))
                y_train.append(y_s.astype(np.float32))
                aux_train.append(aux.astype(np.float32))
                tid_train.append(ticker_to_id[t])
                in_date_train.append(str(pd.Timestamp(in_end).date()))
                y_date_train.append(str(pd.Timestamp(y_date).date()))
                c_train += 1
            elif split == "test":
                X_test.append(x_s.astype(np.float32))
                y_test.append(y_s.astype(np.float32))
                aux_test.append(aux.astype(np.float32))
                tid_test.append(ticker_to_id[t])
                in_date_test.append(str(pd.Timestamp(in_end).date()))
                y_date_test.append(str(pd.Timestamp(y_date).date()))
                c_test += 1
            elif split == "val":
                if args.emit_gap_as_val:
                    X_val.append(x_s.astype(np.float32))
                    y_val.append(y_s.astype(np.float32))
                    aux_val.append(aux.astype(np.float32))
                    tid_val.append(ticker_to_id[t])
                    in_date_val.append(str(pd.Timestamp(in_end).date()))
                    y_date_val.append(str(pd.Timestamp(y_date).date()))
                    c_val += 1
                else:
                    c_gap += 1
            else:
                if args.emit_gap_as_val:
                    X_val.append(x_s.astype(np.float32))
                    y_val.append(y_s.astype(np.float32))
                    aux_val.append(aux.astype(np.float32))
                    tid_val.append(ticker_to_id[t])
                    in_date_val.append(str(pd.Timestamp(in_end).date()))
                    y_date_val.append(str(pd.Timestamp(y_date).date()))
                    c_val += 1
                else:
                    c_gap += 1

        seq_meta[t] = {"train": c_train, "val": c_val, "test": c_test, "gap_unused": c_gap}

    def stack_or_empty(lst: List[np.ndarray], shape_tail: Tuple[int, ...]) -> np.ndarray:
        if not lst:
            return np.empty((0,) + shape_tail, dtype=np.float32)
        return np.stack(lst, axis=0).astype(np.float32)

    Xtr = stack_or_empty(X_train, (L, K, M))
    Ytr = stack_or_empty(y_train, (K, M))
    Xva = stack_or_empty(X_val, (L, K, M))
    Yva = stack_or_empty(y_val, (K, M))
    Xte = stack_or_empty(X_test, (L, K, M))
    Yte = stack_or_empty(y_test, (K, M))
    Auxtr = stack_or_empty(aux_train, (2, K, M))
    Auxva = stack_or_empty(aux_val, (2, K, M))
    Auxte = stack_or_empty(aux_test, (2, K, M))

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    train_npz = f"{out_prefix}_train.npz"
    val_npz = f"{out_prefix}_val.npz"
    test_npz = f"{out_prefix}_test.npz"
    scaler_json = f"{out_prefix}_scalers.json"
    meta_json = f"{out_prefix}_meta.json"

    np.savez_compressed(
        train_npz,
        X=Xtr,
        y=Ytr,
        X_aux=Auxtr,
        ticker_id=np.asarray(tid_train, dtype=np.int32),
        input_end_date=np.asarray(in_date_train),
        target_date=np.asarray(y_date_train),
    )
    if args.emit_gap_as_val:
        np.savez_compressed(
            val_npz,
            X=Xva,
            y=Yva,
            X_aux=Auxva,
            ticker_id=np.asarray(tid_val, dtype=np.int32),
            input_end_date=np.asarray(in_date_val),
            target_date=np.asarray(y_date_val),
        )
    np.savez_compressed(
        test_npz,
        X=Xte,
        y=Yte,
        X_aux=Auxte,
        ticker_id=np.asarray(tid_test, dtype=np.int32),
        input_end_date=np.asarray(in_date_test),
        target_date=np.asarray(y_date_test),
    )

    def arr_to_list(a: np.ndarray) -> List[float] | List[List[float]]:
        return a.tolist()

    scaler_payload = {
        "scaler_mode": args.scaler_mode,
        "scaler_scope": args.scaler_scope,
        "tickers": ticker_list,
        "ticker_to_id": ticker_to_id,
        "tau_days": tau_days,
        "k_grid": k_grid,
        "target_transform": args.target_transform,
        "transform_floor": args.transform_floor,
        "aux_feature_names": ["support_score", "edge_proximity"],
        "scalers": {},
    }
    for key, obj in scaler_map.items():
        scaler_payload["scalers"][key] = {
            "mean": arr_to_list(obj["mean"]),
            "std": arr_to_list(obj["std"]),
        }
    with open(scaler_json, "w", encoding="utf-8") as f:
        json.dump(scaler_payload, f, indent=2)

    meta_payload = {
        "surface_input": str(args.surface),
        "grid_input": str(args.grid),
        "lookback_L": L,
        "shape": {"K": K, "M": M},
        "aux_shape": {"A": int(Auxtr.shape[1]) if Auxtr.ndim == 4 else 0},
        "split_mode": "explicit_dates" if explicit_date_split else "rolling_years",
        "train_years": args.train_years,
        "test_years": args.test_years,
        "start_date": args.start_date or None,
        "train_end_date": args.train_end_date or None,
        "val_start_date": args.val_start_date or None,
        "test_start_date": args.test_start_date or None,
        "emit_gap_as_val": bool(args.emit_gap_as_val),
        "allow_cross_split_history": allow_cross_split_history,
        "split_per_ticker": split_meta,
        "sequence_counts_per_ticker": seq_meta,
        "samples_total": {
            "train": int(Xtr.shape[0]),
            "val": int(Xva.shape[0]),
            "test": int(Xte.shape[0]),
            "gap_unused": int(sum(v["gap_unused"] for v in seq_meta.values())),
            "skipped_for_history": int(skipped_for_history),
        },
        "outputs": {
            "train_npz": train_npz,
            "val_npz": val_npz if args.emit_gap_as_val else None,
            "test_npz": test_npz,
            "scaler_json": scaler_json,
            "meta_json": meta_json,
        },
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    print("Finished supervised dataset build.")
    print(f"Train NPZ:  {train_npz}")
    if args.emit_gap_as_val:
        print(f"Val NPZ:    {val_npz}")
    print(f"Test NPZ:   {test_npz}")
    print(f"Scalers:    {scaler_json}")
    print(f"Meta:       {meta_json}")
    print(f"Train samples: {Xtr.shape[0]:,}")
    if args.emit_gap_as_val:
        print(f"Val samples:   {Xva.shape[0]:,}")
    print(f"Test samples:  {Xte.shape[0]:,}")
    print(f"Gap unused:    {sum(v['gap_unused'] for v in seq_meta.values()):,}")


if __name__ == "__main__":
    main()
