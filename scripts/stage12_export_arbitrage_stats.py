#!/usr/bin/env python3
"""Export calendar/positivity arbitrage stats for a single checkpoint on test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surface_model import GridDeltaConvNet
from pipeline_paths import (
    CONTEXT_L5_TEST_INPUT_DEFAULT,
    SUPERVISED_L5_SCALERS_INPUT_DEFAULT,
    SUPERVISED_L5_TEST_INPUT_DEFAULT,
)
from stage08_train_surface_model import choose_device, decode_surface_from_scaled, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export arbitrage stats for single model checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--surface-test", default=SUPERVISED_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--context-test", default=CONTEXT_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--surface-scalers", default=SUPERVISED_L5_SCALERS_INPUT_DEFAULT)
    p.add_argument("--out-json", required=True)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()
def _calendar_stats(w: np.ndarray) -> tuple[int, int]:
    diff = w[:, :, 1:] - w[:, :, :-1]
    vio = diff < -1e-12
    return int(vio.sum()), int(vio.size)


def _positivity_stats(w: np.ndarray) -> tuple[int, int]:
    neg = w <= 0
    return int(neg.sum()), int(neg.size)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    import math

    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _normalized_call_prices(w: np.ndarray, k_grid: np.ndarray, eps: float) -> np.ndarray:
    w_pos = np.maximum(w, eps)
    sqrt_w = np.sqrt(w_pos)
    k = k_grid[None, :, None]
    d1 = (-k + 0.5 * w_pos) / sqrt_w
    d2 = d1 - sqrt_w
    return _norm_cdf(d1) - np.exp(k) * _norm_cdf(d2)


def _butterfly_stats_from_calls(c: np.ndarray, k_grid: np.ndarray, eps: float) -> tuple[int, int]:
    if c.shape[1] < 3:
        return 0, 0
    x = np.exp(k_grid)
    d1 = x[1:-1] - x[:-2]
    d2 = x[2:] - x[1:-1]
    slope_left = (c[:, 1:-1, :] - c[:, :-2, :]) / np.maximum(d1[None, :, None], eps)
    slope_right = (c[:, 2:, :] - c[:, 1:-1, :]) / np.maximum(d2[None, :, None], eps)
    vio = slope_right < (slope_left - 1e-10)
    return int(vio.sum()), int(vio.size)


def _butterfly_stats(w: np.ndarray, k_grid: np.ndarray, eps: float) -> tuple[int, int]:
    if w.shape[1] < 3:
        return 0, 0
    return _butterfly_stats_from_calls(_normalized_call_prices(w, k_grid, eps=eps), k_grid=k_grid, eps=eps)


def main() -> None:
    args = parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required: {exc}")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck.get("config", {})
    set_seed(int(cfg.get("seed", 42)), torch)
    device = choose_device(torch, args.device)

    te = np.load(args.surface_test, allow_pickle=True)
    ce = np.load(args.context_test, allow_pickle=True)
    X = te["X"].astype(np.float32)
    X_aux = te["X_aux"].astype(np.float32) if "X_aux" in te.files else np.zeros((len(X), 0, X.shape[2], X.shape[3]), dtype=np.float32)
    tid = te["ticker_id"].astype(np.int64)
    C = ce["C"].astype(np.float32)
    if not np.array_equal(te["ticker_id"], ce["ticker_id"]):
        raise ValueError("ticker_id mismatch between surface-test and context-test")

    scal = json.load(open(args.surface_scalers, "r", encoding="utf-8"))
    ticker_to_id = {k: int(v) for k, v in scal["ticker_to_id"].items()}
    id_to_ticker = {v: k for k, v in ticker_to_id.items()}
    k_grid = np.asarray(scal["k_grid"], dtype=np.float64)
    n_ticker = int(max(tid) + 1)
    M = len(scal["tau_days"])
    mean = np.zeros((n_ticker, M), dtype=np.float32)
    std = np.ones((n_ticker, M), dtype=np.float32)
    for i in range(n_ticker):
        tk = id_to_ticker[i]
        mean[i] = np.asarray(scal["scalers"][tk]["mean"], dtype=np.float32)
        std[i] = np.asarray(scal["scalers"][tk]["std"], dtype=np.float32)

    model = GridDeltaConvNet(
        lookback=X.shape[1],
        context_dim=C.shape[1],
        n_tickers=n_ticker,
        k_size=X.shape[2],
        m_size=X.shape[3],
        k_coords=scal["k_grid"],
        tau_coords=[d / 365.0 for d in scal["tau_days"]],
        aux_channels=X_aux.shape[1],
        emb_dim=int(cfg.get("emb_dim", 6)),
        hidden_channels=int(cfg.get("hidden_channels", 64)),
        n_blocks=int(cfg.get("n_blocks", 6)),
        context_map_channels=int(cfg.get("context_map_channels", 2)),
        context_hidden=int(cfg.get("context_hidden", 64)),
        dropout=float(cfg.get("dropout", 0.05)),
        use_film=True,
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    with torch.no_grad():
        _, y_scaled = model(
            torch.from_numpy(X).to(device),
            torch.from_numpy(C).to(device),
            torch.from_numpy(tid).to(device),
            aux_maps=torch.from_numpy(X_aux).to(device),
    )
    y_w = (
        decode_surface_from_scaled(
            torch,
            y_scaled,
            torch.from_numpy(tid).to(device),
            torch.from_numpy(mean).to(device),
            torch.from_numpy(std).to(device),
            scal,
            eps=args.epsilon,
        )
        .cpu()
        .numpy()
    )

    raw_cal, raw_pairs = _calendar_stats(y_w)
    raw_neg, raw_pts = _positivity_stats(y_w)
    raw_bfly, raw_bfly_triplets = _butterfly_stats(y_w, k_grid=k_grid, eps=args.epsilon)

    per_ticker: dict[str, dict[str, float | int]] = {}
    for i in range(n_ticker):
        tk = id_to_ticker[i]
        m = tid == i
        if not m.any():
            continue
        w_i = y_w[m]
        c_raw, n_pairs = _calendar_stats(w_i)
        g_raw, n_pts = _positivity_stats(w_i)
        b_raw, n_triplets = _butterfly_stats(w_i, k_grid=k_grid, eps=args.epsilon)
        per_ticker[tk] = {
            "n_surfaces": int(m.sum()),
            "raw_calendar_violations": int(c_raw),
            "raw_calendar_pairs": int(n_pairs),
            "raw_calendar_violation_frac": float(c_raw / max(n_pairs, 1)),
            "raw_nonpositive_points": int(g_raw),
            "raw_total_points": int(n_pts),
            "raw_nonpositive_frac": float(g_raw / max(n_pts, 1)),
            "raw_butterfly_violations": int(b_raw),
            "raw_butterfly_triplets": int(n_triplets),
            "raw_butterfly_violation_frac": float(b_raw / max(n_triplets, 1)),
        }

    out = {
        "checkpoint": args.checkpoint,
        "epsilon": args.epsilon,
        "overall": {
            "raw_calendar_violations": int(raw_cal),
            "raw_calendar_pairs": int(raw_pairs),
            "raw_calendar_violation_frac": float(raw_cal / max(raw_pairs, 1)),
            "raw_nonpositive_points": int(raw_neg),
            "raw_total_points": int(raw_pts),
            "raw_nonpositive_frac": float(raw_neg / max(raw_pts, 1)),
            "raw_butterfly_violations": int(raw_bfly),
            "raw_butterfly_triplets": int(raw_bfly_triplets),
            "raw_butterfly_violation_frac": float(raw_bfly / max(raw_bfly_triplets, 1)),
        },
        "per_ticker": per_ticker,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
