#!/usr/bin/env python3
"""Export predicted vs actual next-day IV surface snapshots for one checkpoint."""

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
    SUPERVISED_L5_TRAIN_INPUT_DEFAULT,
)
from stage08_train_surface_model import build_scaler_tensors, choose_device, decode_surface_from_scaled, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export 3D IV surface snapshots for a single checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--surface-train", default=SUPERVISED_L5_TRAIN_INPUT_DEFAULT)
    p.add_argument("--surface-test", default=SUPERVISED_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--context-test", default=CONTEXT_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--surface-scalers", default=SUPERVISED_L5_SCALERS_INPUT_DEFAULT)
    p.add_argument("--out-json", required=True)
    p.add_argument("--all-dates", action="store_true", help="Export all test dates per ticker.")
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument(
        "--support-threshold",
        type=float,
        default=0.05,
        help="Hide grid cells with input-day support_score below this threshold in downstream UI plots.",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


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
    Y = te["y"].astype(np.float32)
    X_aux = (
        te["X_aux"].astype(np.float32)
        if "X_aux" in te.files
        else np.zeros((len(X), 0, X.shape[2], X.shape[3]), dtype=np.float32)
    )
    tid = te["ticker_id"].astype(np.int64)
    target_date = te["target_date"].astype("U10")
    input_end_date = te["input_end_date"].astype("U10")
    C = ce["C"].astype(np.float32)
    if not np.array_equal(te["ticker_id"], ce["ticker_id"]):
        raise ValueError("ticker_id mismatch between surface-test and context-test")
    if not np.array_equal(te["target_date"], ce["target_date"]):
        raise ValueError("target_date mismatch between surface-test and context-test")

    scal = json.load(open(args.surface_scalers, "r", encoding="utf-8"))
    ticker_to_id = {k: int(v) for k, v in scal["ticker_to_id"].items()}
    id_to_ticker = {v: k for k, v in ticker_to_id.items()}
    tau_days = np.asarray(scal["tau_days"], dtype=np.float64)
    tau_years = tau_days / 365.0
    k_grid = np.asarray(scal["k_grid"], dtype=np.float64)
    m_grid = np.exp(k_grid)

    n_ticker = int(max(tid.max(), max(id_to_ticker.keys())) + 1)
    mean_np, std_np, _ = build_scaler_tensors(scal, n_tickers=n_ticker)
    mean_t = torch.from_numpy(mean_np).to(device)
    std_t = torch.from_numpy(std_np).to(device)
    tid_t = torch.from_numpy(tid).to(device)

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
        _, y_pred_scaled = model(
            torch.from_numpy(X).to(device),
            torch.from_numpy(C).to(device),
            torch.from_numpy(tid).to(device),
            aux_maps=torch.from_numpy(X_aux).to(device),
        )

    y_pred_w = decode_surface_from_scaled(torch, y_pred_scaled, tid_t, mean_t, std_t, scal, eps=args.epsilon).cpu().numpy()
    y_true_w = decode_surface_from_scaled(torch, torch.from_numpy(Y).to(device), tid_t, mean_t, std_t, scal, eps=args.epsilon).cpu().numpy()

    def w_to_iv(w: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(w, args.epsilon) / np.maximum(tau_years[None, None, :], args.epsilon))

    y_pred_iv = w_to_iv(y_pred_w)
    y_true_iv = w_to_iv(y_true_w)

    out = {
        "checkpoint": args.checkpoint,
        "k_grid_log_moneyness": k_grid.tolist(),
        "moneyness_grid_k_over_f": m_grid.tolist(),
        "tau_days": tau_days.astype(int).tolist(),
        "tau_years": tau_years.tolist(),
        "support_threshold": float(args.support_threshold),
        "all_dates": bool(args.all_dates),
        "snapshots": {},
    }

    for i in range(n_ticker):
        tk = id_to_ticker.get(i)
        if tk is None:
            continue
        idx = np.where(tid == i)[0]
        if len(idx) == 0:
            continue
        if args.all_dates:
            order = idx[np.argsort(target_date[idx])]
            rows = []
            for pos in order:
                rows.append(
                    {
                        "input_end_date": str(input_end_date[pos]),
                        "target_date": str(target_date[pos]),
                        "support_score_surface": X_aux[pos, 0].astype(float).tolist() if X_aux.shape[1] else [],
                        "pred_iv_surface": y_pred_iv[pos].astype(float).tolist(),
                        "actual_iv_surface": y_true_iv[pos].astype(float).tolist(),
                    }
                )
            out["snapshots"][tk] = rows
        else:
            latest_pos = idx[np.argmax(target_date[idx])]
            out["snapshots"][tk] = {
                "input_end_date": str(input_end_date[latest_pos]),
                "target_date": str(target_date[latest_pos]),
                "support_score_surface": X_aux[latest_pos, 0].astype(float).tolist() if X_aux.shape[1] else [],
                "pred_iv_surface": y_pred_iv[latest_pos].astype(float).tolist(),
                "actual_iv_surface": y_true_iv[latest_pos].astype(float).tolist(),
            }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
