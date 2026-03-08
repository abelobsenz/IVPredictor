#!/usr/bin/env python3
"""Evaluate a quote-space v2 checkpoint against persistence on test quotes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from model_grid2grid import GridDeltaConvNet
from train_quote_space_only_v2 import (
    build_scaler_tensors,
    choose_device,
    decode_surface_from_scaled,
    interpolate_grid_to_quotes_torch,
    load_and_validate,
    prepare_quote_aligned_splits,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate quote-space-only v2 checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--surface-train", default="supervised_L5_train.npz")
    p.add_argument("--surface-test", default="supervised_L5_test.npz")
    p.add_argument("--context-train", default="supervised_L5_context_train.npz")
    p.add_argument("--context-test", default="supervised_L5_context_test.npz")
    p.add_argument("--surface-scalers", default="supervised_L5_scalers.json")
    p.add_argument("--quotes-csv", default="model_core_fields_iv_recomputed.csv")
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-quotes-per-sample", type=int, default=96)
    p.add_argument("--min-quotes-per-sample", type=int, default=8)
    p.add_argument("--quote-chunksize", type=int, default=700_000)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required: {exc}")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck.get("config", {})

    seed = int(cfg.get("seed", 42))
    set_seed(seed, torch)
    device = choose_device(torch, args.device)

    train_all = load_and_validate(args.surface_train, args.context_train, "train")
    test_all = load_and_validate(args.surface_test, args.context_test, "test")

    scaler_payload = json.load(open(args.surface_scalers, "r", encoding="utf-8"))
    n_tickers = int(max(train_all["ticker_id"].max(), test_all["ticker_id"].max()) + 1)
    mean_np, std_np, id_to_ticker = build_scaler_tensors(scaler_payload, n_tickers=n_tickers)

    split_ns = argparse.Namespace(
        val_frac=float(cfg.get("val_frac", args.val_frac)),
        max_quotes_per_sample=int(cfg.get("max_quotes_per_sample", args.max_quotes_per_sample)),
        min_quotes_per_sample=int(cfg.get("min_quotes_per_sample", args.min_quotes_per_sample)),
        quote_chunksize=int(cfg.get("quote_chunksize", args.quote_chunksize)),
        quotes_csv=args.quotes_csv,
    )
    k_grid_np = np.asarray(scaler_payload["k_grid"], dtype=np.float32)
    tau_grid_np = np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32)
    _, _, test_ds, val_start, quote_filter_stats = prepare_quote_aligned_splits(
        train_all,
        test_all,
        id_to_ticker,
        split_ns,
        k_grid=k_grid_np,
        tau_grid=tau_grid_np,
    )
    if len(test_ds["X"]) == 0:
        raise RuntimeError("No test samples after quote alignment.")

    te_dl = DataLoader(
        TensorDataset(
            torch.from_numpy(test_ds["X"]),
            torch.from_numpy(test_ds["aux_maps"]),
            torch.from_numpy(test_ds["context"]),
            torch.from_numpy(test_ds["ticker_id"]),
            torch.from_numpy(test_ds["q_k"]),
            torch.from_numpy(test_ds["q_tau"]),
            torch.from_numpy(test_ds["q_sigma"]),
            torch.from_numpy(test_ds["q_mask"]),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    L, K, M = test_ds["X"].shape[1:]
    context_dim = test_ds["context"].shape[1]
    aux_channels = test_ds["aux_maps"].shape[1]
    model = GridDeltaConvNet(
        lookback=L,
        context_dim=context_dim,
        n_tickers=n_tickers,
        k_size=K,
        m_size=M,
        k_coords=scaler_payload["k_grid"],
        tau_coords=[d / 365.0 for d in scaler_payload["tau_days"]],
        aux_channels=aux_channels,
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

    mean_t = torch.tensor(mean_np, device=device)
    std_t = torch.tensor(std_np, device=device)
    k_grid = torch.tensor(k_grid_np, device=device)
    tau_grid = torch.tensor(tau_grid_np, device=device)

    sum_se_m = sum_se_p = 0.0
    sum_ae_m = sum_ae_p = 0.0
    n_q = 0
    per = {id_to_ticker[i]: {"n": 0, "se_m": 0.0, "se_p": 0.0, "ae_m": 0.0, "ae_p": 0.0} for i in range(n_tickers)}

    with torch.no_grad():
        for xb, ab, cb, tb, kq, tq, sq, mq in te_dl:
            xb = xb.to(device)
            ab = ab.to(device)
            cb = cb.to(device)
            tb = tb.to(device)
            kq = kq.to(device)
            tq = tq.to(device)
            sq = sq.to(device)
            mq = mq.to(device)

            _, y_scaled = model(xb, cb, tb, aux_maps=ab)
            y_last = xb[:, -1, :, :]
            y_w = decode_surface_from_scaled(torch, y_scaled, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)
            y_last_w = decode_surface_from_scaled(torch, y_last, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)

            sig_m = interpolate_grid_to_quotes_torch(torch, y_w, kq, tq, k_grid, tau_grid, eps=args.epsilon)
            sig_p = interpolate_grid_to_quotes_torch(torch, y_last_w, kq, tq, k_grid, tau_grid, eps=args.epsilon)

            for i in range(tb.size(0)):
                mask_i = mq[i] > 0
                if mask_i.sum() == 0:
                    continue
                em = (sig_m[i][mask_i] - sq[i][mask_i]).cpu().numpy()
                ep = (sig_p[i][mask_i] - sq[i][mask_i]).cpu().numpy()
                tk = id_to_ticker[int(tb[i].item())]
                n_i = len(em)
                per[tk]["n"] += n_i
                per[tk]["se_m"] += float(np.sum(em**2))
                per[tk]["se_p"] += float(np.sum(ep**2))
                per[tk]["ae_m"] += float(np.sum(np.abs(em)))
                per[tk]["ae_p"] += float(np.sum(np.abs(ep)))

                sum_se_m += float(np.sum(em**2))
                sum_se_p += float(np.sum(ep**2))
                sum_ae_m += float(np.sum(np.abs(em)))
                sum_ae_p += float(np.sum(np.abs(ep)))
                n_q += n_i

    rmse_m = float(np.sqrt(sum_se_m / max(n_q, 1)))
    rmse_p = float(np.sqrt(sum_se_p / max(n_q, 1)))
    mae_m = float(sum_ae_m / max(n_q, 1))
    mae_p = float(sum_ae_p / max(n_q, 1))

    per_out = {}
    for tk, d in per.items():
        n = max(d["n"], 1)
        per_out[tk] = {
            "n_quotes": int(d["n"]),
            "model_rmse_iv": float(np.sqrt(d["se_m"] / n)),
            "persistence_rmse_iv": float(np.sqrt(d["se_p"] / n)),
            "model_mae_iv": float(d["ae_m"] / n),
            "persistence_mae_iv": float(d["ae_p"] / n),
        }

    out = {
        "checkpoint": str(args.checkpoint),
        "device": device,
        "val_start_date": val_start,
        "quote_filter_stats": quote_filter_stats,
        "test_quote_metrics": {
            "n_quotes": int(n_q),
            "model_rmse_iv": rmse_m,
            "persistence_rmse_iv": rmse_p,
            "model_mae_iv": mae_m,
            "persistence_mae_iv": mae_p,
            "rmse_improvement_pct": float((rmse_p - rmse_m) / max(rmse_p, 1e-12) * 100.0),
        },
        "test_quote_metrics_per_ticker": per_out,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved: {out_path}")
    print(
        f"Test RMSE model={rmse_m:.6f} persistence={rmse_p:.6f} "
        f"improvement={out['test_quote_metrics']['rmse_improvement_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
