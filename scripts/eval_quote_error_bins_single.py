#!/usr/bin/env python3
"""Evaluate single checkpoint RMSE by moneyness/tenor bins vs persistence."""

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
    p = argparse.ArgumentParser(description="Single-model quote-space error bins.")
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
    p.add_argument("--k-bins", type=int, default=21)
    p.add_argument("--tau-rel-tol", type=float, default=0.30)
    p.add_argument("--min-count-per-cell", type=int, default=15)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def _rmse_from_sums(sum_sq: np.ndarray, count: np.ndarray, min_count: int) -> np.ndarray:
    out = np.full_like(sum_sq, np.nan, dtype=np.float64)
    ok = count >= min_count
    out[ok] = np.sqrt(sum_sq[ok] / np.maximum(count[ok], 1))
    return out


def _weighted_axis_mean(mat: np.ndarray, count: np.ndarray, axis: int, min_count: int = 1) -> list[float | None]:
    # axis=0 => collapse k, keep tenor; axis=1 => collapse tenor, keep k
    num = np.nansum(mat * count, axis=axis)
    den = np.sum(count, axis=axis)
    out: list[float | None] = []
    for n, d in zip(num, den):
        if d < min_count:
            out.append(None)
        else:
            out.append(float(n / d))
    return out


def main() -> None:
    args = parse_args()
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required: {exc}")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck.get("config", {})
    set_seed(int(cfg.get("seed", 42)), torch)
    device = choose_device(torch, args.device)

    train_all = load_and_validate(args.surface_train, args.context_train, "train")
    test_all = load_and_validate(args.surface_test, args.context_test, "test")
    scaler_payload = json.load(open(args.surface_scalers, "r", encoding="utf-8"))
    n_tickers = int(max(train_all["ticker_id"].max(), test_all["ticker_id"].max()) + 1)
    mean_np, std_np, id_to_ticker = build_scaler_tensors(scaler_payload, n_tickers=n_tickers)
    tickers = [id_to_ticker[i] for i in range(n_tickers)]

    split_ns = argparse.Namespace(
        val_frac=float(cfg.get("val_frac", args.val_frac)),
        max_quotes_per_sample=int(cfg.get("max_quotes_per_sample", args.max_quotes_per_sample)),
        min_quotes_per_sample=int(cfg.get("min_quotes_per_sample", args.min_quotes_per_sample)),
        quote_chunksize=int(cfg.get("quote_chunksize", args.quote_chunksize)),
        quotes_csv=args.quotes_csv,
        quote_vega_power=float(cfg.get("quote_vega_power", 1.0)),
    )
    k_grid_np = np.asarray(scaler_payload["k_grid"], dtype=np.float32)
    tau_grid_np = np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32)
    _, _, test_ds, _, _ = prepare_quote_aligned_splits(
        train_all,
        test_all,
        id_to_ticker,
        split_ns,
        k_grid=k_grid_np,
        tau_grid=tau_grid_np,
    )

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

    L, K, M = train_all["X"].shape[1:]
    context_dim = train_all["context"].shape[1]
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
    k_grid = torch.tensor(k_grid_np, dtype=torch.float32, device=device)
    tau_days = np.asarray(scaler_payload["tau_days"], dtype=np.int32)
    tau_years = tau_grid_np
    tau_grid = torch.tensor(tau_years, dtype=torch.float32, device=device)

    k_min = float(k_grid.min().item())
    k_max = float(k_grid.max().item())
    k_edges = np.linspace(k_min, k_max, args.k_bins + 1, dtype=np.float64)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    Kb = args.k_bins
    Mb = len(tau_days)

    sum_sq_model = {tk: np.zeros((Kb, Mb), dtype=np.float64) for tk in tickers}
    sum_sq_pers = {tk: np.zeros((Kb, Mb), dtype=np.float64) for tk in tickers}
    count = {tk: np.zeros((Kb, Mb), dtype=np.int64) for tk in tickers}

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
                tk = id_to_ticker[int(tb[i].item())]
                mask_i = (mq[i] > 0).cpu().numpy()
                if mask_i.sum() == 0:
                    continue

                k_i = kq[i].cpu().numpy()[mask_i]
                tau_i = tq[i].cpu().numpy()[mask_i]
                y_i = sq[i].cpu().numpy()[mask_i]
                pred_m = sig_m[i].cpu().numpy()[mask_i]
                pred_p = sig_p[i].cpu().numpy()[mask_i]

                k_bin = np.searchsorted(k_edges, k_i, side="right") - 1
                k_bin = np.clip(k_bin, 0, Kb - 1)

                tau_days_i = tau_i * 365.0
                rel = np.abs((tau_days_i[:, None] - tau_days[None, :]) / np.maximum(tau_days[None, :], 1e-9))
                tau_bin = np.argmin(rel, axis=1)
                tau_rel_min = rel[np.arange(len(tau_bin)), tau_bin]
                keep_tau = tau_rel_min <= args.tau_rel_tol
                if not keep_tau.any():
                    continue

                k_bin = k_bin[keep_tau]
                tau_bin = tau_bin[keep_tau]
                err_m = pred_m[keep_tau] - y_i[keep_tau]
                err_p = pred_p[keep_tau] - y_i[keep_tau]

                for b_k, b_t, e_m, e_p in zip(k_bin, tau_bin, err_m, err_p):
                    sum_sq_model[tk][b_k, b_t] += float(e_m * e_m)
                    sum_sq_pers[tk][b_k, b_t] += float(e_p * e_p)
                    count[tk][b_k, b_t] += 1

    by_ticker = {}
    for tk in tickers:
        rm_m = _rmse_from_sums(sum_sq_model[tk], count[tk], args.min_count_per_cell)
        rm_p = _rmse_from_sums(sum_sq_pers[tk], count[tk], args.min_count_per_cell)
        imp = rm_p - rm_m

        total_n = int(count[tk].sum())
        overall_m = float(np.sqrt(sum_sq_model[tk].sum() / max(total_n, 1)))
        overall_p = float(np.sqrt(sum_sq_pers[tk].sum() / max(total_n, 1)))
        overall_imp = float((overall_p - overall_m) / max(overall_p, 1e-12) * 100.0)

        by_ticker[tk] = {
            "overall": {
                "n_quotes_included": total_n,
                "model_rmse": overall_m,
                "persistence_rmse": overall_p,
                "improvement_pct": overall_imp,
            },
            "model_rmse": np.where(np.isnan(rm_m), None, rm_m).tolist(),
            "persistence_rmse": np.where(np.isnan(rm_p), None, rm_p).tolist(),
            "improvement": np.where(np.isnan(imp), None, imp).tolist(),
            "count": count[tk].astype(int).tolist(),
            "by_tenor_model_rmse": _weighted_axis_mean(rm_m, count[tk], axis=0),
            "by_tenor_persistence_rmse": _weighted_axis_mean(rm_p, count[tk], axis=0),
            "by_moneyness_model_rmse": _weighted_axis_mean(rm_m, count[tk], axis=1),
            "by_moneyness_persistence_rmse": _weighted_axis_mean(rm_p, count[tk], axis=1),
        }

    out = {
        "checkpoint": args.checkpoint,
        "k_bin_edges": k_edges.tolist(),
        "k_bin_labels": [f"{x:.2f}" for x in k_centers],
        "tau_days": tau_days.tolist(),
        "tau_days_labels": [str(int(x)) for x in tau_days.tolist()],
        "tau_rel_tolerance": args.tau_rel_tol,
        "min_count_per_cell": args.min_count_per_cell,
        "by_ticker": by_ticker,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
