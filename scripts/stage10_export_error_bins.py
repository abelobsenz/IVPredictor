#!/usr/bin/env python3
"""Evaluate quote RMSE by moneyness/tenor bins for model and quote-space baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surface_model import GridDeltaConvNet
from pipeline_paths import (
    CONTEXT_L5_TEST_INPUT_DEFAULT,
    CONTEXT_L5_TRAIN_INPUT_DEFAULT,
    CONTEXT_L5_VAL_INPUT_DEFAULT,
    CONTEXT_L5_VAL_OPTIONAL_DEFAULT,
    QUOTE_TRAINING_INPUT_DEFAULT,
    SUPERVISED_L5_SCALERS_INPUT_DEFAULT,
    SUPERVISED_L5_TEST_INPUT_DEFAULT,
    SUPERVISED_L5_TRAIN_INPUT_DEFAULT,
    SUPERVISED_L5_VAL_OPTIONAL_DEFAULT,
)
from baseline_quote_ridge import fit_quote_ridge_baseline, predict_quote_ridge_baseline
from stage08_train_surface_model import (
    build_scaler_tensors,
    choose_device,
    decode_surface_from_scaled,
    interpolate_grid_to_quotes_torch,
    interpolate_prev_quotes_to_targets_torch,
    load_and_validate,
    prepare_quote_aligned_splits,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-model quote-space error bins.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--surface-train", default=SUPERVISED_L5_TRAIN_INPUT_DEFAULT)
    p.add_argument("--surface-val", default=SUPERVISED_L5_VAL_OPTIONAL_DEFAULT)
    p.add_argument("--surface-test", default=SUPERVISED_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--context-train", default=CONTEXT_L5_TRAIN_INPUT_DEFAULT)
    p.add_argument("--context-val", default=CONTEXT_L5_VAL_OPTIONAL_DEFAULT)
    p.add_argument("--context-test", default=CONTEXT_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--surface-scalers", default=SUPERVISED_L5_SCALERS_INPUT_DEFAULT)
    p.add_argument("--quotes-csv", default=QUOTE_TRAINING_INPUT_DEFAULT)
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-quotes-per-sample", type=int, default=96)
    p.add_argument("--min-quotes-per-sample", type=int, default=8)
    p.add_argument("--quote-chunksize", type=int, default=700_000)
    p.add_argument("--quote-cache-path", default="")
    p.add_argument("--quote-moneyness-min", type=float, default=0.0)
    p.add_argument("--quote-moneyness-max", type=float, default=0.0)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--k-bins", type=int, default=21)
    p.add_argument("--tau-rel-tol", type=float, default=0.30)
    p.add_argument("--min-count-per-cell", type=int, default=15)
    p.add_argument("--ridge-lambda-grid", nargs="+", type=float, default=[1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def _rmse_from_sums(sum_sq: np.ndarray, count: np.ndarray, min_count: int) -> np.ndarray:
    out = np.full_like(sum_sq, np.nan, dtype=np.float64)
    ok = count >= min_count
    out[ok] = np.sqrt(sum_sq[ok] / np.maximum(count[ok], 1))
    return out


def _weighted_axis_mean(mat: np.ndarray, count: np.ndarray, axis: int, min_count: int = 1) -> list[float | None]:
    num = np.nansum(mat * count, axis=axis)
    den = np.sum(count, axis=axis)
    out: list[float | None] = []
    for n, d in zip(num, den):
        out.append(None if d < min_count else float(n / d))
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
    if bool(args.surface_val) != bool(args.context_val):
        raise ValueError("Provide both --surface-val and --context-val, or neither.")
    val_all = None
    if args.surface_val and args.context_val:
        val_all = load_and_validate(args.surface_val, args.context_val, "val")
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
        quote_cache_path=str(cfg.get("quote_cache_path", args.quote_cache_path)),
        quotes_csv=args.quotes_csv,
        quote_vega_power=float(cfg.get("quote_vega_power", 1.0)),
        quote_moneyness_min=float(cfg.get("quote_moneyness_min", args.quote_moneyness_min)),
        quote_moneyness_max=float(cfg.get("quote_moneyness_max", args.quote_moneyness_max)),
    )
    k_grid_np = np.asarray(scaler_payload["k_grid"], dtype=np.float32)
    tau_grid_np = np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32)
    train_ds, val_ds, test_ds, _, _ = prepare_quote_aligned_splits(
        train_all,
        test_all,
        id_to_ticker,
        split_ns,
        val_all=val_all,
        k_grid=k_grid_np,
        tau_grid=tau_grid_np,
    )
    quote_ridge_model = fit_quote_ridge_baseline(
        torch,
        train_ds=train_ds,
        val_ds=val_ds if len(val_ds["X"]) else None,
        mean_np=mean_np,
        std_np=std_np,
        scaler_payload=scaler_payload,
        eps=args.epsilon,
        lambda_grid=tuple(float(x) for x in args.ridge_lambda_grid),
    )
    quote_ridge_pred = predict_quote_ridge_baseline(
        torch,
        model=quote_ridge_model,
        ds=test_ds,
        mean_np=mean_np,
        std_np=std_np,
        scaler_payload=scaler_payload,
        eps=args.epsilon,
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
            torch.from_numpy(test_ds["prev_q_k"]),
            torch.from_numpy(test_ds["prev_q_tau"]),
            torch.from_numpy(test_ds["prev_q_sigma"]),
            torch.from_numpy(test_ds["prev_q_mask"]),
            torch.from_numpy(quote_ridge_pred.astype(np.float32)),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    lookback, k_size, m_size = train_all["X"].shape[1:]
    context_dim = train_all["context"].shape[1]
    aux_channels = test_ds["aux_maps"].shape[1]
    model = GridDeltaConvNet(
        lookback=lookback,
        context_dim=context_dim,
        n_tickers=n_tickers,
        k_size=k_size,
        m_size=m_size,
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
    tau_grid = torch.tensor(tau_grid_np, dtype=torch.float32, device=device)

    k_min = float(k_grid.min().item())
    k_max = float(k_grid.max().item())
    k_edges = np.linspace(k_min, k_max, args.k_bins + 1, dtype=np.float64)
    Kb = args.k_bins
    Mb = len(tau_days)

    metric_names = ["model", "quote_ridge", "persistence"]
    sum_sq = {name: {tk: np.zeros((Kb, Mb), dtype=np.float64) for tk in tickers} for name in metric_names}
    count = {tk: np.zeros((Kb, Mb), dtype=np.int64) for tk in tickers}

    with torch.no_grad():
        k_span = float(np.max(k_grid_np) - np.min(k_grid_np))
        tau_span = float(np.max(tau_grid_np) - np.min(tau_grid_np))
        for xb, ab, cb, tb, kq, tq, sq, mq, pk, pt, ps, pm, rq in te_dl:
            xb = xb.to(device)
            ab = ab.to(device)
            cb = cb.to(device)
            tb = tb.to(device)
            kq = kq.to(device)
            tq = tq.to(device)
            sq = sq.to(device)
            mq = mq.to(device)
            pk = pk.to(device)
            pt = pt.to(device)
            ps = ps.to(device)
            pm = pm.to(device)
            rq = rq.to(device)

            _, y_scaled = model(xb, cb, tb, aux_maps=ab)
            mw = decode_surface_from_scaled(torch, y_scaled, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)

            preds = {
                "model": interpolate_grid_to_quotes_torch(torch, mw, kq, tq, k_grid, tau_grid, eps=args.epsilon),
                "quote_ridge": rq,
                "persistence": interpolate_prev_quotes_to_targets_torch(
                    torch, pk, pt, ps, pm, kq, tq, k_span, tau_span, eps=args.epsilon
                ),
            }

            for i in range(tb.size(0)):
                tk = id_to_ticker[int(tb[i].item())]
                mask_i = (mq[i] > 0).cpu().numpy()
                if mask_i.sum() == 0:
                    continue

                k_i = kq[i].cpu().numpy()[mask_i]
                tau_i = tq[i].cpu().numpy()[mask_i]
                y_i = sq[i].cpu().numpy()[mask_i]
                pred_np = {name: tensor[i].cpu().numpy()[mask_i] for name, tensor in preds.items()}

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
                err_np = {name: pred_np[name][keep_tau] - y_i[keep_tau] for name in metric_names}

                for idx_k, idx_t, pos in zip(k_bin, tau_bin, range(len(k_bin))):
                    for name in metric_names:
                        e = float(err_np[name][pos])
                        sum_sq[name][tk][idx_k, idx_t] += e * e
                    count[tk][idx_k, idx_t] += 1

    by_ticker = {}
    for tk in tickers:
        method_rm = {
            name: _rmse_from_sums(sum_sq[name][tk], count[tk], args.min_count_per_cell) for name in metric_names
        }
        by_ticker[tk] = {
            "count": count[tk].astype(int).tolist(),
            "model_rmse": np.where(np.isnan(method_rm["model"]), None, method_rm["model"]).tolist(),
            "quote_ridge_rmse": np.where(np.isnan(method_rm["quote_ridge"]), None, method_rm["quote_ridge"]).tolist(),
            "persistence_rmse": np.where(np.isnan(method_rm["persistence"]), None, method_rm["persistence"]).tolist(),
            "by_tenor_model_rmse": _weighted_axis_mean(method_rm["model"], count[tk], axis=0),
            "by_tenor_quote_ridge_rmse": _weighted_axis_mean(method_rm["quote_ridge"], count[tk], axis=0),
            "by_tenor_persistence_rmse": _weighted_axis_mean(method_rm["persistence"], count[tk], axis=0),
            "by_moneyness_model_rmse": _weighted_axis_mean(method_rm["model"], count[tk], axis=1),
            "by_moneyness_quote_ridge_rmse": _weighted_axis_mean(method_rm["quote_ridge"], count[tk], axis=1),
            "by_moneyness_persistence_rmse": _weighted_axis_mean(method_rm["persistence"], count[tk], axis=1),
        }

    out = {
        "checkpoint": str(args.checkpoint),
        "k_bin_edges": k_edges.tolist(),
        "tau_days": tau_days.astype(int).tolist(),
        "min_count_per_cell": int(args.min_count_per_cell),
        "tau_relative_tolerance": float(args.tau_rel_tol),
        "metric_notes": {
            "model": "ConvNet surface forecast interpolated to quotes.",
            "quote_ridge": "Per-ticker ridge autoregression fit directly in quote space.",
            "persistence": "Carry-forward of previous-day observed quotes.",
        },
        "by_ticker": by_ticker,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
