#!/usr/bin/env python3
"""Evaluate a quote-space v2 checkpoint against quote-space baselines."""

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
    p = argparse.ArgumentParser(description="Evaluate quote-space-only v2 checkpoint against quote-space baselines.")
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
    p.add_argument("--ridge-lambda-grid", nargs="+", type=float, default=[1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def _init_metric_state(metric_names: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in metric_names:
        out[f"se_{name}"] = 0.0
        out[f"ae_{name}"] = 0.0
    out["n"] = 0.0
    return out


def _finalize_metric_block(
    state: dict[str, float],
    metric_names: list[str],
    prefix_rmse: str,
    prefix_mae: str,
    count_key: str,
) -> dict[str, float | int]:
    n = max(int(state["n"]), 1)
    out: dict[str, float | int] = {count_key: int(state["n"])}
    for name in metric_names:
        out[f"{name}_{prefix_rmse}"] = float(np.sqrt(state[f"se_{name}"] / n))
        out[f"{name}_{prefix_mae}"] = float(state[f"ae_{name}"] / n)
    return out


def _add_improvement_fields(block: dict[str, float | int], baseline: str, challenger: str, rmse_key_suffix: str) -> None:
    b = float(block[f"{baseline}_{rmse_key_suffix}"])
    c = float(block[f"{challenger}_{rmse_key_suffix}"])
    block[f"{challenger}_vs_{baseline}_improvement_pct"] = float((b - c) / max(b, 1e-12) * 100.0)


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
    train_ds, val_ds, test_ds, val_start, quote_filter_stats = prepare_quote_aligned_splits(
        train_all,
        test_all,
        id_to_ticker,
        split_ns,
        val_all=val_all,
        k_grid=k_grid_np,
        tau_grid=tau_grid_np,
    )
    if len(test_ds["X"]) == 0:
        raise RuntimeError("No test samples after quote alignment.")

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

    lookback, k_size, m_size = test_ds["X"].shape[1:]
    context_dim = test_ds["context"].shape[1]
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
    k_grid = torch.tensor(k_grid_np, device=device)
    tau_grid = torch.tensor(tau_grid_np, device=device)
    metric_names = ["model", "quote_ridge", "persistence"]
    quote_state = _init_metric_state(metric_names)
    per_quote = {id_to_ticker[i]: _init_metric_state(metric_names) for i in range(n_tickers)}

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
            sig_m = interpolate_grid_to_quotes_torch(torch, mw, kq, tq, k_grid, tau_grid, eps=args.epsilon)
            sig_p = interpolate_prev_quotes_to_targets_torch(
                torch, pk, pt, ps, pm, kq, tq, k_span, tau_span, eps=args.epsilon
            )

            for i in range(tb.size(0)):
                tk = id_to_ticker[int(tb[i].item())]
                mask_i = mq[i] > 0
                if mask_i.sum() == 0:
                    continue
                err_quote = {
                    "model": (sig_m[i][mask_i] - sq[i][mask_i]).cpu().numpy(),
                    "quote_ridge": (rq[i][mask_i] - sq[i][mask_i]).cpu().numpy(),
                    "persistence": (sig_p[i][mask_i] - sq[i][mask_i]).cpu().numpy(),
                }
                n_quote_i = int(len(err_quote["model"]))
                quote_state["n"] += n_quote_i
                per_quote[tk]["n"] += n_quote_i
                for name, err in err_quote.items():
                    quote_state[f"se_{name}"] += float(np.sum(err**2))
                    quote_state[f"ae_{name}"] += float(np.sum(np.abs(err)))
                    per_quote[tk][f"se_{name}"] += float(np.sum(err**2))
                    per_quote[tk][f"ae_{name}"] += float(np.sum(np.abs(err)))

    quote_out = _finalize_metric_block(
        quote_state,
        metric_names,
        prefix_rmse="rmse_iv",
        prefix_mae="mae_iv",
        count_key="n_quotes",
    )
    _add_improvement_fields(quote_out, "persistence", "model", "rmse_iv")
    _add_improvement_fields(quote_out, "persistence", "quote_ridge", "rmse_iv")
    _add_improvement_fields(quote_out, "quote_ridge", "model", "rmse_iv")

    quote_per_ticker = {}
    for tk, state in per_quote.items():
        block = _finalize_metric_block(
            state,
            metric_names,
            prefix_rmse="rmse_iv",
            prefix_mae="mae_iv",
            count_key="n_quotes",
        )
        _add_improvement_fields(block, "persistence", "model", "rmse_iv")
        _add_improvement_fields(block, "persistence", "quote_ridge", "rmse_iv")
        _add_improvement_fields(block, "quote_ridge", "model", "rmse_iv")
        quote_per_ticker[tk] = block

    out = {
        "checkpoint": str(args.checkpoint),
        "device": device,
        "val_start_date": val_start,
        "quote_filter_stats": quote_filter_stats,
        "metric_definitions": {
            "quote_metrics": (
                "Quote-space IV errors on the quote-aligned test split. "
                "'quote_ridge' is a per-ticker ridge autoregression on lagged same-location IVs plus quote coordinates. "
                "'persistence' is carry-forward of prior-day observed quotes."
            ),
        },
        "quote_ridge_baseline": {
            "feature_names": list(quote_ridge_model.feature_names),
            "lag_count": int(quote_ridge_model.lag_count),
            "lambda_grid": quote_ridge_model.lambda_grid.astype(float).tolist(),
            "selected_lambda": float(quote_ridge_model.selected_lambda),
            "train_quotes_total": int(sum(sub.train_quotes for sub in quote_ridge_model.ticker_models.values())),
            "val_quotes_total": int(sum(sub.val_quotes for sub in quote_ridge_model.ticker_models.values())),
            "per_ticker": {
                id_to_ticker[tid]: {
                    "train_quotes": int(sub.train_quotes),
                    "val_quotes": int(sub.val_quotes),
                    "val_rmse_iv": float(sub.val_rmse),
                    "val_mae_iv": float(sub.val_mae),
                }
                for tid, sub in sorted(quote_ridge_model.ticker_models.items())
            },
        },
        "test_quote_metrics": quote_out,
        "test_quote_metrics_per_ticker": quote_per_ticker,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved: {out_path}")
    print(
        f"Quote RMSE IV model={quote_out['model_rmse_iv']:.6f} "
        f"quote_ridge={quote_out['quote_ridge_rmse_iv']:.6f} "
        f"persistence={quote_out['persistence_rmse_iv']:.6f}"
    )


if __name__ == "__main__":
    main()
