#!/usr/bin/env python3
"""Quote-space-only training (single-pass quote scan) + persistence comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from pipeline_paths import (
    CONTEXT_L5_TEST_INPUT_DEFAULT,
    CONTEXT_L5_TRAIN_INPUT_DEFAULT,
    MODEL_RUN_DIR_CANONICAL,
    QUOTE_TRAINING_INPUT_DEFAULT,
    SUPERVISED_L5_SCALERS_INPUT_DEFAULT,
    SUPERVISED_L5_TEST_INPUT_DEFAULT,
    SUPERVISED_L5_TRAIN_INPUT_DEFAULT,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quote-space-only training with persistence comparison.")
    p.add_argument("--surface-train", default=SUPERVISED_L5_TRAIN_INPUT_DEFAULT)
    p.add_argument("--surface-val", default="")
    p.add_argument("--surface-test", default=SUPERVISED_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--context-train", default=CONTEXT_L5_TRAIN_INPUT_DEFAULT)
    p.add_argument("--context-val", default="")
    p.add_argument("--context-test", default=CONTEXT_L5_TEST_INPUT_DEFAULT)
    p.add_argument("--surface-scalers", default=SUPERVISED_L5_SCALERS_INPUT_DEFAULT)
    p.add_argument("--quotes-csv", default=QUOTE_TRAINING_INPUT_DEFAULT)
    p.add_argument("--outdir", default=MODEL_RUN_DIR_CANONICAL)

    p.add_argument("--max-quotes-per-sample", type=int, default=48)
    p.add_argument("--min-quotes-per-sample", type=int, default=8)
    p.add_argument("--quote-chunksize", type=int, default=700_000)
    p.add_argument("--quote-cache-path", default="", help="Optional cache file for aligned quote reservoirs.")
    p.add_argument(
        "--quote-moneyness-min",
        type=float,
        default=0.0,
        help="Optional lower bound on quote moneyness K/F used in training/eval alignment.",
    )
    p.add_argument(
        "--quote-moneyness-max",
        type=float,
        default=0.0,
        help="Optional upper bound on quote moneyness K/F used in training/eval alignment.",
    )

    p.add_argument("--emb-dim", type=int, default=6)
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--n-blocks", type=int, default=6)
    p.add_argument("--context-map-channels", type=int, default=2)
    p.add_argument("--context-hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)

    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p.add_argument("--huber-delta", type=float, default=0.02)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--init-checkpoint", default="", help="Optional checkpoint to warm-start model weights.")
    p.add_argument("--time-decay-halflife-days", type=float, default=160.0)
    p.add_argument("--time-decay-min-weight", type=float, default=0.30)
    p.add_argument(
        "--quote-vega-power",
        type=float,
        default=1.0,
        help="Use vega**power in quote weights; values below 1.0 compress ATM dominance.",
    )
    p.add_argument("--context-z-clip", type=float, default=4.0)
    p.add_argument("--smoothness-lambda", type=float, default=2e-4)
    p.add_argument(
        "--calendar-arb-lambda",
        type=float,
        default=0.0,
        help="Penalty on negative total-variance term-structure slopes across tenor.",
    )
    p.add_argument(
        "--moneyness-arb-lambda",
        type=float,
        default=0.0,
        help="Penalty on strike-space call-price arbitrage across moneyness.",
    )
    p.add_argument(
        "--k-curvature-lambda",
        type=float,
        default=0.0,
        help="Penalty on second differences across k as a smile-shape regularizer.",
    )
    p.add_argument(
        "--normalize-quote-weights-per-sample",
        action="store_true",
        help="Normalize quote weights inside each sample before applying quote loss.",
    )
    p.add_argument("--torch-threads", type=int, default=max(1, os.cpu_count() or 1), help="Torch intra-op CPU threads")
    p.add_argument("--torch-interop-threads", type=int, default=1, help="Torch inter-op CPU threads")
    p.add_argument("--dataloader-workers", type=int, default=0, help="DataLoader worker processes")
    return p.parse_args()


def choose_device(torch, device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int, torch_mod) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def load_and_validate(surface_npz: str, context_npz: str, split_name: str) -> dict[str, np.ndarray]:
    s = np.load(surface_npz, allow_pickle=True)
    c = np.load(context_npz, allow_pickle=True)

    if len(s["ticker_id"]) != len(c["ticker_id"]):
        raise ValueError(f"{split_name}: sample count mismatch")
    if not np.array_equal(s["ticker_id"], c["ticker_id"]):
        raise ValueError(f"{split_name}: ticker_id mismatch")
    if not np.array_equal(s["target_date"], c["target_date"]):
        raise ValueError(f"{split_name}: target_date mismatch")

    return {
        "X": s["X"].astype(np.float32),
        "aux_maps": (
            s["X_aux"].astype(np.float32)
            if "X_aux" in s.files
            else np.zeros((len(s["X"]), 0, s["X"].shape[2], s["X"].shape[3]), dtype=np.float32)
        ),
        "ticker_id": s["ticker_id"].astype(np.int64),
        "input_end_date": s["input_end_date"].astype("U10") if "input_end_date" in s.files else s["target_date"].astype("U10"),
        "target_date": s["target_date"].astype("U10"),
        "context": c["C"].astype(np.float32),
    }


def make_train_val_mask(target_dates: np.ndarray, val_frac: float):
    dates = np.array(target_dates, dtype="U10")
    uniq = np.unique(dates)
    uniq.sort()
    split_idx = max(1, int((1.0 - val_frac) * len(uniq)))
    split_idx = min(split_idx, len(uniq) - 1)
    val_start = uniq[split_idx]
    is_val = dates >= val_start
    is_tr = ~is_val
    return is_tr, is_val, str(val_start)


def build_scaler_tensors(scaler_payload: dict, n_tickers: int):
    mode = scaler_payload["scaler_mode"]
    scope = scaler_payload["scaler_scope"]
    if mode != "per_maturity":
        raise ValueError(f"Expected scaler_mode=per_maturity, got {mode}")

    ticker_to_id = {k: int(v) for k, v in scaler_payload["ticker_to_id"].items()}
    id_to_ticker = {v: k for k, v in ticker_to_id.items()}
    M = len(scaler_payload["tau_days"])
    mean = np.zeros((n_tickers, M), dtype=np.float32)
    std = np.ones((n_tickers, M), dtype=np.float32)

    for i in range(n_tickers):
        key = "__global__" if scope == "global" else id_to_ticker[i]
        mean[i] = np.asarray(scaler_payload["scalers"][key]["mean"], dtype=np.float32)
        std[i] = np.asarray(scaler_payload["scalers"][key]["std"], dtype=np.float32)

    return mean, std, id_to_ticker


def decode_surface_from_scaled(torch, arr_scaled, ticker_idx, mean_t, std_t, scaler_payload, eps=1e-8):
    arr = arr_scaled * std_t[ticker_idx][:, None, :] + mean_t[ticker_idx][:, None, :]
    transform = str(scaler_payload.get("target_transform", "none"))
    if transform == "none":
        return arr
    if transform == "log_w":
        return torch.exp(arr).clamp_min(eps)
    raise ValueError(f"Unknown target_transform: {transform}")


def interpolate_grid_to_quotes_torch(torch, w_grid, k_q, tau_q, k_grid, tau_grid, eps=1e-8):
    B, K, M = w_grid.shape
    Q = k_q.shape[1]

    k_hi = torch.searchsorted(k_grid, k_q)
    k_hi = torch.clamp(k_hi, 1, K - 1)
    k_lo = k_hi - 1

    k0 = k_grid[k_lo]
    k1 = k_grid[k_hi]
    a_k = (k_q - k0) / torch.clamp(k1 - k0, min=eps)

    w_mk = w_grid.permute(0, 2, 1)
    idx_lo = k_lo[:, None, :].expand(B, M, Q)
    idx_hi = k_hi[:, None, :].expand(B, M, Q)
    w_lo = torch.gather(w_mk, 2, idx_lo)
    w_hi = torch.gather(w_mk, 2, idx_hi)
    w_k = (w_lo + a_k[:, None, :] * (w_hi - w_lo)).permute(0, 2, 1)

    t_hi = torch.searchsorted(tau_grid, tau_q)
    t_hi = torch.clamp(t_hi, 1, M - 1)
    t_lo = t_hi - 1
    t0 = tau_grid[t_lo]
    t1 = tau_grid[t_hi]
    a_t = (tau_q - t0) / torch.clamp(t1 - t0, min=eps)

    w_t0 = torch.gather(w_k, 2, t_lo.unsqueeze(-1)).squeeze(-1)
    w_t1 = torch.gather(w_k, 2, t_hi.unsqueeze(-1)).squeeze(-1)
    w_q = w_t0 + a_t * (w_t1 - w_t0)
    return torch.sqrt(torch.clamp(w_q, min=eps) / torch.clamp(tau_q, min=eps))


def interpolate_prev_quotes_to_targets_torch(
    torch,
    src_k,
    src_tau,
    src_sigma,
    src_mask,
    tgt_k,
    tgt_tau,
    k_span,
    tau_span,
    eps=1e-8,
    topk=4,
):
    if src_k.shape[1] == 0:
        return torch.zeros_like(tgt_k)
    k_scale = max(float(k_span), eps)
    tau_scale = max(float(tau_span), eps)
    dk = (tgt_k[:, :, None] - src_k[:, None, :]) / k_scale
    dt = (tgt_tau[:, :, None] - src_tau[:, None, :]) / tau_scale
    dist2 = dk * dk + dt * dt
    dist2 = dist2.masked_fill(src_mask[:, None, :] <= 0, float("inf"))
    nn_k = min(int(topk), int(src_k.shape[1]))
    vals, idx = torch.topk(dist2, k=nn_k, dim=2, largest=False)
    gathered_sigma = torch.gather(src_sigma[:, None, :].expand(-1, tgt_k.shape[1], -1), 2, idx)
    valid = torch.isfinite(vals)
    inv = torch.where(valid, 1.0 / torch.clamp(vals, min=eps), torch.zeros_like(vals))
    inv_sum = torch.clamp(inv.sum(dim=2), min=eps)
    pred = (inv * gathered_sigma).sum(dim=2) / inv_sum
    return pred


def weighted_huber_loss(torch, pred, target, weight, mask, delta=0.02, eps=1e-8):
    err = pred - target
    ae = torch.abs(err)
    d = torch.tensor(delta, device=pred.device, dtype=pred.dtype)
    quad = torch.minimum(ae, d)
    lin = ae - quad
    hub = 0.5 * quad * quad + d * lin
    w = weight * mask
    return torch.sum(hub * w) / torch.clamp(torch.sum(w), min=eps)


def weighted_huber_loss_per_sample_normalized(torch, pred, target, weight, mask, delta=0.02, eps=1e-8):
    err = pred - target
    ae = torch.abs(err)
    d = torch.tensor(delta, device=pred.device, dtype=pred.dtype)
    quad = torch.minimum(ae, d)
    lin = ae - quad
    hub = 0.5 * quad * quad + d * lin
    w_raw = weight * mask
    w_sum = torch.clamp(torch.sum(w_raw, dim=1, keepdim=True), min=eps)
    count = torch.clamp(torch.sum(mask, dim=1, keepdim=True), min=1.0)
    w_norm = (w_raw / w_sum) * count
    return torch.sum(hub * w_norm) / torch.clamp(torch.sum(mask), min=eps)


def support_weighted_smoothness_loss(torch, w_grid, aux_maps, tau_grid, eps=1e-8):
    if w_grid.shape[1] < 3:
        return torch.tensor(0.0, device=w_grid.device, dtype=w_grid.dtype)
    second = w_grid[:, 2:, :] - 2.0 * w_grid[:, 1:-1, :] + w_grid[:, :-2, :]
    tau_w = 1.0 / torch.sqrt(torch.clamp(tau_grid, min=eps))
    tau_w = tau_w / torch.clamp(torch.mean(tau_w), min=eps)

    if aux_maps is not None and aux_maps.shape[1] >= 2:
        support_score = aux_maps[:, 0, 1:-1, :]
        edge_proximity = aux_maps[:, 1, 1:-1, :]
        weak_support = torch.clamp(1.0 - 0.65 * support_score - 0.35 * edge_proximity, 0.10, 1.0)
    else:
        weak_support = torch.ones_like(second)

    penalty = second * second * weak_support * tau_w[None, None, :]
    return torch.mean(penalty)


def k_curvature_regularization(torch, w_grid, k_grid, eps=1e-8):
    if w_grid.shape[1] < 3:
        return torch.tensor(0.0, device=w_grid.device, dtype=w_grid.dtype)
    dk = k_grid[1:] - k_grid[:-1]
    dk1 = dk[:-1].view(1, -1, 1)
    dk2 = dk[1:].view(1, -1, 1)
    w0 = w_grid[:, :-2, :]
    w1 = w_grid[:, 1:-1, :]
    w2 = w_grid[:, 2:, :]
    first_1 = (w1 - w0) / torch.clamp(dk1, min=eps)
    first_2 = (w2 - w1) / torch.clamp(dk2, min=eps)
    second = (first_2 - first_1) / torch.clamp(0.5 * (dk1 + dk2), min=eps)
    return torch.mean(second * second)


def normalized_call_prices_torch(torch, w_grid, k_grid, eps=1e-8):
    w_pos = torch.clamp(w_grid, min=eps)
    sqrt_w = torch.sqrt(w_pos)
    k = k_grid.view(1, -1, 1)
    d1 = (-k + 0.5 * w_pos) / sqrt_w
    d2 = d1 - sqrt_w
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    nd1 = 0.5 * (1.0 + torch.erf(d1 * inv_sqrt2))
    nd2 = 0.5 * (1.0 + torch.erf(d2 * inv_sqrt2))
    return nd1 - torch.exp(k) * nd2


def calendar_arb_penalty(torch, w_grid, tau_grid, eps=1e-8):
    if w_grid.shape[2] < 2:
        return torch.tensor(0.0, device=w_grid.device, dtype=w_grid.dtype)
    dt = (tau_grid[1:] - tau_grid[:-1]).view(1, 1, -1)
    slope = (w_grid[:, :, 1:] - w_grid[:, :, :-1]) / torch.clamp(dt, min=eps)
    vio = torch.relu(-slope)
    return torch.mean(vio * vio)


def moneyness_arb_penalty(torch, w_grid, k_grid, eps=1e-8):
    if w_grid.shape[1] < 3:
        return torch.tensor(0.0, device=w_grid.device, dtype=w_grid.dtype)
    c = normalized_call_prices_torch(torch, w_grid, k_grid, eps=eps)
    x = torch.exp(k_grid)
    dx = x[1:] - x[:-1]
    slopes = (c[:, 1:, :] - c[:, :-1, :]) / torch.clamp(dx.view(1, -1, 1), min=eps)
    convex_vio = torch.relu(slopes[:, :-1, :] - slopes[:, 1:, :])
    slope_upper_vio = torch.relu(slopes)
    slope_lower_vio = torch.relu(-1.0 - slopes)
    return (
        torch.mean(convex_vio * convex_vio)
        + 0.25 * torch.mean(slope_upper_vio * slope_upper_vio)
        + 0.25 * torch.mean(slope_lower_vio * slope_lower_vio)
    )


def build_time_decay_weights(ticker_id: np.ndarray, target_date: np.ndarray, halflife_days: float, min_weight: float):
    n = len(ticker_id)
    out = np.ones(n, dtype=np.float32)
    hl = float(halflife_days)
    if not np.isfinite(hl) or hl <= 0:
        return out
    min_w = float(np.clip(min_weight, 0.0, 1.0))
    tid = np.asarray(ticker_id, dtype=np.int64)
    d = np.asarray(target_date, dtype="U10")
    for t in np.unique(tid):
        m = tid == t
        if not m.any():
            continue
        d_t = d[m]
        uniq = np.unique(d_t)
        uniq.sort()
        rank_map = {x: i for i, x in enumerate(uniq)}
        ranks = np.array([rank_map[x] for x in d_t], dtype=np.float64)
        age = float(np.max(ranks)) - ranks
        w = np.exp(-np.log(2.0) * age / hl)
        w = np.clip(w, min_w, 1.0)
        out[m] = w.astype(np.float32)
    return out


def compute_quote_weights_from_components(q_vega: np.ndarray, q_spread: np.ndarray, quote_vega_power: float) -> np.ndarray:
    vega_term = np.clip(np.maximum(q_vega, 1e-12) ** float(quote_vega_power), 1e-12, None)
    return np.clip(vega_term * q_spread, 1e-3, 100.0).astype(np.float32)


def _quote_cache_key(
    *,
    tid: np.ndarray,
    input_end_date: np.ndarray,
    target_date: np.ndarray,
    split_code: np.ndarray,
    q: int,
    k_min: float,
    k_max: float,
    tau_min: float,
    tau_max: float,
    quotes_csv: str,
) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(tid, dtype=np.int32).tobytes())
    h.update(np.asarray(split_code, dtype=np.int8).tobytes())
    h.update("||".join(np.asarray(input_end_date, dtype="U10").tolist()).encode("utf-8"))
    h.update("||".join(np.asarray(target_date, dtype="U10").tolist()).encode("utf-8"))
    h.update(f"{q}|{k_min:.12f}|{k_max:.12f}|{tau_min:.12f}|{tau_max:.12f}".encode("ascii"))
    p = Path(quotes_csv)
    if p.exists():
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
    else:
        h.update(quotes_csv.encode("utf-8"))
    return h.hexdigest()


def prepare_quote_aligned_splits(train_all, test_all, id_to_ticker, args, val_all=None, k_grid=None, tau_grid=None):
    if val_all is None:
        is_tr, is_val, val_start = make_train_val_mask(train_all["target_date"], args.val_frac)

        # split_code: 0 train, 1 val, 2 test
        X = np.concatenate([train_all["X"], test_all["X"]], axis=0)
        X_aux = np.concatenate([train_all["aux_maps"], test_all["aux_maps"]], axis=0)
        C = np.concatenate([train_all["context"], test_all["context"]], axis=0)
        tid = np.concatenate([train_all["ticker_id"], test_all["ticker_id"]], axis=0)
        in_end = np.concatenate([train_all["input_end_date"], test_all["input_end_date"]], axis=0)
        tdate = np.concatenate([train_all["target_date"], test_all["target_date"]], axis=0)

        split_code = np.full(len(X), 2, dtype=np.int8)
        split_code[: len(train_all["X"])][is_tr] = 0
        split_code[: len(train_all["X"])][is_val] = 1
    else:
        val_start = str(min(val_all["target_date"].tolist())) if len(val_all["target_date"]) else "explicit"
        X = np.concatenate([train_all["X"], val_all["X"], test_all["X"]], axis=0)
        X_aux = np.concatenate([train_all["aux_maps"], val_all["aux_maps"], test_all["aux_maps"]], axis=0)
        C = np.concatenate([train_all["context"], val_all["context"], test_all["context"]], axis=0)
        tid = np.concatenate([train_all["ticker_id"], val_all["ticker_id"], test_all["ticker_id"]], axis=0)
        in_end = np.concatenate([train_all["input_end_date"], val_all["input_end_date"], test_all["input_end_date"]], axis=0)
        tdate = np.concatenate([train_all["target_date"], val_all["target_date"], test_all["target_date"]], axis=0)

        split_code = np.full(len(X), 2, dtype=np.int8)
        split_code[: len(train_all["X"])] = 0
        split_code[len(train_all["X"]) : len(train_all["X"]) + len(val_all["X"])] = 1

    target_key_arr = np.array([f"{id_to_ticker[int(t)]}|{d}" for t, d in zip(tid, tdate)], dtype=object)
    prev_key_arr = np.array([f"{id_to_ticker[int(t)]}|{d}" for t, d in zip(tid, in_end)], dtype=object)

    target_key_to_idx: Dict[object, list[int]] = {}
    prev_key_to_idx: Dict[object, list[int]] = {}
    for i, k in enumerate(target_key_arr):
        target_key_to_idx.setdefault(k, []).append(i)
    for i, k in enumerate(prev_key_arr):
        prev_key_to_idx.setdefault(k, []).append(i)
    keys_set = set(target_key_to_idx.keys()) | set(prev_key_to_idx.keys())

    def _reservoir_put(k_arr, tau_arr, sigma_arr, weight_arr, mask_arr, seen_arr, fill_arr, idx: int, k: float, tau: float, sigma: float, weight: float):
        seen_arr[idx] += 1
        n_seen = int(seen_arr[idx])
        n_fill = int(fill_arr[idx])
        if n_fill < Q:
            pos = n_fill
            fill_arr[idx] += 1
        else:
            j = random.randint(0, n_seen - 1)
            if j >= Q:
                return -1
            pos = j
        k_arr[idx, pos] = k
        tau_arr[idx, pos] = tau
        sigma_arr[idx, pos] = sigma
        if weight_arr is not None:
            weight_arr[idx, pos] = weight
        mask_arr[idx, pos] = 1.0
        return pos

    usecols = ["ticker", "date", "k", "tau", "sigma_final", "vega", "best_bid", "best_offer"]
    k_min = float(np.min(k_grid)) if k_grid is not None else -np.inf
    k_max = float(np.max(k_grid)) if k_grid is not None else np.inf
    q_mny_min = float(getattr(args, "quote_moneyness_min", 0.0) or 0.0)
    q_mny_max = float(getattr(args, "quote_moneyness_max", 0.0) or 0.0)
    if q_mny_min > 0:
        k_min = max(k_min, math.log(q_mny_min))
    if q_mny_max > 0:
        k_max = min(k_max, math.log(q_mny_max))
    tau_min = float(np.min(tau_grid)) if tau_grid is not None else 0.0
    tau_max = float(np.max(tau_grid)) if tau_grid is not None else np.inf
    cache_path = Path(args.quote_cache_path) if getattr(args, "quote_cache_path", "") else None
    cache_key = _quote_cache_key(
        tid=tid,
        input_end_date=in_end,
        target_date=tdate,
        split_code=split_code,
        q=int(args.max_quotes_per_sample),
        k_min=k_min,
        k_max=k_max,
        tau_min=tau_min,
        tau_max=tau_max,
        quotes_csv=args.quotes_csv,
    )
    cache_loaded = False
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached["cache_key"].item()) == cache_key:
            q_k = cached["q_k"].astype(np.float32)
            q_tau = cached["q_tau"].astype(np.float32)
            q_sigma = cached["q_sigma"].astype(np.float32)
            q_vega = cached["q_vega"].astype(np.float32)
            q_spread = cached["q_spread"].astype(np.float32)
            q_m = cached["q_mask"].astype(np.float32)
            p_k = cached["prev_q_k"].astype(np.float32)
            p_tau = cached["prev_q_tau"].astype(np.float32)
            p_sigma = cached["prev_q_sigma"].astype(np.float32)
            p_m = cached["prev_q_mask"].astype(np.float32)
            filter_stats = json.loads(str(cached["filter_stats_json"].item()))
            cache_loaded = True
            print(f"Loaded quote cache: {cache_path}")
    if not cache_loaded:
        # reservoir arrays
        N, Q = len(X), args.max_quotes_per_sample
        q_k = np.zeros((N, Q), dtype=np.float32)
        q_tau = np.zeros((N, Q), dtype=np.float32)
        q_sigma = np.zeros((N, Q), dtype=np.float32)
        q_vega = np.zeros((N, Q), dtype=np.float32)
        q_spread = np.zeros((N, Q), dtype=np.float32)
        q_m = np.zeros((N, Q), dtype=np.float32)
        seen = np.zeros(N, dtype=np.int32)
        fill = np.zeros(N, dtype=np.int32)
        p_k = np.zeros((N, Q), dtype=np.float32)
        p_tau = np.zeros((N, Q), dtype=np.float32)
        p_sigma = np.zeros((N, Q), dtype=np.float32)
        p_m = np.zeros((N, Q), dtype=np.float32)
        seen_prev = np.zeros(N, dtype=np.int32)
        fill_prev = np.zeros(N, dtype=np.int32)
        filter_stats = {
            "quotes_seen": 0,
            "quotes_kept": 0,
            "quotes_outside_grid": 0,
            "effective_k_min": k_min,
            "effective_k_max": k_max,
        }
        for chunk_id, chunk in enumerate(pd.read_csv(args.quotes_csv, usecols=usecols, chunksize=args.quote_chunksize), start=1):
            chunk["ticker"] = chunk["ticker"].astype(str).str.upper().str.strip()
            chunk["date"] = chunk["date"].astype(str)
            keys = chunk["ticker"] + "|" + chunk["date"]
            keep = keys.isin(keys_set)
            if not keep.any():
                continue
            sub = chunk.loc[keep].copy()
            sub["key"] = keys.loc[keep].values

            for row in sub.itertuples(index=False):
                k = float(row.k)
                tau = float(row.tau)
                sigma = float(row.sigma_final)
                if not (np.isfinite(k) and np.isfinite(tau) and np.isfinite(sigma) and tau > 0 and sigma > 0):
                    continue
                if k < k_min or k > k_max or tau < tau_min or tau > tau_max:
                    filter_stats["quotes_outside_grid"] += 1
                    continue

                vega = abs(float(row.vega)) if np.isfinite(row.vega) else 1.0
                if not np.isfinite(vega) or vega <= 1e-12:
                    vega = 1.0

                if np.isfinite(row.best_bid) and np.isfinite(row.best_offer):
                    bid = float(row.best_bid)
                    ask = float(row.best_offer)
                    mid = 0.5 * (bid + ask)
                    rel = (ask - bid) / mid if (ask >= bid and mid > 1e-12) else 0.30
                else:
                    rel = 0.30
                spread_w = float(np.clip(1.0 / (1.0 + (rel / 0.30) ** 2), 0.05, 1.0))

                tgt_idx_list = target_key_to_idx.get(row.key, [])
                if tgt_idx_list:
                    filter_stats["quotes_seen"] += 1
                    for idx in tgt_idx_list:
                        pos = _reservoir_put(q_k, q_tau, q_sigma, q_vega, q_m, seen, fill, idx, k, tau, sigma, vega)
                        if pos >= 0:
                            filter_stats["quotes_kept"] += 1
                            q_spread[idx, pos] = spread_w

                prev_idx_list = prev_key_to_idx.get(row.key, [])
                for idx in prev_idx_list:
                    _reservoir_put(p_k, p_tau, p_sigma, None, p_m, seen_prev, fill_prev, idx, k, tau, sigma, 1.0)

            if chunk_id % 10 == 0:
                print(f"Scanned quote chunks={chunk_id}")

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                cache_key=np.asarray(cache_key),
                q_k=q_k,
                q_tau=q_tau,
                q_sigma=q_sigma,
                q_vega=q_vega,
                q_spread=q_spread,
                q_mask=q_m,
                prev_q_k=p_k,
                prev_q_tau=p_tau,
                prev_q_sigma=p_sigma,
                prev_q_mask=p_m,
                filter_stats_json=np.asarray(json.dumps(filter_stats)),
            )
            print(f"Saved quote cache: {cache_path}")

    valid = q_m.sum(axis=1) >= args.min_quotes_per_sample
    q_w = compute_quote_weights_from_components(q_vega, q_spread, float(args.quote_vega_power))

    def slice_split(code):
        m = valid & (split_code == code)
        return {
            "X": X[m],
            "aux_maps": X_aux[m],
            "context": C[m],
            "ticker_id": tid[m],
            "target_date": tdate[m],
            "q_k": q_k[m],
            "q_tau": q_tau[m],
            "q_sigma": q_sigma[m],
            "q_vega": q_vega[m],
            "q_spread": q_spread[m],
            "q_w": q_w[m],
            "q_mask": q_m[m],
            "prev_q_k": p_k[m],
            "prev_q_tau": p_tau[m],
            "prev_q_sigma": p_sigma[m],
            "prev_q_mask": p_m[m],
        }

    return slice_split(0), slice_split(1), slice_split(2), val_start, filter_stats


def main() -> None:
    args = parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required: {exc}")

    from surface_model import GridDeltaConvNet

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed, torch)
    torch.set_num_threads(max(1, int(args.torch_threads)))
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, int(args.torch_interop_threads)))
    device = choose_device(torch, args.device)

    train_all = load_and_validate(args.surface_train, args.context_train, "train")
    val_all = None
    if bool(args.surface_val) != bool(args.context_val):
        raise ValueError("Provide both --surface-val and --context-val, or neither.")
    if args.surface_val and args.context_val:
        val_all = load_and_validate(args.surface_val, args.context_val, "val")
    test_all = load_and_validate(args.surface_test, args.context_test, "test")

    scaler_payload = json.load(open(args.surface_scalers, "r", encoding="utf-8"))
    ticker_max = max(train_all["ticker_id"].max(), test_all["ticker_id"].max())
    if val_all is not None:
        ticker_max = max(ticker_max, val_all["ticker_id"].max())
    n_tickers = int(ticker_max + 1)
    mean_np, std_np, id_to_ticker = build_scaler_tensors(scaler_payload, n_tickers=n_tickers)

    tau_grid_np = np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32)
    k_grid_np = np.asarray(scaler_payload["k_grid"], dtype=np.float32)
    train_ds, val_ds, test_ds, val_start, quote_filter_stats = prepare_quote_aligned_splits(
        train_all,
        test_all,
        id_to_ticker,
        args,
        val_all=val_all,
        k_grid=k_grid_np,
        tau_grid=tau_grid_np,
    )

    if len(train_ds["X"]) == 0 or len(val_ds["X"]) == 0 or len(test_ds["X"]) == 0:
        raise RuntimeError("No quote-aligned samples. Lower --min-quotes-per-sample.")

    train_sample_w = build_time_decay_weights(
        train_ds["ticker_id"],
        train_ds["target_date"],
        halflife_days=args.time_decay_halflife_days,
        min_weight=args.time_decay_min_weight,
    )
    val_sample_w = np.ones(len(val_ds["X"]), dtype=np.float32)
    test_sample_w = np.ones(len(test_ds["X"]), dtype=np.float32)
    train_ds["sample_w"] = train_sample_w
    val_ds["sample_w"] = val_sample_w
    test_ds["sample_w"] = test_sample_w

    mean_t = torch.tensor(mean_np, device=device)
    std_t = torch.tensor(std_np, device=device)
    k_grid = torch.tensor(k_grid_np, device=device)
    tau_grid = torch.tensor(tau_grid_np, device=device)
    k_span = float(np.max(k_grid_np) - np.min(k_grid_np))
    tau_span = float(np.max(tau_grid_np) - np.min(tau_grid_np))

    def make_loader(ds, shuffle, include_prev=False):
        num_workers = max(0, int(args.dataloader_workers))
        tensors = [
            torch.from_numpy(ds["X"]),
            torch.from_numpy(ds["aux_maps"]),
            torch.from_numpy(ds["context"]),
            torch.from_numpy(ds["ticker_id"]),
            torch.from_numpy(ds["q_k"]),
            torch.from_numpy(ds["q_tau"]),
            torch.from_numpy(ds["q_sigma"]),
            torch.from_numpy(ds["q_w"]),
            torch.from_numpy(ds["q_mask"]),
            torch.from_numpy(ds["sample_w"]),
        ]
        if include_prev:
            tensors.extend(
                [
                    torch.from_numpy(ds["prev_q_k"]),
                    torch.from_numpy(ds["prev_q_tau"]),
                    torch.from_numpy(ds["prev_q_sigma"]),
                    torch.from_numpy(ds["prev_q_mask"]),
                ]
            )
        return DataLoader(
            TensorDataset(*tensors),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            persistent_workers=bool(num_workers),
            drop_last=False,
        )

    tr_dl = make_loader(train_ds, True)
    va_dl = make_loader(val_ds, False)
    te_dl = make_loader(test_ds, False, include_prev=True)

    L, K, M = train_ds["X"].shape[1:]
    context_dim = train_ds["context"].shape[1]
    aux_channels = train_ds["aux_maps"].shape[1]

    model = GridDeltaConvNet(
        lookback=L,
        context_dim=context_dim,
        n_tickers=n_tickers,
        k_size=K,
        m_size=M,
        k_coords=scaler_payload["k_grid"],
        tau_coords=[d / 365.0 for d in scaler_payload["tau_days"]],
        aux_channels=aux_channels,
        emb_dim=args.emb_dim,
        hidden_channels=args.hidden_channels,
        n_blocks=args.n_blocks,
        context_map_channels=args.context_map_channels,
        context_hidden=args.context_hidden,
        dropout=args.dropout,
        use_film=True,
    ).to(device)

    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        print(f"Loaded init checkpoint: {args.init_checkpoint}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_ckpt = outdir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_quote_loss = 0.0
        tr_cal_arb = 0.0
        tr_mny_arb = 0.0
        tr_n = 0
        for xb, ab, cb, tb, kq, tq, sq, wq, mq, sw in tr_dl:
            xb = xb.to(device)
            ab = ab.to(device)
            cb = cb.to(device)
            tb = tb.to(device)
            kq = kq.to(device)
            tq = tq.to(device)
            sq = sq.to(device)
            wq = wq.to(device)
            mq = mq.to(device)
            sw = sw.to(device)
            if args.context_z_clip > 0:
                cb = torch.clamp(cb, -args.context_z_clip, args.context_z_clip)

            _, y_scaled = model(xb, cb, tb, aux_maps=ab)
            y_w = decode_surface_from_scaled(torch, y_scaled, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)

            sig_pred = interpolate_grid_to_quotes_torch(torch, y_w, kq, tq, k_grid, tau_grid, eps=args.epsilon)
            w_eff = wq * sw[:, None]
            if args.normalize_quote_weights_per_sample:
                quote_loss = weighted_huber_loss_per_sample_normalized(
                    torch, sig_pred, sq, w_eff, mq, delta=args.huber_delta, eps=args.epsilon
                )
            else:
                quote_loss = weighted_huber_loss(torch, sig_pred, sq, w_eff, mq, delta=args.huber_delta, eps=args.epsilon)
            smooth_loss = support_weighted_smoothness_loss(torch, y_w, ab, tau_grid, eps=args.epsilon)
            k_curv_loss = k_curvature_regularization(torch, y_w, k_grid, eps=args.epsilon)
            cal_arb_loss = calendar_arb_penalty(torch, y_w, tau_grid, eps=args.epsilon)
            mny_arb_loss = moneyness_arb_penalty(torch, y_w, k_grid, eps=args.epsilon)
            loss = (
                quote_loss
                + args.smoothness_lambda * smooth_loss
                + args.k_curvature_lambda * k_curv_loss
                + args.calendar_arb_lambda * cal_arb_loss
                + args.moneyness_arb_lambda * mny_arb_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = xb.size(0)
            tr_n += bs
            tr_loss += float(loss.item()) * bs
            tr_quote_loss += float(quote_loss.item()) * bs
            tr_cal_arb += float(cal_arb_loss.item()) * bs
            tr_mny_arb += float(mny_arb_loss.item()) * bs

        tr_loss /= max(tr_n, 1)
        tr_quote_loss /= max(tr_n, 1)
        tr_cal_arb /= max(tr_n, 1)
        tr_mny_arb /= max(tr_n, 1)

        model.eval()
        va_loss = 0.0
        va_quote_loss = 0.0
        va_cal_arb = 0.0
        va_mny_arb = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, ab, cb, tb, kq, tq, sq, wq, mq, sw in va_dl:
                xb = xb.to(device)
                ab = ab.to(device)
                cb = cb.to(device)
                tb = tb.to(device)
                kq = kq.to(device)
                tq = tq.to(device)
                sq = sq.to(device)
                wq = wq.to(device)
                mq = mq.to(device)
                if args.context_z_clip > 0:
                    cb = torch.clamp(cb, -args.context_z_clip, args.context_z_clip)

                _, y_scaled = model(xb, cb, tb, aux_maps=ab)
                y_w = decode_surface_from_scaled(torch, y_scaled, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)

                sig_pred = interpolate_grid_to_quotes_torch(torch, y_w, kq, tq, k_grid, tau_grid, eps=args.epsilon)
                if args.normalize_quote_weights_per_sample:
                    quote_loss = weighted_huber_loss_per_sample_normalized(
                        torch, sig_pred, sq, wq, mq, delta=args.huber_delta, eps=args.epsilon
                    )
                else:
                    quote_loss = weighted_huber_loss(torch, sig_pred, sq, wq, mq, delta=args.huber_delta, eps=args.epsilon)
                cal_arb_loss = calendar_arb_penalty(torch, y_w, tau_grid, eps=args.epsilon)
                mny_arb_loss = moneyness_arb_penalty(torch, y_w, k_grid, eps=args.epsilon)
                loss = (
                    quote_loss
                    + args.smoothness_lambda * support_weighted_smoothness_loss(torch, y_w, ab, tau_grid, eps=args.epsilon)
                    + args.k_curvature_lambda * k_curvature_regularization(torch, y_w, k_grid, eps=args.epsilon)
                    + args.calendar_arb_lambda * cal_arb_loss
                    + args.moneyness_arb_lambda * mny_arb_loss
                )

                bs = xb.size(0)
                va_n += bs
                va_loss += float(loss.item()) * bs
                va_quote_loss += float(quote_loss.item()) * bs
                va_cal_arb += float(cal_arb_loss.item()) * bs
                va_mny_arb += float(mny_arb_loss.item()) * bs

        va_loss /= max(va_n, 1)
        va_quote_loss /= max(va_n, 1)
        va_cal_arb /= max(va_n, 1)
        va_mny_arb /= max(va_n, 1)
        history.append(
            {
                "epoch": epoch,
                "train_total_loss": tr_loss,
                "train_quote_loss": tr_quote_loss,
                "train_calendar_arb_loss": tr_cal_arb,
                "train_moneyness_arb_loss": tr_mny_arb,
                "val_total_loss": va_loss,
                "val_quote_loss": va_quote_loss,
                "val_calendar_arb_loss": va_cal_arb,
                "val_moneyness_arb_loss": va_mny_arb,
            }
        )
        print(
            f"Epoch {epoch:03d} "
            f"train_total={tr_loss:.6f} train_quote={tr_quote_loss:.6f} "
            f"train_cal_arb={tr_cal_arb:.6f} train_mny_arb={tr_mny_arb:.6f} "
            f"val_total={va_loss:.6f} val_quote={va_quote_loss:.6f} "
            f"val_cal_arb={va_cal_arb:.6f} val_mny_arb={va_mny_arb:.6f}"
        )

        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state_dict": model.state_dict(), "config": vars(args)}, best_ckpt)

    ck = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    sum_se_m = sum_se_p = 0.0
    sum_ae_m = sum_ae_p = 0.0
    n_q = 0

    per = {
        id_to_ticker[i]: {"n": 0, "se_m": 0.0, "se_p": 0.0, "ae_m": 0.0, "ae_p": 0.0}
        for i in range(n_tickers)
    }

    with torch.no_grad():
        for xb, ab, cb, tb, kq, tq, sq, wq, mq, sw, pk, pt, ps, pm in te_dl:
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
            if args.context_z_clip > 0:
                cb = torch.clamp(cb, -args.context_z_clip, args.context_z_clip)

            _, y_scaled = model(xb, cb, tb, aux_maps=ab)
            y_w = decode_surface_from_scaled(torch, y_scaled, tb, mean_t, std_t, scaler_payload, eps=args.epsilon)

            sig_m = interpolate_grid_to_quotes_torch(torch, y_w, kq, tq, k_grid, tau_grid, eps=args.epsilon)
            sig_p = interpolate_prev_quotes_to_targets_torch(
                torch,
                pk,
                pt,
                ps,
                pm,
                kq,
                tq,
                k_span=k_span,
                tau_span=tau_span,
                eps=args.epsilon,
            )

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

    metrics = {
        "config": vars(args),
        "device": device,
        "split": {
            "val_start_date": val_start,
            "n_train_samples": int(len(train_ds["X"])),
            "n_val_samples": int(len(val_ds["X"])),
            "n_test_samples": int(len(test_ds["X"])),
        },
        "quote_filter_stats": quote_filter_stats,
        "history": history,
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

    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(outdir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print("\nTraining finished.")
    print(f"Best checkpoint: {best_ckpt}")
    print(f"Metrics:         {outdir / 'metrics.json'}")
    print(f"Test quote RMSE (model):       {rmse_m:.6f}")
    print(f"Test quote RMSE (persistence): {rmse_p:.6f}")


if __name__ == "__main__":
    main()
