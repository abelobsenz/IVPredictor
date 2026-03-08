#!/usr/bin/env python3
"""Quote-space ridge autoregression baseline for next-day IV prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage08_train_surface_model import (
    decode_surface_from_scaled,
    interpolate_grid_to_quotes_torch,
    interpolate_prev_quotes_to_targets_torch,
)


@dataclass(frozen=True)
class QuoteRidgeTickerModel:
    weights: np.ndarray
    train_quotes: int
    val_quotes: int
    val_rmse: float
    val_mae: float


@dataclass(frozen=True)
class QuoteRidgeBaselineModel:
    feature_names: tuple[str, ...]
    lag_count: int
    lambda_grid: np.ndarray
    selected_lambda: float
    k_span: float
    tau_span: float
    ticker_models: dict[int, QuoteRidgeTickerModel]


def _build_feature_names(lag_count: int) -> tuple[str, ...]:
    return (
        "intercept",
        *[f"lag_surface_iv_{idx + 1}" for idx in range(lag_count)],
        "quote_persistence_iv",
        "k",
        "tau",
        "k_tau",
    )


def _compute_lag_surface_quote_iv(
    torch,
    *,
    x_scaled: np.ndarray,
    ticker_idx: np.ndarray,
    q_k: np.ndarray,
    q_tau: np.ndarray,
    mean_np: np.ndarray,
    std_np: np.ndarray,
    scaler_payload: dict,
    eps: float,
    batch_size: int = 512,
) -> np.ndarray:
    n_samples, lag_count, _, _ = x_scaled.shape
    n_quotes = q_k.shape[1]
    out = np.zeros((n_samples, n_quotes, lag_count), dtype=np.float32)
    mean_t = torch.from_numpy(mean_np.astype(np.float32))
    std_t = torch.from_numpy(std_np.astype(np.float32))
    k_grid = torch.tensor(np.asarray(scaler_payload["k_grid"], dtype=np.float32))
    tau_grid = torch.tensor(np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32))

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        tid_t = torch.from_numpy(ticker_idx[start:end].astype(np.int64))
        kq_t = torch.from_numpy(q_k[start:end].astype(np.float32))
        tq_t = torch.from_numpy(q_tau[start:end].astype(np.float32))
        x_t = torch.from_numpy(x_scaled[start:end].astype(np.float32))
        for lag_idx in range(lag_count):
            w_t = decode_surface_from_scaled(
                torch,
                x_t[:, lag_idx, :, :],
                tid_t,
                mean_t,
                std_t,
                scaler_payload,
                eps=eps,
            )
            sig_t = interpolate_grid_to_quotes_torch(torch, w_t, kq_t, tq_t, k_grid, tau_grid, eps=eps)
            out[start:end, :, lag_idx] = sig_t.cpu().numpy().astype(np.float32)
    return out


def _build_feature_tensor(
    torch,
    *,
    ds: dict[str, np.ndarray],
    mean_np: np.ndarray,
    std_np: np.ndarray,
    scaler_payload: dict,
    eps: float,
) -> tuple[np.ndarray, float, float]:
    lag_iv = _compute_lag_surface_quote_iv(
        torch,
        x_scaled=ds["X"],
        ticker_idx=ds["ticker_id"],
        q_k=ds["q_k"],
        q_tau=ds["q_tau"],
        mean_np=mean_np,
        std_np=std_np,
        scaler_payload=scaler_payload,
        eps=eps,
    )
    k_span = float(np.max(scaler_payload["k_grid"]) - np.min(scaler_payload["k_grid"]))
    tau_grid = np.asarray([d / 365.0 for d in scaler_payload["tau_days"]], dtype=np.float32)
    tau_span = float(np.max(tau_grid) - np.min(tau_grid))
    quote_persistence = interpolate_prev_quotes_to_targets_torch(
        torch,
        torch.from_numpy(ds["prev_q_k"].astype(np.float32)),
        torch.from_numpy(ds["prev_q_tau"].astype(np.float32)),
        torch.from_numpy(ds["prev_q_sigma"].astype(np.float32)),
        torch.from_numpy(ds["prev_q_mask"].astype(np.float32)),
        torch.from_numpy(ds["q_k"].astype(np.float32)),
        torch.from_numpy(ds["q_tau"].astype(np.float32)),
        k_span,
        tau_span,
        eps=eps,
    ).cpu().numpy().astype(np.float32)

    features = np.concatenate(
        [
            np.ones((*lag_iv.shape[:2], 1), dtype=np.float32),
            lag_iv,
            quote_persistence[..., None],
            ds["q_k"].astype(np.float32)[..., None],
            ds["q_tau"].astype(np.float32)[..., None],
            (ds["q_k"].astype(np.float32) * ds["q_tau"].astype(np.float32))[..., None],
        ],
        axis=2,
    )
    return features, k_span, tau_span


def _flatten_by_ticker(
    *,
    features: np.ndarray,
    q_sigma: np.ndarray,
    q_mask: np.ndarray,
    ticker_idx: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for tid in sorted({int(x) for x in ticker_idx.tolist()}):
        sample_mask = ticker_idx == tid
        if not np.any(sample_mask):
            continue
        feat_t = features[sample_mask]
        sig_t = q_sigma[sample_mask]
        mask_t = q_mask[sample_mask] > 0
        if not np.any(mask_t):
            continue
        x_flat = feat_t[mask_t]
        y_flat = sig_t[mask_t]
        out[tid] = (x_flat.astype(np.float64, copy=False), y_flat.astype(np.float64, copy=False))
    return out


def _solve_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    xtx = x.T @ x
    xty = x.T @ y
    reg = np.eye(x.shape[1], dtype=np.float64) * float(lam)
    reg[0, 0] = 0.0
    return np.linalg.solve(xtx + reg, xty)


def fit_quote_ridge_baseline(
    torch,
    *,
    train_ds: dict[str, np.ndarray],
    val_ds: dict[str, np.ndarray] | None,
    mean_np: np.ndarray,
    std_np: np.ndarray,
    scaler_payload: dict,
    eps: float = 1e-8,
    lambda_grid: tuple[float, ...] = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> QuoteRidgeBaselineModel:
    feature_names = _build_feature_names(int(train_ds["X"].shape[1]))
    train_features, k_span, tau_span = _build_feature_tensor(
        torch,
        ds=train_ds,
        mean_np=mean_np,
        std_np=std_np,
        scaler_payload=scaler_payload,
        eps=eps,
    )
    train_flat = _flatten_by_ticker(
        features=train_features,
        q_sigma=train_ds["q_sigma"],
        q_mask=train_ds["q_mask"],
        ticker_idx=train_ds["ticker_id"],
    )

    val_features = None
    val_flat: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if val_ds is not None and len(val_ds["X"]):
        val_features, _, _ = _build_feature_tensor(
            torch,
            ds=val_ds,
            mean_np=mean_np,
            std_np=std_np,
            scaler_payload=scaler_payload,
            eps=eps,
        )
        val_flat = _flatten_by_ticker(
            features=val_features,
            q_sigma=val_ds["q_sigma"],
            q_mask=val_ds["q_mask"],
            ticker_idx=val_ds["ticker_id"],
        )

    lambda_grid_np = np.asarray(lambda_grid, dtype=np.float64)
    selected_lambda = float(lambda_grid_np[0])
    best_rmse = float("inf")
    best_weights: dict[int, np.ndarray] = {}

    for lam in lambda_grid_np:
        weights_by_ticker: dict[int, np.ndarray] = {}
        se = 0.0
        n = 0
        for tid, (x_t, y_t) in train_flat.items():
            weights = _solve_ridge(x_t, y_t, float(lam))
            weights_by_ticker[tid] = weights
            if tid in val_flat:
                x_val, y_val = val_flat[tid]
                pred = x_val @ weights
                err = pred - y_val
                se += float(np.dot(err, err))
                n += int(len(err))
        rmse = float(np.sqrt(se / max(n, 1))) if n > 0 else float(lam)
        if rmse < best_rmse:
            best_rmse = rmse
            selected_lambda = float(lam)
            best_weights = weights_by_ticker

    ticker_models: dict[int, QuoteRidgeTickerModel] = {}
    for tid, (x_t, y_t) in train_flat.items():
        weights = best_weights.get(tid)
        if weights is None:
            weights = _solve_ridge(x_t, y_t, selected_lambda)
        if tid in val_flat:
            x_val, y_val = val_flat[tid]
            pred = x_val @ weights
            err = pred - y_val
            val_rmse = float(np.sqrt(np.mean(err * err)))
            val_mae = float(np.mean(np.abs(err)))
            val_quotes = int(len(err))
        else:
            val_rmse = float("nan")
            val_mae = float("nan")
            val_quotes = 0
        ticker_models[tid] = QuoteRidgeTickerModel(
            weights=weights.astype(np.float64),
            train_quotes=int(len(y_t)),
            val_quotes=val_quotes,
            val_rmse=val_rmse,
            val_mae=val_mae,
        )

    return QuoteRidgeBaselineModel(
        feature_names=feature_names,
        lag_count=int(train_ds["X"].shape[1]),
        lambda_grid=lambda_grid_np,
        selected_lambda=selected_lambda,
        k_span=k_span,
        tau_span=tau_span,
        ticker_models=ticker_models,
    )


def predict_quote_ridge_baseline(
    torch,
    *,
    model: QuoteRidgeBaselineModel,
    ds: dict[str, np.ndarray],
    mean_np: np.ndarray,
    std_np: np.ndarray,
    scaler_payload: dict,
    eps: float = 1e-8,
) -> np.ndarray:
    features, _, _ = _build_feature_tensor(
        torch,
        ds=ds,
        mean_np=mean_np,
        std_np=std_np,
        scaler_payload=scaler_payload,
        eps=eps,
    )
    pred = np.zeros_like(ds["q_sigma"], dtype=np.float32)
    for idx in range(len(ds["ticker_id"])):
        tid = int(ds["ticker_id"][idx])
        sub = model.ticker_models.get(tid)
        if sub is None:
            fallback = 1 + model.lag_count
            pred[idx] = np.maximum(features[idx, :, fallback], eps)
            continue
        pred[idx] = np.maximum(features[idx] @ sub.weights, eps).astype(np.float32)
    return pred
