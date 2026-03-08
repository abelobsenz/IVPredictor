#!/usr/bin/env python3
"""Streamlit UI for latest saved evaluation stats."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_paths import ARTIFACTS_SEARCH_ROOT_DEFAULT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--artifacts-dir", default=ARTIFACTS_SEARCH_ROOT_DEFAULT)
    return p.parse_known_args()[0]


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _is_compatible_stats(obj: dict[str, Any]) -> bool:
    return isinstance(obj.get("test_quote_metrics"), dict) and isinstance(obj.get("test_quote_metrics_per_ticker"), dict)


def _has_quote_ridge_schema(obj: dict[str, Any]) -> bool:
    q = obj.get("test_quote_metrics")
    return isinstance(q, dict) and "quote_ridge_rmse_iv" in q


def _find_latest_stats(artifacts_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates = sorted(artifacts_dir.rglob("metrics*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    legacy_match: tuple[Path, dict[str, Any]] | None = None
    for p in candidates:
        obj = _load_json(p)
        if obj is None or not _is_compatible_stats(obj):
            continue
        if _has_quote_ridge_schema(obj):
            return p, obj
        if legacy_match is None:
            legacy_match = (p, obj)
    if legacy_match is not None:
        raise FileNotFoundError(
            f"Only legacy metrics were found under {artifacts_dir}. Re-run evaluation to produce quote-ridge metrics."
        )
    raise FileNotFoundError(f"No compatible quote-ridge stats JSON found under {artifacts_dir}")


def _normalize_overall(stats: dict[str, Any]) -> dict[str, float]:
    q = stats["test_quote_metrics"]
    if "quote_ridge_rmse_iv" not in q:
        raise KeyError("Quote-ridge metrics are required for this UI.")
    return {
        "n_quotes": int(q.get("n_quotes", 0)),
        "model_rmse_iv": float(q.get("model_rmse_iv", np.nan)),
        "quote_ridge_rmse_iv": float(q.get("quote_ridge_rmse_iv", np.nan)),
        "persistence_rmse_iv": float(q.get("persistence_rmse_iv", np.nan)),
        "model_mae_iv": float(q.get("model_mae_iv", np.nan)),
        "quote_ridge_mae_iv": float(q.get("quote_ridge_mae_iv", np.nan)),
        "persistence_mae_iv": float(q.get("persistence_mae_iv", np.nan)),
        "model_vs_persistence_improvement_pct": float(q.get("model_vs_persistence_improvement_pct", np.nan)),
        "model_vs_quote_ridge_improvement_pct": float(q.get("model_vs_quote_ridge_improvement_pct", np.nan)),
        "quote_ridge_vs_persistence_improvement_pct": float(
            q.get("quote_ridge_vs_persistence_improvement_pct", np.nan)
        ),
    }


def _normalize_per_ticker(stats: dict[str, Any]) -> dict[str, dict[str, float]]:
    src = stats["test_quote_metrics_per_ticker"]
    out: dict[str, dict[str, float]] = {}
    for tk, d in src.items():
        if "quote_ridge_rmse_iv" not in d:
            raise KeyError(f"Quote-ridge metrics are required for ticker {tk}.")
        out[tk] = {
            "n_quotes": int(d.get("n_quotes", 0)),
            "model_rmse_iv": float(d.get("model_rmse_iv", np.nan)),
            "quote_ridge_rmse_iv": float(d.get("quote_ridge_rmse_iv", np.nan)),
            "persistence_rmse_iv": float(d.get("persistence_rmse_iv", np.nan)),
            "model_mae_iv": float(d.get("model_mae_iv", np.nan)),
            "quote_ridge_mae_iv": float(d.get("quote_ridge_mae_iv", np.nan)),
            "persistence_mae_iv": float(d.get("persistence_mae_iv", np.nan)),
            "model_vs_persistence_improvement_pct": float(d.get("model_vs_persistence_improvement_pct", np.nan)),
            "model_vs_quote_ridge_improvement_pct": float(d.get("model_vs_quote_ridge_improvement_pct", np.nan)),
            "quote_ridge_vs_persistence_improvement_pct": float(
                d.get("quote_ridge_vs_persistence_improvement_pct", np.nan)
            ),
        }
    if not out:
        raise KeyError("No compatible per-ticker rows found.")
    return out


def _load_optional_bin_report(stats_path: Path) -> dict[str, Any] | None:
    run_dir = stats_path.parent
    candidates = [
        run_dir / "error_by_tenor_moneyness.json",
        run_dir / "error_bins.json",
        run_dir / "rmse_error_bins.json",
    ]
    for p in candidates:
        if p.exists():
            obj = _load_json(p)
            if not isinstance(obj, dict) or "by_ticker" not in obj:
                continue
            by_ticker = obj.get("by_ticker", {})
            sample = next(iter(by_ticker.values()), {}) if isinstance(by_ticker, dict) else {}
            if isinstance(sample, dict) and "quote_ridge_rmse" in sample:
                obj["_path"] = str(p)
                return obj
    return None


def _load_optional_surface_snapshot(stats_path: Path) -> dict[str, Any] | None:
    run_dir = stats_path.parent
    candidates = [
        run_dir / "iv_surface_timeseries_all.json",
        run_dir / "iv_surface_timeseries_latest.json",
        run_dir / "iv_surface_snapshot_latest.json",
        run_dir / "surface_snapshot_latest.json",
    ]
    for p in candidates:
        if p.exists():
            obj = _load_json(p)
            if isinstance(obj, dict) and "snapshots" in obj:
                obj["_path"] = str(p)
                return obj
    return None


def _load_optional_arbitrage_report(stats_path: Path) -> dict[str, Any] | None:
    run_dir = stats_path.parent
    candidates = [
        run_dir / "arbitrage_stats.json",
        run_dir / "tuned2_tuned3_arbitrage_report.json",
    ]
    for p in candidates:
        if p.exists():
            obj = _load_json(p)
            if isinstance(obj, dict):
                obj["_path"] = str(p)
                return obj
    return None


def _parse_float_list(values: list[Any]) -> list[float]:
    out: list[float] = []
    for v in values:
        try:
            out.append(float(v))
        except Exception:
            out.append(np.nan)
    return out


def _surface_overlay_figure(
    z_pred: np.ndarray,
    z_act: np.ndarray,
    x_vals: list[float],
    y_vals: list[float],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    zaxis_title: str,
) -> go.Figure:
    zmin = float(np.nanmin(np.concatenate([z_pred.ravel(), z_act.ravel()])))
    zmax = float(np.nanmax(np.concatenate([z_pred.ravel(), z_act.ravel()])))
    zpad = max((zmax - zmin) * 0.05, 1e-4)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            z=z_act,
            x=x_vals,
            y=y_vals,
            colorscale=((0.0, "#1f77b4"), (1.0, "#1f77b4")),
            showscale=False,
            opacity=0.88,
            name="Actual Tomorrow Surface",
            hovertemplate="Actual tomorrow<br>Tenor: %{x:.0f}d<br>Log-moneyness: %{y:.3f}<br>IV: %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Surface(
            z=z_pred,
            x=x_vals,
            y=y_vals,
            colorscale=((0.0, "#d62728"), (1.0, "#d62728")),
            showscale=False,
            opacity=0.45,
            name="Predicted Tomorrow Surface",
            contours=dict(z=dict(show=True, usecolormap=False, color="rgba(255,255,255,0.7)", width=2, highlight=False)),
            hovertemplate="Predicted tomorrow<br>Tenor: %{x:.0f}d<br>Log-moneyness: %{y:.3f}<br>IV: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        scene=dict(
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            zaxis_title=zaxis_title,
            zaxis=dict(range=[zmin - zpad, zmax + zpad]),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=520,
    )
    return fig


def _parse_tenor_value(v: Any) -> float:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().lower()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return np.nan
    try:
        return float(m.group(0))
    except Exception:
        return np.nan


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)

    st.set_page_config(page_title="Latest Run Stats", layout="wide")
    st.title("Latest Run Evaluation")
    st.caption("Primary metric is quote-space IV error. Surface views below are qualitative diagnostics only.")

    try:
        stats_path, metrics = _find_latest_stats(artifacts_dir)
        overall = _normalize_overall(metrics)
        per_ticker = _normalize_per_ticker(metrics)
        bin_report = _load_optional_bin_report(stats_path)
        surf_snap = _load_optional_surface_snapshot(stats_path)
        arb_report = _load_optional_arbitrage_report(stats_path)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    stat = stats_path.stat()
    created_ts = getattr(stat, "st_birthtime", stat.st_mtime)
    modified_ts = stat.st_mtime

    st.sidebar.subheader("Resolved Stats Artifact")
    st.sidebar.code(str(stats_path))
    st.sidebar.write(f"Created: `{_fmt_ts(created_ts)}`")
    st.sidebar.write(f"Modified: `{_fmt_ts(modified_ts)}`")
    st.sidebar.write(f"Artifact name: `{stats_path.name}`")
    if bin_report is not None:
        st.sidebar.write(f"Error bins: `{Path(bin_report['_path']).name}`")
    if surf_snap is not None:
        st.sidebar.write(f"3D surfaces: `{Path(surf_snap['_path']).name}`")
    if arb_report is not None:
        st.sidebar.write(f"Arb stats: `{Path(arb_report['_path']).name}`")
    ridge_meta = metrics.get("quote_ridge_baseline", {})
    if isinstance(ridge_meta, dict) and ridge_meta:
        st.sidebar.write(f"Quote Ridge baseline lambda: `{float(ridge_meta.get('selected_lambda', np.nan))}`")
        st.sidebar.write(f"Quote Ridge train quotes: `{int(ridge_meta.get('train_quotes_total', 0)):,}`")
        if int(ridge_meta.get("val_quotes_total", 0)) > 0:
            st.sidebar.write(f"Quote Ridge val quotes: `{int(ridge_meta.get('val_quotes_total', 0)):,}`")

    st.subheader("Quote-Level IV Error")
    cols = st.columns(8)
    cols[0].metric("ConvNet RMSE", f"{overall.get('model_rmse_iv', np.nan):.6f}")
    cols[1].metric("Quote Ridge RMSE", f"{overall.get('quote_ridge_rmse_iv', np.nan):.6f}")
    cols[2].metric("Persistence RMSE", f"{overall.get('persistence_rmse_iv', np.nan):.6f}")
    cols[3].metric("ConvNet MAE", f"{overall.get('model_mae_iv', np.nan):.6f}")
    cols[4].metric("Quote Ridge MAE", f"{overall.get('quote_ridge_mae_iv', np.nan):.6f}")
    cols[5].metric("Persistence MAE", f"{overall.get('persistence_mae_iv', np.nan):.6f}")
    cols[6].metric("ConvNet vs Persistence", f"{overall.get('model_vs_persistence_improvement_pct', np.nan):.2f}%")
    cols[7].metric("Quotes", f"{int(overall.get('n_quotes', 0)):,}")

    rows = []
    for tk, d in sorted(per_ticker.items()):
        rows.append(
            {
                "ticker": tk,
                "n_quotes": int(d.get("n_quotes", 0)),
                "model_rmse": float(d.get("model_rmse_iv", np.nan)),
                "quote_ridge_rmse": float(d.get("quote_ridge_rmse_iv", np.nan)),
                "persistence_rmse": float(d.get("persistence_rmse_iv", np.nan)),
                "model_mae": float(d.get("model_mae_iv", np.nan)),
                "quote_ridge_mae": float(d.get("quote_ridge_mae_iv", np.nan)),
                "persistence_mae": float(d.get("persistence_mae_iv", np.nan)),
                "model_vs_persistence_pct": float(d.get("model_vs_persistence_improvement_pct", np.nan)),
                "model_vs_quote_ridge_pct": float(d.get("model_vs_quote_ridge_improvement_pct", np.nan)),
                "quote_ridge_vs_persistence_pct": float(d.get("quote_ridge_vs_persistence_improvement_pct", np.nan)),
            }
        )
    df = pd.DataFrame(rows).sort_values("model_vs_persistence_pct", ascending=False)

    st.subheader("Per-Ticker Quote Metrics")
    fmt = {col: "{:.6f}" for col in df.columns if col.endswith("_rmse") or col.endswith("_mae")}
    fmt.update({col: "{:.2f}%" for col in df.columns if col.endswith("_pct")})
    fmt["n_quotes"] = "{:,.0f}"
    st.dataframe(df.style.format(fmt), use_container_width=True, hide_index=True)

    st.subheader("Benchmark Ladder")
    st.bar_chart(
        df.set_index("ticker")[["model_rmse", "quote_ridge_rmse", "persistence_rmse"]],
        use_container_width=True,
    )

    tab_error, tab_arb, tab_surface = st.tabs(["Error By Tenor / Moneyness", "Arbitrage", "Tomorrow Surface 3D"])

    with tab_arb:
        if arb_report is None:
            st.info("No arbitrage sidecar found for this run.")
        else:
            st.subheader("Arbitrage Stats")
            ov = arb_report.get("overall", {})
            if not ov and "raw" in arb_report and "after_projection" in arb_report:
                ov = {
                    "raw_calendar_violations": arb_report["raw"].get("calendar_violations", 0),
                    "raw_calendar_violation_frac": arb_report["raw"].get("calendar_violation_frac", 0.0),
                    "raw_nonpositive_frac": arb_report["raw"].get("nonpositive_frac", 0.0),
                    "raw_butterfly_violations": arb_report["raw"].get("butterfly_violations", 0),
                    "raw_butterfly_violation_frac": arb_report["raw"].get("butterfly_violation_frac", 0.0),
                }
            a1, a2, a3 = st.columns(3)
            a1.metric("Raw Calendar Violations", f"{int(ov.get('raw_calendar_violations', 0)):,}")
            a2.metric("Raw Calendar Violation %", f"{100.0 * float(ov.get('raw_calendar_violation_frac', 0.0)):.4f}%")
            a3.metric("Raw Non-Positive %", f"{100.0 * float(ov.get('raw_nonpositive_frac', 0.0)):.4f}%")
            b1, b2 = st.columns(2)
            b1.metric("Raw Butterfly Violations", f"{int(ov.get('raw_butterfly_violations', 0)):,}")
            b2.metric("Raw Butterfly Violation %", f"{100.0 * float(ov.get('raw_butterfly_violation_frac', 0.0)):.4f}%")

    with tab_error:
        if bin_report is None:
            st.info("No saved tenor/moneyness bin artifact found for this run folder.")
        else:
            st.subheader("Error By Tenor / Moneyness")
            ticker_choices = sorted(per_ticker.keys()) if per_ticker else sorted(bin_report.get("by_ticker", {}).keys())
            ticker = st.selectbox("Ticker", ticker_choices, index=0, key="err_ticker")
            b = bin_report["by_ticker"].get(ticker)
            if not b:
                st.warning(f"No bin data for {ticker}.")
            else:
                tau_raw = bin_report.get("tau_days", bin_report.get("tau_days_labels", []))
                tau_vals = np.array([_parse_tenor_value(x) for x in list(tau_raw)], dtype=float)
                tau_order = np.argsort(tau_vals)
                tau_vals = tau_vals[tau_order]
                tau_labels = [f"{int(x)}d" if np.isfinite(x) else "NA" for x in tau_vals]

                if "k_bin_edges" in bin_report and len(bin_report["k_bin_edges"]) >= 2:
                    k_edges = np.array(_parse_float_list(list(bin_report["k_bin_edges"])), dtype=float)
                    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
                else:
                    k_centers = np.array(_parse_float_list(list(bin_report.get("k_bin_labels", []))), dtype=float)
                mny_vals = np.exp(k_centers)
                mny_order = np.argsort(mny_vals)
                mny_vals = mny_vals[mny_order]
                mny_labels = [f"{x:.2f}x" if np.isfinite(x) else "NA" for x in mny_vals]

                series_specs = [
                    ("model", "ConvNet"),
                    ("quote_ridge", "Quote Ridge"),
                    ("persistence", "Persistence"),
                ]

                by_tenor = {}
                by_moneyness = {}
                heatmaps = {}
                for key, label in series_specs:
                    ten = np.array(_parse_float_list(b.get(f"by_tenor_{key}_rmse", [])), dtype=float)
                    mon = np.array(_parse_float_list(b.get(f"by_moneyness_{key}_rmse", [])), dtype=float)
                    hm = np.array(b.get(f"{key}_rmse", []), dtype=float) if f"{key}_rmse" in b else np.empty((0, 0))
                    if len(ten) == len(tau_order):
                        ten = ten[tau_order]
                    if len(mon) == len(mny_order):
                        mon = mon[mny_order]
                    if hm.ndim == 2:
                        if hm.shape[1] == len(tau_order):
                            hm = hm[:, tau_order]
                        if hm.shape[0] == len(mny_order):
                            hm = hm[mny_order, :]
                    by_tenor[label] = ten
                    by_moneyness[label] = mon
                    heatmaps[label] = hm

                st.markdown("**Selectable Cross Sections**")
                s1, s2 = st.columns(2)
                with s1:
                    selected_tau = st.selectbox("RMSE by Moneyness at Tenor", tau_labels, index=0, key=f"err_tau_slice_{ticker}")
                    tau_idx = tau_labels.index(selected_tau)
                    tau_slice_df = pd.DataFrame({"moneyness_K_over_F": mny_labels})
                    for label, hm in heatmaps.items():
                        if hm.size:
                            tau_slice_df[label] = hm[:, tau_idx]
                    st.line_chart(tau_slice_df.set_index("moneyness_K_over_F"), use_container_width=True)
                with s2:
                    default_m_idx = int(np.argmin(np.abs(mny_vals - 1.0))) if len(mny_vals) else 0
                    selected_mny = st.selectbox("RMSE by Tenor at Moneyness", mny_labels, index=default_m_idx, key=f"err_mny_slice_{ticker}")
                    mny_idx = mny_labels.index(selected_mny)
                    mny_slice_df = pd.DataFrame({"tenor_days_num": tau_vals})
                    for label, hm in heatmaps.items():
                        if hm.size:
                            mny_slice_df[label] = hm[mny_idx, :]
                    st.line_chart(mny_slice_df.set_index("tenor_days_num"), use_container_width=True)
                st.caption("These views are slices of the saved tenor/moneyness error grid.")

                st.markdown("**Heatmap Tables (Rows: moneyness bins, Cols: tenor)**")
                selected_heatmap = st.selectbox("Heatmap Method", [label for _, label in series_specs], index=0, key=f"err_heatmap_method_{ticker}")
                selected_baseline = st.selectbox("Improvement Baseline", ["Quote Ridge", "Persistence"], index=1, key=f"err_heatmap_baseline_{ticker}")
                hm_model = heatmaps["ConvNet"]
                hm_selected = heatmaps[selected_heatmap]
                hm_baseline = heatmaps[selected_baseline]
                hm_i = hm_baseline - hm_model
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.caption(f"{selected_heatmap} RMSE")
                    df_hm_m = pd.DataFrame(hm_selected, index=mny_labels, columns=tau_vals)
                    df_hm_m.columns = [f"{int(x)}d" for x in df_hm_m.columns]
                    st.dataframe(df_hm_m.style.background_gradient(cmap="RdYlGn_r", axis=None).format("{:.3f}", na_rep=""), use_container_width=True, height=380)
                with c2:
                    st.caption(f"{selected_baseline} RMSE")
                    df_hm_p = pd.DataFrame(hm_baseline, index=mny_labels, columns=tau_vals)
                    df_hm_p.columns = [f"{int(x)}d" for x in df_hm_p.columns]
                    st.dataframe(df_hm_p.style.background_gradient(cmap="RdYlGn_r", axis=None).format("{:.3f}", na_rep=""), use_container_width=True, height=380)
                with c3:
                    st.caption(f"Improvement ({selected_baseline} - ConvNet)")
                    lim = float(np.nanmax(np.abs(hm_i))) if np.isfinite(np.nanmax(np.abs(hm_i))) else 1.0
                    df_hm_i = pd.DataFrame(hm_i, index=mny_labels, columns=tau_vals)
                    df_hm_i.columns = [f"{int(x)}d" for x in df_hm_i.columns]
                    st.dataframe(df_hm_i.style.background_gradient(cmap="RdYlGn", axis=None, vmin=-lim, vmax=lim).format("{:.3f}", na_rep=""), use_container_width=True, height=380)

    with tab_surface:
        st.subheader("Tomorrow Surface 3D")
        st.caption("This is a qualitative ConvNet surface snapshot, not a benchmark error panel.")
        ticker_choices = sorted(per_ticker.keys())
        if not ticker_choices:
            st.info("No ticker metrics found for this run.")
            return
        ticker = st.selectbox("Ticker", ticker_choices, index=0, key="surf_ticker")
        if surf_snap is None:
            st.info("No saved 3D IV surface snapshot found for this run folder.")
        else:
            snap = surf_snap.get("snapshots", {}).get(ticker)
            if not snap:
                st.info(f"No 3D snapshot available for {ticker}.")
            else:
                if isinstance(snap, list):
                    if len(snap) == 0:
                        st.info(f"No dated 3D snapshots available for {ticker}.")
                        return
                    date_labels = [f"{row.get('target_date', '?')} (from {row.get('input_end_date', '?')})" for row in snap]
                    selected_label = st.select_slider("Tomorrow Surface Date", options=date_labels, value=date_labels[-1])
                    snap = snap[date_labels.index(selected_label)]

                st.caption(
                    f"Forecast made from entry date {snap.get('input_end_date')} against realized next-day target {snap.get('target_date')}"
                )
                x_tenor = [float(v) for v in surf_snap.get("tau_days", [])]
                y_k = [float(v) for v in surf_snap.get("k_grid_log_moneyness", [])]
                z_pred = np.array(snap.get("pred_iv_surface", []), dtype=float)
                z_act = np.array(snap.get("actual_iv_surface", []), dtype=float)
                z_support = np.array(snap.get("support_score_surface", []), dtype=float)
                support_threshold = float(surf_snap.get("support_threshold", 0.05))
                if z_support.shape == z_pred.shape:
                    supported = np.isfinite(z_support) & (z_support >= support_threshold)
                    z_pred = np.where(supported, z_pred, np.nan)
                    z_act = np.where(supported, z_act, np.nan)
                if z_pred.size and z_act.size:
                    st.plotly_chart(
                        _surface_overlay_figure(
                            z_pred,
                            z_act,
                            x_tenor,
                            y_k,
                            "ConvNet vs Actual Tomorrow IV Surface",
                            xaxis_title="Tenor Days",
                            yaxis_title="Log-Moneyness ln(K/F)",
                            zaxis_title="IV",
                        ),
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
