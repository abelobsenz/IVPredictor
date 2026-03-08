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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--artifacts-dir", default="artifacts")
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
    return (
        isinstance(obj.get("test_quote_metrics"), dict)
        and isinstance(obj.get("test_quote_metrics_per_ticker"), dict)
    )


def _find_latest_stats(artifacts_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates = sorted(artifacts_dir.rglob("metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in candidates:
        obj = _load_json(p)
        if obj is None:
            continue
        if _is_compatible_stats(obj):
            return p, obj
    raise FileNotFoundError(f"No compatible stats JSON with test_quote_metrics found under {artifacts_dir}")


def _normalize_overall(stats: dict[str, Any]) -> dict[str, Any]:
    t = stats["test_quote_metrics"]
    if "model_rmse_iv" in t and "persistence_rmse_iv" in t:
        model = float(t["model_rmse_iv"])
        pers = float(t["persistence_rmse_iv"])
        model_mae = float(t.get("model_mae_iv", np.nan))
        pers_mae = float(t.get("persistence_mae_iv", np.nan))
        imp = float(t.get("rmse_improvement_pct", (pers - model) / max(pers, 1e-12) * 100.0))
        mae_imp = float((pers_mae - model_mae) / max(pers_mae, 1e-12) * 100.0) if np.isfinite(model_mae) and np.isfinite(pers_mae) else np.nan
        return {
            "model_rmse_iv": model,
            "persistence_rmse_iv": pers,
            "model_mae_iv": model_mae,
            "persistence_mae_iv": pers_mae,
            "rmse_improvement_pct": imp,
            "mae_improvement_pct": mae_imp,
            "n_quotes": int(t.get("n_quotes", 0)),
        }
    if "rmse_blend" in t and "rmse_persistence" in t:
        model = float(t["rmse_blend"])
        pers = float(t["rmse_persistence"])
        imp = float((pers - model) / max(pers, 1e-12) * 100.0)
        return {
            "model_rmse_iv": model,
            "persistence_rmse_iv": pers,
            "model_mae_iv": float(t.get("mae_blend", np.nan)),
            "persistence_mae_iv": float(t.get("mae_persistence", np.nan)),
            "rmse_improvement_pct": imp,
            "mae_improvement_pct": float((float(t.get("mae_persistence", np.nan)) - float(t.get("mae_blend", np.nan))) / max(float(t.get("mae_persistence", np.nan)), 1e-12) * 100.0) if np.isfinite(float(t.get("mae_blend", np.nan))) and np.isfinite(float(t.get("mae_persistence", np.nan))) else np.nan,
            "n_quotes": int(t.get("n_quotes", 0)),
        }
    raise KeyError("Unsupported test_quote_metrics schema.")


def _normalize_per_ticker(stats: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    src = stats["test_quote_metrics_per_ticker"]
    for tk, d in src.items():
        if "model_rmse_iv" in d and "persistence_rmse_iv" in d:
            m = float(d["model_rmse_iv"])
            p = float(d["persistence_rmse_iv"])
            ma = float(d.get("model_mae_iv", np.nan))
            pa = float(d.get("persistence_mae_iv", np.nan))
            n = int(d.get("n_quotes", 0))
        elif "rmse_blend" in d and "rmse_persistence" in d:
            m = float(d["rmse_blend"])
            p = float(d["rmse_persistence"])
            ma = float(d.get("mae_blend", np.nan))
            pa = float(d.get("mae_persistence", np.nan))
            n = int(d.get("n_quotes", 0))
        else:
            continue
        out[tk] = {
            "n_quotes": n,
            "model_rmse_iv": m,
            "persistence_rmse_iv": p,
            "model_mae_iv": ma,
            "persistence_mae_iv": pa,
            "rmse_improvement_pct": float((p - m) / max(p, 1e-12) * 100.0),
            "mae_improvement_pct": float((pa - ma) / max(pa, 1e-12) * 100.0) if np.isfinite(ma) and np.isfinite(pa) else np.nan,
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
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict) and "by_ticker" in obj:
                    obj["_path"] = str(p)
                    return obj
            except Exception:
                continue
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
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict) and "snapshots" in obj:
                    obj["_path"] = str(p)
                    return obj
            except Exception:
                continue
    return None


def _load_optional_arbitrage_report(stats_path: Path) -> dict[str, Any] | None:
    run_dir = stats_path.parent
    candidates = [
        run_dir / "arbitrage_stats.json",
        run_dir / "tuned2_tuned3_arbitrage_report.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    obj["_path"] = str(p)
                    return obj
            except Exception:
                continue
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
            contours=dict(
                z=dict(show=True, usecolormap=False, color="rgba(255,255,255,0.7)", width=2, highlight=False)
            ),
            hovertemplate="Predicted tomorrow<br>Tenor: %{x:.0f}d<br>Log-moneyness: %{y:.3f}<br>IV: %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[x_vals[0] if x_vals else 0.0],
            y=[y_vals[0] if y_vals else 0.0],
            z=[zmin],
            mode="markers",
            marker=dict(size=8, color="#1f77b4"),
            name="Actual Tomorrow Surface",
            visible="legendonly",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[x_vals[0] if x_vals else 0.0],
            y=[y_vals[0] if y_vals else 0.0],
            z=[zmin],
            mode="markers",
            marker=dict(size=8, color="#d62728"),
            name="Predicted Tomorrow Surface",
            visible="legendonly",
            showlegend=True,
        )
    )
    fig.update_layout(
        title=title,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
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
    # Accept numeric values and strings like "7d", "30 DTE", "180".
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().lower()
    m = re.search(r"-?\\d+(?:\\.\\d+)?", s)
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
    st.caption("Uses saved raw-model artifacts only. No quote rescan in the UI.")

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

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Model RMSE", f"{overall['model_rmse_iv']:.6f}")
    c2.metric("Persistence RMSE", f"{overall['persistence_rmse_iv']:.6f}")
    c3.metric(
        "Model MAE",
        f"{overall['model_mae_iv']:.6f}" if np.isfinite(overall["model_mae_iv"]) else "NA",
        delta=f"{overall['mae_improvement_pct']:.2f}%" if np.isfinite(overall.get("mae_improvement_pct", np.nan)) else None,
    )
    c4.metric("Persistence MAE", f"{overall['persistence_mae_iv']:.6f}" if np.isfinite(overall["persistence_mae_iv"]) else "NA")
    c5.metric("RMSE Improvement", f"{overall['rmse_improvement_pct']:.2f}%")
    c6.metric("Quotes", f"{int(overall['n_quotes']):,}")

    rows = []
    for tk, d in sorted(per_ticker.items()):
        m = float(d["model_rmse_iv"])
        p = float(d["persistence_rmse_iv"])
        imp = (p - m) / max(p, 1e-12) * 100.0
        rows.append(
            {
                "ticker": tk,
                "n_quotes": int(d.get("n_quotes", 0)),
                "model_rmse_iv": m,
                "persistence_rmse_iv": p,
                "model_mae_iv": float(d.get("model_mae_iv", np.nan)),
                "persistence_mae_iv": float(d.get("persistence_mae_iv", np.nan)),
                "rmse_improvement_pct": float(d.get("rmse_improvement_pct", imp)),
                "mae_improvement_pct": float(d.get("mae_improvement_pct", np.nan)),
            }
        )

    df = pd.DataFrame(rows).sort_values("rmse_improvement_pct", ascending=False)
    st.subheader("Per-Ticker RMSE")
    st.dataframe(
        df.style.format(
            {
                "model_rmse_iv": "{:.6f}",
                "persistence_rmse_iv": "{:.6f}",
                "model_mae_iv": "{:.6f}",
                "persistence_mae_iv": "{:.6f}",
                "rmse_improvement_pct": "{:.2f}%",
                "mae_improvement_pct": "{:.2f}%",
                "n_quotes": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Model vs Persistence (Per Ticker)")
    chart_df = df.set_index("ticker")[["model_rmse_iv", "persistence_rmse_iv"]]
    st.bar_chart(chart_df, use_container_width=True)

    tab_error, tab_arb, tab_surface = st.tabs(
        ["Error By Tenor / Moneyness", "Arbitrage", "Tomorrow Surface 3D"]
    )

    with tab_arb:
        if arb_report is None:
            st.info("No arbitrage sidecar found for this run.")
        else:
            st.subheader("Arbitrage Stats")
            ov = arb_report.get("overall", {})
            if not ov and "raw" in arb_report and "after_projection" in arb_report:
                # Backward compatibility format
                ov = {
                    "raw_calendar_violations": arb_report["raw"].get("calendar_violations", 0),
                    "raw_calendar_pairs": arb_report["raw"].get("calendar_pairs", 0),
                    "raw_calendar_violation_frac": arb_report["raw"].get("calendar_violation_frac", 0.0),
                    "raw_nonpositive_points": arb_report["raw"].get("nonpositive_points", 0),
                    "raw_total_points": arb_report["raw"].get("total_points", 0),
                    "raw_nonpositive_frac": arb_report["raw"].get("nonpositive_frac", 0.0),
                    "projected_calendar_violations": arb_report["after_projection"].get("calendar_violations", 0),
                    "projected_calendar_pairs": arb_report["after_projection"].get("calendar_pairs", 0),
                    "projected_calendar_violation_frac": arb_report["after_projection"].get("calendar_violation_frac", 0.0),
                    "projected_nonpositive_points": arb_report["after_projection"].get("nonpositive_points", 0),
                    "projected_total_points": arb_report["after_projection"].get("total_points", 0),
                    "projected_nonpositive_frac": arb_report["after_projection"].get("nonpositive_frac", 0.0),
                }

            a1, a2, a3 = st.columns(3)
            a1.metric("Raw Calendar Violations", f"{int(ov.get('raw_calendar_violations', 0)):,}")
            a2.metric("Raw Calendar Violation %", f"{100.0 * float(ov.get('raw_calendar_violation_frac', 0.0)):.4f}%")
            a3.metric("Raw Non-Positive %", f"{100.0 * float(ov.get('raw_nonpositive_frac', 0.0)):.4f}%")

            b1, b2 = st.columns(2)
            b1.metric("Raw Butterfly Violations", f"{int(ov.get('raw_butterfly_violations', 0)):,}")
            b2.metric("Raw Butterfly Violation %", f"{100.0 * float(ov.get('raw_butterfly_violation_frac', 0.0)):.4f}%")

            per = arb_report.get("per_ticker", {})
            if per:
                rows = []
                for tk, d in sorted(per.items()):
                    rows.append(
                        {
                            "ticker": tk,
                            "raw_calendar_violation_pct": 100.0 * float(d.get("raw_calendar_violation_frac", 0.0)),
                            "raw_nonpositive_pct": 100.0 * float(d.get("raw_nonpositive_frac", 0.0)),
                            "raw_butterfly_violation_pct": 100.0 * float(d.get("raw_butterfly_violation_frac", 0.0)),
                        }
                    )
                arb_df = pd.DataFrame(rows)
                st.dataframe(
                    arb_df.style.format(
                        {
                            "raw_calendar_violation_pct": "{:.4f}%",
                            "raw_nonpositive_pct": "{:.4f}%",
                            "raw_butterfly_violation_pct": "{:.4f}%",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_error:
        if bin_report is None:
            st.info(
                "No saved tenor/moneyness bin artifact found for this run folder. "
                "UI is showing summary stats only."
            )
        else:
            st.subheader("Error By Tenor / Moneyness")
            ticker = st.selectbox("Ticker", sorted(per_ticker.keys()), index=0, key="err_ticker")
            b = bin_report["by_ticker"].get(ticker)
            if not b:
                st.warning(f"No bin data for {ticker}.")
            else:

                # Tenor: force numeric ascending order (7d, 14d, ..., 180d).
                tau_raw = bin_report.get("tau_days", bin_report.get("tau_days_labels", []))
                tau_vals = np.array([_parse_tenor_value(x) for x in list(tau_raw)], dtype=float)
                tau_order = np.argsort(tau_vals)
                tau_vals = tau_vals[tau_order]
                tau_labels = [f"{int(x)}d" if np.isfinite(x) else "NA" for x in tau_vals]

                # Moneyness: convert from log-moneyness k to actual K/F = exp(k), then sort.
                if "k_bin_edges" in bin_report and len(bin_report["k_bin_edges"]) >= 2:
                    k_edges = np.array(_parse_float_list(list(bin_report["k_bin_edges"])), dtype=float)
                    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
                else:
                    k_centers = np.array(_parse_float_list(list(bin_report.get("k_bin_labels", []))), dtype=float)
                mny_vals = np.exp(k_centers)
                mny_order = np.argsort(mny_vals)
                mny_vals = mny_vals[mny_order]
                mny_labels = [f"{x:.2f}x" if np.isfinite(x) else "NA" for x in mny_vals]

                ten_m = b.get("by_tenor_model_rmse", [])
                ten_p = b.get("by_tenor_persistence_rmse", [])
                mon_m = b.get("by_moneyness_model_rmse", [])
                mon_p = b.get("by_moneyness_persistence_rmse", [])

                ten_m_arr = np.array(_parse_float_list(ten_m), dtype=float)
                ten_p_arr = np.array(_parse_float_list(ten_p), dtype=float)
                mon_m_arr = np.array(_parse_float_list(mon_m), dtype=float)
                mon_p_arr = np.array(_parse_float_list(mon_p), dtype=float)
                if len(ten_m_arr) == len(tau_order):
                    ten_m_arr = ten_m_arr[tau_order]
                if len(ten_p_arr) == len(tau_order):
                    ten_p_arr = ten_p_arr[tau_order]
                if len(mon_m_arr) == len(mny_order):
                    mon_m_arr = mon_m_arr[mny_order]
                if len(mon_p_arr) == len(mny_order):
                    mon_p_arr = mon_p_arr[mny_order]

                ten_df = pd.DataFrame(
                    {
                        "tenor_days_num": tau_vals,
                        "tenor_days_label": tau_labels,
                        "model_rmse": ten_m_arr,
                        "persistence_rmse": ten_p_arr,
                    }
                ).sort_values("tenor_days_num")
                ten_chart_df = ten_df.set_index("tenor_days_num")[["model_rmse", "persistence_rmse"]]

                mon_df = pd.DataFrame(
                    {
                        "moneyness_K_over_F": mny_labels,
                        "model_rmse": mon_m_arr,
                        "persistence_rmse": mon_p_arr,
                    }
                ).set_index("moneyness_K_over_F")

                a, bcol = st.columns(2)
                with a:
                    st.markdown("**RMSE by Tenor**")
                    st.line_chart(ten_chart_df, use_container_width=True)
                    st.caption("Tenor x-axis is numeric DTE.")
                with bcol:
                    st.markdown("**RMSE by Moneyness**")
                    st.line_chart(mon_df, use_container_width=True)
                st.caption("Moneyness axis uses actual K/F (converted from log-moneyness k via exp(k)).")

                if "model_rmse" in b and "persistence_rmse" in b:
                    hm_m = np.array(b["model_rmse"], dtype=float)
                    hm_p = np.array(b["persistence_rmse"], dtype=float)
                    if hm_m.shape[1] == len(tau_order):
                        hm_m = hm_m[:, tau_order]
                    if hm_p.shape[1] == len(tau_order):
                        hm_p = hm_p[:, tau_order]
                    if hm_m.shape[0] == len(mny_order):
                        hm_m = hm_m[mny_order, :]
                    if hm_p.shape[0] == len(mny_order):
                        hm_p = hm_p[mny_order, :]
                    hm_i = hm_p - hm_m
                    st.markdown("**Heatmap Tables (Rows: moneyness bins, Cols: tenor)**")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.caption("Model RMSE")
                        df_hm_m = pd.DataFrame(hm_m, index=mny_labels, columns=tau_vals)
                        df_hm_m = df_hm_m.reindex(sorted(df_hm_m.columns), axis=1)
                        df_hm_m.columns = [f"{int(x)}d" for x in df_hm_m.columns]
                        st.dataframe(
                            df_hm_m.style.background_gradient(cmap="RdYlGn_r", axis=None).format("{:.3f}", na_rep=""),
                            use_container_width=True,
                            height=380,
                        )
                    with c2:
                        st.caption("Persistence RMSE")
                        df_hm_p = pd.DataFrame(hm_p, index=mny_labels, columns=tau_vals)
                        df_hm_p = df_hm_p.reindex(sorted(df_hm_p.columns), axis=1)
                        df_hm_p.columns = [f"{int(x)}d" for x in df_hm_p.columns]
                        st.dataframe(
                            df_hm_p.style.background_gradient(cmap="RdYlGn_r", axis=None).format("{:.3f}", na_rep=""),
                            use_container_width=True,
                            height=380,
                        )
                    with c3:
                        st.caption("Improvement (Pers - Model)")
                        lim = float(np.nanmax(np.abs(hm_i))) if np.isfinite(np.nanmax(np.abs(hm_i))) else 1.0
                        df_hm_i = pd.DataFrame(hm_i, index=mny_labels, columns=tau_vals)
                        df_hm_i = df_hm_i.reindex(sorted(df_hm_i.columns), axis=1)
                        df_hm_i.columns = [f"{int(x)}d" for x in df_hm_i.columns]
                        st.dataframe(
                            df_hm_i.style.background_gradient(cmap="RdYlGn", axis=None, vmin=-lim, vmax=lim).format("{:.3f}", na_rep=""),
                            use_container_width=True,
                            height=380,
                        )

    with tab_surface:
        st.subheader("Tomorrow Surface 3D")
        ticker = st.selectbox("Ticker", sorted(per_ticker.keys()), index=0, key="surf_ticker")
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
                    else:
                        idx = st.slider(
                            "Forecast Pair Index",
                            min_value=0,
                            max_value=len(snap) - 1,
                            value=len(snap) - 1,
                            step=1,
                        )
                        snap = snap[idx]

                st.caption(
                    f"Forecast made from entry date {snap.get('input_end_date')} against realized next-day target {snap.get('target_date')}"
                )
                x_tenor = [float(v) for v in surf_snap.get("tau_days", [])]
                y_k = [float(v) for v in surf_snap.get("k_grid_log_moneyness", [])]
                z_pred = np.array(snap.get("pred_iv_surface", []), dtype=float)
                z_act = np.array(snap.get("actual_iv_surface", []), dtype=float)
                if z_pred.size and z_act.size:
                    st.caption("Blue surface = actual tomorrow. Red translucent surface = model-predicted tomorrow.")
                    st.plotly_chart(
                        _surface_overlay_figure(
                            z_pred,
                            z_act,
                            x_tenor,
                            y_k,
                            "Predicted vs Actual Tomorrow IV Surface",
                            xaxis_title="Tenor Days",
                            yaxis_title="Log-Moneyness ln(K/S)",
                            zaxis_title="IV",
                        ),
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
