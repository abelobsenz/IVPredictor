#!/usr/bin/env python3
"""Shared path conventions and legacy aliases for the ETF surface pipeline."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_TAG = "etf_2005plus"

RAW_DIR = "data/raw"
INTERMEDIATE_DIR = "data/intermediate"
PROCESSED_DIR = "data/processed"
MODEL_ARTIFACTS_DIR = "artifacts/models"
REFERENCE_DIR = "data/reference"


def _first_existing(*relative_paths: str) -> str:
    for rel in relative_paths:
        if (PROJECT_ROOT / rel).exists():
            return rel
    return relative_paths[0]


def _existing_or_empty(*relative_paths: str) -> str:
    for rel in relative_paths:
        if (PROJECT_ROOT / rel).exists():
            return rel
    return ""


RAW_OPTIONS_CANONICAL = f"{RAW_DIR}/options_chain_{PIPELINE_TAG}.csv"
RAW_FORWARDS_CANONICAL = f"{RAW_DIR}/forwards_{PIPELINE_TAG}.csv"
RAW_UNDERLYING_CANONICAL = f"{RAW_DIR}/underlying_{PIPELINE_TAG}.csv"
VIX_CANONICAL = f"{RAW_DIR}/vix_full.csv"
ZERO_COUPON_CANONICAL = f"{RAW_DIR}/zero_coupon_curve.csv"
TICKER_ALIAS_MAP_CANONICAL = f"{REFERENCE_DIR}/ticker_alias_map.json"

JOINED_OPTIONS_CANONICAL = f"{INTERMEDIATE_DIR}/options_joined_{PIPELINE_TAG}.csv"
CORE_FIELDS_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_{PIPELINE_TAG}.csv"
CORE_FIELDS_REPORT_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_quality_{PIPELINE_TAG}.json"
CORE_FIELDS_REJECTS_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_rejects_{PIPELINE_TAG}.csv"
MODELING_FIELDS_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_modeling_{PIPELINE_TAG}.csv"
MODELING_REPORT_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_modeling_{PIPELINE_TAG}_report.json"
MODELING_COVERAGE_CANONICAL = f"{INTERMEDIATE_DIR}/model_core_fields_modeling_{PIPELINE_TAG}_coverage.csv"
MODELING_SUMMARY_CANONICAL = (
    f"{INTERMEDIATE_DIR}/model_core_fields_modeling_{PIPELINE_TAG}_coverage_summary.json"
)
SURFACE_GRID_CANONICAL = f"{INTERMEDIATE_DIR}/surface_grid_{PIPELINE_TAG}.json"
SURFACE_GRID_REPORT_CANONICAL = f"{INTERMEDIATE_DIR}/surface_grid_report_{PIPELINE_TAG}.json"
DAILY_SURFACE_CANONICAL = f"{INTERMEDIATE_DIR}/surface_daily_dense_{PIPELINE_TAG}.csv"
DAILY_SURFACE_META_CANONICAL = f"{INTERMEDIATE_DIR}/surface_daily_fit_meta_{PIPELINE_TAG}.csv"

SUPERVISED_L5_PREFIX_CANONICAL = f"{PROCESSED_DIR}/surface_supervised_{PIPELINE_TAG}_L5"
CONTEXT_L5_PREFIX_CANONICAL = f"{PROCESSED_DIR}/surface_context_{PIPELINE_TAG}_L5"
MODEL_RUN_DIR_CANONICAL = f"{MODEL_ARTIFACTS_DIR}/quote_surface_{PIPELINE_TAG}_L5"


RAW_OPTIONS_INPUT_DEFAULT = _first_existing(
    RAW_OPTIONS_CANONICAL,
    "ETF_Options_chain_2005plus.csv",
    "ETF_Options_chain.csv",
    "Options_chain.csv",
)
RAW_FORWARDS_INPUT_DEFAULT = _first_existing(
    RAW_FORWARDS_CANONICAL,
    "ETF_Forwards_2005plus.csv",
    "ETF_Forwards.csv",
    "Foward_prices.csv",
)
RAW_UNDERLYING_INPUT_DEFAULT = _first_existing(
    RAW_UNDERLYING_CANONICAL,
    "ETF_Underlying_2005plus.csv",
    "ETF_Underlying.csv",
    "Underlying.csv",
)
VIX_INPUT_DEFAULT = _first_existing(VIX_CANONICAL, "FULL_VIX.csv")
ZERO_COUPON_INPUT_DEFAULT = _first_existing(ZERO_COUPON_CANONICAL, "FULL_zero_coupon_rate.csv")
JOINED_OPTIONS_INPUT_DEFAULT = _first_existing(
    JOINED_OPTIONS_CANONICAL,
    "joined_options_underlying.csv",
)
CORE_FIELDS_INPUT_DEFAULT = _first_existing(
    MODELING_FIELDS_CANONICAL,
    "model_core_fields_etf_2005plus_modeling.csv",
    "model_core_fields_iv_recomputed.csv",
    "model_core_fields.csv",
)
RAW_CORE_FIELDS_INPUT_DEFAULT = _first_existing(
    CORE_FIELDS_CANONICAL,
    "model_core_fields_etf_2005plus.csv",
    "model_core_fields_iv_recomputed.csv",
    "model_core_fields.csv",
)
SURFACE_GRID_INPUT_DEFAULT = _first_existing(
    SURFACE_GRID_CANONICAL,
    "surface_grid_etf_2005plus.json",
    "surface_grid.json",
)
DAILY_SURFACE_INPUT_DEFAULT = _first_existing(
    DAILY_SURFACE_CANONICAL,
    "daily_surface_grid.csv",
    "daily_surface_grid_noarb.csv",
)
SUPERVISED_L5_TRAIN_INPUT_DEFAULT = _first_existing(
    f"{SUPERVISED_L5_PREFIX_CANONICAL}_train.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_train.npz",
    "supervised_L5_train.npz",
)
SUPERVISED_L5_VAL_INPUT_DEFAULT = _first_existing(
    f"{SUPERVISED_L5_PREFIX_CANONICAL}_val.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_val.npz",
    "supervised_L5_val.npz",
)
SUPERVISED_L5_TEST_INPUT_DEFAULT = _first_existing(
    f"{SUPERVISED_L5_PREFIX_CANONICAL}_test.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_test.npz",
    "supervised_L5_test.npz",
)
SUPERVISED_L5_SCALERS_INPUT_DEFAULT = _first_existing(
    f"{SUPERVISED_L5_PREFIX_CANONICAL}_scalers.json",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_scalers.json",
    "supervised_L5_scalers.json",
)
CONTEXT_L5_TRAIN_INPUT_DEFAULT = _first_existing(
    f"{CONTEXT_L5_PREFIX_CANONICAL}_train.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_context_train.npz",
    "supervised_L5_context_train.npz",
)
CONTEXT_L5_VAL_INPUT_DEFAULT = _first_existing(
    f"{CONTEXT_L5_PREFIX_CANONICAL}_val.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_context_val.npz",
    "supervised_L5_context_val.npz",
)
CONTEXT_L5_TEST_INPUT_DEFAULT = _first_existing(
    f"{CONTEXT_L5_PREFIX_CANONICAL}_test.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_context_test.npz",
    "supervised_L5_context_test.npz",
)
CONTEXT_L5_SCALER_INPUT_DEFAULT = _first_existing(
    f"{CONTEXT_L5_PREFIX_CANONICAL}_scaler.json",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_context_scaler.json",
    "supervised_L5_context_scaler.json",
)
QUOTE_TRAINING_INPUT_DEFAULT = _first_existing(
    MODELING_FIELDS_CANONICAL,
    "model_core_fields_etf_2005plus_modeling.csv",
    "model_core_fields_iv_recomputed.csv",
)
SUPERVISED_L5_VAL_OPTIONAL_DEFAULT = _existing_or_empty(
    f"{SUPERVISED_L5_PREFIX_CANONICAL}_val.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_val.npz",
    "supervised_L5_val.npz",
)
CONTEXT_L5_VAL_OPTIONAL_DEFAULT = _existing_or_empty(
    f"{CONTEXT_L5_PREFIX_CANONICAL}_val.npz",
    "supervised_L5_etf_2005plus_k05_t3_essvi_kfit06_context_val.npz",
    "supervised_L5_context_val.npz",
)
ARTIFACTS_SEARCH_ROOT_DEFAULT = _first_existing("artifacts/models", "artifacts")
TICKER_ALIAS_MAP_DEFAULT = _existing_or_empty(TICKER_ALIAS_MAP_CANONICAL, "ticker_alias_map.json")
