#!/usr/bin/env python3
"""Join options, forward prices, and underlying tables for IV modeling.

Join logic:
1) OPTION CHAINS LEFT JOIN FORWARD PRICES on (secid, date, exdate == expiration)
2) If forward table value missing, fallback to option-chain forward_price
3) JOIN UNDERLYING on (ticker, date) by default
4) Optional: JOIN UNDERLYING via secid->PERMNO mapping if mapping file provided
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_paths import (
    JOINED_OPTIONS_CANONICAL,
    RAW_FORWARDS_INPUT_DEFAULT,
    RAW_OPTIONS_INPUT_DEFAULT,
    RAW_UNDERLYING_INPUT_DEFAULT,
    TICKER_ALIAS_MAP_DEFAULT,
)

OPTION_DEFAULT = RAW_OPTIONS_INPUT_DEFAULT
FORWARD_DEFAULT = RAW_FORWARDS_INPUT_DEFAULT
UNDERLYING_DEFAULT = RAW_UNDERLYING_INPUT_DEFAULT
OUTPUT_DEFAULT = JOINED_OPTIONS_CANONICAL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Join options, forwards, and underlying data.")
    parser.add_argument("--options", default=OPTION_DEFAULT, help="Path to options-chain CSV")
    parser.add_argument("--forwards", default=FORWARD_DEFAULT, help="Path to forward-prices CSV")
    parser.add_argument("--underlying", default=UNDERLYING_DEFAULT, help="Path to underlying CSV")
    parser.add_argument("--output", default=OUTPUT_DEFAULT, help="Output CSV path")
    parser.add_argument("--chunksize", type=int, default=1_000_000, help="Rows per options chunk")
    parser.add_argument(
        "--secid-permno-map",
        default=None,
        help="Optional CSV containing columns secid and PERMNO for mapping-based underlying join",
    )
    parser.add_argument(
        "--secid-ticker-map",
        default=None,
        help="Optional CSV containing columns secid and ticker for files that do not carry ticker symbols",
    )
    parser.add_argument(
        "--ticker-alias-map",
        default=TICKER_ALIAS_MAP_DEFAULT,
        help="Optional JSON mapping canonical tickers to historical aliases; aliases are normalized before underlying join",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional number of option chunks to process (for quick validation)",
    )
    return parser.parse_args()


def load_forwards(path: Path) -> pd.DataFrame:
    forwards = pd.read_csv(path, parse_dates=["date", "expiration"])
    forwards = forwards.rename(columns={"expiration": "exdate", "ForwardPrice": "forward_price_fp"})
    if "AMSettlement" not in forwards.columns:
        forwards["AMSettlement"] = np.nan
    if "ticker" not in forwards.columns:
        forwards["ticker"] = np.nan
    forwards["ticker"] = forwards["ticker"].astype(str).str.upper().str.strip()
    key_cols = ["secid", "date", "exdate"]
    if forwards.duplicated(key_cols).any():
        forwards = forwards.sort_values(key_cols + ["forward_price_fp"]).drop_duplicates(key_cols, keep="last")
    return forwards[key_cols + ["forward_price_fp", "AMSettlement", "ticker"]].rename(
        columns={"ticker": "ticker_fp"}
    )


def load_underlying(path: Path, alias_map: dict[str, list[str]] | None = None) -> pd.DataFrame:
    und = pd.read_csv(path, parse_dates=["date"])
    und["TICKER"] = und["TICKER"].astype(str).str.upper().str.strip()
    reverse_alias: dict[str, str] = {}
    for canon, aliases in (alias_map or {}).items():
        reverse_alias[canon] = canon
        for alias in aliases:
            reverse_alias[alias] = canon
    und["ticker_join"] = und["TICKER"].map(lambda x: reverse_alias.get(x, x))
    return und


def maybe_load_permno_map(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    secid_map = pd.read_csv(path)
    required = {"secid", "PERMNO"}
    missing = required - set(secid_map.columns)
    if missing:
        raise ValueError(f"Mapping file missing columns: {sorted(missing)}")
    return secid_map[["secid", "PERMNO"]].drop_duplicates(["secid"])


def maybe_load_ticker_map(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    secid_map = pd.read_csv(path)
    required = {"secid", "ticker"}
    missing = required - set(secid_map.columns)
    if missing:
        raise ValueError(f"Ticker mapping file missing columns: {sorted(missing)}")
    out = secid_map[["secid", "ticker"]].drop_duplicates(["secid"]).copy()
    out["ticker"] = out["ticker"].astype(str).str.upper().str.strip()
    return out.rename(columns={"ticker": "ticker_map"})


def maybe_load_alias_map(path: str | None) -> dict[str, list[str]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, list[str]] = {}
    for canon, aliases in raw.items():
        canon_norm = str(canon).upper().strip()
        out[canon_norm] = [str(alias).upper().strip() for alias in aliases]
    return out


def main() -> None:
    args = parse_args()

    options_path = Path(args.options)
    forwards_path = Path(args.forwards)
    underlying_path = Path(args.underlying)
    output_path = Path(args.output)

    forwards = load_forwards(forwards_path)
    alias_map = maybe_load_alias_map(args.ticker_alias_map)
    underlying = load_underlying(underlying_path, alias_map=alias_map)
    secid_permno_map = maybe_load_permno_map(args.secid_permno_map)
    secid_ticker_map = maybe_load_ticker_map(args.secid_ticker_map)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    total_rows = 0
    forward_match_rows = 0
    fallback_rows = 0
    underlying_match_rows = 0

    option_iter = pd.read_csv(
        options_path,
        parse_dates=["date", "exdate"],
        chunksize=args.chunksize,
    )

    for chunk_idx, opt in enumerate(option_iter, start=1):
        if "ticker" in opt.columns:
            opt["ticker"] = opt["ticker"].astype(str).str.upper().str.strip()
        else:
            opt["ticker"] = np.nan
        if "forward_price" not in opt.columns:
            opt["forward_price"] = np.nan
        if secid_ticker_map is not None:
            opt = opt.merge(secid_ticker_map, on="secid", how="left")
        else:
            opt["ticker_map"] = np.nan

        joined = opt.merge(forwards, on=["secid", "date", "exdate"], how="left")

        forward_match = joined["forward_price_fp"].notna()
        joined["forward_price_final"] = np.where(forward_match, joined["forward_price_fp"], joined["forward_price"])
        joined["ticker_final"] = joined["ticker"]
        joined["ticker_final"] = joined["ticker_final"].where(
            joined["ticker_final"].notna() & (joined["ticker_final"].astype(str) != ""),
            joined["ticker_map"],
        )
        joined["ticker_final"] = joined["ticker_final"].where(
            joined["ticker_final"].notna() & (joined["ticker_final"].astype(str) != ""),
            joined["ticker_fp"],
        )
        joined["ticker_final"] = joined["ticker_final"].astype("string").str.upper().str.strip()
        joined["ticker_final"] = joined["ticker_final"].replace({"": pd.NA, "NAN": pd.NA, "<NA>": pd.NA})
        joined["ticker"] = joined["ticker_final"]
        underlying["ticker_join"] = underlying["ticker_join"].astype("string").str.upper().str.strip()

        if secid_permno_map is not None:
            joined = joined.merge(secid_permno_map, on="secid", how="left")
            joined = joined.merge(
                underlying,
                on=["PERMNO", "date"],
                how="left",
                suffixes=("", "_und"),
            )
        else:
            joined = joined.merge(
                underlying,
                left_on=["ticker_final", "date"],
                right_on=["ticker_join", "date"],
                how="left",
                suffixes=("", "_und"),
            )

        und_match = joined["PRC"].notna()

        total_rows += len(joined)
        forward_match_rows += int(forward_match.sum())
        fallback_rows += int((~forward_match & joined["forward_price"].notna()).sum())
        underlying_match_rows += int(und_match.sum())

        mode = "w" if chunk_idx == 1 else "a"
        header = chunk_idx == 1
        joined.to_csv(output_path, mode=mode, header=header, index=False)

        print(
            f"Chunk {chunk_idx}: rows={len(joined):,}, "
            f"forward_match={forward_match.mean():.2%}, "
            f"underlying_match={und_match.mean():.2%}"
        )

        if args.max_chunks and chunk_idx >= args.max_chunks:
            break

    if total_rows == 0:
        print("No rows processed.")
        return

    print("\nFinished.")
    print(f"Output: {output_path}")
    print(f"Rows processed: {total_rows:,}")
    print(f"Forward-table match rate: {forward_match_rows / total_rows:.2%}")
    print(f"Forward fallback rows (used option-chain forward_price): {fallback_rows:,}")
    print(f"Underlying match rate: {underlying_match_rows / total_rows:.2%}")


if __name__ == "__main__":
    main()
