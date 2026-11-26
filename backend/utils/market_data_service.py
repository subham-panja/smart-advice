"""
Market Data & Real Pricing Adapter Service
==========================================
Provides real intraday OHLCV bars and real-time live quotes with:
- 15-second in-memory TTL caching.
- MultiIndex column flattening and IST timezone alignment.
- Fast_info ticker quotes with fallback to 1-minute history or daily parquet.
- Deduplication and flicker protection against transient drops or previousClose toggling.
"""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Cache directories
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORICAL_DIR = os.path.join(BACKEND_DIR, "data", "historical")

# In-memory TTL caches
CACHE_TTL_SECONDS = 15.0

_intraday_bars_cache: Dict[str, dict] = {}
_live_quotes_cache: Dict[str, dict] = {}
_last_valid_quotes: Dict[str, dict] = {}


def _format_ticker(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym.startswith("^") or "." in sym:
        return sym
    return f"{sym}.NS"


def get_intraday_bars(
    symbol: str,
    interval: str = "5m",
    period: str = "5d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch real intraday bars using yfinance download with 15s in-memory TTL caching.
    Converts index to IST (Asia/Kolkata tz-naive).
    Falls back to cached daily bars if offline, rate-limited, or market is closed with no intraday data.
    """
    sym = symbol.strip().upper()
    cache_key = f"{sym}_{interval}_{period}"
    now_ts = time.time()

    if not force_refresh and cache_key in _intraday_bars_cache:
        cached_entry = _intraday_bars_cache[cache_key]
        if (now_ts - cached_entry["timestamp"]) < CACHE_TTL_SECONDS:
            return cached_entry["data"].copy()

    ticker_str = _format_ticker(sym)
    df = pd.DataFrame()

    try:
        raw_df = yf.download(
            ticker_str,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
        )

        if raw_df is not None and not raw_df.empty:
            # Flatten MultiIndex columns if present
            if isinstance(raw_df.columns, pd.MultiIndex):
                raw_df.columns = [col[0] for col in raw_df.columns]

            cols_needed = ["Open", "High", "Low", "Close", "Volume"]
            present_cols = [c for c in cols_needed if c in raw_df.columns]

            if len(present_cols) >= 4:
                df = raw_df[present_cols].dropna().copy()
                for c in present_cols:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                df = df.dropna()

                # Normalize timezone to Asia/Kolkata tz-naive
                if df.index.tz is not None:
                    df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    except Exception as e:
        logger.warning(f"Failed to fetch intraday bars from yfinance for {sym}: {e}")

    # Fallback to local daily parquet if intraday download empty
    if df.empty or len(df) < 3:
        parquet_path = os.path.join(HISTORICAL_DIR, f"{sym}.parquet")
        if os.path.exists(parquet_path):
            try:
                pdf = pd.read_parquet(parquet_path)
                if not pdf.empty:
                    # If daily data, slice last 10 bars
                    df = pdf[["Open", "High", "Low", "Close", "Volume"]].tail(10).copy()
                    if df.index.tz is not None:
                        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
            except Exception as e:
                logger.warning(f"Failed to fallback to parquet for {sym}: {e}")

    if not df.empty:
        _intraday_bars_cache[cache_key] = {"timestamp": now_ts, "data": df.copy()}

    return df


def _fetch_single_quote(symbol: str) -> dict:
    """Fetch live quote for a single symbol using fast_info with fallbacks."""
    sym = symbol.strip().upper()
    now_ts = time.time()

    # Check 15s in-memory quote cache
    if sym in _live_quotes_cache:
        cached = _live_quotes_cache[sym]
        if (now_ts - cached["timestamp"]) < CACHE_TTL_SECONDS:
            return cached["quote"]

    ticker_str = _format_ticker(sym)
    ltp: Optional[float] = None
    prev_close: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None

    try:
        t = yf.Ticker(ticker_str)
        fi = getattr(t, "fast_info", None)

        if fi:
            ltp = getattr(fi, "last_price", None)
            prev_close = getattr(fi, "previous_close", None) or getattr(fi, "regular_market_previous_close", None)
            day_high = getattr(fi, "day_high", None)
            day_low = getattr(fi, "day_low", None)

        # Fallback to 1d history if last_price is invalid/missing
        if ltp is None or np.isnan(ltp) or ltp <= 0:
            hist = t.history(period="1d", interval="1m")
            if not hist.empty:
                ltp = float(hist["Close"].iloc[-1])
                if day_high is None or np.isnan(day_high):
                    day_high = float(hist["High"].max())
                if day_low is None or np.isnan(day_low):
                    day_low = float(hist["Low"].min())
                if prev_close is None or np.isnan(prev_close):
                    prev_close = float(hist["Open"].iloc[0])
    except Exception as e:
        logger.debug(f"yfinance quote fetch failed for {sym}: {e}")

    # Fallback to local daily parquet if still missing
    if ltp is None or np.isnan(ltp) or ltp <= 0:
        parquet_path = os.path.join(HISTORICAL_DIR, f"{sym}.parquet")
        if os.path.exists(parquet_path):
            try:
                pdf = pd.read_parquet(parquet_path)
                if not pdf.empty:
                    ltp = float(pdf["Close"].iloc[-1])
                    if prev_close is None or np.isnan(prev_close):
                        prev_close = float(pdf["Close"].iloc[-2]) if len(pdf) >= 2 else ltp
                    if day_high is None or np.isnan(day_high):
                        day_high = float(pdf["High"].iloc[-1])
                    if day_low is None or np.isnan(day_low):
                        day_low = float(pdf["Low"].iloc[-1])
            except Exception:
                pass

    # Flicker and deduplication protection:
    # If fetch failed or returned 0, preserve previous known valid price
    if (ltp is None or ltp <= 0) and sym in _last_valid_quotes:
        return _last_valid_quotes[sym]

    ltp_val = round(float(ltp), 2) if (ltp is not None and not np.isnan(ltp)) else 0.0
    prev_val = (
        round(float(prev_close), 2)
        if (prev_close is not None and not np.isnan(prev_close) and prev_close > 0)
        else ltp_val
    )
    high_val = (
        round(float(day_high), 2) if (day_high is not None and not np.isnan(day_high) and day_high > 0) else ltp_val
    )
    low_val = round(float(day_low), 2) if (day_low is not None and not np.isnan(day_low) and day_low > 0) else ltp_val

    if prev_val > 0 and ltp_val > 0:
        change_pct = round(((ltp_val - prev_val) / prev_val) * 100.0, 2)
    else:
        change_pct = 0.0

    quote = {
        "symbol": sym,
        "ltp": ltp_val,
        "previous_close": prev_val,
        "day_high": high_val,
        "day_low": low_val,
        "change_pct": change_pct,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if ltp_val > 0:
        _last_valid_quotes[sym] = quote
        _live_quotes_cache[sym] = {"timestamp": now_ts, "quote": quote}

    return quote


def get_live_quotes(symbols: List[str]) -> Dict[str, dict]:
    """
    Fetch live quotes for a list of symbols concurrently.
    Returns Dict[str, dict] keyed by symbol.
    """
    if not symbols:
        return {}

    unique_symbols = list({s.strip().upper() for s in symbols if s})
    quotes = {}
    missing_symbols = []

    now_ts = time.time()
    for sym in unique_symbols:
        if sym in _live_quotes_cache:
            entry = _live_quotes_cache[sym]
            if (now_ts - entry["timestamp"]) < CACHE_TTL_SECONDS:
                quotes[sym] = entry["quote"]
                continue
        missing_symbols.append(sym)

    if missing_symbols:
        max_workers = min(10, len(missing_symbols))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_sym = {executor.submit(_fetch_single_quote, sym): sym for sym in missing_symbols}
            for future in as_completed(future_to_sym):
                sym = future_to_sym[future]
                try:
                    quote = future.result()
                    quotes[sym] = quote
                except Exception as e:
                    logger.warning(f"Error getting quote for {sym}: {e}")
                    # Fallback to last valid or zero
                    quotes[sym] = _last_valid_quotes.get(
                        sym,
                        {
                            "symbol": sym,
                            "ltp": 0.0,
                            "previous_close": 0.0,
                            "day_high": 0.0,
                            "day_low": 0.0,
                            "change_pct": 0.0,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )

    return quotes
