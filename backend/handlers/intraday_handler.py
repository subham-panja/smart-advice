"""
Intraday Trading Handlers
=========================
Handles business logic for the Intraday Trading System API.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from scripts.intraday_engine import CONFIG_PATH, IntradayEngine, load_intraday_config
from scripts.intraday_scanner import IntradayScanner
from utils.market_data_service import get_intraday_bars, get_live_quotes
from utils.trading_clock import trading_now

logger = logging.getLogger(__name__)


def _get_current_time_str() -> str:
    return trading_now(timezone.utc).strftime("%H:%M")


def get_status() -> dict:
    """Returns current intraday trading status, clock, phase, and day stats."""
    engine = IntradayEngine()
    stats = engine.get_day_stats()
    now_ist = trading_now()

    time_str = now_ist.strftime("%H:%M")

    # Determine session phase
    if time_str < "09:00":
        phase = "PRE_MARKET_EARLY"
    elif "09:00" <= time_str < "09:15":
        phase = "PRE_MARKET_OPEN"
    elif "09:15" <= time_str < "09:30":
        phase = "OPENING_RANGE_OBSERVE"
    elif "09:30" <= time_str < "14:45":
        phase = "ACTIVE_TRADING"
    elif "14:45" <= time_str < "15:15":
        phase = "SQUARE_OFF_ONLY"
    elif "15:15" <= time_str < "15:30":
        phase = "AUTO_SQUARED_OFF"
    else:
        phase = "MARKET_CLOSED"

    return {
        "status": "success",
        "clock": {
            "current_time_ist": now_ist.strftime("%H:%M:%S"),
            "market_open": "09:15",
            "trading_start": "09:30",
            "no_new_entries": "14:45",
            "auto_square_off": engine.auto_square_off_time,
            "market_close": "15:30",
            "phase": phase,
            "is_market_open": "09:15" <= time_str <= "15:30",
        },
        "stats": stats,
    }


def get_config() -> dict:
    cfg = load_intraday_config()
    return {"status": "success", "config": cfg}


def update_config(new_config: dict) -> dict:
    if not new_config:
        raise ValueError("Missing configuration payload")

    with open(CONFIG_PATH, "w") as f:
        json.dump(new_config, f, indent=2)

    return {"status": "success", "message": "Intraday configuration updated successfully"}


def get_positions(status_filter: Optional[str] = None) -> dict:
    engine = IntradayEngine()
    col = engine._get_collection()

    now_ist = trading_now()
    time_str = now_ist.strftime("%H:%M")

    # Fetch live LTP for open positions and update mark-to-market & exit checks
    try:
        open_docs = list(col.find({"status": "OPEN"}))
        if open_docs:
            open_symbols = list({p["symbol"] for p in open_docs if p.get("symbol")})
            quotes = get_live_quotes(open_symbols)
            for p in open_docs:
                sym = p.get("symbol")
                if not sym:
                    continue
                quote = quotes.get(sym, {})
                ltp = quote.get("ltp")
                if not ltp or ltp <= 0:
                    ltp = p.get("current_price", p.get("entry_price", 0.0))
                if ltp > 0:
                    try:
                        engine.process_price_tick(symbol=sym, current_price=float(ltp), current_time_str=time_str)
                    except Exception as tick_err:
                        logger.warning(f"Failed to process price tick for {sym}: {tick_err}")
    except Exception as e:
        logger.warning(f"Error updating open positions with live quotes: {e}")

    query = {}
    if status_filter:
        query["status"] = status_filter.upper()

    positions = list(col.find(query).sort("created_at", -1))

    # Calculate time remaining until 15:15 IST auto square-off
    curr_mins = now_ist.hour * 60 + now_ist.minute
    sq_mins = 15 * 60 + 15
    rem_mins = sq_mins - curr_mins
    if rem_mins <= 0:
        time_rem_str = "0m (Market Squared Off)"
    else:
        rem_h = rem_mins // 60
        rem_m = rem_mins % 60
        time_rem_str = f"{rem_h}h {rem_m}m" if rem_h > 0 else f"{rem_m}m"

    for p in positions:
        p["_id"] = str(p["_id"])

        # Calculate holding time elapsed
        created_dt = p.get("created_at")
        if isinstance(created_dt, str):
            try:
                created_dt = datetime.fromisoformat(created_dt.replace("Z", "+00:00"))
            except Exception:
                created_dt = None

        if created_dt and isinstance(created_dt, datetime):
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=timezone.utc)
            now_utc = datetime.now(timezone.utc)
            elapsed_sec = max(0, int((now_utc - created_dt).total_seconds()))
            el_h = elapsed_sec // 3600
            el_m = (elapsed_sec % 3600) // 60
            p["holding_time_elapsed"] = f"{el_h}h {el_m}m" if el_h > 0 else f"{el_m}m"
            p["holding_time_minutes"] = round(elapsed_sec / 60.0, 1)
        else:
            p["holding_time_elapsed"] = "0m"
            p["holding_time_minutes"] = 0.0

        p["time_remaining_until_1515"] = time_rem_str
        p["minutes_remaining_until_1515"] = max(0, rem_mins)

        if "created_at" in p and hasattr(p["created_at"], "isoformat"):
            p["created_at"] = p["created_at"].isoformat()
        if "updated_at" in p and hasattr(p["updated_at"], "isoformat"):
            p["updated_at"] = p["updated_at"].isoformat()
        if "closed_at" in p and hasattr(p["closed_at"], "isoformat"):
            p["closed_at"] = p["closed_at"].isoformat()

    return {"status": "success", "count": len(positions), "positions": positions}


def create_position(data: dict) -> dict:
    symbol = data.get("symbol")
    entry_price = float(data.get("entry_price", 0))
    quantity = int(data.get("quantity", 1))
    stop_loss = float(data.get("stop_loss", entry_price * 0.985))
    target_1 = float(data.get("target_1", entry_price * 1.018))
    target_2 = float(data.get("target_2", entry_price * 1.035))
    pattern = data.get("pattern", "orb_15m_breakout")
    reason = data.get("reason", "")
    note = data.get("note", "")

    if not symbol or entry_price <= 0:
        raise ValueError("Symbol and valid entry price are required")

    engine = IntradayEngine()
    pos = engine.create_position(
        symbol=symbol,
        entry_price=entry_price,
        quantity=quantity,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        pattern=pattern,
        reason=reason,
        note=note,
    )

    return {"status": "success", "message": f"Intraday position for {symbol} created", "position": pos}


def close_position(position_id: str, reason: str = "MANUAL_CLOSE") -> dict:
    """Close an individual intraday position."""
    from bson import ObjectId

    engine = IntradayEngine()
    col = engine._get_collection()

    # Support both MongoDB ObjectId and mock string IDs
    try:
        oid = ObjectId(position_id)
        pos = col.find_one({"_id": oid})
    except Exception:
        oid = position_id
        pos = col.find_one({"_id": position_id})

    if not pos:
        pos = col.find_one({"_id": position_id})

    if not pos:
        raise ValueError(f"Position {position_id} not found")

    target_id = pos["_id"]
    current = pos.get("current_price", pos.get("entry_price"))
    qty = pos.get("quantity", 0)
    pnl = round((current - pos["entry_price"]) * qty, 2)
    now = datetime.now(timezone.utc)

    col.update_one(
        {"_id": target_id},
        {
            "$set": {
                "status": "CLOSED",
                "exit_price": current,
                "exit_reason": reason or "MANUAL_CLOSE",
                "realized_pnl": round(pos.get("realized_pnl", 0.0) + pnl, 2),
                "closed_at": now,
                "updated_at": now,
            }
        },
    )

    pos["_id"] = str(pos["_id"])
    pos["status"] = "CLOSED"
    pos["exit_price"] = current
    pos["exit_reason"] = reason or "MANUAL_CLOSE"
    pos["realized_pnl"] = round(pos.get("realized_pnl", 0.0) + pnl, 2)
    pos["closed_at"] = now.isoformat()

    return {"status": "success", "message": f"Closed intraday position for {pos.get('symbol')}", "position": pos}


def square_off_all() -> dict:
    engine = IntradayEngine()
    closed = engine.square_off_all(reason="MANUAL_UI_SQUARE_OFF")
    return {
        "status": "success",
        "message": f"Successfully squared off {len(closed)} intraday positions",
        "closed_count": len(closed),
        "closed_trades": closed,
    }


def get_signals(allow_simulate: bool = False) -> dict:
    """
    Evaluates intraday setups across primary liquid symbols.
    During market hours (09:15 - 15:30 IST on weekdays), scans live symbols.
    When market is closed and allow_simulate is False, returns empty signals list
    to ensure backtests or off-hours never generate confusing phantom recommendations.
    """
    now_ist = trading_now()
    time_str = now_ist.strftime("%H:%M")
    is_weekday = now_ist.weekday() < 5
    is_market_open = is_weekday and ("09:15" <= time_str <= "15:30")

    if not is_market_open and not allow_simulate:
        return {
            "status": "success",
            "count": 0,
            "signals": [],
            "message": "Market is closed. Intraday recommendations only scan during live market hours (09:15 - 15:30 IST). Backtest executions do not create live trade recommendations.",
        }

    scanner = IntradayScanner()

    # Default liquid universe
    universe = [
        "RELIANCE",
        "TCS",
        "INFY",
        "HDFCBANK",
        "ICICIBANK",
        "BHARTIARTL",
        "SBIN",
        "LT",
        "BAJFINANCE",
        "TATAMOTORS",
    ]

    historical_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "historical",
    )

    symbols_data = {}
    for sym in universe:
        try:
            # Fetch real intraday bars (5m, 5d) with in-memory TTL caching
            df_5m = get_intraday_bars(sym, interval="5m", period="5d")
            if df_5m is None or df_5m.empty:
                continue

            prev_ohlc = None
            parquet_file = os.path.join(historical_dir, f"{sym}.parquet")
            if os.path.exists(parquet_file):
                try:
                    df_daily = pd.read_parquet(parquet_file)
                    if len(df_daily) >= 2:
                        prev_bar = df_daily.iloc[-2]
                        prev_ohlc = {
                            "High": float(prev_bar["High"]),
                            "Low": float(prev_bar["Low"]),
                            "Close": float(prev_bar["Close"]),
                        }
                except Exception:
                    pass

            # If daily parquet didn't yield prev_ohlc, extract from multi-day 5m bars
            if not prev_ohlc and isinstance(df_5m.index, pd.DatetimeIndex):
                dates = df_5m.index.normalize().unique()
                if len(dates) >= 2:
                    prev_date = dates[-2]
                    prev_day_bars = df_5m.loc[df_5m.index.normalize() == prev_date]
                    if not prev_day_bars.empty:
                        prev_ohlc = {
                            "High": float(prev_day_bars["High"].max()),
                            "Low": float(prev_day_bars["Low"].min()),
                            "Close": float(prev_day_bars["Close"].iloc[-1]),
                        }

            if not prev_ohlc:
                prev_ohlc = {
                    "High": float(df_5m["High"].max()),
                    "Low": float(df_5m["Low"].min()),
                    "Close": float(df_5m["Close"].iloc[0]),
                }

            symbols_data[sym] = {"df_5m": df_5m, "prev_day": prev_ohlc}
        except Exception as e:
            logger.warning(f"Failed to fetch intraday data for {sym}: {e}")

    # Pass current IST time (or during simulated off-hours run, active trading time e.g. "10:30")
    scan_time = time_str if is_market_open else "10:30"
    candidates = scanner.scan_universe(symbols_5m_data=symbols_data, current_time_str=scan_time)
    return {"status": "success", "count": len(candidates), "signals": candidates}
