import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
INSTRUMENTS = [
    ("HDFCBANK.NS", Path("data.json")),
    ("BHARTIARTL.NS", Path("data/BHARTIARTL.json")),
    ("KPITTECH.NS", Path("data/KPITTECH.json")),
    ("TATAELXSI.NS", Path("data/TATAELXSI.json")),
    ("544937.BO", Path("data/NSEINDIA.json")),
]

def records(frame):
    if frame is None or frame.empty:
        raise ValueError("provider returned no candles")
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in frame.columns for c in required):
        raise ValueError("provider response is missing OHLCV columns")
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    valid = (
        (frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "Close", "High"]].min(axis=1))
        & (frame["Volume"] >= 0)
    )
    frame = frame.loc[valid].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.empty:
        raise ValueError("provider returned no valid OHLCV candles")
    out = []
    for ts, row in frame.iterrows():
        stamp = pd.Timestamp(ts)
        stamp = stamp.tz_localize(IST) if stamp.tzinfo is None else stamp.tz_convert(IST)
        out.append({"time": stamp.isoformat(), **{
            key.lower(): round(float(row[key]), 2) if key != "Volume" else int(row[key])
            for key in required
        }})
    return out

def refresh(symbol, path):
    old = {}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
    # Fetch independently. A failed provider response never overwrites good cached data.
    ticker = yf.Ticker(symbol)
    intraday = records(ticker.history(period="60d", interval="5m", auto_adjust=False, prepost=False))
    daily = records(ticker.history(period="5y", interval="1d", auto_adjust=False))
    now_ist = datetime.now(IST)
    now = now_ist.isoformat()
    previous_model_time = old.get("models_updated_ist") or old.get("updated_ist")

    old["symbol"] = old.get("symbol") or symbol
    old["provider"] = "Yahoo Finance via yfinance (unofficial; delayed/availability not guaranteed)"
    old["intraday_last"] = intraday[-240:]
    old["daily_last"] = daily[-260:]
    old["updated_utc"] = datetime.now(timezone.utc).isoformat()
    old["updated_ist"] = now
    old["price_updated_ist"] = now
    old["models_updated_ist"] = previous_model_time or "Not yet refreshed by the model workflow"

    latest = pd.Timestamp(intraday[-1]["time"])
    candle_end = latest + pd.Timedelta(minutes=5)
    age = max(0.0, (now_ist - candle_end.to_pydatetime()).total_seconds() / 60)
    in_session = now_ist.weekday() < 5 and datetime.strptime("09:15", "%H:%M").time() <= now_ist.time() <= datetime.strptime("15:35", "%H:%M").time()
    stale = bool(in_session and (latest.date() != now_ist.date() or age > 20))
    validation = old.get("data_validation") or {}
    validation["intraday_freshness"] = {
        "latest_candle_time_ist": latest.isoformat(),
        "estimated_candle_end_ist": candle_end.isoformat(),
        "age_minutes": round(age, 1),
        "status": "stale" if stale else "passed",
        "issues": ["Latest provider candle is from an earlier date or more than 20 minutes old during NSE hours."] if stale else [],
    }
    old["data_validation"] = validation
    old["feed_status"] = "stale" if stale else "available"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(old, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    print(f"{symbol}: {len(intraday)} intraday, {len(daily)} daily; latest candle {latest.isoformat()}; stale={stale}")

def main():
    failures = []
    for symbol, path in INSTRUMENTS:
        try:
            refresh(symbol, path)
        except Exception as exc:
            now = datetime.now(IST).isoformat()
            message = f"{type(exc).__name__}: {exc}"
            print(f"ERROR {symbol}: {message}", file=sys.stderr)
            old = {}
            if path.exists():
                try:
                    old = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    old = {}
            old["symbol"] = old.get("symbol") or symbol
            old["feed_status"] = "unavailable"
            old["feed_message"] = message
            old["price_attempt_ist"] = now
            validation = old.get("data_validation") or {}
            validation["status"] = "unavailable"
            validation["issues"] = list(dict.fromkeys((validation.get("issues") or []) + [f"Latest price refresh failed: {message}"]))
            validation["intraday_freshness"] = {
                "status": "unavailable",
                "issues": [f"Latest price refresh failed: {message}"]
            }
            old["data_validation"] = validation
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(old, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            failures.append(symbol)
    if failures:
        print("FAILED REQUIRED FEEDS: " + ", ".join(failures), file=sys.stderr)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
