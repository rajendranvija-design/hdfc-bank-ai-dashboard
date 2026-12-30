import json, math, sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import feedparser
from urllib.parse import quote
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, precision_score, recall_score, f1_score, mean_squared_error
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier

TICKER = sys.argv[1] if len(sys.argv)>1 else "HDFCBANK.NS"
OUT = Path(sys.argv[2]) if len(sys.argv)>2 else Path("data.json")
STOCK_NAME = sys.argv[3] if len(sys.argv)>3 else "HDFC Bank"
EXCHANGE = sys.argv[4] if len(sys.argv)>4 else "NSE"

def frame_to_records(df):
    if df is None or df.empty:
        return []
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    time_col = "Datetime" if "Datetime" in df.columns else "Date"
    rows = []
    for _, r in df.iterrows():
        ts = pd.Timestamp(r[time_col])
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Kolkata")
        else:
            ts = ts.tz_convert("Asia/Kolkata")
        rows.append({"time": ts.isoformat(), **{k.lower(): round(float(r[k]), 2) for k in ["Open","High","Low","Close","Volume"] if k in r and pd.notna(r[k])}})
    return rows

def validate_ohlcv(df, label):
    """Normalize and validate OHLCV data before it reaches models or exports."""
    if df is None or df.empty:
        raise RuntimeError(f"{label}: provider returned no rows.")
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise RuntimeError(f"{label}: missing columns: {', '.join(missing)}")
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    out.index = idx
    duplicate_count = int(out.index.duplicated(keep="last").sum())
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    values = out[required].to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1)
    positive = (out[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    ordered = (
        (out["High"] >= out[["Open", "Close", "Low"]].max(axis=1)) &
        (out["Low"] <= out[["Open", "Close", "High"]].min(axis=1)) &
        (out["High"] >= out["Low"]) &
        (out["Volume"] >= 0)
    )
    valid = finite & positive.to_numpy() & ordered.to_numpy()
    invalid_count = int((~valid).sum())
    if invalid_count:
        # Provider occasionally emits isolated malformed candles. Exclude only those
        # rows, retain the valid history, and record the exclusion in validation.
        out = out.loc[valid].copy()
        if out.empty:
            raise RuntimeError(f"{label}: provider returned no valid OHLCV rows.")
    returns = out["Close"].pct_change().abs()
    jump_count = int((returns > 0.15).sum())
    issues = []
    if duplicate_count:
        issues.append(f"Removed {duplicate_count} duplicate timestamp(s).")
    if invalid_count:
        issues.append(f"Excluded {invalid_count} invalid OHLCV row(s) returned by the provider.")
    if jump_count:
        issues.append(f"Review required: {jump_count} close-to-close move(s) exceeded 15%.")
    return out, {
        "rows": int(len(out)),
        "duplicate_timestamps_removed": duplicate_count,
        "invalid_rows": invalid_count,
        "invalid_rows_excluded": invalid_count,
        "large_price_moves_over_15pct": jump_count,
        "status": "warning" if issues else "passed",
        "issues": issues
    }


def detect_intraday_gaps(df, now=None):
    """Report missing 5-minute slots only through the latest observed candle for an in-progress session."""
    if df is None or df.empty:
        return {"missing_candles": 0, "sessions_with_gaps": 0, "gaps": []}
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    now = now.astimezone(ZoneInfo("Asia/Kolkata"))
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    gaps = []
    for day in sorted(set(idx.date)):
        session = idx[idx.date == day].sort_values()
        session_start = pd.Timestamp(f"{day} 09:15", tz="Asia/Kolkata")
        session_close = pd.Timestamp(f"{day} 15:25", tz="Asia/Kolkata")
        # Do not count future candles as missing during today's still-open session.
        observed_end = min(session.max(), session_close)
        if day == now.date():
            current_slot = now.replace(second=0, microsecond=0, minute=(now.minute // 5) * 5)
            observed_end = min(observed_end, pd.Timestamp(current_slot))
        if observed_end < session_start:
            continue
        expected = pd.date_range(session_start, observed_end, freq="5min")
        missing = expected.difference(session)
        if len(missing):
            gaps.append({"date": str(day), "missing_candles": int(len(missing)), "first_missing": missing[0].isoformat(), "last_missing": missing[-1].isoformat()})
    return {"missing_candles": int(sum(g["missing_candles"] for g in gaps)), "sessions_with_gaps": len(gaps), "gaps": gaps[-20:]}


def latest_completed_daily_close(daily, now=None):
    """Return the latest completed daily close; never use today's partial candle pre-close."""
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date()
    eligible = daily
    if now.time() < datetime.strptime("15:35", "%H:%M").time():
        eligible = daily[pd.DatetimeIndex(daily.index).date < today]
    if eligible.empty:
        raise RuntimeError("No completed daily candle is available for the closing-price reference.")
    row = eligible.iloc[-1]
    ts = pd.Timestamp(eligible.index[-1])
    return {
        "date": ts.strftime("%Y-%m-%d"),
        "close": round(float(row["Close"]), 2)
    }


def validate_intraday_freshness(intraday, now=None):
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    latest = pd.Timestamp(intraday.index[-1])
    candle_end = latest + pd.Timedelta(minutes=5)
    age = max(0.0, (now - candle_end.to_pydatetime()).total_seconds() / 60.0)
    same_day_session = latest.date() == now.date() and now.weekday() < 5
    market_open = datetime.strptime("09:15", "%H:%M").time() <= now.time() <= datetime.strptime("15:35", "%H:%M").time()
    stale = bool(same_day_session and market_open and age > 20)
    return {
        "latest_candle_time_ist": latest.isoformat(),
        "estimated_candle_end_ist": candle_end.isoformat(),
        "age_minutes": round(age, 1),
        "status": "stale" if stale else "passed",
        "issues": ["Latest 5-minute candle is more than 20 minutes old during the NSE session."] if stale else []
    }


def features(df):
    x = pd.DataFrame(index=df.index)
    close = df["Close"].astype(float)
    vol = df["Volume"].astype(float).replace(0, np.nan)
    for n in [1,2,3,4,8]:
        x[f"ret{n}"] = close.pct_change(n)
    x["range"] = (df["High"] - df["Low"]) / close
    x["body"] = (df["Close"] - df["Open"]) / df["Open"]
    x["vol_change"] = vol.pct_change().replace([np.inf,-np.inf], np.nan)
    x["vol_mean_ratio"] = vol / vol.rolling(10).mean()
    x["ma_gap"] = close / close.rolling(10).mean() - 1
    x["std10"] = close.pct_change().rolling(10).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi14"] = 100 - (100 / (1 + rs))
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    x["macd"] = (ema12 - ema26) / close
    x["macd_signal"] = (ema12 - ema26).ewm(span=9, adjust=False).mean() / close
    for n in [5, 20]:
        x[f"ema_gap{n}"] = close / close.ewm(span=n, adjust=False).mean() - 1
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    x["bb_position"] = (close - (sma20 - 2*std20)) / (4*std20).replace(0, np.nan)
    x["bb_width"] = (4*std20) / sma20.replace(0, np.nan)
    tr = pd.concat([(df["High"]-df["Low"]), (df["High"]-close.shift()).abs(), (df["Low"]-close.shift()).abs()], axis=1).max(axis=1)
    x["atr14_pct"] = tr.rolling(14).mean() / close
    x["obv_change"] = (np.sign(close.diff()).fillna(0) * vol).rolling(10).sum() / vol.rolling(10).sum()
    return x.replace([np.inf,-np.inf], np.nan)

def model_result(df, horizon):
    if df is None or len(df) < 160:
        return {"status":"insufficient_data","message":"At least 160 candles are required for walk-forward validation."}
    x = features(df)
    next_close = df["Close"].shift(-1)
    valid_next = next_close.notna()
    if "5-minute" in horizon:
        delta_minutes = pd.Series(df.index, index=df.index).shift(-1).sub(pd.Series(df.index, index=df.index)).dt.total_seconds().div(60)
        valid_next &= delta_minutes.eq(5)
    y = (next_close > df["Close"]).where(valid_next)
    data = x.copy()
    data["target"] = y
    data = data.dropna()
    if len(data) < 160:
        return {"status":"insufficient_data","message":"Not enough clean observations after feature preparation."}
    X, target = data.drop(columns="target"), data["target"].astype(int)
    splitter = TimeSeriesSplit(n_splits=5)
    actual_all, pred_all, base_all, index_all = [], [], [], []
    for train_idx, test_idx in splitter.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
        if y_train.nunique() < 2:
            base = int(y_train.iloc[-1])
            pred = np.full(len(test_idx), base, dtype=int)
            base_pred = pred.copy()
        else:
            model = RandomForestClassifier(n_estimators=180, max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=42, n_jobs=2)
            model.fit(X_train, y_train)
            pred = model.predict(X_test).astype(int)
            baseline = DummyClassifier(strategy="prior")
            baseline.fit(X_train, y_train)
            base_pred = baseline.predict(X_test).astype(int)
        actual_all.extend(y_test.to_numpy().astype(int))
        pred_all.extend(pred)
        base_all.extend(base_pred)
        index_all.extend(y_test.index)
    actual_arr, pred_arr, base_arr = np.array(actual_all), np.array(pred_all), np.array(base_all)
    accuracy = accuracy_score(actual_arr, pred_arr)
    balanced = balanced_accuracy_score(actual_arr, pred_arr)
    baseline_accuracy = accuracy_score(actual_arr, base_arr)
    tested = pd.DataFrame({"actual":actual_arr,"predicted":pred_arr}, index=pd.Index(index_all))
    tested["date"] = pd.to_datetime(tested.index).strftime("%Y-%m-%d")
    accuracy_by_date = []
    for date, group in tested.groupby("date", sort=True):
        accuracy_by_date.append({"date":date,"accuracy_pct":round(float((group["actual"] == group["predicted"]).mean()*100),1),"samples":int(len(group))})
    latest_x = x.dropna().tail(1)
    if latest_x.empty:
        return {"status":"insufficient_data","message":"Latest candle is incomplete."}
    final_model = RandomForestClassifier(n_estimators=180, max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=42, n_jobs=2)
    final_model.fit(X, target)
    prob_up = float(final_model.predict_proba(latest_x)[0][list(final_model.classes_).index(1)])
    last = float(df["Close"].iloc[-1])
    recent_vol = float(df["Close"].pct_change().tail(20).std())
    band = max(last * (recent_vol if math.isfinite(recent_vol) else 0.005), last*0.001)
    direction = "UP" if prob_up >= 0.55 else ("DOWN" if prob_up <= 0.45 else "NEUTRAL")
    return {"status":"experimental","horizon":horizon,"direction":direction,"probability_up_pct":round(prob_up*100,1),"reference_price":round(last,2),"estimated_low":round(last-band,2),"estimated_high":round(last+band,2),"test_samples":int(len(actual_arr)),"test_accuracy_pct":round(accuracy*100,1),"test_balanced_accuracy_pct":round(balanced*100,1),"baseline_accuracy_pct":round(baseline_accuracy*100,1),"accuracy_by_date":accuracy_by_date,"validation":"Five-fold expanding walk-forward validation; compared with majority-class baseline; not a guarantee"}


def price_prediction_result(df, horizon, limit):
    if df is None or len(df) < 160:
        return {"status":"insufficient_data","message":"At least 160 candles are required for walk-forward price testing."}
    x = features(df)
    previous_close = df["Close"].astype(float)
    target_return = df["Close"].shift(-1).astype(float) / previous_close - 1.0
    valid_next = target_return.notna()
    if "5-minute" in horizon:
        delta_minutes = pd.Series(df.index, index=df.index).shift(-1).sub(pd.Series(df.index, index=df.index)).dt.total_seconds().div(60)
        valid_next &= delta_minutes.eq(5)
    target_return = target_return.where(valid_next)
    data = x.copy()
    data["target_return"] = target_return
    data = data.dropna()
    if len(data) < 160:
        return {"status":"insufficient_data","message":"Not enough clean observations for price testing."}
    X, target = data.drop(columns="target_return"), data["target_return"]
    splitter = TimeSeriesSplit(n_splits=5)
    rows, actual_prices, predicted_prices, baseline_prices = [], [], [], []
    correct, baseline_correct = 0, 0
    for train_idx, test_idx in splitter.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = target.iloc[train_idx]
        model = RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=15, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        predicted_returns = model.predict(X_test)
        for idx, ret in zip(X.index[test_idx], predicted_returns):
            prev = float(previous_close.loc[idx])
            actual = float(df["Close"].shift(-1).loc[idx])
            predicted = prev * (1.0 + float(ret))
            baseline = prev
            ok = (predicted > prev) == (actual > prev)
            base_ok = (baseline > prev) == (actual > prev)
            correct += int(ok)
            baseline_correct += int(base_ok)
            next_pos = df.index.get_loc(idx) + 1
            ts = pd.Timestamp(df.index[next_pos])
            if ts.tzinfo is None: ts = ts.tz_localize("Asia/Kolkata")
            else: ts = ts.tz_convert("Asia/Kolkata")
            rows.append({"time":ts.isoformat(),"actual_close":round(actual,2),"predicted_close":round(predicted,2),"baseline_close":round(baseline,2),"direction_correct":bool(ok),"running_accuracy_pct":round(correct/len(rows + [1])*100,1)})
            actual_prices.append(actual)
            predicted_prices.append(predicted)
            baseline_prices.append(baseline)
    final_model = RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=15, random_state=42, n_jobs=-1)
    final_model.fit(X, target)
    latest_x = x.dropna().tail(1)
    last_close = float(df["Close"].iloc[-1])
    next_close = last_close * (1.0 + float(final_model.predict(latest_x)[0]))
    last_ts = pd.Timestamp(df.index[-1])
    next_ts = last_ts + pd.Timedelta(minutes=5)
    if next_ts.time() > datetime.strptime("15:30", "%H:%M").time():
        next_day = pd.Timestamp(last_ts.tz_convert("Asia/Kolkata").date()) + pd.offsets.BDay(1)
        next_ts = pd.Timestamp(f"{next_day:%Y-%m-%d} 09:20", tz="Asia/Kolkata")
    elif next_ts.time() < datetime.strptime("09:20", "%H:%M").time():
        next_ts = pd.Timestamp(f"{last_ts:%Y-%m-%d} 09:20", tz="Asia/Kolkata")
    next_prediction_time = next_ts.tz_convert("Asia/Kolkata").isoformat()
    mae = float(mean_absolute_error(actual_prices, predicted_prices))
    baseline_mae = float(mean_absolute_error(actual_prices, baseline_prices))
    return {"status":"experimental","horizon":horizon,"predicted_next_close":round(next_close,2),"predicted_next_time":next_prediction_time,"reference_close":round(last_close,2),"test_samples":len(rows),"direction_accuracy_pct":round(correct/len(rows)*100,1),"baseline_direction_accuracy_pct":round(baseline_correct/len(rows)*100,1),"mae":round(mae,2),"baseline_mae":round(baseline_mae,2),"series":rows[-limit:],"validation":"Five-fold expanding walk-forward return regression; compared with a zero-return (last-close) baseline; next-candle estimate is experimental, not guaranteed"}
def filter_nse_session(df):
    if df is None or df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    out = df.copy()
    out.index = idx
    return out.between_time("09:15", "16:00", inclusive="both")


def forecast_next_session(df):
    """Recursive experimental close-price path for the next NSE weekday session."""
    if df is None or len(df) < 160:
        return {"status":"insufficient_data","message":"At least 160 five-minute candles are required."}
    x = features(df)
    close = df["Close"].astype(float)
    target_return = close.shift(-1) / close - 1.0
    train = x.copy()
    train["target_return"] = target_return
    train = train.dropna()
    if len(train) < 160:
        return {"status":"insufficient_data","message":"Not enough clean observations to build the session forecast."}
    X, y = train.drop(columns="target_return"), train["target_return"]
    model = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=12,
                                  random_state=42, n_jobs=-1)
    model.fit(X, y)
    # Next weekday after the last available candle. Exchange holidays can move the session.
    last_ts = pd.Timestamp(df.index[-1])
    session_day = (last_ts.tz_convert("Asia/Kolkata").date() if last_ts.tzinfo else last_ts.date())
    session_day = pd.Timestamp(session_day) + pd.offsets.BDay(1)
    session_date = session_day.strftime("%Y-%m-%d")
    extended = df.copy()
    recent_ranges = ((df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)).tail(60)
    typical_range = float(recent_ranges.median()) if recent_ranges.notna().any() else 0.002
    typical_range = max(typical_range, 0.0005)
    volume_by_time = df.groupby(df.index.strftime("%H:%M"))["Volume"].median()
    fallback_volume = float(df["Volume"].tail(60).median())
    rows = []
    prev_close = float(close.iloc[-1])
    for i in range(75):  # 75 five-minute candles; close timestamps 09:20 through 15:30
        minute = 9*60 + 15 + (i+1)*5
        hh, mm = divmod(minute, 60)
        ts = pd.Timestamp(f"{session_date} {hh:02d}:{mm:02d}", tz="Asia/Kolkata")
        current_features = features(extended).dropna().tail(1)
        if current_features.empty:
            return {"status":"insufficient_data","message":"Could not calculate recursive forecast features."}
        predicted_return = float(model.predict(current_features[X.columns])[0])
        # Keep extreme recursive steps from exploding; this is a stability guard, not a confidence interval.
        predicted_return = float(np.clip(predicted_return, -0.025, 0.025))
        predicted_close = max(0.01, prev_close * (1.0 + predicted_return))
        half_range = max(prev_close * typical_range * 0.5, 0.05)
        slot_minute = minute - 5
        slot_hh, slot_mm = divmod(slot_minute, 60)
        slot = f"{slot_hh:02d}:{slot_mm:02d}"
        slot_volume = float(volume_by_time.get(slot, fallback_volume))
        rows.append({"time":ts.isoformat(),"predicted_close":round(predicted_close,2),
                     "estimated_low":round(min(prev_close,predicted_close)-half_range,2),
                     "estimated_high":round(max(prev_close,predicted_close)+half_range,2)})
        synthetic = pd.DataFrame([{"Open":prev_close,"High":max(prev_close,predicted_close)+half_range,
                                   "Low":min(prev_close,predicted_close)-half_range,
                                   "Close":predicted_close,"Volume":slot_volume}], index=[ts])
        extended = pd.concat([extended, synthetic])
        prev_close = predicted_close
    return {"status":"experimental","session_date":session_date,"interval_minutes":5,
            "forecast_candles":len(rows),"reference_close":round(float(close.iloc[-1]),2),
            "series":rows,"method":"Recursive RandomForest return forecast; each timestamp is the 5-minute candle close; future candles are model-generated",
            "calendar_note":"Next weekday estimate; NSE holidays may shift the actual next session."}


def model_comparison(df, horizon):
    """Paired expanding-window out-of-sample comparison: Random Forest vs XGBoost."""
    if df is None or len(df) < 220:
        return {"status":"insufficient_data","message":"At least 220 candles are required for model comparison."}
    x = features(df)
    close = df["Close"].astype(float)
    nxt = close.shift(-1)
    valid_next = nxt.notna()
    if "5-minute" in horizon:
        delta_minutes = pd.Series(df.index, index=df.index).shift(-1).sub(pd.Series(df.index, index=df.index)).dt.total_seconds().div(60)
        valid_next &= delta_minutes.eq(5)
    frame = x.copy()
    frame["direction"] = (nxt > close).where(valid_next)
    frame["target_return"] = (nxt / close - 1).where(valid_next)
    frame = frame.replace([np.inf,-np.inf],np.nan).dropna()
    if len(frame) < 220:
        return {"status":"insufficient_data","message":"Not enough clean rows for paired walk-forward testing."}
    X=frame.drop(columns=["direction","target_return"])
    yd=frame["direction"].astype(int); yr=frame["target_return"].astype(float)
    split=TimeSeriesSplit(n_splits=5)
    names=["Random Forest","XGBoost"]
    cls={n:{"actual":[],"pred":[]} for n in names}
    reg={n:{"actual":[],"pred":[]} for n in names}
    baseline_dir=[]; baseline_ret=[]
    for tr,te in split.split(X):
        xt,xv=X.iloc[tr],X.iloc[te]; ytr=yd.iloc[tr]; yv=yd.iloc[te]
        yrt=yr.iloc[tr]; yrv=yr.iloc[te]
        dc=DummyClassifier(strategy="prior").fit(xt,ytr)
        baseline_dir.extend(dc.predict(xv).astype(int).tolist())
        baseline_ret.extend(np.zeros(len(te)).tolist())
        models_c=[
          RandomForestClassifier(n_estimators=180,max_depth=5,min_samples_leaf=12,class_weight="balanced",random_state=42,n_jobs=2),
          XGBClassifier(n_estimators=180,max_depth=3,learning_rate=0.035,subsample=0.85,colsample_bytree=0.85,
                        reg_lambda=3,min_child_weight=8,objective="binary:logistic",eval_metric="logloss",
                        random_state=42,n_jobs=2,tree_method="hist")
        ]
        models_r=[
          RandomForestRegressor(n_estimators=180,max_depth=5,min_samples_leaf=12,random_state=42,n_jobs=2),
          XGBRegressor(n_estimators=180,max_depth=3,learning_rate=0.035,subsample=0.85,colsample_bytree=0.85,
                       reg_lambda=3,min_child_weight=8,objective="reg:squarederror",random_state=42,n_jobs=2,tree_method="hist")
        ]
        for name,mc,mr in zip(names,models_c,models_r):
            mc.fit(xt,ytr); mp=mc.predict(xv).astype(int)
            mr.fit(xt,yrt); rp=mr.predict(xv)
            cls[name]["actual"].extend(yv.astype(int).tolist()); cls[name]["pred"].extend(mp.tolist())
            reg[name]["actual"].extend(yrv.astype(float).tolist()); reg[name]["pred"].extend(rp.astype(float).tolist())
    out={}
    for name in names:
        a=np.array(cls[name]["actual"]); p=np.array(cls[name]["pred"])
        ya=np.array(reg[name]["actual"]); yp=np.array(reg[name]["pred"])
        prices=close.loc[frame.index].to_numpy()[-len(ya):]
        # Regression errors are expressed in rupees after converting predicted returns to prices.
        actual_price=prices*(1+ya); pred_price=prices*(1+yp)
        out[name]={
          "direction_accuracy_pct":round(accuracy_score(a,p)*100,2),
          "balanced_accuracy_pct":round(balanced_accuracy_score(a,p)*100,2),
          "precision_up_pct":round(precision_score(a,p,zero_division=0)*100,2),
          "recall_up_pct":round(recall_score(a,p,zero_division=0)*100,2),
          "f1_up_pct":round(f1_score(a,p,zero_division=0)*100,2),
          "price_mae":round(float(mean_absolute_error(actual_price,pred_price)),3),
          "price_rmse":round(float(mean_squared_error(actual_price,pred_price)**0.5),3),
          "samples":int(len(a))}
    a=np.array(cls[names[0]]["actual"]); bp=np.array(baseline_dir)
    ya=np.array(reg[names[0]]["actual"])
    price_base=close.loc[frame.index].to_numpy()[-len(ya):]
    actual_price=price_base*(1+ya)
    baseline_price=price_base
    out["Baselines"]={
      "direction_accuracy_pct":round(accuracy_score(a,bp)*100,2),
      "balanced_accuracy_pct":round(balanced_accuracy_score(a,bp)*100,2),
      "precision_up_pct":round(precision_score(a,bp,zero_division=0)*100,2),
      "recall_up_pct":round(recall_score(a,bp,zero_division=0)*100,2),
      "f1_up_pct":round(f1_score(a,bp,zero_division=0)*100,2),
      "price_mae":round(float(mean_absolute_error(actual_price,baseline_price)),3),
      "price_rmse":round(float(mean_squared_error(actual_price,baseline_price)**0.5),3),
      "samples":int(len(a))}
    best_dir=max(names,key=lambda n:out[n]["balanced_accuracy_pct"])
    best_price=min(names,key=lambda n:out[n]["price_mae"])
    return {"status":"experimental","horizon":horizon,"validation":"Same five expanding TimeSeriesSplit folds for both models; no random shuffle; compared against majority-direction and zero-return price baselines.","feature_count":int(X.shape[1]),"models":out,"best_direction_model":best_dir,"best_price_model":best_price}



def market_news_and_reasons(stock_daily, stock_intraday):
    factors, headlines = [], []
    def add(name, impact, detail, value=None):
        factors.append({"factor":name,"impact":impact,"detail":detail,"value":value})
    def ret(ticker, period="1mo"):
        h=yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
        if h is None or len(h)<2: return None
        return float(h["Close"].iloc[-1]/h["Close"].iloc[0]-1)*100
    cl=stock_daily["Close"].astype(float)
    for label,n in [("1 week",5),("1 month",21),("3 months",63),("1 year",252)]:
        if len(cl)>n:
            v=float(cl.iloc[-1]/cl.iloc[-n-1]-1)*100
            add(STOCK_NAME+" "+label+" performance","positive" if v>.5 else "negative" if v<-.5 else "neutral",
                f"Share price is {abs(v):.2f}% {'higher' if v>=0 else 'lower'} over {label}.",round(v,2))
    delta=cl.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=-delta.clip(upper=0).rolling(14).mean()
    rs=gain.iloc[-1]/loss.iloc[-1] if pd.notna(loss.iloc[-1]) and loss.iloc[-1]!=0 else np.nan
    rsi=float(100-100/(1+rs)) if pd.notna(rs) else 50.0
    add("RSI momentum","positive" if rsi<35 else "negative" if rsi>70 else "neutral",
        ("Possible oversold condition" if rsi<35 else "Possible overbought condition" if rsi>70 else "Momentum is in a middle range")+f" (RSI {rsi:.1f}).",round(rsi,1))
    macd=cl.ewm(span=12,adjust=False).mean()-cl.ewm(span=26,adjust=False).mean()
    signal=macd.ewm(span=9,adjust=False).mean(); m=float(macd.iloc[-1]-signal.iloc[-1])
    add("MACD momentum","positive" if m>0 else "negative" if m<0 else "neutral",
        "Momentum is above its signal line." if m>0 else "Momentum is below its signal line." if m<0 else "Momentum lines are together.",round(m,3))
    for n in [20,50,200]:
        if len(cl)>n:
            avg=float(cl.rolling(n).mean().iloc[-1]); px=float(cl.iloc[-1])
            add(f"Price vs {n}-day average","positive" if px>avg*1.002 else "negative" if px<avg*.998 else "neutral",
                f"Latest price ₹{px:.2f} is {'above' if px>avg else 'below'} the {n}-day average ₹{avg:.2f}.",round(avg,2))
    if len(stock_daily)>21:
        ratio=float(stock_daily["Volume"].iloc[-1]/stock_daily["Volume"].tail(20).mean())
        add("Trading volume","neutral" if ratio<1.5 else "positive" if cl.iloc[-1]>cl.iloc[-2] else "negative",
            f"Latest volume is {ratio:.1f} times its 20-day average.",round(ratio,2))
    for ticker,label in [("^NSEBANK","Nifty Bank"),("^NSEI","Nifty 50"),("^GSPC","S&P 500"),("^IXIC","Nasdaq")]:
        try:
            v=ret(ticker)
            if v is not None: add(label,"positive" if v>.5 else "negative" if v<-.5 else "neutral",f"{label} moved {v:+.2f}% over the latest month.",round(v,2))
        except Exception: add(label,"unavailable","Market data was unavailable in this refresh.")
    for ticker,label in [("CL=F","Crude oil"),("INR=X","USD/INR"),("^TNX","US 10-year yield")]:
        try:
            v=ret(ticker)
            if v is not None: add(label,"negative" if v>.75 else "positive" if v<-.75 else "neutral",f"{label} changed {v:+.2f}% over the latest month; rising values can add inflation, currency or global-rate pressure.",round(v,2))
        except Exception: add(label,"unavailable","This indicator was unavailable in the latest refresh.")
    queries=[STOCK_NAME+" company results announcements",STOCK_NAME+" share news", "Indian stock market sector news", "global markets central banks interest rates oil"]
    seen=set()
    positive=["profit growth","beats estimates","record profit","strong growth","upgrade","buyback","dividend","capital raise","rate cut","inflation eases","deposit growth"]
    negative=["fraud","cyber attack","cybersecurity incident","penalty","fine","lawsuit","resigns","resignation","downgrade","misses estimates","profit falls","margin pressure","rate hike","geopolitical tension","war","oil surge","outflow"]
    for q in queries:
        try:
            feed=feedparser.parse("https://news.google.com/rss/search?q="+quote(q)+"&hl=en-IN&gl=IN&ceid=IN:en")
            for e in feed.entries[:12]:
                title=str(e.get("title","")).strip()
                if not title or title in seen: continue
                seen.add(title); low=title.lower()
                p=sum(w in low for w in positive); n=sum(w in low for w in negative)
                impact="positive" if p>n else "negative" if n>p else "neutral"
                headlines.append({"title":title,"source":str(e.get("source",{}).get("title","News source")),"published":str(e.get("published","")),"link":str(e.get("link","")),"impact":impact})
        except Exception: pass
    # Exclude undated and stale headlines; keep only the last 7 days and newest first.
    from email.utils import parsedate_to_datetime
    fresh_headlines=[]
    now_utc=datetime.now(timezone.utc)
    for item in headlines:
        try:
            published=parsedate_to_datetime(item.get("published",""))
            if published.tzinfo is None: published=published.replace(tzinfo=timezone.utc)
            age=(now_utc-published.astimezone(timezone.utc)).total_seconds()
            if 0 <= age <= 7*24*60*60:
                item["age_hours"]=round(age/3600,1)
                fresh_headlines.append(item)
        except Exception:
            continue
    headlines=sorted(fresh_headlines,key=lambda x:x.get("age_hours",9999))[:12]
    p=sum(x["impact"]=="positive" for x in headlines); n=sum(x["impact"]=="negative" for x in headlines)
    add("Recent news","positive" if p>n else "negative" if n>p else "neutral",
        f"{len(headlines)} recent headlines collected; {p} matched positive keywords and {n} matched negative keywords. Read the headlines before drawing a conclusion.",len(headlines))
    pos=sum(x["impact"]=="positive" for x in factors); neg=sum(x["impact"]=="negative" for x in factors)
    return {"status":"available","updated_ist":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
      "overall_tone":"positive" if pos>neg else "negative" if neg>pos else "mixed",
      "plain_summary":f"{pos} factors support a rise, {neg} point to pressure, and {len(factors)-pos-neg} are neutral or unavailable.",
      "factors":factors,"news":headlines,
      "limitations":"Market feeds may be delayed. Only dated headlines from the last 7 days are shown. News tone uses simple headline keywords, not verified AI interpretation. RSS search is not a complete historical news archive or guaranteed real-time feed."}


def main():
    now = datetime.now(timezone.utc).isoformat()
    intraday = yf.Ticker(TICKER).history(period="60d", interval="5m", auto_adjust=False, prepost=False)
    daily = yf.Ticker(TICKER).history(period="5y", interval="1d", auto_adjust=False)
    if intraday.empty or daily.empty:
        reason = f"No verified Yahoo Finance OHLCV feed is available for {TICKER}."
        payload = {
          "symbol":TICKER,"company":STOCK_NAME,"exchange":EXCHANGE,"currency":"INR",
          "provider":"Yahoo Finance via yfinance (unofficial)",
          "updated_utc":now,"updated_ist":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),"models_updated_ist":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
          "feed_status":"unavailable","feed_message":reason,
          "data_validation":{"status":"unavailable","issues":[reason]},
          "intraday_last":[],"daily_last":[],
          "intraday_prediction":{"status":"unavailable","message":reason},
          "next_session_5m_forecast":{"status":"unavailable","message":reason,"series":[]},
          "daily_prediction":{"status":"unavailable","message":reason},
          "market_context":{"status":"unavailable","plain_summary":reason,"factors":[],"news":[]},
          "intraday_model_comparison":{"status":"unavailable","models":{}},
          "daily_model_comparison":{"status":"unavailable","models":{}},
          "intraday_price_test":{"status":"unavailable","series":[]},
          "daily_price_test":{"status":"unavailable","series":[]},
          "data_limits":{"note":reason}
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, separators=(",",":"), allow_nan=False), encoding="utf-8")
        print(reason)
        return
    intraday = filter_nse_session(intraday)
    intraday, intraday_validation = validate_ohlcv(intraday, "5-minute data")
    intraday_gaps = detect_intraday_gaps(intraday)
    if intraday_gaps["missing_candles"]:
        intraday_validation["status"] = "warning"
        intraday_validation["issues"].append(f"Yahoo Finance omitted {intraday_gaps['missing_candles']} expected 5-minute candle(s) across {intraday_gaps['sessions_with_gaps']} session(s); no synthetic candles were created.")
    daily, daily_validation = validate_ohlcv(daily, "Daily data")
    # Exclude today's still-forming daily candle until after the exchange close buffer.
    close_reference = latest_completed_daily_close(daily)
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    intraday_freshness = validate_intraday_freshness(intraday, now_ist)
    if intraday_freshness["status"] == "stale":
        raise RuntimeError("Stale intraday data: " + " ".join(intraday_freshness["issues"]))
    daily = daily[pd.DatetimeIndex(daily.index).date <= pd.Timestamp(close_reference["date"]).date()]
    if intraday.empty or daily.empty:
        raise RuntimeError(f"Yahoo Finance returned no usable completed {TICKER} candles.")
    next_session_forecast = forecast_next_session(intraday)
    if next_session_forecast.get("status") == "experimental":
        next_session_forecast["reference_close"] = close_reference["close"]
        next_session_forecast["reference_close_date"] = close_reference["date"]
    intraday_models = model_comparison(intraday,"next 5-minute candle")
    daily_models = model_comparison(daily,"next trading day")
    intraday_prediction = model_result(intraday,"next 5-minute candle")
    daily_prediction = model_result(daily,"next trading day")
    intraday_price_test = price_prediction_result(intraday,"next 5-minute candle",240)
    daily_price_test = price_prediction_result(daily,"next trading day",180)
    def apply_prediction_gate(prediction, comparison):
        if prediction.get("status") != "experimental" or comparison.get("status") != "experimental":
            return prediction
        baseline = comparison.get("models",{}).get("Baselines",{})
        # The live prediction is generated by Random Forest, so validate that same
        # algorithm rather than allowing XGBoost's score to approve a different model.
        live_model = comparison.get("models",{}).get("Random Forest")
        if not baseline or not live_model:
            prediction.update({"status":"not_validated","direction":"NO RELIABLE EDGE","message":"Random Forest comparison is unavailable; directional signal suppressed."})
            return prediction
        edge = live_model.get("balanced_accuracy_pct",0)-baseline.get("balanced_accuracy_pct",0)
        if live_model.get("samples",0) < 200 or edge < 2.0:
            prediction.update({"status":"not_validated","direction":"NO RELIABLE EDGE","message":f"Random Forest out-of-sample balanced-accuracy improvement over baseline is only {edge:.2f} percentage points; directional signal suppressed.","validation_gate":{"validated_model":"Random Forest","model_balanced_accuracy_pct":live_model.get("balanced_accuracy_pct"),"baseline_balanced_accuracy_pct":baseline.get("balanced_accuracy_pct"),"improvement_percentage_points":round(edge,2),"test_samples":live_model.get("samples",0),"minimum_samples":200,"minimum_edge_percentage_points":2.0}})
        else:
            prediction["validation_gate"]={"status":"passed","validated_model":"Random Forest","model_balanced_accuracy_pct":live_model.get("balanced_accuracy_pct"),"baseline_balanced_accuracy_pct":baseline.get("balanced_accuracy_pct"),"improvement_percentage_points":round(edge,2),"samples":live_model.get("samples")}
        return prediction
    intraday_prediction=apply_prediction_gate(intraday_prediction,intraday_models)
    daily_prediction=apply_prediction_gate(daily_prediction,daily_models)
    payload = {
      "symbol":TICKER,"company":STOCK_NAME,"exchange":EXCHANGE,"currency":"INR",
      "provider":"Yahoo Finance via yfinance (unofficial; delayed/availability not guaranteed)",
      "updated_utc":now,"updated_ist":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
      "data_validation":{
        "status":"warning" if intraday_validation["status"] == "warning" or daily_validation["status"] == "warning" else "passed",
        "intraday":intraday_validation,"intraday_gaps":intraday_gaps,"daily":daily_validation,
        "intraday_freshness":intraday_freshness,
        "completed_daily_close":close_reference,
        "checks":["Required OHLCV columns","Finite positive OHLC prices","High/low consistency","Non-negative volume","Duplicate timestamp removal","Intraday freshness","Completed daily close reference"]
      },
      "intraday_last":frame_to_records(intraday)[-240:],
      "daily_last":frame_to_records(daily)[-260:],
      "intraday_prediction":intraday_prediction,
      "next_session_5m_forecast":next_session_forecast,
      "daily_prediction":daily_prediction,
      "market_context":market_news_and_reasons(daily,intraday),
      "intraday_model_comparison":intraday_models,
      "daily_model_comparison":daily_models,
      "intraday_price_test":intraday_price_test,
      "daily_price_test":daily_price_test,
      "data_limits":{"intraday_history":"Yahoo Finance intraday history is limited to the latest 60 days","schedule":"GitHub Actions scheduled runs are best-effort and may be delayed","note":"Not an official NSE real-time feed"}
    }
    OUT.write_text(json.dumps(payload, separators=(",",":"), allow_nan=False), encoding="utf-8")
    print("Saved", len(payload["intraday_last"]), "5-minute candles and", len(payload["daily_last"]), "daily candles.")

if __name__ == "__main__":
    main()
