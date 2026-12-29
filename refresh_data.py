import json, math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error

OUT = Path("data.json")
TICKER = "HDFCBANK.NS"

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
    return x.replace([np.inf,-np.inf], np.nan)

def model_result(df, horizon):
    if df is None or len(df) < 100:
        return {"status":"insufficient_data","message":"At least 100 candles are required before testing a model."}
    x = features(df)
    y = (df["Close"].shift(-1) > df["Close"]).astype(int)
    data = x.copy()
    data["target"] = y
    data = data.dropna()
    if len(data) < 100:
        return {"status":"insufficient_data","message":"Not enough clean observations after feature preparation."}
    split = int(len(data)*0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    if len(test) < 20 or train["target"].nunique() < 2:
        return {"status":"insufficient_data","message":"Not enough independent test observations."}
    model = RandomForestClassifier(n_estimators=250, max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(train.drop(columns="target"), train["target"])
    pred = model.predict(test.drop(columns="target"))
    accuracy = accuracy_score(test["target"], pred)
    tested = pd.DataFrame({"actual":test["target"].astype(int), "predicted":pred.astype(int)}, index=test.index)
    tested["date"] = pd.to_datetime(tested.index).strftime("%Y-%m-%d")
    accuracy_by_date = []
    for date, group in tested.groupby("date", sort=True):
        accuracy_by_date.append({"date":date,"accuracy_pct":round(float((group["actual"] == group["predicted"]).mean()*100),1),"samples":int(len(group))})
    balanced = balanced_accuracy_score(test["target"], pred)
    latest_x = x.dropna().tail(1)
    if latest_x.empty:
        return {"status":"insufficient_data","message":"Latest candle is incomplete."}
    model.fit(data.drop(columns="target"), data["target"])
    prob_up = float(model.predict_proba(latest_x)[0][list(model.classes_).index(1)])
    last = float(df["Close"].iloc[-1])
    recent_vol = float(df["Close"].pct_change().tail(20).std())
    band = max(last * (recent_vol if math.isfinite(recent_vol) else 0.005), last*0.001)
    direction = "UP" if prob_up >= 0.55 else ("DOWN" if prob_up <= 0.45 else "NEUTRAL")
    return {"status":"experimental","horizon":horizon,"direction":direction,"probability_up_pct":round(prob_up*100,1),"reference_price":round(last,2),"estimated_low":round(last-band,2),"estimated_high":round(last+band,2),"test_samples":int(len(test)),"test_accuracy_pct":round(accuracy*100,1),"test_balanced_accuracy_pct":round(balanced*100,1),"accuracy_by_date":accuracy_by_date,"validation":"Chronological 80/20 holdout; one-step direction only; not a guarantee"}


def price_prediction_result(df, horizon, limit):
    if df is None or len(df) < 120:
        return {"status":"insufficient_data","message":"Not enough candles for price backtesting."}
    x = features(df)
    target = df["Close"].shift(-1)
    data = x.copy()
    data["actual_next_close"] = target
    data = data.dropna()
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    if len(test) < 20:
        return {"status":"insufficient_data","message":"Not enough independent test observations."}
    model = RandomForestRegressor(n_estimators=250, max_depth=6, min_samples_leaf=8, random_state=42, n_jobs=-1)
    model.fit(train.drop(columns="actual_next_close"), train["actual_next_close"])
    predicted = model.predict(test.drop(columns="actual_next_close"))
    previous = df.loc[test.index, "Close"].astype(float).to_numpy()
    actual = test["actual_next_close"].astype(float).to_numpy()
    pred_dir = predicted > previous
    actual_dir = actual > previous
    rows = []
    correct = 0
    for idx, a, p, ok in zip(test.index, actual, predicted, pred_dir == actual_dir):
        correct += int(ok)
        ts = pd.Timestamp(df.index[df.index.get_loc(idx)+1])
        if ts.tzinfo is None: ts = ts.tz_localize("Asia/Kolkata")
        else: ts = ts.tz_convert("Asia/Kolkata")
        rows.append({"time":ts.isoformat(),"actual_close":round(float(a),2),"predicted_close":round(float(p),2),"direction_correct":bool(ok),"running_accuracy_pct":round(correct/len(rows + [1])*100,1)})
    model.fit(data.drop(columns="actual_next_close"), data["actual_next_close"])
    latest_x = x.dropna().tail(1)
    next_close = float(model.predict(latest_x)[0])
    last_close = float(df["Close"].iloc[-1])
    return {"status":"experimental","horizon":horizon,"predicted_next_close":round(next_close,2),"reference_close":round(last_close,2),"test_samples":len(test),"direction_accuracy_pct":round(float((pred_dir == actual_dir).mean()*100),1),"mae":round(float(mean_absolute_error(actual,predicted)),2),"series":rows[-limit:],"validation":"Chronological 80/20 holdout; next-close regression; direction accuracy is based on predicted versus actual movement"}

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

def main():
    now = datetime.now(timezone.utc).isoformat()
    intraday = yf.Ticker(TICKER).history(period="60d", interval="15m", auto_adjust=False, prepost=False)
    daily = yf.Ticker(TICKER).history(period="5y", interval="1d", auto_adjust=False)
    intraday = intraday.dropna(subset=["Open","High","Low","Close"])
    intraday = filter_nse_session(intraday)
    daily = daily.dropna(subset=["Open","High","Low","Close"])
    if intraday.empty or daily.empty:
        raise RuntimeError("Yahoo Finance returned no usable HDFCBANK.NS candles.")
    payload = {
      "symbol":"HDFCBANK.NS","exchange":"NSE","currency":"INR",
      "provider":"Yahoo Finance via yfinance (unofficial; delayed/availability not guaranteed)",
      "updated_utc":now,"updated_ist":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
      "intraday_last":frame_to_records(intraday)[-240:],
      "daily_last":frame_to_records(daily)[-260:],
      "intraday_prediction":model_result(intraday,"next 15-minute candle"),
      "daily_prediction":model_result(daily,"next trading day"),
      "intraday_price_test":price_prediction_result(intraday,"next 15-minute candle",240),
      "daily_price_test":price_prediction_result(daily,"next trading day",180),
      "data_limits":{"intraday_history":"Yahoo Finance intraday history is limited to the latest 60 days","schedule":"GitHub Actions scheduled runs are best-effort and may be delayed","note":"Not an official NSE real-time feed"}
    }
    OUT.write_text(json.dumps(payload, separators=(",",":"), allow_nan=False), encoding="utf-8")
    print("Saved", len(payload["intraday_last"]), "15-minute candles and", len(payload["daily_last"]), "daily candles.")

if __name__ == "__main__":
    main()
