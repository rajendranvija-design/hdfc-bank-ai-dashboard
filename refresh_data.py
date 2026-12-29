import json, math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier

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
    if df is None or len(df) < 160:
        return {"status":"insufficient_data","message":"At least 160 candles are required for walk-forward validation."}
    x = features(df)
    next_close = df["Close"].shift(-1)
    y = (next_close > df["Close"]).where(next_close.notna())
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
            model = RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=42, n_jobs=-1)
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
    final_model = RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=42, n_jobs=-1)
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
    mae = float(mean_absolute_error(actual_prices, predicted_prices))
    baseline_mae = float(mean_absolute_error(actual_prices, baseline_prices))
    return {"status":"experimental","horizon":horizon,"predicted_next_close":round(next_close,2),"reference_close":round(last_close,2),"test_samples":len(rows),"direction_accuracy_pct":round(correct/len(rows)*100,1),"baseline_direction_accuracy_pct":round(baseline_correct/len(rows)*100,1),"mae":round(mae,2),"baseline_mae":round(baseline_mae,2),"series":rows[-limit:],"validation":"Five-fold expanding walk-forward return regression; compared with a zero-return (last-close) baseline"}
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
    intraday = yf.Ticker(TICKER).history(period="60d", interval="5m", auto_adjust=False, prepost=False)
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
      "intraday_prediction":model_result(intraday,"next 5-minute candle"),
      "daily_prediction":model_result(daily,"next trading day"),
      "intraday_price_test":price_prediction_result(intraday,"next 5-minute candle",240),
      "daily_price_test":price_prediction_result(daily,"next trading day",180),
      "data_limits":{"intraday_history":"Yahoo Finance intraday history is limited to the latest 60 days","schedule":"GitHub Actions scheduled runs are best-effort and may be delayed","note":"Not an official NSE real-time feed"}
    }
    OUT.write_text(json.dumps(payload, separators=(",",":"), allow_nan=False), encoding="utf-8")
    print("Saved", len(payload["intraday_last"]), "15-minute candles and", len(payload["daily_last"]), "daily candles.")

if __name__ == "__main__":
    main()
