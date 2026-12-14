import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

WIB = timezone(timedelta(hours=7))


def get_idx_tick(price: float) -> int:
    """Fraksi harga BEI sesuai Peraturan II-A / SK Kep-00136/BEI/09-2026."""
    if price < 200:
        return 1
    if price < 500:
        return 2
    if price < 2000:
        return 5
    if price < 5000:
        return 10
    return 25


def calc_arb_floor(prev_close: float) -> int:
    """Batas ARB sesuai SK Direksi BEI No. Kep-00158/BEI/10-2026."""
    if prev_close <= 10:
        return max(1, int(round(prev_close - 1)))
    if prev_close <= 14:
        return int(round(prev_close - 1))
    raw_floor = prev_close * 0.93
    tick = get_idx_tick(raw_floor)
    return int(math.ceil(raw_floor / tick) * tick)


def compute_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else 50.0


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (pd.Series(minus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan))
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    val = adx.iloc[-1]
    return float(val) if pd.notna(val) else 20.0


def compute_cmf(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    hl = (high - low).replace(0, np.nan)
    clv = (((close - low) - (high - close)) / hl).fillna(0.0)
    mfv = clv * volume
    vol_sum = volume.rolling(period).sum().replace(0, np.nan)
    cmf = mfv.rolling(period).sum() / vol_sum
    val = cmf.iloc[-1]
    return float(val) if pd.notna(val) else 0.0


def refresh_ticker_universe(base_path: str) -> list[str]:
    with open(base_path, "r", encoding="utf-8") as f:
        tickers = set(json.load(f))

    mirror_urls = [
        "https://raw.githubusercontent.com/wildangunawan/Dataset-Saham-IDX/master/Daftar%20Saham%20%20-%2020240205.csv"
    ]
    for url in mirror_urls:
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200 and len(resp.text) > 500:
                for line in resp.text.splitlines()[1:]:
                    parts = line.split(",")
                    if parts and len(parts[0].strip()) == 4 and parts[0].strip().isalpha():
                        tickers.add(parts[0].strip().upper())
        except Exception:
            pass

    sorted_tickers = sorted(tickers)
    with open(base_path, "w", encoding="utf-8") as f:
        json.dump(sorted_tickers, f, indent=2)
    return sorted_tickers


def evaluate_ticker(ticker: str, df: pd.DataFrame) -> dict | None:
    if df is None or df.empty or len(df) < 55:
        return None

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 55:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_p = df["Open"]
    vol = df["Volume"]

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    last_high = float(high.iloc[-1])
    last_low = float(low.iloc[-1])
    last_open = float(open_p.iloc[-1])
    last_vol = float(vol.iloc[-1])

    if last_close < 15 or prev_close < 15 or last_vol <= 0:
        return None

    turnover_rp = last_close * last_vol
    if turnover_rp < 500_000_000:
        return None

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    vol_ma20 = float(vol.rolling(20).mean().iloc[-1])
    rvol = (last_vol / vol_ma20) if vol_ma20 > 0 else 1.0
    cmf = compute_cmf(high, low, close, vol, 20)
    adx = compute_adx(high, low, close, 14)
    rsi = compute_rsi(close, 14)

    hl_span = max(1e-6, last_high - last_low)
    clv = (last_close - last_low) / hl_span
    high_20 = float(high.iloc[-21:-1].max())
    breakout = last_close >= high_20 * 0.995

    arb_floor = calc_arb_floor(prev_close)
    dist_arb_pct = ((last_close - arb_floor) / last_close) * 100.0

    gate1_trend = last_close > ema20 and ema20 >= ema50 * 0.985
    gate2_rvol = rvol >= 1.35
    gate3_cmf = cmf > 0.02
    gate4_adx = adx >= 20.0
    gate5_mom = (48.0 <= rsi <= 76.0) and (clv >= 0.65)
    gate6_arb = dist_arb_pct >= 3.5

    gates_passed = sum([gate1_trend, gate2_rvol, gate3_cmf, gate4_adx, gate5_mom, gate6_arb])
    if gates_passed < 5:
        return None

    if clv >= 0.80 and last_close >= last_open and rvol >= 1.6:
        mode = "BSJP"
    elif adx >= 26.0 and ema20 > ema50 and cmf >= 0.08:
        mode = "BJSP"
    else:
        mode = "BPJS"

    score = 55
    score += min(12, int((rvol - 1.0) * 6))
    score += min(10, int(max(0.0, cmf) * 35))
    score += min(10, int(max(0.0, adx - 18) * 0.5))
    score += 8 if clv >= 0.80 else 4
    score += 5 if breakout else 0
    score = max(60, min(99, score))

    hist_60 = [round(float(x), 2) for x in close.tail(60).tolist()]

    return {
        "ticker": ticker,
        "sector": "BEI Reguler",
        "mode": mode,
        "price": int(round(last_close)),
        "prevClose": int(round(prev_close)),
        "score": int(score),
        "gatesPassed": int(gates_passed),
        "rvol": round(rvol, 2),
        "cmf": round(cmf, 2),
        "adx": round(adx, 1),
        "rsi": round(rsi, 1),
        "clv": round(clv, 2),
        "breakout": bool(breakout),
        "arbFloor": arb_floor,
        "distArbPct": round(dist_arb_pct, 2),
        "turnoverMn": round(turnover_rp / 1_000_000, 1),
        "history60": hist_60
    }


def main():
    start_ts = time.time()
    tickers_file = os.path.join("data", "tickers_idx.json")
    out_file = os.path.join("data", "radar.json")

    tickers = refresh_ticker_universe(tickers_file)
    total_count = len(tickers)
    print(f"Memulai pemindaian {total_count} emiten BEI...")

    candidates = []
    chunk_size = 90
    for i in range(0, total_count, chunk_size):
        chunk = tickers[i:i + chunk_size]
        yf_symbols = [f"{t}.JK" for t in chunk]
        try:
            data = yf.download(
                yf_symbols,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False
            )
            for t in chunk:
                sym = f"{t}.JK"
                try:
                    if isinstance(data.columns, pd.MultiIndex):
                        if sym not in data.columns.get_level_values(0):
                            continue
                        sub_df = data[sym].copy()
                    else:
                        sub_df = data.copy()
                    res = evaluate_ticker(t, sub_df)
                    if res:
                        candidates.append(res)
                except Exception:
                    continue
        except Exception as exc:
            print(f"Peringatan chunk {i}: {exc}")
        time.sleep(1.2)

    candidates.sort(key=lambda x: (x["gatesPassed"], x["score"], x["rvol"]), reverse=True)
    top_signals = candidates[:60]

    elapsed = round(time.time() - start_ts, 1)
    now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")

    payload = {
        "engine": "IDX Radar & Tracker V3.2 (GitHub Actions Python Engine)",
        "updatedAtWib": now_wib,
        "runtimeSec": elapsed,
        "totalScanned": total_count,
        "totalPassed": len(candidates),
        "regulation": "SK Direksi BEI Kep-00158/BEI/10-2026 (ARB 7% >= Rp15; Rp1 Rp1-Rp14)",
        "signals": top_signals
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Selesai dalam {elapsed} dtk. Total lolos: {len(candidates)} dari {total_count} emiten.")


if __name__ == "__main__":
    main()
