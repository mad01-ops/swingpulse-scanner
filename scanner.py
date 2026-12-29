import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 120+ Liquid NSE Fallback Universe (used only if NSE blocks cloud IPs)
FALLBACK_NSE_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL", "ITC",
    "LT", "HINDUNILVR", "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN", "KOTAKBANK", "AXISBANK",
    "ASIANPAINT", "NTPC", "M&M", "ULTRACEMCO", "HCLTECH", "POWERGRID", "BAJAJFINSV", "ADANIPORTS",
    "ONGC", "COALINDIA", "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "HINDALCO", "GRASIM", "TECHM",
    "WIPRO", "DRREDDY", "CIPLA", "APOLLOHOSP", "EICHERMOT", "BAJAJ-AUTO", "HEROMOTOCO", "TVSMOTOR",
    "HAL", "BEL", "BDL", "MAZDOCK", "COCHINSHIP", "DATAPATTNS", "BHEL", "JSWENERGY",
    "TATAPOWER", "SIEMENS", "ABB", "CGPOWER", "REC", "PFC", "IRFC", "RVNL",
    "SONACOMS", "BHARATFORG", "MOTHERSON", "ASHOKLEY", "EXIDEIND", "BOSCHLTD", "MRF", "BALKRISIND",
    "LUPIN", "AJANTPHARM", "MAXHEALTH", "DIVISLAB", "AUROPHARMA", "TORNTPHARM", "ALKEM", "BIOCON",
    "TRENT", "DMART", "NAUKRI", "DIXON", "KALYANKJIL", "ZOMATO", "NYKAA", "SWIGGY",
    "FINEORG", "PIIND", "SRF", "NAVINFLUOR", "DEEPAKNTR", "ATUL", "AARTIIND", "TATACHEM",
    "VEDL", "JINDALSTEL", "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO", "RATNAMANI",
    "PERSISTENT", "COFORGE", "KPITTECH", "MPHASIS", "TATAELXSI", "LTIM", "OFSS", "CYIENT",
    "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN", "SBILIFE", "HDFCLIFE", "ICICIGI", "BAJAJHLDNG", "JIOFIN",
    "INDIGO", "DLF", "GODREJPROP", "OBEROIRLTY", "LODHA", "PRESTIGE", "PHOENIXLTD", "POLYCAB",
    "HAVELLS", "VOLTAS", "BLUESTARCO", "CUMMINSIND", "THERMAX", "TIMKEN", "SCHAEFFLER", "SKFINDIA"
]

def fetch_nse_symbols():
    """Fetch full NSE mainboard equity list with multi-tier fallback."""
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Referer": "https://www.nseindia.com/",
        "Accept": "text/csv,text/plain,*/*",
    }

    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.ok and "SYMBOL" in resp.text[:300]:
                df = pd.read_csv(io.StringIO(resp.text))
                df.columns = [c.strip().upper() for c in df.columns]
                if "SERIES" in df.columns:
                    df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
                syms = df["SYMBOL"].dropna().astype(str).str.strip().unique().tolist()
                if len(syms) > 200:
                    print(f"Loaded {len(syms)} NSE symbols from {url}")
                    return syms
        except Exception as exc:
            print(f"Could not fetch {url}: {exc}")

    if os.path.exists("EQUITY_L.csv"):
        try:
            df = pd.read_csv("EQUITY_L.csv")
            df.columns = [c.strip().upper() for c in df.columns]
            syms = df["SYMBOL"].dropna().astype(str).str.strip().unique().tolist()
            if syms:
                print(f"Loaded {len(syms)} NSE symbols from local EQUITY_L.csv")
                return syms
        except Exception as exc:
            print(f"Local EQUITY_L.csv failed: {exc}")

    print(f"Using built-in fallback universe ({len(FALLBACK_NSE_SYMBOLS)} liquid NSE stocks)")
    return FALLBACK_NSE_SYMBOLS

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

def score_and_classify(ltp, ema20, ema50, rsi, rvol, swing_high20):
    score = 0
    if ltp > ema20:
        score += 12
    if ltp > ema50:
        score += 10
    if ema20 > ema50:
        score += 13

    if 52 <= rsi <= 70:
        score += 25
    elif 45 <= rsi < 52:
        score += 15
    elif rsi <= 35:
        score += 18
    elif 70 < rsi <= 78:
        score += 12

    if rvol >= 1.8:
        score += 20
    elif rvol >= 1.3:
        score += 14
    elif rvol >= 1.0:
        score += 8

    dist = (swing_high20 - ltp) / swing_high20 if swing_high20 > 0 else 1.0
    if dist <= 0.01:
        score += 20
    elif dist <= 0.03:
        score += 15
    elif dist <= 0.06:
        score += 9

    if ltp >= swing_high20 * 0.99 and rvol >= 1.35 and rsi >= 54:
        setup = "Breakout"
    elif ltp > ema50 and abs(ltp - ema20) / ema20 <= 0.025 and 45 <= rsi <= 64:
        setup = "EMA Pullback"
    elif ltp > ema20 and ema20 > ema50 and rsi >= 55:
        setup = "Momentum"
    elif rsi <= 36:
        setup = "Oversold Bounce"
    else:
        setup = "Neutral"

    return int(max(0, min(100, round(score)))), setup

def analyze_stock(symbol, df):
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 60:
        return None

    closes = df["Close"]
    highs = df["High"]
    lows = df["Low"]
    vols = df["Volume"]

    ltp = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    avg_vol20 = float(vols.iloc[-21:-1].mean())

    # Liquidity & price filter
    if ltp < 50 or avg_vol20 < 100000:
        return None

    chg = ((ltp - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0
    ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    rsi = calc_rsi(closes, 14)
    last_vol = float(vols.iloc[-1])
    rvol = last_vol / avg_vol20 if avg_vol20 > 0 else 1.0

    swing_high20 = float(highs.iloc[-21:-1].max())
    swing_low10 = float(lows.iloc[-11:-1].min())

    score, setup = score_and_classify(ltp, ema20, ema50, rsi, rvol, swing_high20)
    if setup == "Neutral" and score < 55:
        return None

    sl = round(max(swing_low10, ltp * 0.94), 2)
    risk = max(ltp - sl, ltp * 0.02)
    target = round(ltp + risk * 2.0, 2)

    return {
        "symbol": symbol,
        "ltp": round(ltp, 2),
        "chg": round(chg, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "rsi": round(rsi, 1),
        "rvol": round(rvol, 2),
        "support": round(swing_low10, 2),
        "resistance": round(swing_high20, 2),
        "sl": sl,
        "target": target,
        "setup": setup,
        "score": score,
    }

def run_full_scan():
    symbols = fetch_nse_symbols()
    results = []
    batch_size = 100

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        tickers = [f"{s}.NS" for s in batch]
        print(f"Scanning batch {i // batch_size + 1} ({i + 1}..{min(i + batch_size, len(symbols))} of {len(symbols)})...")
        try:
            data = yf.download(
                tickers=tickers,
                period="6mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            for sym, tkr in zip(batch, tickers):
                try:
                    sub = data[tkr] if isinstance(data.columns, pd.MultiIndex) and tkr in data.columns.get_level_values(0) else data
                    item = analyze_stock(sym, sub)
                    if item:
                        results.append(item)
                except Exception:
                    continue
        except Exception as exc:
            print(f"Batch error: {exc}")
        time.sleep(1.2)

    results.sort(key=lambda x: x["score"], reverse=True)
    top_40 = results[:40]

    ist = timezone(timedelta(hours=5, minutes=30))
    updated_ist = datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST")

    payload = {
        "updated_ist": updated_ist,
        "total_scanned": len(symbols),
        "stocks": top_40,
    }
    with open("scan_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame(top_40).to_csv("swingpulse_full_nse_top_picks.csv", index=False)
    print(f"Done! Scanned {len(symbols)} NSE stocks -> saved top {len(top_40)} setups.")
    return top_40

if __name__ == "__main__":
    run_full_scan()
