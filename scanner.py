import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Liquid NSE Fallback Universe (used only if NSE blocks cloud IPs)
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
    "TRENT", "DMART", "NAUKRI", "DIXON", "KALYANKJIL", "ZOMATO", "NYKAA", "FINEORG",
    "PIIND", "SRF", "NAVINFLUOR", "DEEPAKNTR", "ATUL", "AARTIIND", "TATACHEM", "VEDL",
    "JINDALSTEL", "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO", "RATNAMANI", "PERSISTENT",
    "COFORGE", "KPITTECH", "MPHASIS", "TATAELXSI", "LTIM", "OFSS", "CHOLAFIN", "SHRIRAMFIN",
    "MUTHOOTFIN", "SBILIFE", "HDFCLIFE", "INDIGO", "DLF", "GODREJPROP", "OBEROIRLTY", "LODHA",
    "PRESTIGE", "PHOENIXLTD", "POLYCAB", "HAVELLS", "VOLTAS", "BLUESTARCO", "CUMMINSIND", "THERMAX"
]

def fetch_nse_symbols():
    """Fetch NSE official EQUITY_L.csv with fallback."""
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.nseindia.com/",
    }
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            if r.ok and "SYMBOL" in r.text[:300]:
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = [c.strip().upper() for c in df.columns]
                if "SERIES" in df.columns:
                    df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
                syms = df["SYMBOL"].dropna().astype(str).str.strip().unique().tolist()
                if len(syms) > 200:
                    print(f"Loaded {len(syms)} NSE symbols from {url}")
                    return syms
        except Exception as e:
            print(f"NSE CSV fetch warning: {e}")

    print(f"Using fallback NSE universe ({len(FALLBACK_NSE_SYMBOLS)} stocks)")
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

def analyze_10y_breakout(symbol, df, updated_ist):
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 250:
        return None

    closes = df["Close"]
    highs = df["High"]
    lows = df["Low"]
    vols = df["Volume"]

    ltp = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    avg_vol20 = float(vols.iloc[-21:-1].mean())

    # Liquidity filter
    if ltp < 50 or avg_vol20 < 100000:
        return None

    chg = ((ltp - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0
    ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200_series = closes.ewm(span=200, adjust=False).mean()
    ema200 = float(ema200_series.iloc[-1])
    ema200_prev20 = float(ema200_series.iloc[-21]) if len(ema200_series) > 21 else ema200

    # Stage 2 Uptrend: Price > 50 DMA > 200 DMA and 200 DMA rising
    if not (ltp > ema50 > ema200 and ema200 > ema200_prev20):
        return None

    # Multi-year highs (excluding today's candle for clean trigger level)
    hist_highs = highs.iloc[:-1]
    high_3y = float(hist_highs.tail(756).max())
    high_5y = float(hist_highs.tail(1260).max())
    high_10y = float(hist_highs.max())

    # Determine nearest/highest multi-year trigger within 5% or breaking out
    trigger_10y = high_10y
    setup_type = "10Y Breakout"
    dist_10y = (high_10y - ltp) / high_10y if high_10y > 0 else 1.0
    dist_5y = (high_5y - ltp) / high_5y if high_5y > 0 else 1.0
    dist_3y = (high_3y - ltp) / high_3y if high_3y > 0 else 1.0

    if dist_10y <= 0.05:
        trigger_10y = high_10y
        setup_type = "10Y Breakout" if ltp >= high_10y * 0.998 else "10Y Coil"
    elif dist_5y <= 0.05:
        trigger_10y = high_5y
        setup_type = "5Y Breakout" if ltp >= high_5y * 0.998 else "5Y Coil"
    elif dist_3y <= 0.05:
        trigger_10y = high_3y
        setup_type = "3Y Breakout" if ltp >= high_3y * 0.998 else "3Y Coil"
    else:
        return None

    # Volatility contraction (tight recent 15-day base <= 15% range)
    recent_high = float(highs.iloc[-15:].max())
    recent_low = float(lows.iloc[-15:].min())
    base_range_pct = ((recent_high - recent_low) / recent_low) * 100 if recent_low > 0 else 99.0
    if base_range_pct > 15.0:
        return None

    # Volume confirmation (RVol >= 1.2x)
    last_vol = float(vols.iloc[-1])
    rvol = last_vol / avg_vol20 if avg_vol20 > 0 else 1.0
    if rvol < 1.2:
        return None

    rsi14 = calc_rsi(closes, 14)

    # 0-100 Institutional Breakout Score
    score = 40
    if "10Y" in setup_type:
        score += 20
    elif "5Y" in setup_type:
        score += 14
    else:
        score += 8
    if ltp >= trigger_10y:
        score += 12
    elif (trigger_10y - ltp) / trigger_10y <= 0.02:
        score += 8
    if rvol >= 2.0:
        score += 15
    elif rvol >= 1.5:
        score += 10
    else:
        score += 5
    if base_range_pct <= 8.0:
        score += 8
    elif base_range_pct <= 12.0:
        score += 5
    if 55 <= rsi14 <= 75:
        score += 5
    score = int(min(100, round(score)))

    swing_low10 = float(lows.iloc[-11:-1].min())
    sl = round(max(swing_low10, ltp * 0.93), 2)
    risk = max(ltp - sl, ltp * 0.025)
    target = round(ltp + risk * 2.5, 2)

    return {
        "symbol": symbol,
        "ltp": round(ltp, 2),
        "chg": round(chg, 2),
        "trigger_10y": round(trigger_10y, 2),
        "high_3y": round(high_3y, 2),
        "high_5y": round(high_5y, 2),
        "high_10y": round(high_10y, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "rsi14": round(rsi14, 1),
        "rvol": round(rvol, 2),
        "sl": sl,
        "target": target,
        "score": score,
        "setup_type": setup_type,
        "updated_ist": updated_ist,
    }

def run_10y_scan():
    symbols = fetch_nse_symbols()
    ist = timezone(timedelta(hours=5, minutes=30))
    updated_ist = datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST")

    results = []
    batch_size = 80
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        tickers = [f"{s}.NS" for s in batch]
        print(f"Scanning 10Y batch {i // batch_size + 1} ({i + 1}..{min(i + batch_size, len(symbols))} of {len(symbols)})...")
        try:
            data = yf.download(
                tickers=tickers,
                period="10y",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            for sym, tkr in zip(batch, tickers):
                try:
                    sub = data[tkr] if isinstance(data.columns, pd.MultiIndex) and tkr in data.columns.get_level_values(0) else data
                    item = analyze_10y_breakout(sym, sub, updated_ist)
                    if item:
                        results.append(item)
                except Exception:
                    continue
        except Exception as e:
            print(f"Batch error: {e}")
        time.sleep(1.2)

    results.sort(key=lambda x: x["score"], reverse=True)
    top_25 = results[:25]

    payload = {
        "updated_ist": updated_ist,
        "total_scanned": len(symbols),
        "stocks": top_25,
    }
    with open("swingpulse_breakouts.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Done! Scanned {len(symbols)} NSE stocks -> saved Top {len(top_25)} 10Y breakout setups.")

if __name__ == "__main__":
    run_10y_scan()
