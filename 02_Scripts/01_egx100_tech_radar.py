#!/usr/bin/env python3
"""
EGX 100 Pure Technical Trading Radar OS  (v2)
---------------------------------------------
Scanner + pure pandas/numpy indicator engine + signal classifier + Excel exporter
+ signal log / performance tracker + Telegram dispatcher.

Modes
    --mode postclose   (default) fetch data, scan, export Excel, log signals, alert
    --mode preopen     read the last committed scan and send the pre-open plan

Examples (from the project root)
    python 02_Scripts/01_egx100_tech_radar.py
    python 02_Scripts/01_egx100_tech_radar.py --mode preopen
    python 02_Scripts/01_egx100_tech_radar.py --offline --no-telegram
    python 02_Scripts/01_egx100_tech_radar.py --reset-tickers

Environment variables (optional): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
Optional numeric filters live in 01_Configs/settings.json (null = off).
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "01_Configs")
DATA_DIR = os.path.join(ROOT, "03_Market_Data")
OUT_DIR = os.path.join(ROOT, "04_Signals_Excel")
TICKERS_FILE = os.path.join(CONFIG_DIR, "egx100_tickers.txt")
HOLDINGS_FILE = os.path.join(CONFIG_DIR, "my_holdings.txt")
SETTINGS_FILE = os.path.join(CONFIG_DIR, "settings.json")
EXCEL_FILE = os.path.join(OUT_DIR, "EGX100_Daily_Radar.xlsx")
SCAN_CSV = os.path.join(OUT_DIR, "EGX100_Full_Scan.csv")
LOG_CSV = os.path.join(OUT_DIR, "signals_log.csv")
LAST_RUN_JSON = os.path.join(OUT_DIR, "last_run_signals.json")
for _d in (CONFIG_DIR, DATA_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

# --------------------------------------------------------------------------- #
# Fixed rules (from the strategy spec)
# --------------------------------------------------------------------------- #
CAPITAL_EGP = 100000.0
RISK_PER_TRADE_PCT = 0.015
ATR_SL_MULT = 1.5
T1_R, T2_R = 1.5, 3.0
EXIT_OVERRIDES_BUY = True
MAX_TELEGRAM_SETUPS = 10
BUYS = ["BREAKOUT BUY", "HIDDEN GEM", "PULLBACK ENTRY"]
BUY_ORDER = {"BREAKOUT BUY": 0, "PULLBACK ENTRY": 1, "HIDDEN GEM": 2}

# Optional filters. null = disabled. Fill in 01_Configs/settings.json.
DEFAULT_SETTINGS = {
    "_help": {
        "min_avg_value_egp": "Exclude buys whose 20-day average traded value (EGP) is below this. null = off",
        "max_adv_pct": "Cap shares at this percent of 20-day average daily volume. null = off",
        "round_trip_cost_pct": "Round-trip commission+slippage as a fraction of entry (0.004 = 0.4%). null = 0",
        "regime_min_breadth_pct": "Suppress buys when percent of scanned stocks above EMA50 is below this. null = off",
        "max_gap_pct": "Pre-open plan: skip a setup if the open gaps more than this percent from entry. null = not shown",
        "preopen_max_setups": "How many setups the pre-open message lists",
        "show_portfolio": "true = add portfolio / holdings sections to the Telegram messages",
        "capital_egp": "Capital used for position sizing (EGP). null = spec default of 100000",
    },
    "min_avg_value_egp": None,
    "max_adv_pct": None,
    "round_trip_cost_pct": None,
    "regime_min_breadth_pct": None,
    "max_gap_pct": None,
    "preopen_max_setups": 5,
    "show_portfolio": False,
    "capital_egp": None,
}

# Default list = EGX 100 constituents per investing.com (copy of 19 Sep 2026) with
# tickers taken from stockanalysis / egxbot. Official EGX100 list (Reuters codes) supplied by the user, 101 names;
# any that return no data appear in the Data_Issues sheet. Verify on TradingView.
DEFAULT_TICKERS = """
ABUK ADIB ACTF ATLC ALCN AMOC AMER ARAB AMIA AIDC AIHC ARCC ASCM ASPI AIFI BTFH BONY COSG
POUL CSAG PRCL CLHO COMI CNFN CIEB DAPH DSCW EAST EFID HRHO EFIH EGAL EGCH EGTS PHAR MPRC
ETRS EHDR ELKA KABO OBRI ELSH ELEC NIPH UEGC SWDY EMFD ENGC EXPA ZEOT FWRY GDWA GBCO GOUR
GPIM HELI HDBK ISPH IEEC ICFC ISMQ IDRE ISMA JUFO LCSW MCRO MASR MPCO MEPA MPCI MBSC MCQE
MFPC ATQA MTIE NCCW OFH ORAS ORHD OIH ORWE PHDC PRDC CCAP RAYA SIPC SDTI SKPC SCEM OCDI
SVCE TMGH TAQA ETEL RMDA MOED VALU UNIP VLMR VLMRA ZMID
""".split()


def _dedupe(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


DEFAULT_TICKERS = _dedupe(DEFAULT_TICKERS)


def write_default_tickers():
    with open(TICKERS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(DEFAULT_TICKERS) + "\n")


def _clean(t):
    return t.strip().upper().replace(".CA", "")


def read_list(path):
    """One ticker per line; text after '#' ignored; extra tokens ignored."""
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split("#")[0].split()
                if parts:
                    out.append(_clean(parts[0]))
    return _dedupe(out)


def read_holdings(path=HOLDINGS_FILE):
    """Returns {ticker: entry_price or None}. Line format: 'COMI' or 'COMI 85.5'."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split("#")[0].split()
                if not parts:
                    continue
                entry = None
                if len(parts) > 1:
                    try:
                        entry = float(parts[1].replace(",", ""))
                    except ValueError:
                        entry = None
                out[_clean(parts[0])] = entry
    return out


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                s.update(json.load(f))
        except Exception as e:
            print(f"settings.json unreadable ({e}) — using defaults.")
    else:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_SETTINGS, f, indent=2, ensure_ascii=False)
    return s


# --------------------------------------------------------------------------- #
# Trading calendar helpers (warn-only; holidays are not known)
# --------------------------------------------------------------------------- #
def cairo_now():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:
        return datetime.now(timezone.utc) + timedelta(hours=2)


def expected_last_session():
    """Most recent Sun-Thu session whose data should already be published."""
    now = cairo_now()
    d = now.date()
    trading = lambda x: x.weekday() in (6, 0, 1, 2, 3)  # Sun..Thu
    if trading(d) and (now.hour, now.minute) < (15, 30):
        d -= timedelta(days=1)
    while not trading(d):
        d -= timedelta(days=1)
    return d


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def csv_path(ticker):
    return os.path.join(DATA_DIR, f"{ticker}.csv")


def load_cached(ticker):
    p = csv_path(ticker)
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df if len(df) else None
    except Exception:
        return None


def fetch_ticker(ticker, offline=False):
    """Download 2y daily data from yfinance, cache to CSV; fall back to cache."""
    if offline:
        return ticker, load_cached(ticker), "cache"
    import yfinance as yf

    for attempt in range(3):
        try:
            df = yf.Ticker(f"{ticker}.CA").history(period="2y", interval="1d", auto_adjust=False)
            if df is not None and len(df):
                df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["Close"])
                df.to_csv(csv_path(ticker))
                return ticker, df, "live"
            break  # empty result: symbol has no data, retrying will not help
        except Exception as e:
            print(f"  ! {ticker}: download failed, attempt {attempt + 1}/3 ({e})")
            time.sleep(1.5 * (attempt + 1))
    return ticker, load_cached(ticker), "cache"


# --------------------------------------------------------------------------- #
# Own data collection: TradingView snapshots, kept so they can be audited against Yahoo
# --------------------------------------------------------------------------- #
COLLECT_DIR = os.path.join(DATA_DIR, "_collected")
SNAP_CSV = os.path.join(COLLECT_DIR, "tv_snapshots.csv")        # every TV bar we used
COMPARE_CSV = os.path.join(COLLECT_DIR, "tv_vs_yahoo.csv")      # TV bar vs Yahoo's later bar
SNAP_COLS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "TV_Change"]
COMPARE_SUMMARY = {}
os.makedirs(COLLECT_DIR, exist_ok=True)


def collected_path(ticker):
    return os.path.join(COLLECT_DIR, f"{ticker}.csv")


def load_collected(ticker):
    p = collected_path(ticker)
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df if len(df) else None
    except Exception:
        return None


def save_snapshots(rows):
    """Append TV bars to the snapshot log (one row per date+ticker)."""
    if not rows:
        return
    new = pd.DataFrame(rows, columns=SNAP_COLS)
    old = pd.read_csv(SNAP_CSV) if os.path.exists(SNAP_CSV) else pd.DataFrame(columns=SNAP_COLS)
    both = pd.concat([old, new]).drop_duplicates(["Date", "Ticker"], keep="last")
    both.sort_values(["Date", "Ticker"]).to_csv(SNAP_CSV, index=False)


def collect_unlisted(ticker, df_yahoo, bar, exp):
    """Tickers Yahoo has no data for: build our own daily history from TradingView, one
    bar per session. Returns the collected frame (possibly short) or None."""
    df = load_collected(ticker)
    if bar and all(math.isfinite(bar[k]) and bar[k] > 0 for k in ("open", "high", "low", "close")):
        ok_ohlc = bar["high"] >= max(bar["open"], bar["close"]) - 1e-9 and bar["low"] <= min(bar["open"], bar["close"]) + 1e-9
        d = pd.Timestamp(exp)
        fresh = df is None or d > df.index[-1]
        same = df is not None and all(abs(bar[k] / df.iloc[-1][k.title()] - 1) < 1e-4
                                      for k in ("open", "high", "low", "close"))
        coherent = df is None or abs((bar["close"] / df.iloc[-1]["Close"] - 1) * 100 - bar["change"]) <= TV_CHANGE_TOLERANCE_PP
        if ok_ohlc and fresh and not same and coherent:
            row = pd.DataFrame({"Open": [bar["open"]], "High": [bar["high"]], "Low": [bar["low"]],
                                "Close": [bar["close"]], "Volume": [bar["volume"]]}, index=[d])
            df = row if df is None else pd.concat([df, row])
            df.to_csv(collected_path(ticker))
            save_snapshots([[str(exp), ticker, bar["open"], bar["high"], bar["low"], bar["close"],
                             bar["volume"], bar["change"]]])
    return df


def compare_with_yahoo(live_results):
    """Audit: for every TV snapshot whose session now exists in a freshly downloaded Yahoo
    series, compare the two. Writes tv_vs_yahoo.csv and fills COMPARE_SUMMARY."""
    if not os.path.exists(SNAP_CSV):
        return pd.DataFrame()
    snaps = pd.read_csv(SNAP_CSV)
    yahoo = {t: df for t, df, src in live_results if src == "live" and df is not None}
    rows = []
    for r in snaps.itertuples(index=False):
        y = yahoo.get(r.Ticker)
        d = pd.Timestamp(r.Date)
        if y is None or d not in y.index:
            continue
        b = y.loc[d]
        rows.append({"Date": r.Date, "Ticker": r.Ticker,
                     "TV_Close": r.Close, "Yahoo_Close": float(b["Close"]),
                     "Close_Diff_%": (r.Close / b["Close"] - 1) * 100,
                     "High_Diff_%": (r.High / b["High"] - 1) * 100,
                     "Low_Diff_%": (r.Low / b["Low"] - 1) * 100,
                     "Volume_Ratio": (r.Volume / b["Volume"]) if b["Volume"] else float("nan")})
    cmp = pd.DataFrame(rows)
    if len(cmp):
        cmp.to_csv(COMPARE_CSV, index=False)
        COMPARE_SUMMARY.update({
            "bars": len(cmp),
            "close_match_pct": float((cmp["Close_Diff_%"].abs() < 0.1).mean() * 100),
            "median_abs_close_diff": float(cmp["Close_Diff_%"].abs().median()),
            "median_volume_ratio": float(cmp["Volume_Ratio"].median()),
        })
        print(f"TV vs Yahoo: {len(cmp)} bars compared | close within 0.1%: "
              f"{COMPARE_SUMMARY['close_match_pct']:.0f}% | median volume ratio "
              f"{COMPARE_SUMMARY['median_volume_ratio']:.2f}")
    return cmp


# --------------------------------------------------------------------------- #
# Same-day candle top-up from TradingView (Yahoo often lags one session)
# --------------------------------------------------------------------------- #
TV_CHANGE_TOLERANCE_PP = 0.5   # TradingView % change vs our implied change from the last cached close


TOPUP_WHY = {}
TV_KEYS = ["open", "high", "low", "close", "volume", "change"]


def _bar_from(ind):
    bar = {k: (ind or {}).get(k) for k in TV_KEYS}
    return None if any(v is None for v in bar.values()) else {k: float(v) for k, v in bar.items()}


def tv_bars(tickers):
    """Latest daily bars for many symbols in ONE scanner request (TradingView throttles
    bursts of single requests). Returns {ticker: bar-or-None}."""
    from tradingview_ta import Interval, get_multiple_analysis

    res = {}
    for attempt in range(3):
        try:
            out = get_multiple_analysis(screener="egypt", interval=Interval.INTERVAL_1_DAY,
                                        symbols=[f"EGX:{t}" for t in tickers])
            for t in tickers:
                a = out.get(f"EGX:{t}")
                res[t] = _bar_from(a.indicators) if a else None
            return res
        except Exception as e:
            print(f"  TV batch attempt {attempt + 1} failed: {type(e).__name__}")
            time.sleep(3 * (attempt + 1))
    return {t: None for t in tickers}


def topup_one(ticker, df, exp, b=None):
    """Append the TradingView daily bar as the session `exp` when it is verifiably the
    next bar after our last cached close. Returns (df, appended, volume_ratio)."""
    if df.index[-1].date() >= exp:
        return df, False, None
    if not b:
        TOPUP_WHY[ticker] = "no TV data"
        return df, False, None
    o, h, l, c, v, chg = (b[k] for k in ("open", "high", "low", "close", "volume", "change"))
    if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c)):
        return df, False, None
    if h < max(o, c) - 1e-9 or l > min(o, c) + 1e-9:
        return df, False, None
    last = df.iloc[-1]
    if all(abs(b[k] / last[k.title()] - 1) < 1e-4 for k in ("open", "high", "low", "close")):
        TOPUP_WHY[ticker] = "same as last bar (no trade today?)"
        return df, False, None  # identical to our last bar: no new session yet
    if abs((c / last["Close"] - 1) * 100 - chg) > TV_CHANGE_TOLERANCE_PP:
        TOPUP_WHY[ticker] = f"change mismatch (TV {chg:.2f}% vs implied {(c / last['Close'] - 1) * 100:.2f}%)"
        return df, False, None  # not the bar that follows our last close
    row = pd.DataFrame({"Open": [o], "High": [h], "Low": [l], "Close": [c], "Volume": [v]},
                       index=[pd.Timestamp(exp)])
    out = pd.concat([df, row])
    out.to_csv(csv_path(ticker))
    base = df["Volume"].tail(20).mean()
    return out, True, (v / base if base else None)


def apply_tv_topup(results):
    exp = expected_last_session()
    lag = [t for t, df, _ in results if df is not None and len(df) and df.index[-1].date() < exp]
    nodata = [t for t, df, _ in results if df is None or not len(df)]
    ask = lag + nodata
    if not ask:
        return results
    bars = {}
    for i in range(0, len(ask), 50):
        bars.update(tv_bars(ask[i:i + 50]))
    out, added, ratios, snaps, collected = [], 0, [], [], []
    for t, df, src in results:
        if t in nodata:
            cdf = collect_unlisted(t, df, bars.get(t), exp)
            if cdf is not None:
                df, src = cdf, "tv-collected"
                collected.append(f"{t}({len(cdf)})")
        elif t in bars:
            df, ok, ratio = topup_one(t, df, exp, bars[t])
            if ok:
                added, src = added + 1, src + "+tv"
                b = bars[t]
                snaps.append([str(exp), t, b["open"], b["high"], b["low"], b["close"], b["volume"], b["change"]])
                if ratio:
                    ratios.append(ratio)
        out.append((t, df, src))
    save_snapshots(snaps)
    med = f"{np.median(ratios):.2f}" if ratios else "n/a"
    print(f"TV top-up for session {exp}: appended {added} of {len(lag)} bars "
          f"(median volume vs 20-day average: {med})")
    if nodata:
        print(f"Collected from TradingView (no Yahoo data) {len(nodata)} tickers; bars so far: "
              + (", ".join(collected) or "none"))
    for t, why in sorted(TOPUP_WHY.items()):
        print(f"  not appended {t}: {why}")
    return out


# --------------------------------------------------------------------------- #
# Indicators (pure pandas / numpy)
# --------------------------------------------------------------------------- #
def add_indicators(df):
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)

    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    df["EMA200"] = c.ewm(span=200, adjust=False).mean()

    d = c.diff()
    gain, loss = d.clip(lower=0), (-d).clip(lower=0)
    ag = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    rsi[(al == 0) & ag.notna()] = 100.0
    df["RSI14"] = rsi

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd, sig, macd - sig

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    df["OBV"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df["OBV_MA20"] = df["OBV"].rolling(20).mean()
    df["Rel_Vol"] = v / v.rolling(20).mean().shift(1).replace(0, np.nan)
    df["High_20"] = h.rolling(20).max().shift(1)
    df["Low_20"] = l.rolling(20).min().shift(1)
    df["Avg_Vol20"] = v.rolling(20).mean()
    df["Avg_Val20"] = (c * v).rolling(20).mean()
    return df


# --------------------------------------------------------------------------- #
# Signal classification
# --------------------------------------------------------------------------- #
def classify(df):
    """Classify the latest bar. Returns (signal, notes list, flags dict)."""
    return classify_rows(df.iloc[-1], df.iloc[-2])


def classify_rows(r, p):
    """Classify one bar `r` given the previous bar `p` (both with indicators)."""
    need = ["EMA20", "EMA50", "EMA200", "RSI14", "ATR14", "High_20", "Rel_Vol", "OBV_MA20"]
    if r[need].isna().any():
        return "INSUFFICIENT DATA", [], {}

    close, rsi = r["Close"], r["RSI14"]
    breakout = (close > r["High_20"] and r["Rel_Vol"] >= 1.5 and close > r["EMA50"]
                and 50 <= rsi <= 72)
    hidden = (r["OBV"] > r["OBV_MA20"] and close > r["EMA200"]
              and abs(close / r["EMA50"] - 1) <= 0.04 and 42 <= rsi <= 58
              and r["Rel_Vol"] < 1.5)
    pullback = (close > r["EMA50"] and r["EMA20"] > r["EMA50"]
                and abs(close / r["EMA20"] - 1) <= 0.025 and 40 <= rsi <= 55
                and r["MACD_Hist"] > p["MACD_Hist"])

    exit_reasons = []
    if rsi >= 76:
        exit_reasons.append("RSI>=76")
    if p["Close"] >= p["EMA20"] and close < r["EMA20"]:
        exit_reasons.append("Close<EMA20 cross")
    if p["Close"] >= p["EMA50"] and close < r["EMA50"]:
        exit_reasons.append("Close<EMA50 cross")
    if p["MACD_Hist"] > 0 >= r["MACD_Hist"] and rsi > 55:
        exit_reasons.append("Bearish MACD cross")
    exit_ = bool(exit_reasons)

    buys = []
    if breakout:
        buys.append("BREAKOUT BUY")
    if hidden:
        buys.append("HIDDEN GEM")
    if pullback:
        buys.append("PULLBACK ENTRY")

    if exit_ and (EXIT_OVERRIDES_BUY or not buys):
        return "EXIT / TAKE PROFIT", exit_reasons, {"buy_conflict": bool(buys)}
    if buys:
        return buys[0], buys[1:], {}
    return "HOLD / WATCH", [], {}


def levels(entry, atr, settings, avg_vol20=None):
    """ATR stop, R-multiple targets and position sizing (with optional cost / ADV cap)."""
    if not (math.isfinite(atr) and atr > 0 and entry > 0):
        return {}
    sl = entry - ATR_SL_MULT * atr
    risk = entry - sl
    cost = (settings.get("round_trip_cost_pct") or 0.0) * entry
    capital = settings.get("capital_egp") or CAPITAL_EGP
    shares = min((capital * RISK_PER_TRADE_PCT) // (risk + cost), capital // entry)
    cap = settings.get("max_adv_pct")
    if cap and avg_vol20 and math.isfinite(avg_vol20):
        shares = min(shares, int(avg_vol20 * cap / 100.0))
    shares = int(max(shares, 0))
    return {
        "Entry": entry, "Stop_Loss": sl, "Risk_Per_Share": risk,
        "Target_1": entry + T1_R * risk, "Target_2": entry + T2_R * risk,
        "Rec_Shares": shares, "Position_EGP": shares * entry,
    }


def build_row(ticker, df, source, settings):
    d = add_indicators(df)
    sig, notes, _ = classify(d)
    r = d.iloc[-1]
    entry = float(r["Close"])
    atr = float(r["ATR14"]) if pd.notna(r["ATR14"]) else float("nan")
    row = {
        "Ticker": ticker, "Date": d.index[-1].date().isoformat(), "Signal": sig,
        "Notes": "; ".join(notes), "Close": entry,
        "EMA20": r["EMA20"], "EMA50": r["EMA50"], "EMA200": r["EMA200"],
        "RSI14": r["RSI14"], "MACD_Hist": r["MACD_Hist"], "ATR14": atr,
        "Rel_Vol": r["Rel_Vol"], "High_20": r["High_20"], "Low_20": r["Low_20"],
        "Avg_Val20": r["Avg_Val20"],
        "OBV_vs_MA20": "Above" if r["OBV"] > r["OBV_MA20"] else "Below",
        "Data_Source": source,
    }
    row.update(levels(entry, atr, settings, r["Avg_Vol20"]))
    return row


# --------------------------------------------------------------------------- #
# Filters: TradingView consensus, liquidity, market regime
# --------------------------------------------------------------------------- #
def tv_recommendation(ticker):
    try:
        from tradingview_ta import Interval, TA_Handler

        h = TA_Handler(symbol=ticker, screener="egypt", exchange="EGX",
                       interval=Interval.INTERVAL_1_DAY)
        return h.get_analysis().summary.get("RECOMMENDATION", "N/A")
    except Exception:
        return "N/A"


def apply_tv_filter(scan):
    for i in scan.index[scan["Signal"].isin(BUYS)]:
        reco = tv_recommendation(scan.at[i, "Ticker"])
        scan.at[i, "TV_Reco"] = reco
        # Fail only on an explicit bearish consensus; N/A (unavailable) passes.
        scan.at[i, "TV_Filter"] = "FAIL" if reco in ("SELL", "STRONG_SELL") else "PASS"
        time.sleep(0.3)
    return scan


def apply_liquidity_and_regime(scan, settings):
    thr = settings.get("min_avg_value_egp")
    if thr is None:
        scan["Liquidity_Flag"] = "OFF"
    else:
        scan["Liquidity_Flag"] = np.where(scan["Avg_Val20"].fillna(0) >= thr, "PASS", "FAIL")
    ok = scan[scan["EMA50"].notna()]
    breadth = float((ok["Close"] > ok["EMA50"]).mean() * 100) if len(ok) else float("nan")
    rthr = settings.get("regime_min_breadth_pct")
    if rthr is None or not math.isfinite(breadth):
        scan["Regime"] = "OFF"
    else:
        scan["Regime"] = "PASS" if breadth >= rthr else "FAIL"
    return scan, breadth


def breadth_of(scan):
    ok = scan[scan["EMA50"].notna()]
    return float((ok["Close"] > ok["EMA50"]).mean() * 100) if len(ok) else float("nan")


def held_back_line(scan, settings):
    """Explain an empty buy list when the market-trend filter is suppressing setups."""
    thr = settings.get("regime_min_breadth_pct")
    if thr is None or "Regime" not in scan or not (scan["Regime"] == "FAIL").any():
        return ""
    n = int(scan["Signal"].isin(BUYS).sum())
    return (f"Market-trend filter ON: only {breadth_of(scan):.0f}% of stocks are above EMA50 "
            f"(minimum {thr}%). {n} buy setups held back.")


def eligible_buys(scan):
    m = scan["Signal"].isin(BUYS)
    for col in ("TV_Filter", "Liquidity_Flag", "Regime"):
        if col in scan:
            m &= scan[col] != "FAIL"
    return scan[m]


def rank_buys(df):
    if not len(df):
        return df
    return (df.assign(_o=df["Signal"].map(BUY_ORDER), _v=df["Rel_Vol"].fillna(0))
              .sort_values(["_o", "_v"], ascending=[True, False]).drop(columns=["_o", "_v"]))


# --------------------------------------------------------------------------- #
# Data quality
# --------------------------------------------------------------------------- #
def data_issues(scan, missing):
    rows = []
    for t in missing:
        c = load_collected(t)
        rows.append({"Ticker": t, "Issue": "COLLECTING" if c is not None else "NO_DATA",
                     "Detail": (f"no Yahoo history; collecting own daily bars from TradingView "
                                f"({len(c)} so far, about 200 needed for signals)") if c is not None
                     else "no price history returned"})
    if len(scan):
        ref = scan["Date"].max()
        for _, r in scan[scan["Signal"] == "INSUFFICIENT DATA"].iterrows():
            rows.append({"Ticker": r["Ticker"], "Issue": "INSUFFICIENT_DATA",
                         "Detail": "not enough history for indicators"})
        for _, r in scan[scan["Date"] < ref].iterrows():
            rows.append({"Ticker": r["Ticker"], "Issue": "STALE",
                         "Detail": f"last bar {r['Date']} vs latest {ref}"})
    return pd.DataFrame(rows, columns=["Ticker", "Issue", "Detail"])


def freshness_warning(scan):
    if not len(scan):
        return ""
    latest = pd.to_datetime(scan["Date"].max()).date()
    exp = expected_last_session()
    if latest < exp:
        return (f"WARNING: latest price bar is {latest}, expected session {exp} "
                f"(market holiday or data-provider delay). Signals use older data.")
    return ""


# --------------------------------------------------------------------------- #
# Signal log + performance tracking
# --------------------------------------------------------------------------- #
LOG_COLS = ["Date", "Ticker", "Signal", "Entry", "Stop_Loss", "Target_1", "Target_2",
            "RSI14", "Rel_Vol", "TV_Reco"]


def update_signal_log(buys):
    old = pd.read_csv(LOG_CSV) if os.path.exists(LOG_CSV) else pd.DataFrame(columns=LOG_COLS)
    new = buys[LOG_COLS] if len(buys) else pd.DataFrame(columns=LOG_COLS)
    log = pd.concat([old, new], ignore_index=True)
    log = log.drop_duplicates(subset=["Date", "Ticker", "Signal"], keep="first")
    log.to_csv(LOG_CSV, index=False)
    return log


def evaluate_log(log):
    """Walk each logged signal forward over cached bars (after the signal date).
    Same-bar SL and target -> SL is assumed first (conservative)."""
    rows = []
    for r in log.itertuples(index=False):
        px = load_cached(r.Ticker)
        status, bars, last_close = "NO_DATA", 0, np.nan
        if px is not None:
            fwd = px[px.index > pd.Timestamp(r.Date)]
            status, t1_done = "OPEN", False
            for _, bar in fwd.iterrows():
                bars += 1
                sl, t1, t2 = bar["Low"] <= r.Stop_Loss, bar["High"] >= r.Target_1, bar["High"] >= r.Target_2
                if not t1_done:
                    if sl:
                        status = "STOPPED"; break
                    if t2:
                        status = "T2_HIT"; break
                    if t1:
                        t1_done, status = True, "T1_HIT"
                else:
                    if sl:
                        status = "T1_THEN_SL"; break
                    if t2:
                        status = "T2_HIT"; break
            if len(fwd):
                last_close = float(fwd["Close"].iloc[-1])
        rows.append({**r._asdict(), "Status": status, "Bars_Since": bars, "Last_Close": last_close})
    detail = pd.DataFrame(rows)
    return detail, summarize_by(detail, "Signal"), summarize_by(detail, "TV_Reco")


SUMMARY_COLS = ["Signals", "Stopped", "Reached_T1", "Reached_T2", "Still_Running", "No_Data"]


def _summarize(g):
    s = g["Status"]
    return {
        "Signals": len(g),
        "Stopped": int((s == "STOPPED").sum()),
        "Reached_T1": int(s.isin(["T1_HIT", "T1_THEN_SL", "T2_HIT"]).sum()),
        "Reached_T2": int((s == "T2_HIT").sum()),
        "Still_Running": int(s.isin(["OPEN", "T1_HIT"]).sum()),
        "No_Data": int((s == "NO_DATA").sum()),
    }


def summarize_by(detail, col):
    """Outcome counts per value of `col`, plus an ALL row."""
    if not len(detail) or col not in detail:
        return pd.DataFrame(columns=[col] + SUMMARY_COLS)
    d = detail.copy()
    d[col] = d[col].fillna("not checked").replace("", "not checked")
    out = [{col: name, **_summarize(g)} for name, g in d.groupby(col)]
    out.append({col: "ALL", **_summarize(d)})
    return pd.DataFrame(out)[[col] + SUMMARY_COLS]


def resolved_stats(summ):
    """(reached_T1, stopped) from the ALL row of a summary table."""
    if not len(summ):
        return 0, 0
    r = summ[summ.iloc[:, 0] == "ALL"].iloc[0]
    return int(r["Reached_T1"]), int(r["Stopped"])


# --------------------------------------------------------------------------- #
# Excel export
# --------------------------------------------------------------------------- #
FILLS = {
    "BREAKOUT BUY": "C6EFCE", "HIDDEN GEM": "DDEBF7", "PULLBACK ENTRY": "FFF2CC",
    "EXIT / TAKE PROFIT": "F8CBAD", "HOLD / WATCH": "FFFFFF", "INSUFFICIENT DATA": "D9D9D9",
}
COLS = ["Ticker", "Date", "Signal", "Notes", "TV_Reco", "TV_Filter", "Liquidity_Flag", "Regime",
        "Close", "Entry", "Stop_Loss", "Target_1", "Target_2", "Rec_Shares", "Position_EGP",
        "Risk_Per_Share", "RSI14", "Rel_Vol", "ATR14", "Avg_Val20", "EMA20", "EMA50", "EMA200",
        "MACD_Hist", "High_20", "Low_20", "OBV_vs_MA20", "Data_Source",
        "My_Entry", "PnL_%", "My_SL", "My_T1", "My_T2"]


def _write_sheet(xw, name, df, cols=None, color_by_signal=True):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    cols = [c for c in (cols or list(df.columns)) if c in df.columns]
    out = df[cols].copy() if len(df) else pd.DataFrame(columns=cols)
    out.to_excel(xw, sheet_name=name, index=False)
    ws = xw.sheets[name]
    head_fill = PatternFill("solid", fgColor="1F3864")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sig_idx = cols.index("Signal") if (color_by_signal and "Signal" in cols) else None
    for row in ws.iter_rows(min_row=2):
        if sig_idx is not None:
            color = FILLS.get(str(row[sig_idx].value))
            if color:
                fill = PatternFill("solid", fgColor=color)
                for cell in row:
                    cell.fill = fill
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = "#,##0.00"
    for j, col in enumerate(cols, start=1):
        width = max([len(col)] + [len(str(v)) for v in out[col].head(200)]) if len(out) else len(col)
        ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 10), 40)
    ws.freeze_panes = "B2"
    if len(out):
        ws.auto_filter.ref = ws.dimensions


def holdings_view(scan, holdings):
    h = scan[scan["Ticker"].isin(holdings)].copy()
    h["My_Entry"] = pd.to_numeric(h["Ticker"].map(holdings), errors="coerce").astype(float)
    for c in ("PnL_%", "My_SL", "My_T1", "My_T2"):
        h[c] = np.nan
    has = h["My_Entry"].notna()
    h.loc[has, "PnL_%"] = (h.loc[has, "Close"] / h.loc[has, "My_Entry"] - 1) * 100
    for i in h.index[has]:
        atr = h.at[i, "ATR14"]
        lv = levels(float(h.at[i, "My_Entry"]), float(atr), {}) if pd.notna(atr) else {}
        h.at[i, "My_SL"] = lv.get("Stop_Loss", np.nan)
        h.at[i, "My_T1"] = lv.get("Target_1", np.nan)
        h.at[i, "My_T2"] = lv.get("Target_2", np.nan)
    return h


def export_excel(scan, holdings, issues, detail, summ, summ_tv):
    exits_h = scan[(scan["Signal"] == "EXIT / TAKE PROFIT") & scan["Ticker"].isin(holdings)]
    act = pd.concat([exits_h, rank_buys(eligible_buys(scan))])
    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as xw:
        _write_sheet(xw, "Actionable_Signals", act, COLS)
        _write_sheet(xw, "My_Holdings_Monitor", holdings_view(scan, holdings), COLS)
        _write_sheet(xw, "Full_EGX100_Scan", scan, COLS)
        _write_sheet(xw, "Data_Issues", issues, color_by_signal=False)
        _write_sheet(xw, "Signal_Performance", detail, color_by_signal=False)
        _write_sheet(xw, "Performance_Summary", summ, color_by_signal=False)
        _write_sheet(xw, "Summary_By_TV", summ_tv, color_by_signal=False)
    scan.to_csv(SCAN_CSV, index=False)
    return act


# --------------------------------------------------------------------------- #
# Telegram
# --------------------------------------------------------------------------- #
SIGNAL_INFO = {
    "BREAKOUT BUY": ("BREAKOUT", "price pushed above its 20-day high on strong volume"),
    "HIDDEN GEM": ("HIDDEN GEM", "quiet accumulation: volume building before a move"),
    "PULLBACK ENTRY": ("PULLBACK", "uptrend stock that dipped back to its moving average"),
}
SIGNAL_ORDER = ["BREAKOUT BUY", "PULLBACK ENTRY", "HIDDEN GEM"]
LEGEND = ("Buy = planned entry price | Stop = sell if price falls to this level | "
          "T1/T2 = profit targets | Shares = position size")


def _table(headers, rows):
    """Monospace table for a Telegram code block (renders aligned on any phone)."""
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    fmt = lambda r: " ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r))
    return "```\n" + "\n".join([fmt(headers), " ".join("-" * x for x in w)] + [fmt(r) for r in rows]) + "\n```"


def _setup_tables(df):
    """One small table per setup type, each with a plain-English one-liner."""
    out = []
    for sig in SIGNAL_ORDER:
        g = df[df["Signal"] == sig]
        if not len(g):
            continue
        name, meaning = SIGNAL_INFO[sig]
        out += [f"*{name}* ({len(g)}) - {meaning}",
                _table(["Stock", "Buy", "Stop", "T1", "T2", "Shares"],
                       [[r["Ticker"], f"{r['Entry']:.2f}", f"{r['Stop_Loss']:.2f}", f"{r['Target_1']:.2f}",
                         f"{r['Target_2']:.2f}", int(r["Rec_Shares"])] for _, r in g.iterrows()])]
    return out


def build_postclose_message(scan, holdings, prev_keys, issues, breadth, warn, show_portfolio=False, settings=None):
    lines = ["*EGX100 DAILY SCAN*", f"Session: {scan['Date'].max()} (after market close)"]
    if warn:
        lines += ["", warn]
    buys = rank_buys(eligible_buys(scan))
    keys = buys["Ticker"] + "|" + buys["Signal"]
    is_new = ~keys.isin(prev_keys)
    new, cont = buys[is_new.values], buys[~is_new.values]
    n_exit = int((scan["Signal"] == "EXIT / TAKE PROFIT").sum())
    mood = ""
    if math.isfinite(breadth):
        mood = " (weak)" if breadth < 40 else " (strong)" if breadth > 60 else " (neutral)"
    lines += ["", "*Market snapshot*",
              _table(["Item", "Value"], [
                  ["Stocks scanned", len(scan)],
                  ["New buy setups", len(new)],
                  ["Still active", len(cont)],
                  ["Exit / take-profit", n_exit],
                  ["Above 50-day avg", f"{breadth:.0f}%{mood}" if math.isfinite(breadth) else "n/a"],
              ])]
    held = held_back_line(scan, settings or {})
    if held:
        lines += ["", held]
    lines += ["", f"*NEW BUY SETUPS ({len(new)})*"]
    if len(new):
        lines += _setup_tables(new.head(MAX_TELEGRAM_SETUPS))
        lines += ["", LEGEND]
    else:
        lines.append("No new setups today.")
    if len(cont):
        lines += ["", f"*Still active ({len(cont)}):* " + ", ".join(cont["Ticker"].head(30))]
    if len(issues):
        lines += ["", f"Data issues: {issues['Ticker'].nunique()} stocks ("
                      + ", ".join(issues["Ticker"].drop_duplicates().head(15)) + ")"]
    return "\n".join(lines)


def trigger_text(r):
    s = r["Signal"]
    if s == "BREAKOUT BUY":
        return f"buy only if it holds above {r['High_20']:.2f} with strong volume"
    if s == "PULLBACK ENTRY":
        return f"buy near {r['EMA20']:.2f}; cancel if it closes below {r['EMA50']:.2f}"
    return "quiet accumulation: no volume trigger, buy near the last close"


def build_preopen_message(scan, holdings, settings, warn):
    lines = ["*EGX100 PRE-OPEN PLAN*", f"Based on the close of {scan['Date'].max()}"]
    if warn:
        lines += ["", warn]
    buys = rank_buys(eligible_buys(scan)).head(int(settings.get("preopen_max_setups") or 5))
    held = held_back_line(scan, settings)
    if held:
        lines += ["", held]
    lines += ["", f"*TOP SETUPS TO WATCH ({len(buys)})*"]
    if len(buys):
        lines.append(_table(["Stock", "Type", "Buy", "Stop", "T1", "Shares"],
                            [[r["Ticker"], {"HIDDEN GEM": "GEM"}.get(SIGNAL_INFO[r["Signal"]][0], SIGNAL_INFO[r["Signal"]][0]), f"{r['Entry']:.2f}",
                              f"{r['Stop_Loss']:.2f}", f"{r['Target_1']:.2f}", int(r["Rec_Shares"])]
                             for _, r in buys.iterrows()]))
        lines += ["", "*When to buy*"]
        lines += [f"- {r['Ticker']}: {trigger_text(r)}" for _, r in buys.iterrows()]
    else:
        lines.append("No setups to watch today.")
    lines += ["", "*Rules for the open*",
              "- Re-size shares from your actual entry price.",
              "- Always place the Stop level as soon as you buy."]
    if settings.get("max_gap_pct") is not None:
        lines.append(f"- Skip a setup if the open gaps more than {settings['max_gap_pct']}% from its Buy price.")
    lines += ["", LEGEND]
    return "\n".join(lines)


def build_review_message(scan, log, summ, show_portfolio=False):
    """After-session review: did today's bar confirm yesterday's plan, and how is the
    logged track record doing against the break-even implied by the 1.5R / 1R rules."""
    today = scan["Date"].max()
    lines = ["*EGX100 SESSION REVIEW*", f"Session: {today}"]
    prior = sorted(d for d in log["Date"].astype(str).unique() if d < today) if len(log) else []
    if not prior:
        lines += ["", "No earlier plan to review yet."]
    else:
        prev = prior[-1]
        sigs = log[log["Date"].astype(str) == prev]
        lines += ["", f"*How the plan of {prev} did today*"]
        rows, changes = [], []
        for r in sigs.itertuples(index=False):
            px = load_cached(r.Ticker)
            bar = None if px is None else px[px.index == pd.Timestamp(today)]
            if bar is None or not len(bar):
                rows.append([r.Ticker, f"{r.Entry:.2f}", "-", "-", "no data"])
                continue
            b = bar.iloc[0]
            gap, chg = (b["Open"] / r.Entry - 1) * 100, (b["Close"] / r.Entry - 1) * 100
            changes.append(chg)
            if b["Low"] <= r.Stop_Loss:
                res = "STOPPED"
            elif b["High"] >= r.Target_2:
                res = "T2 HIT"
            elif b["High"] >= r.Target_1:
                res = "T1 HIT"
            else:
                res = f"{chg:+.1f}%"
            rows.append([r.Ticker, f"{r.Entry:.2f}", f"{gap:+.1f}%", f"{b['Close']:.2f}", res])
        lines.append(_table(["Stock", "Entry", "Gap", "Close", "Result"], rows))
        lines.append("Gap = today's open vs planned entry | Result = hit stop / target, or close vs entry")
        if changes:
            up = sum(c > 0 for c in changes)
            lines += ["", f"Closed above entry: {up} of {len(changes)} | average move {np.mean(changes):+.1f}%"]

    t1, stopped = resolved_stats(summ)
    total = int(summ[summ.iloc[:, 0] == "ALL"]["Signals"].iloc[0]) if len(summ) else 0
    lines += ["", "*Track record so far*"]
    if total == 0:
        lines.append("No logged signals yet.")
    else:
        rows = [["Signals logged", total], ["Reached T1 first", t1], ["Stopped out first", stopped]]
        if t1 + stopped:
            rows.append(["Success rate", f"{t1 / (t1 + stopped) * 100:.0f}%"])
        lines.append(_table(["Item", "Value"], rows))
        if t1 + stopped:
            lines.append(f"Break-even is {100 / (1 + T1_R):.0f}% (a {T1_R}R target against a 1R stop, before costs). "
                         "Judge the rate only as the sample grows.")
    if COMPARE_SUMMARY:
        c = COMPARE_SUMMARY
        lines += ["", "*Data check: TradingView bars vs Yahoo*",
                  _table(["Item", "Value"], [
                      ["Bars compared", c["bars"]],
                      ["Close within 0.1%", f"{c['close_match_pct']:.0f}%"],
                      ["Median close gap", f"{c['median_abs_close_diff']:.2f}%"],
                      ["Median volume ratio", f"{c['median_volume_ratio']:.2f}"]]),
                  "Volume ratio = TradingView volume / Yahoo volume (1.00 means identical)."]
    return "\n".join(lines)


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set — skipped.")
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": text[:4000], "parse_mode": "Markdown"},
            timeout=30,
        )
        if resp.ok:
            print("Telegram alert sent.")
            return True
        print(f"Telegram error {resp.status_code}: {resp.text[:200]}")
        if resp.status_code == 400:  # formatting rejected: resend without Markdown
            r2 = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                               json={"chat_id": chat, "text": text.replace("```", "")[:4000]}, timeout=30)
            if r2.ok:
                print("Telegram alert sent (plain text fallback).")
                return True
    except Exception as e:
        print(f"Telegram failed: {e}")
    return False


def dispatch(text, args):
    if args.no_telegram:
        print("\n--- message (Telegram skipped) ---\n" + text)
    else:
        send_telegram(text)


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_preopen(args, settings):
    if not os.path.exists(SCAN_CSV):
        sys.exit("No previous scan found — run the post-close mode first.")
    scan = pd.read_csv(SCAN_CSV)
    holdings = read_holdings()
    msg = build_preopen_message(scan, holdings, settings, freshness_warning(scan))
    dispatch(msg, args)


def run_postclose(args, settings):
    if args.reset_tickers or not os.path.exists(TICKERS_FILE):
        write_default_tickers()
        print(f"Ticker list written: {len(DEFAULT_TICKERS)} tickers.")
    if not os.path.exists(HOLDINGS_FILE):
        with open(HOLDINGS_FILE, "w", encoding="utf-8") as f:
            f.write("# One ticker per line, optional entry price: COMI 85.5\n")

    holdings = read_holdings()
    all_t = _dedupe(read_list(TICKERS_FILE) + list(holdings))
    print(f"Scanning {len(all_t)} tickers ({'offline' if args.offline else 'yfinance'})...")

    # Sequential on purpose: yfinance's sqlite cache raises "database is locked"
    # when several threads download at once, silently dropping tickers.
    with ThreadPoolExecutor(max_workers=1) as ex:
        results = list(ex.map(lambda t: fetch_ticker(t, args.offline), all_t))

    if not args.offline and not args.no_topup:
        compare_with_yahoo(results)
        results = apply_tv_topup(results)

    rows, missing = [], []
    for t, df, src in results:
        if df is None or len(df) < 30:
            missing.append(t)
            continue
        try:
            rows.append(build_row(t, df, src, settings))
        except Exception as e:
            print(f"  ! {t}: {e}")
            missing.append(t)
    if not rows:
        sys.exit("No data available — nothing to export.")

    scan = pd.DataFrame(rows)
    scan["TV_Reco"], scan["TV_Filter"] = "", ""
    if not args.no_tv and not args.offline:
        scan = apply_tv_filter(scan)
    scan, breadth = apply_liquidity_and_regime(scan, settings)
    issues = data_issues(scan, missing)
    warn = freshness_warning(scan)

    buys = eligible_buys(scan)
    log = update_signal_log(buys)
    detail, summ, summ_tv = evaluate_log(log)
    act = export_excel(scan, holdings, issues, detail, summ, summ_tv)
    if os.path.exists(COMPARE_CSV):
        with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
            pd.read_csv(COMPARE_CSV).round(3).to_excel(xw, sheet_name="TV_vs_Yahoo", index=False)

    prev = []
    if os.path.exists(LAST_RUN_JSON):
        try:
            prev = json.load(open(LAST_RUN_JSON, encoding="utf-8"))
        except Exception:
            prev = []
    msg = build_postclose_message(scan, holdings, prev, issues, breadth, warn,
                                  bool(settings.get("show_portfolio")), settings)
    with open(LAST_RUN_JSON, "w", encoding="utf-8") as f:
        json.dump((buys["Ticker"] + "|" + buys["Signal"]).tolist(), f)

    print(f"Excel: {EXCEL_FILE}  |  actionable rows: {len(act)}  |  data issues: {len(issues)}")
    print(scan["Signal"].value_counts().to_string())
    if len(summ):
        print("\nSignal performance so far:\n" + summ.to_string(index=False))
    dispatch(msg, args)
    dispatch(build_review_message(scan, log, summ, bool(settings.get("show_portfolio"))), args)


def main():
    ap = argparse.ArgumentParser(description="EGX 100 Pure Technical Trading Radar")
    ap.add_argument("--mode", choices=["postclose", "preopen"], default="postclose")
    ap.add_argument("--reset-tickers", action="store_true", help="restore default ticker list")
    ap.add_argument("--offline", action="store_true", help="use cached CSVs only")
    ap.add_argument("--no-tv", action="store_true", help="skip TradingView consensus filter")
    ap.add_argument("--no-topup", action="store_true", help="do not add same-day candles from TradingView")
    ap.add_argument("--no-telegram", action="store_true", help="print instead of sending")
    args = ap.parse_args()
    settings = load_settings()
    if args.mode == "preopen":
        run_preopen(args, settings)
    else:
        run_postclose(args, settings)


if __name__ == "__main__":
    main()
