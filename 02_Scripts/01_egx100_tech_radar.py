#!/usr/bin/env python3
"""
EGX 100 Pure Technical Trading Radar OS
---------------------------------------
Scanner + pure pandas/numpy indicator engine + signal classifier + Excel exporter
+ Telegram dispatcher.

Usage (from the project root, Windows PowerShell or Linux):
    python 02_Scripts/01_egx100_tech_radar.py
    python 02_Scripts/01_egx100_tech_radar.py --reset-tickers
    python 02_Scripts/01_egx100_tech_radar.py --offline        # use cached CSVs only
    python 02_Scripts/01_egx100_tech_radar.py --no-tv --no-telegram

Environment variables (optional): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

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
EXCEL_FILE = os.path.join(OUT_DIR, "EGX100_Daily_Radar.xlsx")
SCAN_CSV = os.path.join(OUT_DIR, "EGX100_Full_Scan.csv")
for _d in (CONFIG_DIR, DATA_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
CAPITAL_EGP = 100000.0
RISK_PER_TRADE_PCT = 0.015
ATR_SL_MULT = 1.5
T1_R, T2_R = 1.5, 3.0
EXIT_OVERRIDES_BUY = True
MAX_TELEGRAM_SETUPS = 10

# Default list. EGX 100 membership changes; verify against the official index
# constituents and edit 01_Configs/egx100_tickers.txt (or pass --reset-tickers
# after editing this list).
DEFAULT_TICKERS = """
COMI HRHO TMGH EKHO ABUK MFPC SWDY ORAS ETEL EAST FWRY PHDC ESRS ORWE JUFO EFIH
CLHO ISPH ADIB CIEB HELI EMFD ORHD AMOC SKPC MNHD OCDI SUGR EGAL DSCW MCQE AUTO
CCAP EFID PHAR BINV GBCO TALM EGCH KZPC RAYA RMDA ACGC ALCN ARAB ATQA AIND BTFH
CANA CSAG DCRC DOMT EGTS EIOD ELKA ELSH EXPA FAIT FAITA GDWA GGCC GPPL ICFC IFAP
IRON ISMA KABO LCSW MASR MEPA MICH MILS MOIL MPCI MPRC MTIE NAHO NCCW NIPH OFH
OIH ORPE PACH PRDC PRMH RACC RTVC SAUD SCEM SDTI SPMD SVCE TANM UEGC UNIP ZMID
UBEE WCDF SCTS MCRO AXPH AALR AMER DAPH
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


def read_list(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split("#")[0].strip().upper().replace(".CA", "")
            if t:
                out.append(t)
    return _dedupe(out)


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
    try:
        import yfinance as yf

        df = yf.Ticker(f"{ticker}.CA").history(period="2y", interval="1d", auto_adjust=False)
        if df is not None and len(df):
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df = df[~df.index.duplicated(keep="last")].dropna(subset=["Close"])
            df.to_csv(csv_path(ticker))
            return ticker, df, "live"
    except Exception as e:  # network / symbol errors
        print(f"  ! {ticker}: download failed ({e})")
    return ticker, load_cached(ticker), "cache"


# --------------------------------------------------------------------------- #
# Indicators (pure pandas / numpy)
# --------------------------------------------------------------------------- #
def add_indicators(df):
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)

    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    df["EMA200"] = c.ewm(span=200, adjust=False).mean()

    # Wilder RSI(14)
    d = c.diff()
    gain, loss = d.clip(lower=0), (-d).clip(lower=0)
    ag = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = ag / al.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi[(al == 0) & ag.notna()] = 100.0
    df["RSI14"] = rsi

    # MACD(12, 26, 9)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd, sig, macd - sig

    # ATR(14), Wilder
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # OBV, relative volume, prior 20-day structure
    df["OBV"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df["OBV_MA20"] = df["OBV"].rolling(20).mean()
    df["Rel_Vol"] = v / v.rolling(20).mean().shift(1).replace(0, np.nan)
    df["High_20"] = h.rolling(20).max().shift(1)
    df["Low_20"] = l.rolling(20).min().shift(1)
    return df


# --------------------------------------------------------------------------- #
# Signal classification
# --------------------------------------------------------------------------- #
def classify(df):
    """Classify the latest bar. Returns (signal, reasons list, flags dict)."""
    r, p = df.iloc[-1], df.iloc[-2]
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


def build_row(ticker, df, source):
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
        "OBV_vs_MA20": "Above" if r["OBV"] > r["OBV_MA20"] else "Below",
        "Data_Source": source,
    }
    if math.isfinite(atr) and atr > 0:
        sl = entry - ATR_SL_MULT * atr
        risk = entry - sl
        shares = int(min((CAPITAL_EGP * RISK_PER_TRADE_PCT) // risk, CAPITAL_EGP // entry))
        row.update({
            "Entry": entry, "Stop_Loss": sl, "Risk_Per_Share": risk,
            "Target_1": entry + T1_R * risk, "Target_2": entry + T2_R * risk,
            "Rec_Shares": max(shares, 0), "Position_EGP": max(shares, 0) * entry,
        })
    return row


# --------------------------------------------------------------------------- #
# TradingView consensus filter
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
    scan["TV_Reco"] = ""
    scan["TV_Filter"] = ""
    buy_mask = scan["Signal"].isin(["BREAKOUT BUY", "HIDDEN GEM", "PULLBACK ENTRY"])
    for i in scan.index[buy_mask]:
        reco = tv_recommendation(scan.at[i, "Ticker"])
        scan.at[i, "TV_Reco"] = reco
        # Fail only on an explicit bearish consensus; N/A (unavailable) passes.
        scan.at[i, "TV_Filter"] = "FAIL" if reco in ("SELL", "STRONG_SELL") else "PASS"
        time.sleep(0.3)
    return scan


# --------------------------------------------------------------------------- #
# Excel export
# --------------------------------------------------------------------------- #
FILLS = {
    "BREAKOUT BUY": "C6EFCE", "HIDDEN GEM": "DDEBF7", "PULLBACK ENTRY": "FFF2CC",
    "EXIT / TAKE PROFIT": "F8CBAD", "HOLD / WATCH": "FFFFFF", "INSUFFICIENT DATA": "D9D9D9",
}
COLS = ["Ticker", "Date", "Signal", "Notes", "TV_Reco", "TV_Filter", "Close", "Entry",
        "Stop_Loss", "Target_1", "Target_2", "Rec_Shares", "Position_EGP",
        "Risk_Per_Share", "RSI14", "Rel_Vol", "ATR14", "EMA20", "EMA50", "EMA200",
        "MACD_Hist", "High_20", "Low_20", "OBV_vs_MA20", "Data_Source"]


def _write_sheet(wb_writer, name, df):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    cols = [c for c in COLS if c in df.columns]
    out = df[cols].copy() if len(df) else pd.DataFrame(columns=cols)
    out.to_excel(wb_writer, sheet_name=name, index=False)
    ws = wb_writer.sheets[name]
    head_fill = PatternFill("solid", fgColor="1F3864")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sig_idx = cols.index("Signal") + 1
    for row in ws.iter_rows(min_row=2):
        color = FILLS.get(str(row[sig_idx - 1].value))
        if color:
            fill = PatternFill("solid", fgColor=color)
            for cell in row:
                cell.fill = fill
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = "#,##0.00"
    for j, col in enumerate(cols, start=1):
        width = max(len(col), *(len(str(v)) for v in out[col].head(200))) if len(out) else len(col)
        ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 10), 40)
    ws.freeze_panes = "B2"
    if len(out):
        ws.auto_filter.ref = ws.dimensions


def export_excel(scan, holdings):
    prio = {"EXIT / TAKE PROFIT": 0, "BREAKOUT BUY": 1, "PULLBACK ENTRY": 2, "HIDDEN GEM": 3}
    buys = scan[scan["Signal"].isin(["BREAKOUT BUY", "HIDDEN GEM", "PULLBACK ENTRY"])]
    if "TV_Filter" in buys:
        buys = buys[buys["TV_Filter"] != "FAIL"]
    exits_h = scan[(scan["Signal"] == "EXIT / TAKE PROFIT") & scan["Ticker"].isin(holdings)]
    act = pd.concat([exits_h, buys])
    if len(act):
        act = act.assign(_p=act["Signal"].map(prio), _v=act["Rel_Vol"].fillna(0))
        act = act.sort_values(["_p", "_v"], ascending=[True, False]).drop(columns=["_p", "_v"])
    hold = scan[scan["Ticker"].isin(holdings)]
    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as xw:
        _write_sheet(xw, "Actionable_Signals", act)
        _write_sheet(xw, "My_Holdings_Monitor", hold)
        _write_sheet(xw, "Full_EGX100_Scan", scan)
    scan.to_csv(SCAN_CSV, index=False)
    return act


# --------------------------------------------------------------------------- #
# Telegram
# --------------------------------------------------------------------------- #
def build_message(scan, holdings):
    today = datetime.now().strftime("%Y-%m-%d")
    lines = [f"*EGX100 Radar — {today}*"]
    ex = scan[(scan["Signal"] == "EXIT / TAKE PROFIT") & scan["Ticker"].isin(holdings)]
    lines.append("")
    lines.append("*PORTFOLIO EXIT ALERTS*")
    if len(ex):
        for _, r in ex.iterrows():
            lines.append(f"• *{r['Ticker']}* close {r['Close']:.2f} | RSI {r['RSI14']:.0f} | {r['Notes']}")
    else:
        lines.append("None")
    buys = scan[scan["Signal"].isin(["BREAKOUT BUY", "HIDDEN GEM", "PULLBACK ENTRY"])]
    if "TV_Filter" in buys:
        buys = buys[buys["TV_Filter"] != "FAIL"]
    order = {"BREAKOUT BUY": 0, "PULLBACK ENTRY": 1, "HIDDEN GEM": 2}
    buys = buys.assign(_o=buys["Signal"].map(order)).sort_values(["_o", "Rel_Vol"], ascending=[True, False])
    lines += ["", "*TOP BUY SETUPS*"]
    if len(buys):
        for _, r in buys.head(MAX_TELEGRAM_SETUPS).iterrows():
            lines.append(
                f"• *{r['Ticker']}* — {r['Signal']}\n"
                f"  Entry {r['Entry']:.2f} | SL {r['Stop_Loss']:.2f} | "
                f"T1 {r['Target_1']:.2f} | T2 {r['Target_2']:.2f} | Shares {int(r['Rec_Shares'])}"
            )
    else:
        lines.append("None")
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
    except Exception as e:
        print(f"Telegram failed: {e}")
    return False


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="EGX 100 Pure Technical Trading Radar")
    ap.add_argument("--reset-tickers", action="store_true", help="restore default ticker list")
    ap.add_argument("--offline", action="store_true", help="use cached CSVs only")
    ap.add_argument("--no-tv", action="store_true", help="skip TradingView consensus filter")
    ap.add_argument("--no-telegram", action="store_true", help="skip Telegram alert")
    args = ap.parse_args()

    if args.reset_tickers or not os.path.exists(TICKERS_FILE):
        write_default_tickers()
        print(f"Ticker list written: {len(DEFAULT_TICKERS)} tickers.")
    if not os.path.exists(HOLDINGS_FILE):
        with open(HOLDINGS_FILE, "w", encoding="utf-8") as f:
            f.write("# One ticker per line (no .CA), e.g. COMI\n")

    tickers, holdings = read_list(TICKERS_FILE), read_list(HOLDINGS_FILE)
    all_t = _dedupe(tickers + holdings)
    print(f"Scanning {len(all_t)} tickers ({'offline' if args.offline else 'yfinance'})...")

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda t: fetch_ticker(t, args.offline), all_t))

    rows, missing = [], []
    for t, df, src in results:
        if df is None or len(df) < 30:
            missing.append(t)
            continue
        try:
            rows.append(build_row(t, df, src))
        except Exception as e:
            print(f"  ! {t}: {e}")
            missing.append(t)
    if not rows:
        sys.exit("No data available — nothing to export.")
    if missing:
        print(f"No usable data for {len(missing)}: {', '.join(missing)}")

    scan = pd.DataFrame(rows)
    if not args.no_tv and not args.offline:
        scan = apply_tv_filter(scan)
    act = export_excel(scan, holdings)
    print(f"Excel: {EXCEL_FILE}  |  actionable rows: {len(act)}")
    print(scan["Signal"].value_counts().to_string())

    if not args.no_telegram:
        send_telegram(build_message(scan, holdings))


if __name__ == "__main__":
    main()
