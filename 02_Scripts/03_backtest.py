#!/usr/bin/env python3
"""
EGX 100 Radar — historical replay of the signal rules on the cached price files.

For every ticker in 01_Configs/egx100_tickers.txt the script walks the cached
history (03_Market_Data/*.csv), applies the same classifier the live radar uses,
and simulates each BUY signal under three exit rules:

    T1           exit at Target_1 (1.5R) or the ATR stop
    T2           exit at Target_2 (3.0R) or the ATR stop
    SIGNAL_EXIT  exit at the next open after an EXIT / TAKE PROFIT signal, or the ATR stop

Realism rules (stated so results can be judged):
  * Signal is read at the close of day i; the trade is entered at the OPEN of day i+1.
  * Stop = entry - 1.5*ATR14(day i); targets are R-multiples of that risk.
  * If the stop and a target are both inside the same bar, the stop is assumed first.
  * A bar that opens below the stop fills at the open (gap through the stop).
  * One position per ticker per scenario at a time.
  * The first 200 bars of each file are warm-up and produce no trades.
  * Costs: round_trip_cost_pct from 01_Configs/settings.json (null = 0, so results are gross).
  * Not testable here: the TradingView consensus filter (no history).

Usage:   python 02_Scripts/03_backtest.py
Output:  04_Signals_Excel/Backtest_Report.xlsx
"""
import importlib.util
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("radar", os.path.join(HERE, "01_egx100_tech_radar.py"))
radar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radar)

WARMUP = 200
SCENARIOS = ["T1", "T2", "SIGNAL_EXIT"]
REPORT = os.path.join(radar.OUT_DIR, "Backtest_Report.xlsx")


def signals_for(d):
    """Classifier output for every bar from WARMUP on (None before)."""
    out = [None] * len(d)
    rows = d.to_dict("records")
    for i in range(max(WARMUP, 1), len(d)):
        r, p = pd.Series(rows[i]), pd.Series(rows[i - 1])
        out[i] = radar.classify_rows(r, p)[0]
    return out


def simulate(ticker, d, sigs, scenario, cost_pct, min_val):
    o, h, l, c = (d[k].values for k in ("Open", "High", "Low", "Close"))
    atr, val = d["ATR14"].values, d["Avg_Val20"].values
    n, trades, i = len(d), [], WARMUP
    while i < n - 1:
        sig = sigs[i]
        if sig not in radar.BUYS or not (math.isfinite(atr[i]) and atr[i] > 0):
            i += 1
            continue
        if min_val is not None and not (val[i] >= min_val):
            i += 1
            continue
        entry = o[i + 1]
        risk = radar.ATR_SL_MULT * atr[i]
        sl, t1, t2 = entry - risk, entry + radar.T1_R * risk, entry + radar.T2_R * risk
        exit_j, px, reason = None, None, None
        for j in range(i + 1, n):
            if l[j] <= sl:
                exit_j, px, reason = j, (o[j] if o[j] < sl else sl), "STOP"
                break
            if scenario == "T1" and h[j] >= t1:
                exit_j, px, reason = j, t1, "T1"
                break
            if scenario == "T2" and h[j] >= t2:
                exit_j, px, reason = j, t2, "T2"
                break
            if scenario == "SIGNAL_EXIT" and sigs[j] == "EXIT / TAKE PROFIT" and j + 1 < n:
                exit_j, px, reason = j + 1, o[j + 1], "EXIT_SIGNAL"
                break
        status = "CLOSED"
        if exit_j is None:
            exit_j, px, reason, status = n - 1, c[n - 1], "OPEN_AT_END", "OPEN"
        r_mult = (px - entry) / risk - cost_pct * entry / risk
        trades.append({
            "Scenario": scenario, "Ticker": ticker, "Signal": sig,
            "Signal_Date": d.index[i].date().isoformat(), "Entry_Date": d.index[i + 1].date().isoformat(),
            "Entry": entry, "Stop": sl, "Exit": px, "Exit_Date": d.index[exit_j].date().isoformat(),
            "Exit_Reason": reason, "Status": status, "R": r_mult, "Bars_Held": exit_j - i,
        })
        if status == "OPEN":
            break
        i = exit_j
    return trades


def stats(g):
    closed = g[g["Status"] == "CLOSED"]
    wins, losses = closed[closed["R"] > 0]["R"], closed[closed["R"] <= 0]["R"]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan
    return {
        "Trades_Closed": len(closed), "Still_Open": int((g["Status"] == "OPEN").sum()),
        "Win_Rate_%": len(wins) / len(closed) * 100 if len(closed) else np.nan,
        "Avg_R": closed["R"].mean() if len(closed) else np.nan,
        "Avg_Win_R": wins.mean() if len(wins) else np.nan,
        "Avg_Loss_R": losses.mean() if len(losses) else np.nan,
        "Profit_Factor": pf,
        "Avg_Bars_Held": closed["Bars_Held"].mean() if len(closed) else np.nan,
    }


def main():
    settings = radar.load_settings()
    cost = settings.get("round_trip_cost_pct") or 0.0
    min_val = settings.get("min_avg_value_egp")
    tickers = radar.read_list(radar.TICKERS_FILE)
    all_trades, tested, skipped, ranges = [], 0, [], []
    for t in tickers:
        df = radar.load_cached(t)
        if df is None or len(df) < WARMUP + 20:
            skipped.append(t)
            continue
        d = radar.add_indicators(df)
        sigs = signals_for(d)
        ranges.append((d.index[WARMUP].date(), d.index[-1].date()))
        tested += 1
        for sc in SCENARIOS:
            all_trades += simulate(t, d, sigs, sc, cost, min_val)
    trades = pd.DataFrame(all_trades)
    if trades.empty:
        raise SystemExit("No trades generated — check the cached data.")

    rows = []
    for sc in SCENARIOS:
        tsc = trades[trades["Scenario"] == sc]
        for sig in sorted(tsc["Signal"].unique()) + ["ALL BUYS"]:
            g = tsc if sig == "ALL BUYS" else tsc[tsc["Signal"] == sig]
            rows.append({"Scenario": sc, "Signal": sig, **stats(g)})
    summary = pd.DataFrame(rows)

    first = min(r[0] for r in ranges)
    last = max(r[1] for r in ranges)
    notes = pd.DataFrame({"Notes": [
        f"Tickers tested: {tested}; skipped (too little cached data): {len(skipped)}",
        f"Test window: {first} to {last} (first {WARMUP} bars of each file are warm-up)",
        f"Round-trip cost used: {cost * 100:.2f}% ({'net' if cost else 'gross, no costs'})",
        f"Liquidity filter: {'min avg value ' + str(min_val) + ' EGP' if min_val else 'off'}",
        "Entry at next day's open; stop first if stop and target fall in the same bar.",
        "TradingView consensus filter and market-breadth filter are not testable on history.",
        "R = profit as a multiple of the initial risk (1.5 x ATR14). Avg_R is the expectancy per trade.",
        f"Break-even win rate for T1 (1.5R vs 1R), before costs: {100 / (1 + radar.T1_R):.0f}%; "
        f"for T2 (3R vs 1R): {100 / (1 + radar.T2_R):.0f}%.",
    ]})
    with pd.ExcelWriter(REPORT, engine="openpyxl") as xw:
        radar._write_sheet(xw, "Summary", summary, color_by_signal=False)
        radar._write_sheet(xw, "Trades", trades, color_by_signal=False)
        radar._write_sheet(xw, "Notes", notes, color_by_signal=False)

    pd.set_option("display.width", 200)
    print(notes["Notes"].to_string(index=False, header=False))
    print()
    print(summary.round(2).to_string(index=False))
    print(f"\nReport: {REPORT}")


if __name__ == "__main__":
    main()
