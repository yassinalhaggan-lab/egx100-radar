"""
EGX 100 Radar — Streamlit dashboard (mobile friendly).
Run from the project root:  streamlit run 02_Scripts/02_radar_dashboard.py
"""
import importlib.util
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCEL = os.path.join(ROOT, "04_Signals_Excel", "EGX100_Daily_Radar.xlsx")
SCAN_CSV = os.path.join(ROOT, "04_Signals_Excel", "EGX100_Full_Scan.csv")
DATA = os.path.join(ROOT, "03_Market_Data")

st.set_page_config(page_title="EGX100 Radar", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource
def load_engine():
    path = os.path.join(ROOT, "02_Scripts", "01_egx100_tech_radar.py")
    spec = importlib.util.spec_from_file_location("radar_engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_data(ttl=300)
def load_scan():
    if os.path.exists(EXCEL):
        return pd.read_excel(EXCEL, sheet_name="Full_EGX100_Scan")
    if os.path.exists(SCAN_CSV):
        return pd.read_csv(SCAN_CSV)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_prices(ticker):
    p = os.path.join(DATA, f"{ticker}.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True)


st.title("EGX 100 Technical Radar")
scan = load_scan()
if scan.empty:
    st.warning("No scan found. Run 02_Scripts/01_egx100_tech_radar.py first.")
    st.stop()

engine = load_engine()
holdings = engine.read_list(engine.HOLDINGS_FILE)
st.caption(f"Data as of {scan['Date'].max()}  |  {len(scan)} tickers scanned")

# KPI cards
counts = scan["Signal"].value_counts()
k = st.columns(5)
for col, name in zip(k, ["BREAKOUT BUY", "HIDDEN GEM", "PULLBACK ENTRY",
                         "EXIT / TAKE PROFIT", "HOLD / WATCH"]):
    col.metric(name, int(counts.get(name, 0)))

# Filters
f1, f2, f3 = st.columns([2, 1, 1])
all_signals = sorted(scan["Signal"].unique())
default = [s for s in all_signals if s not in ("HOLD / WATCH", "INSUFFICIENT DATA")]
chosen = f1.multiselect("Signals", all_signals, default=default)
only_hold = f2.checkbox("My holdings only")
search = f3.text_input("Ticker contains").upper().strip()

view = scan[scan["Signal"].isin(chosen)]
if only_hold:
    view = view[view["Ticker"].isin(holdings)]
if search:
    view = view[view["Ticker"].str.contains(search)]

show = [c for c in ["Ticker", "Signal", "Notes", "TV_Reco", "TV_Filter", "Close", "Entry",
                    "Stop_Loss", "Target_1", "Target_2", "Rec_Shares", "Position_EGP",
                    "RSI14", "Rel_Vol"] if c in view.columns]
st.dataframe(view[show].round(2), use_container_width=True, hide_index=True)

# Chart
st.subheader("Chart")
options = view["Ticker"].tolist() or scan["Ticker"].tolist()
ticker = st.selectbox("Ticker", options)
bars = st.slider("Bars", 60, 500, 180)
px = load_prices(ticker)
if px is None:
    st.info("No cached price file for this ticker.")
    st.stop()

d = engine.add_indicators(px).tail(bars)
fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                               close=d["Close"], name=ticker))
for name, color in (("EMA20", "#1f77b4"), ("EMA50", "#ff7f0e"), ("EMA200", "#7f7f7f")):
    fig.add_trace(go.Scatter(x=d.index, y=d[name], name=name, line=dict(color=color, width=1.4)))

row = scan[scan["Ticker"] == ticker].iloc[0]
for label, key, color in (("Entry", "Entry", "#2ca02c"), ("SL", "Stop_Loss", "#d62728"),
                          ("T1", "Target_1", "#17becf"), ("T2", "Target_2", "#9467bd")):
    if key in row and pd.notna(row[key]):
        fig.add_hline(y=float(row[key]), line_dash="dash", line_color=color,
                      annotation_text=f"{label} {row[key]:.2f}", annotation_position="right")
fig.update_layout(height=560, xaxis_rangeslider_visible=False,
                  margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)
st.write(f"**{ticker}** — {row['Signal']} | RSI {row['RSI14']:.1f} | Rel Vol {row['Rel_Vol']:.2f}")


# Signal performance and data quality (written by the radar after each post-close run)
def _sheet(name):
    try:
        return pd.read_excel(EXCEL, sheet_name=name)
    except Exception:
        return pd.DataFrame()


with st.expander("Signal performance (logged signals vs later price action)"):
    summ = _sheet("Performance_Summary")
    if summ.empty:
        st.info("No logged signals yet.")
    else:
        st.dataframe(summ, use_container_width=True, hide_index=True)
        st.dataframe(_sheet("Signal_Performance"), use_container_width=True, hide_index=True)

with st.expander("Data issues (no data / stale / insufficient history)"):
    issues = _sheet("Data_Issues")
    if issues.empty:
        st.success("No data issues.")
    else:
        st.dataframe(issues, use_container_width=True, hide_index=True)
