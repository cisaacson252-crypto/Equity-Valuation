"""
Equity Valuation App — DCF Model
AIM / Finance Course Project
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Equity Valuation | DCF",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark financial terminal aesthetic */
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] .stTextInput label {
    color: #8b949e !important;
    font-size: 0.78rem !important;
    font-family: 'IBM Plex Mono', monospace !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* Metric cards */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    text-align: center;
}
.metric-card .label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
}
.metric-card .value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.8rem;
    font-weight: 600;
    color: #e6edf3;
}
.metric-card .sub {
    font-size: 0.75rem;
    color: #8b949e;
    margin-top: 0.2rem;
}

.undervalued { color: #3fb950 !important; }
.overvalued  { color: #f85149 !important; }
.neutral     { color: #d29922 !important; }

/* Section headers */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #58a6ff;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    border-bottom: 1px solid #21262d;
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem 0;
}

/* Verdict banner */
.verdict-banner {
    border-radius: 8px;
    padding: 1.4rem 2rem;
    text-align: center;
    margin: 1rem 0;
}
.verdict-banner.undervalued {
    background: rgba(63, 185, 80, 0.12);
    border: 1px solid #3fb950;
}
.verdict-banner.overvalued {
    background: rgba(248, 81, 73, 0.12);
    border: 1px solid #f85149;
}
.verdict-banner .verdict-text {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
}
.verdict-banner .verdict-sub {
    font-size: 0.85rem;
    color: #8b949e;
    margin-top: 0.3rem;
}

/* Info boxes */
.info-box {
    background: #161b22;
    border-left: 3px solid #58a6ff;
    border-radius: 0 6px 6px 0;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #8b949e;
}

/* Table styling */
.dataframe { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }

/* Hide Streamlit branding */
#MainMenu, footer { visibility: hidden; }

/* Ticker input */
.stTextInput input {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
    text-transform: uppercase;
    background: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
}

h1, h2, h3 {
    font-family: 'IBM Plex Sans', sans-serif;
    color: #e6edf3;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

@st.cache_data(ttl=300)
def fetch_stock_data(ticker: str):
    """Fetch key financials from yfinance."""
    try:
        t = yf.Ticker(ticker)
        info = t.info
        return info
    except Exception:
        return None


def get_key_inputs(info: dict):
    """Extract FCF, shares outstanding, net debt from yfinance info."""
    fcf = info.get("freeCashflow", None)
    shares = info.get("sharesOutstanding", None)
    total_debt = info.get("totalDebt", 0) or 0
    cash = info.get("totalCash", 0) or 0
    net_debt = total_debt - cash
    price = info.get("currentPrice") or info.get("regularMarketPrice", None)
    name = info.get("longName", ticker)
    return fcf, shares, net_debt, price, name


def run_dcf(base_fcf: float, growth_rate: float, wacc: float,
            terminal_growth: float, projection_years: int = 5):
    """
    Simple single-stage DCF.
    Returns: (pv_fcfs list, terminal_value, sum_pv_fcf, total_ev)
    """
    pv_fcfs = []
    projected_fcfs = []
    discount_factors = []

    for yr in range(1, projection_years + 1):
        fcf_t = base_fcf * ((1 + growth_rate) ** yr)
        df_t = 1 / ((1 + wacc) ** yr)
        pv_t = fcf_t * df_t
        projected_fcfs.append(fcf_t)
        discount_factors.append(df_t)
        pv_fcfs.append(pv_t)

    # Terminal value (Gordon Growth)
    terminal_fcf = projected_fcfs[-1] * (1 + terminal_growth)
    terminal_value = terminal_fcf / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1 + wacc) ** projection_years)

    sum_pv_fcf = sum(pv_fcfs)
    total_ev = sum_pv_fcf + pv_terminal

    return {
        "years": list(range(1, projection_years + 1)),
        "projected_fcfs": projected_fcfs,
        "discount_factors": discount_factors,
        "pv_fcfs": pv_fcfs,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "sum_pv_fcf": sum_pv_fcf,
        "total_ev": total_ev,
    }


def fmt_billions(val):
    if val is None:
        return "N/A"
    if abs(val) >= 1e9:
        return f"${val/1e9:.2f}B"
    elif abs(val) >= 1e6:
        return f"${val/1e6:.2f}M"
    return f"${val:,.0f}"


def fmt_pct(val):
    return f"{val*100:.1f}%"


# ─────────────────────────────────────────────
# SIDEBAR — INPUTS
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📊 Equity Valuation")
    st.markdown("<div style='font-family:IBM Plex Mono;font-size:0.7rem;color:#58a6ff;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:1rem;'>DCF Model v1.0</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**STOCK**")
    ticker_input = st.text_input("Ticker Symbol", value="AAPL", help="Enter any valid US stock ticker (e.g. AAPL, MSFT, TSLA)").upper().strip()

    st.markdown("---")
    st.markdown("**MODEL ASSUMPTIONS**")

    st.markdown("<div class='info-box'>📘 <b>Revenue Growth Rate</b> — Expected annual FCF growth over the projection period. Use analyst estimates or historical averages.</div>", unsafe_allow_html=True)
    growth_rate = st.slider("FCF Growth Rate (%)", min_value=-20.0, max_value=50.0, value=10.0, step=0.5) / 100

    st.markdown("<div class='info-box'>📘 <b>Discount Rate (WACC)</b> — Weighted average cost of capital. This is the required return investors demand. Higher = riskier.</div>", unsafe_allow_html=True)
    wacc = st.slider("Discount Rate / WACC (%)", min_value=4.0, max_value=25.0, value=9.0, step=0.25) / 100

    st.markdown("<div class='info-box'>📘 <b>Terminal Growth Rate</b> — Long-run perpetuity growth rate after the projection period. Typically close to GDP (~2–3%).</div>", unsafe_allow_html=True)
    terminal_growth = st.slider("Terminal Growth Rate (%)", min_value=0.5, max_value=5.0, value=2.5, step=0.25) / 100

    projection_years = st.selectbox("Projection Period (Years)", [3, 5, 7, 10], index=1)

    st.markdown("---")
    st.markdown("**MANUAL OVERRIDE**")
    st.caption("Leave blank to use live data from Yahoo Finance.")
    manual_fcf = st.number_input("Base FCF ($ Millions) — optional", min_value=0.0, value=0.0, step=100.0)
    manual_price = st.number_input("Current Price ($) — optional", min_value=0.0, value=0.0, step=1.0)

    run_btn = st.button("▶  Run Valuation", use_container_width=True)

# ─────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────

st.markdown("# Equity Valuation Dashboard")
st.markdown("<div style='color:#8b949e;font-size:0.9rem;margin-bottom:1.5rem;'>Discounted Cash Flow (DCF) Model — Intrinsic Value Estimator</div>", unsafe_allow_html=True)

# Guard
if not run_btn and "last_ticker" not in st.session_state:
    st.markdown("""
    <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;padding:2.5rem;text-align:center;margin-top:3rem;'>
        <div style='font-family:IBM Plex Mono;font-size:2rem;margin-bottom:1rem;'>📈</div>
        <div style='font-size:1.1rem;color:#e6edf3;font-weight:600;'>Enter a ticker and configure assumptions</div>
        <div style='font-size:0.85rem;color:#8b949e;margin-top:0.5rem;'>Use the sidebar to set your stock and DCF parameters, then click <b>Run Valuation</b>.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# FETCH DATA
# ─────────────────────────────────────────────

if run_btn:
    st.session_state["last_ticker"] = ticker_input
    st.session_state["params"] = {
        "growth_rate": growth_rate,
        "wacc": wacc,
        "terminal_growth": terminal_growth,
        "projection_years": projection_years,
        "manual_fcf": manual_fcf,
        "manual_price": manual_price,
    }

ticker = st.session_state.get("last_ticker", ticker_input)
params = st.session_state.get("params", {
    "growth_rate": growth_rate,
    "wacc": wacc,
    "terminal_growth": terminal_growth,
    "projection_years": projection_years,
    "manual_fcf": manual_fcf,
    "manual_price": manual_price,
})

with st.spinner(f"Fetching data for **{ticker}**..."):
    info = fetch_stock_data(ticker)

if info is None or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
    st.error(f"❌ Could not retrieve data for **{ticker}**. Check the ticker and try again.")
    st.stop()

fcf_live, shares, net_debt, price_live, company_name = get_key_inputs(info)

# Override with manual inputs if provided
base_fcf = (params["manual_fcf"] * 1e6) if params["manual_fcf"] > 0 else fcf_live
current_price = params["manual_price"] if params["manual_price"] > 0 else price_live

if base_fcf is None or base_fcf <= 0:
    st.warning(f"⚠️ No positive Free Cash Flow found for **{ticker}** in Yahoo Finance. Please enter a manual FCF in the sidebar.")
    st.stop()

if current_price is None:
    st.warning("⚠️ Could not retrieve current market price. Please enter it manually in the sidebar.")
    st.stop()

# ─────────────────────────────────────────────
# RUN DCF
# ─────────────────────────────────────────────

dcf = run_dcf(
    base_fcf=base_fcf,
    growth_rate=params["growth_rate"],
    wacc=params["wacc"],
    terminal_growth=params["terminal_growth"],
    projection_years=params["projection_years"],
)

# Equity value
equity_value = dcf["total_ev"] - (net_debt or 0)
intrinsic_price = equity_value / shares if shares and shares > 0 else None

# Margin of safety
if intrinsic_price:
    pct_diff = (intrinsic_price - current_price) / current_price
    is_undervalued = pct_diff > 0
    signal_class = "undervalued" if is_undervalued else "overvalued"
    signal_word = "UNDERVALUED" if is_undervalued else "OVERVALUED"

# ─────────────────────────────────────────────
# COMPANY HEADER
# ─────────────────────────────────────────────

col_name, col_sector, col_mktcap = st.columns([3, 2, 2])
with col_name:
    st.markdown(f"### {company_name} ({ticker})")
    st.markdown(f"<div style='color:#8b949e;font-size:0.8rem;font-family:IBM Plex Mono;'>{info.get('sector','—')} · {info.get('industry','—')}</div>", unsafe_allow_html=True)
with col_sector:
    st.markdown("<div class='metric-card'><div class='label'>Market Cap</div><div class='value' style='font-size:1.2rem;'>" + fmt_billions(info.get('marketCap')) + "</div></div>", unsafe_allow_html=True)
with col_mktcap:
    st.markdown("<div class='metric-card'><div class='label'>52-Week Range</div><div class='value' style='font-size:1rem;'>" + f"${info.get('fiftyTwoWeekLow','—')} – ${info.get('fiftyTwoWeekHigh','—')}" + "</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KEY METRICS ROW
# ─────────────────────────────────────────────

st.markdown("<div class='section-header'>Valuation Summary</div>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Intrinsic Value</div>
        <div class='value'>${intrinsic_price:,.2f}</div>
        <div class='sub'>Per Share (DCF)</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Market Price</div>
        <div class='value'>${current_price:,.2f}</div>
        <div class='sub'>Current Trading Price</div>
    </div>""", unsafe_allow_html=True)

with c3:
    sign = "+" if pct_diff > 0 else ""
    color_cls = "undervalued" if pct_diff > 0 else "overvalued"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Margin of Safety</div>
        <div class='value {color_cls}'>{sign}{pct_diff*100:.1f}%</div>
        <div class='sub'>Intrinsic vs. Market</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Enterprise Value</div>
        <div class='value'>{fmt_billions(dcf['total_ev'])}</div>
        <div class='sub'>DCF-Derived EV</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# VERDICT BANNER
# ─────────────────────────────────────────────

if intrinsic_price:
    sign = "+" if pct_diff > 0 else ""
    if is_undervalued:
        verdict_msg = f"📉 Stock appears <b>UNDERVALUED</b> by {abs(pct_diff*100):.1f}% — Intrinsic value exceeds market price."
    else:
        verdict_msg = f"📈 Stock appears <b>OVERVALUED</b> by {abs(pct_diff*100):.1f}% — Market price exceeds intrinsic value."

    st.markdown(f"""
    <div class='verdict-banner {signal_class}'>
        <div class='verdict-text {signal_class}'>{verdict_msg}</div>
        <div class='verdict-sub'>Based on DCF with {fmt_pct(params['growth_rate'])} growth · {fmt_pct(params['wacc'])} WACC · {fmt_pct(params['terminal_growth'])} terminal growth</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CHARTS — TWO COLUMNS
# ─────────────────────────────────────────────

st.markdown("<div class='section-header'>Cash Flow Projections</div>", unsafe_allow_html=True)

chart_col1, chart_col2 = st.columns(2)

# Chart 1: Projected vs PV FCFs
with chart_col1:
    years_label = [f"Year {y}" for y in dcf["years"]]
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        name="Projected FCF",
        x=years_label,
        y=[v / 1e9 for v in dcf["projected_fcfs"]],
        marker_color="#58a6ff",
        opacity=0.85,
    ))
    fig1.add_trace(go.Bar(
        name="PV of FCF",
        x=years_label,
        y=[v / 1e9 for v in dcf["pv_fcfs"]],
        marker_color="#3fb950",
        opacity=0.85,
    ))
    fig1.update_layout(
        title="Projected FCF vs. Present Value",
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161b22",
        font=dict(family="IBM Plex Mono", color="#8b949e", size=11),
        title_font=dict(color="#e6edf3", size=13),
        yaxis_title="$ Billions",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=50, b=30, l=50, r=20),
        xaxis=dict(gridcolor="#21262d"),
        yaxis=dict(gridcolor="#21262d"),
    )
    st.plotly_chart(fig1, use_container_width=True)

# Chart 2: Value breakdown (waterfall / pie)
with chart_col2:
    labels = [f"Year {y} PV" for y in dcf["years"]] + ["Terminal Value PV"]
    values = dcf["pv_fcfs"] + [dcf["pv_terminal"]]

    fig2 = go.Figure(go.Pie(
        labels=labels,
        values=[v / 1e9 for v in values],
        hole=0.55,
        marker=dict(
            colors=["#58a6ff", "#388bfd", "#1f6feb", "#0d4f9e", "#043a7a", "#3fb950"],
            line=dict(color="#0d1117", width=2),
        ),
        textfont=dict(family="IBM Plex Mono", size=11),
    ))
    fig2.update_layout(
        title="Enterprise Value Composition",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color="#8b949e", size=11),
        title_font=dict(color="#e6edf3", size=13),
        legend=dict(font=dict(size=10)),
        margin=dict(t=50, b=10, l=10, r=10),
        annotations=[dict(
            text=fmt_billions(dcf["total_ev"]),
            x=0.5, y=0.5, font_size=14,
            showarrow=False,
            font=dict(color="#e6edf3", family="IBM Plex Mono", size=16),
        )],
    )
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# DCF TABLE
# ─────────────────────────────────────────────

st.markdown("<div class='section-header'>Detailed DCF Schedule</div>", unsafe_allow_html=True)

df_dcf = pd.DataFrame({
    "Year": [f"Year {y}" for y in dcf["years"]],
    "Projected FCF ($M)": [f"${v/1e6:,.1f}" for v in dcf["projected_fcfs"]],
    "Discount Factor": [f"{v:.4f}" for v in dcf["discount_factors"]],
    "PV of FCF ($M)": [f"${v/1e6:,.1f}" for v in dcf["pv_fcfs"]],
})

# Summary rows
summary_rows = pd.DataFrame([
    {"Year": "Sum of PV FCFs", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${dcf['sum_pv_fcf']/1e6:,.1f}"},
    {"Year": "Terminal Value (undiscounted)", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${dcf['terminal_value']/1e6:,.1f}"},
    {"Year": "PV of Terminal Value", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${dcf['pv_terminal']/1e6:,.1f}"},
    {"Year": "Enterprise Value (EV)", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${dcf['total_ev']/1e6:,.1f}"},
    {"Year": "Less: Net Debt", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${(net_debt or 0)/1e6:,.1f}"},
    {"Year": "Equity Value", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${equity_value/1e6:,.1f}"},
    {"Year": "Shares Outstanding (M)", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"{(shares or 0)/1e6:,.1f}"},
    {"Year": "▶ Intrinsic Value / Share", "Projected FCF ($M)": "—", "Discount Factor": "—",
     "PV of FCF ($M)": f"${intrinsic_price:,.2f}"},
])

full_table = pd.concat([df_dcf, summary_rows], ignore_index=True)
st.dataframe(full_table, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# SENSITIVITY TABLE
# ─────────────────────────────────────────────

st.markdown("<div class='section-header'>Sensitivity Analysis — Intrinsic Value per Share</div>", unsafe_allow_html=True)
st.markdown("<div style='color:#8b949e;font-size:0.82rem;margin-bottom:0.8rem;'>Growth Rate (rows) vs. WACC (columns). Current assumptions highlighted.</div>", unsafe_allow_html=True)

growth_range = [params["growth_rate"] + delta for delta in [-0.04, -0.02, 0.0, 0.02, 0.04]]
wacc_range   = [params["wacc"] + delta for delta in [-0.02, -0.01, 0.0, 0.01, 0.02]]

sens_data = {}
for w in wacc_range:
    col_vals = []
    for g in growth_range:
        if w <= params["terminal_growth"]:
            col_vals.append("N/A")
            continue
        d = run_dcf(base_fcf, g, w, params["terminal_growth"], params["projection_years"])
        eq = d["total_ev"] - (net_debt or 0)
        iv = eq / shares if shares else 0
        col_vals.append(f"${iv:,.2f}")
    sens_data[f"WACC {w*100:.1f}%"] = col_vals

sens_df = pd.DataFrame(sens_data, index=[f"Growth {g*100:.1f}%" for g in growth_range])
st.dataframe(sens_df, use_container_width=True)

# ─────────────────────────────────────────────
# ASSUMPTIONS RECAP + DISCLAIMERS
# ─────────────────────────────────────────────

st.markdown("<div class='section-header'>Model Inputs & Assumptions</div>", unsafe_allow_html=True)

a1, a2, a3 = st.columns(3)
with a1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Base Free Cash Flow</div>
        <div class='value' style='font-size:1.2rem;'>{fmt_billions(base_fcf)}</div>
        <div class='sub'>LTM FCF from Yahoo Finance</div>
    </div>""", unsafe_allow_html=True)
with a2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Net Debt</div>
        <div class='value' style='font-size:1.2rem;'>{fmt_billions(net_debt)}</div>
        <div class='sub'>Total Debt minus Cash</div>
    </div>""", unsafe_allow_html=True)
with a3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Shares Outstanding</div>
        <div class='value' style='font-size:1.2rem;'>{fmt_billions(shares).replace('$','')}</div>
        <div class='sub'>Diluted Shares</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style='background:#161b22;border:1px solid #30363d;border-radius:8px;padding:1.2rem 1.4rem;color:#6e7681;font-size:0.78rem;'>
⚠️ <b>Disclaimer:</b> This application is built for educational purposes only. The DCF model uses simplified assumptions and should not be used as the sole basis for any investment decision. 
Free cash flow and share data sourced from Yahoo Finance via <code>yfinance</code>. Intrinsic value estimates are highly sensitive to input assumptions — see the sensitivity table above.
Always consult a licensed financial advisor before making investment decisions.
</div>
""", unsafe_allow_html=True)
