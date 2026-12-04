"""Anti-AI Bubble Portfolio: Streamlit app.
Same data, rules and formulas as the group notebook."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import yfinance as yf

ALL_TICKERS = ['PG', 'KO', 'WMT', 'JNJ', 'MRK', 'AWK', 'MCD']
SPY, RSP = 'SPY', 'RSP'

st.set_page_config(page_title="Anti-AI Bubble Portfolio", layout="wide")
st.title("Anti-AI Bubble Portfolio")
st.write("Equal-weighted portfolio of US companies outside the AI theme, rebalanced back to equal weights, "
         "compared with the S&P 500 (SPY) and the S&P 500 Equal Weight (RSP). "
         "Data: Yahoo Finance, monthly, prices adjusted for dividends and splits.")


# DATA (downloaded once and cached)
@st.cache_data(ttl=24 * 3600)
def load_data():
    start, end = "2009-12-01", "2026-01-01"          # first return = January 2010; end is exclusive -> December 2025
    prices = yf.download(ALL_TICKERS + [SPY, RSP], start=start, end=end,
                         interval='1mo', auto_adjust=True, progress=False)['Close']
    prices = prices.tz_localize(None)
    irx = yf.download('^IRX', start=start, end=end,
                      interval='1mo', auto_adjust=False, progress=False)['Close']['^IRX']
    irx = irx.tz_localize(None)
    return prices, irx


# ASSUMPTIONS CHOSEN BY THE USER
st.sidebar.header("Assumptions")
tickers = st.sidebar.multiselect("Stocks in the portfolio", ALL_TICKERS, default=ALL_TICKERS)
years = st.sidebar.slider("Sample period", 2010, 2025, (2010, 2025))
tc_bps = st.sidebar.slider("Transaction cost (basis points per trade)", 0, 100, 5)
tc = tc_bps / 10000
frequency = st.sidebar.radio("Rebalancing frequency", ["Monthly", "Quarterly", "Annual"], index=0)
rebalance_months = {"Monthly": list(range(1, 13)),
                    "Quarterly": [3, 6, 9, 12],
                    "Annual": [12]}[frequency]

if len(tickers) < 2:
    st.warning("Choose at least 2 stocks.")
    st.stop()

try:
    prices, irx = load_data()
except Exception as e:
    st.error(f"Could not download data from Yahoo Finance: {e}")
    st.stop()

# keep the chosen period (one extra month before the start, to compute the first return)
first = pd.Timestamp(f"{years[0]}-01-01") - pd.DateOffset(months=1)
last = pd.Timestamp(f"{years[1]}-12-01")
prices = prices.loc[first:last]
irx = irx.loc[first:last]

# RETURNS AND RISK-FREE RATE (as in the notebook)
returns = prices[tickers].pct_change().dropna()
benchmark_returns = prices[[SPY, RSP]].pct_change().dropna()
rf = (irx.shift(1) / 100 / 12).reindex(returns.index)

# BACKTEST: 1/n weights, rebalanced at the chosen frequency, cost = tc x turnover
# Between rebalancing dates the weights drift with prices. With monthly rebalancing
# this gives exactly the same results as np.dot(weights_target, returns.T) in the notebook.
n_assets = len(tickers)
weights_target = np.ones(n_assets) * (1 / n_assets)
w = weights_target.copy()
gross_list, turnover_list = [], []
for i in range(len(returns)):
    r = returns.iloc[i].values                    # stock returns this month
    ptf_ret = np.dot(w, r)                        # portfolio return = weights x returns
    w = w * (1 + r) / (1 + ptf_ret)               # weights drift with the market
    traded = 1.0 if i == 0 else 0.0               # initial purchase
    if returns.index[i].month in rebalance_months:
        traded += np.abs(weights_target - w).sum()   # trade back to 1/n
        w = weights_target.copy()
    gross_list.append(ptf_ret)
    turnover_list.append(traded)
p_gross = pd.Series(gross_list, index=returns.index)
turnover = pd.Series(turnover_list, index=returns.index)
p = (p_gross - tc * turnover).rename('Portfolio')       # returns net of costs
s_spy = benchmark_returns[SPY]
s_rsp = benchmark_returns[RSP]


# PERFORMANCE MEASURES (same formulas as the notebook)
def standalone(r, rf):
    ex_r = r - rf
    cum_r = np.concatenate([[1.0], (1 + r).cumprod().values])    # starts at 1, like cum
    max_dd = (cum_r / np.maximum.accumulate(cum_r) - 1).min()    # largest fall from a previous peak
    return [100 * 12 * r.mean(), 100 * np.sqrt(12) * r.std(),
            (12 * ex_r.mean()) / (np.sqrt(12) * ex_r.std()),
            100 * max_dd, 100 * r.min()]


def relative(r, b, rf):
    ex_r, ex_b = r - rf, b - rf
    beta = ex_r.cov(ex_b) / ex_b.var()
    alpha = ex_r.mean() - beta * ex_b.mean()
    resid = ex_r - alpha - beta * ex_b                   # epsilon
    active = r - b                                       # active return
    ir = (12 * active.mean()) / (np.sqrt(12) * active.std())
    appraisal = (12 * alpha) / (np.sqrt(12) * resid.std())   # alpha / sigma(epsilon)
    return [beta, 1200 * alpha, ir, appraisal, 100 * np.sqrt(12) * active.std()]


table_1 = pd.DataFrame({'Portfolio': standalone(p, rf), 'SPY': standalone(s_spy, rf),
                        'RSP': standalone(s_rsp, rf)},
                       index=['Annualized return (%)', 'Volatility (%)', 'Sharpe ratio',
                              'Max drawdown (%)', 'Worst month (%)'])
table_2 = pd.DataFrame({'vs SPY': relative(p, s_spy, rf), 'vs RSP': relative(p, s_rsp, rf)},
                       index=['Beta', 'Alpha (% p.a.)', 'Information ratio',
                              'Appraisal ratio (alpha / sigma(e))', 'Tracking error (% p.a.)'])

# CUMULATIVE PERFORMANCE (all start at 1)
perf = pd.concat([p, s_spy, s_rsp], axis=1)
cum = (1 + perf).cumprod()
cum.loc[perf.index[0] - pd.DateOffset(months=1)] = 1
cum = cum.sort_index()

# OUTPUT
st.subheader(f"Cumulative performance, {years[0]}-{years[1]} (start = 1)")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
ax1.plot(cum['Portfolio'], label='Portfolio (net of costs)', color='purple')
ax1.plot(cum[SPY], label='S&P 500 (SPY)', color='grey')
ax1.set_title('Portfolio vs S&P 500'); ax1.set_ylabel('Value of 1 dollar invested'); ax1.legend()
ax2.plot(cum['Portfolio'], label='Portfolio (net of costs)', color='purple')
ax2.plot(cum[RSP], label='S&P 500 Equal Weight (RSP)', color='orange')
ax2.set_title('Portfolio vs S&P 500 Equal Weight'); ax2.legend()
plt.tight_layout()
st.pyplot(fig)

c1, c2, c3 = st.columns(3)
c1.metric("Portfolio: final value of 1 dollar", f"{cum['Portfolio'].iloc[-1]:.2f}")
c2.metric("SPY: final value of 1 dollar", f"{cum[SPY].iloc[-1]:.2f}")
c3.metric("RSP: final value of 1 dollar", f"{cum[RSP].iloc[-1]:.2f}")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Measures of each series")
    st.dataframe(table_1.round(2))
with col_b:
    st.subheader("Portfolio relative to each benchmark")
    st.dataframe(table_2.round(2))

st.subheader("Returns year by year (%)")
yearly = (1 + perf).groupby(perf.index.year).prod() - 1
st.dataframe((100 * yearly).round(1))

st.subheader("Drawdowns (% below previous peak)")
dd = cum / cum.cummax() - 1                         # high-water mark
fig2, ax = plt.subplots(figsize=(14, 4))
ax.plot(100 * dd['Portfolio'], label='Portfolio', color='purple')
ax.plot(100 * dd[SPY], label='S&P 500 (SPY)', color='grey')
ax.plot(100 * dd[RSP], label='S&P 500 Equal Weight (RSP)', color='orange')
ax.set_ylabel('% below previous peak'); ax.legend()
plt.tight_layout()
st.pyplot(fig2)

st.caption(f"Rebalancing: {frequency.lower()} | Average annual turnover: {100 * turnover.iloc[1:].sum() / (len(returns) / 12):.1f}% | "
           "Annualized return = 12 x mean monthly return; volatility = sqrt(12) x monthly std; "
           "beta not annualized; risk-free rate = 13-week T-bill. Past performance does not "
           "guarantee future results.")
