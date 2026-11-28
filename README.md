# Anti-AI Bubble Portfolio – Streamlit app

Interactive version of our Financial Modeling (2270) group project. The app backtests an equal-weighted portfolio of 7 US companies outside the AI theme (PG, KO, WMT, JNJ, MRK, AWK, MCD), rebalanced back to equal weights, and compares it with the S&P 500 (SPY) and the S&P 500 Equal Weight (RSP).

The user can change:
- the stocks in the portfolio,
- the sample period (between 2010 and 2025),
- the transaction cost per trade,
- the rebalancing frequency (monthly, quarterly or annual).

The default settings (all 7 stocks, 2010-2025, 5 bps, monthly rebalancing) reproduce the results of our notebook.

The calculations are the same as in our notebook: monthly simple returns from Yahoo Finance prices adjusted for dividends and splits, the 13-week T-bill (^IRX) as the risk-free rate, and the same formulas for return, volatility, Sharpe ratio, alpha, beta, information ratio and drawdown.

**Live app:** [add the Streamlit URL here]

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: the app
- `requirements.txt`: Python packages needed
