import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pandas_datareader import data as pdr

def get_rf_daily(start, end=None):
    fred_code = "DGS10"
    rf = pdr.DataReader(fred_code, "fred", start, end)
    rf = rf.rename(columns={fred_code: "DGS10"})
    rf["rf_daily"] = (rf["DGS10"] / 100.0) / 252
    return rf["rf_daily"]

def simulate_portfolios(returns, excess_returns, assets, num=3000):
    results = []
    for _ in range(num):
        weights = np.random.random(len(assets))
        weights /= np.sum(weights)
        port_return = np.sum(excess_returns.mean() * weights) * 252
        port_vol = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
        port_sharpe = port_return / port_vol
        results.append([port_vol, port_return, port_sharpe])
    return np.array(results)

def run_optimization(assets, start_date, end_date):
    prices = yf.download(assets, start=start_date, end=end_date, auto_adjust=True, progress=False)

    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices["Close"]

    returns = prices.pct_change().dropna()

    rf_daily_series = get_rf_daily(start_date, end_date)

    excess_returns = returns.join(rf_daily_series, how="inner")
    excess_returns = excess_returns.sub(excess_returns["rf_daily"], axis=0)
    excess_returns = excess_returns.drop(columns=["rf_daily"])

    def sharpe_ratio(weights):
        weights = np.array(weights)
        port_excess_mean = np.sum(excess_returns.mean() * weights) * 252
        port_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
        return port_excess_mean / port_volatility

    def neg_sharpe(weights):
        return -sharpe_ratio(weights)

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = tuple((0, 1) for _ in range(len(assets)))
    initial_weights = [1 / len(assets)] * len(assets)

    result = minimize(neg_sharpe, initial_weights, bounds=bounds, constraints=constraints)
    best_weights = result.x
    best_sharpe = sharpe_ratio(best_weights)

    return best_weights, best_sharpe, returns, excess_returns
