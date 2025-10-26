import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pandas_datareader import data as pdr

# Load real daily risk free rate (10Y US Treasury)
def get_rf_daily(start, end=None):
    fred_code = "DGS10"
    rf = pdr.DataReader(fred_code, "fred", start, end)
    rf = rf.rename(columns={fred_code: "DGS10"})
    rf["rf_daily"] = (rf["DGS10"] / 100.0) / 252
    return rf["rf_daily"]

# Assets to optimize
assets = ["AAPL", "MSFT", "GOOGL"]

# Load price data
prices = yf.download(assets, start="2020-01-01", end=None, auto_adjust=True, progress=False)
if isinstance(prices.columns, pd.MultiIndex):
    prices = prices["Close"]

returns = prices.pct_change().dropna()

# Align risk free data to returns
rf_daily_series = get_rf_daily("2020-01-01")
excess_returns = returns.join(rf_daily_series, how="inner")
excess_returns = excess_returns.sub(excess_returns["rf_daily"], axis=0)
excess_returns = excess_returns.drop(columns=["rf_daily"])


# Sharpe Ratio function
def sharpe_ratio(weights):
    weights = np.array(weights)
    port_excess_mean = np.sum(excess_returns.mean() * weights) * 252
    port_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
    return port_excess_mean / port_volatility

def neg_sharpe(weights):
    return -sharpe_ratio(weights)

# Constraints: weights sum to 1
constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

# Bounds: no shorting
bounds = tuple((0, 1) for _ in range(len(assets)))

# Initial guess
initial_weights = [1/len(assets)] * len(assets)

# Optimize
result = minimize(neg_sharpe, initial_weights, bounds=bounds, constraints=constraints)
best_weights = result.x
best_sharpe = sharpe_ratio(best_weights)

print("\nBest weights:")
for a, w in zip(assets, best_weights):
    print(f"{a}: {w:.2%}")

print("\nBest Sharpe Ratio:", round(best_sharpe, 4))


# Efficient Frontier simulation
def simulate_portfolios(num_portfolios=5000):
    results = []
    for _ in range(num_portfolios):
        weights = np.random.random(len(assets))
        weights /= np.sum(weights)
        port_return = np.sum(excess_returns.mean() * weights) * 252
        port_vol = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
        port_sharpe = port_return / port_vol
        results.append([port_vol, port_return, port_sharpe])
    return np.array(results)

results = simulate_portfolios()

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(results[:, 0], results[:, 1], c=results[:, 2])
plt.colorbar(label="Sharpe Ratio")
plt.xlabel("Volatility (Risk)")
plt.ylabel("Return")
plt.title("Efficient Frontier")

# Highlight best portfolio
best_vol = np.sqrt(np.dot(best_weights.T, np.dot(returns.cov() * 252, best_weights)))
best_return = np.sum(excess_returns.mean() * best_weights) * 252
plt.scatter(best_vol, best_return, color="red", s=120, label="Best Sharpe")
plt.legend()

plt.show()
