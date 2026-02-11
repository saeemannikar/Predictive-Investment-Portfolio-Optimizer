# Predictive Investment Portfolio Optimizer
# Full working version with download fixes and 1-year simulation

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ------------------------------
# Step 1: Define stock tickers and period
# ------------------------------
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
start_date = '2023-01-01'
end_date = '2025-12-01'

# ------------------------------
# Fetch historical data with adjusted close
data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

# If data has columns like 'Adj Close', handle both MultiIndex and single index
if isinstance(data.columns, pd.MultiIndex):
    data = data['Close']  # auto_adjust=True makes 'Close' already adjusted
else:
    data = data  # single-level DataFrame, already adjusted if auto_adjust=True

# Drop tickers that failed to download
data = data.dropna(axis=1, how='all')

# Forward fill remaining missing values
data = data.fillna(method='ffill')

# Update tickers based on successful downloads
tickers = data.columns.tolist()
num_assets = len(tickers)


# ------------------------------
# Step 3: Calculate daily returns
# ------------------------------
returns = data.pct_change().dropna()
mean_returns = returns.mean()
cov_matrix = returns.cov()
risk_free_rate = 0.05

# ------------------------------
# Step 4: Define portfolio performance functions
# ------------------------------
def portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate):
    returns_portfolio = np.sum(mean_returns * weights) * 252
    std_portfolio = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
    sharpe_ratio = (returns_portfolio - risk_free_rate) / std_portfolio
    return returns_portfolio, std_portfolio, sharpe_ratio

def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    return -portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)[2]

# ------------------------------
# Step 5: Set constraints and bounds
# ------------------------------
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0, 1) for _ in range(num_assets))
initial_guess = num_assets * [1./num_assets,]

# ------------------------------
# Step 6: Optimize portfolio
# ------------------------------
optimized = minimize(
    negative_sharpe,
    initial_guess,
    args=(mean_returns, cov_matrix, risk_free_rate),
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)

optimal_weights = optimized.x
opt_return, opt_std, opt_sharpe = portfolio_performance(optimal_weights, mean_returns, cov_matrix, risk_free_rate)

# ------------------------------
# Step 7: Display results
# ------------------------------
print("Optimal Portfolio Allocation:")
for ticker, weight in zip(tickers, optimal_weights):
    print(f"{ticker}: {weight:.2%}")
print(f"Expected Annual Return: {opt_return:.2%}")
print(f"Expected Annual Volatility: {opt_std:.2%}")
print(f"Sharpe Ratio: {opt_sharpe:.2f}")

# ------------------------------
# Step 8: Plot optimal allocation
# ------------------------------
plt.figure(figsize=(8,6))
plt.bar(tickers, optimal_weights, color='skyblue')
plt.title("Optimal Portfolio Allocation")
plt.ylabel("Weight")
plt.savefig('optimal_allocation.png', dpi=300)
plt.show()

# ------------------------------
# Step 9: Efficient frontier simulation
# ------------------------------
def random_portfolios(num_portfolios, mean_returns, cov_matrix, risk_free_rate):
    results = np.zeros((3, num_portfolios))
    weights_record = []
    for i in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        weights_record.append(weights)
        ret, std, sharpe = portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
        results[0,i] = ret
        results[1,i] = std
        results[2,i] = sharpe
    return results, weights_record

num_portfolios = 5000
results, weights_record = random_portfolios(num_portfolios, mean_returns, cov_matrix, risk_free_rate)

plt.figure(figsize=(10,6))
plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o')
plt.xlabel('Volatility')
plt.ylabel('Expected Return')
plt.title('Efficient Frontier')
plt.colorbar(label='Sharpe Ratio')
plt.scatter(opt_std, opt_return, c='red', marker='*', s=200)
plt.savefig('efficient_frontier.png', dpi=300)
plt.show()

# ------------------------------
# Step 10: Simulate 1-year portfolio returns
# ------------------------------
def simulate_portfolio(weights, mean_returns, cov_matrix, days=252, simulations=1000):
    results = []
    for _ in range(simulations):
        daily_returns = np.random.multivariate_normal(mean_returns, cov_matrix, days)
        portfolio_values = np.cumprod(1 + np.dot(daily_returns, weights))
        results.append(portfolio_values[-1])
    return results

simulated_returns = simulate_portfolio(optimal_weights, mean_returns, cov_matrix)
simulated_returns = np.array(simulated_returns)

plt.figure(figsize=(10,6))
plt.hist(simulated_returns, bins=50, color='skyblue', edgecolor='black')
plt.axvline(np.mean(simulated_returns), color='red', linestyle='dashed', linewidth=2)
plt.title('Simulated 1-Year Portfolio Returns')
plt.xlabel('Portfolio Value (Relative to Starting)')
plt.ylabel('Frequency')
plt.savefig('simulated_returns.png', dpi=300)
plt.show()

print(f"Mean simulated portfolio return: {np.mean(simulated_returns):.2f}")
print(f"5th percentile (worst case) return: {np.percentile(simulated_returns,5):.2f}")
print(f"95th percentile (best case) return: {np.percentile(simulated_returns,95):.2f}")

# ------------------------------
# Step 11: Save optimal portfolio to CSV
# ------------------------------
portfolio_df = pd.DataFrame({'Ticker': tickers, 'Weight': optimal_weights})
portfolio_df.to_csv('optimal_portfolio.csv', index=False)
