import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Function to generate synthetic stock prices
def generate_stock_prices(start_price=100, days=1000, volatility=0.02, trend=0.001):
    """
    Generate synthetic stock prices.
    - start_price: Initial price of the stock.
    - days: Number of days to simulate.
    - volatility: Controls random fluctuations.
    - trend: Daily percentage increase or decrease in price.
    """
    prices = [start_price]
    for _ in range(1, days):
        daily_return = np.random.normal(loc=trend, scale=volatility)
        next_price = prices[-1] * (1 + daily_return)
        prices.append(next_price)
    return prices

# Parameters for synthetic dataset
days = 1000           # Number of days
start_price = 100     # Initial stock price
volatility = 0.015    # Lower volatility for more predictable trends
trend = 0.0015        # Slightly stronger upward trend

# Generate synthetic stock prices
prices = generate_stock_prices(start_price=start_price, days=days, volatility=volatility, trend=trend)

# Create a pandas DataFrame
dates = pd.date_range(start="2023-01-01", periods=days, freq="D")
data = pd.DataFrame({"Date": dates, "Close": prices})

# Save dataset to a CSV file
data.to_csv("synthetic_stock_prices_high_accuracy.csv", index=False)

# Visualize the synthetic stock prices
plt.figure(figsize=(12, 6))
plt.plot(data['Date'], data['Close'], label='Synthetic Stock Prices')
plt.title("Synthetic Stock Price Dataset")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

# Display the first few rows
print(data.head())
