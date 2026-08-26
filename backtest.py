import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from simulator import simulate_gbm


def fetch_data(ticker, start, end):
    return yf.download(ticker, start=start, end=end)


def split_train_test(df, cutoff):
    train = df.loc[:cutoff]
    test = df.loc[cutoff:]
    return train, test


def compute_mu_sigma(train):
    log_returns = np.log(train["Close"] / train["Close"].shift(1)).dropna()
    mu = log_returns.mean() * 252
    sigma = log_returns.std() * np.sqrt(252)
    return float(mu), float(sigma)


def run_backtest(S0, mu, sigma, T, dt, n_sim):
    prices = simulate_gbm(S0, mu, sigma, T, dt, n_sim)
    return prices


def compare_to_actual(final_prices, real_final_price):
    p5, p50, p95 = np.percentile(final_prices, [5, 50, 95])
    inside_range = p5 <= real_final_price <= p95

    print(f"Real final price:            ${real_final_price:.2f}")
    print(f"Simulated range (5th-95th):  ${p5:.2f} - ${p95:.2f}")
    print(f"Simulated median:            ${p50:.2f}")
    print(f"Inside model's 90% range?    {inside_range}")

    return p5, p50, p95, inside_range


def plot_backtest(prices, test, ticker, cutoff):
    for i in range(200):
        plt.plot(prices[i], linewidth=0.5, alpha=0.4, color="steelblue")

    real_prices = test["Close"].values[:prices.shape[1]]
    plt.plot(real_prices, color="black", linewidth=2, label="Actual price")

    plt.title(f"{ticker}: Simulated Fan vs. Actual Price — starting {cutoff}")
    plt.xlabel("Trading day")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.savefig("backtest_fan.png", dpi=150)
    plt.show()


def main():
    np.random.seed(42)

    ticker = "AAPL"
    start, end = "2023-01-01", "2025-01-01"
    cutoff = "2024-01-01"
    T, dt, n_sim = 1.0, 1/252, 1000

    df = fetch_data(ticker, start, end)
    train, test = split_train_test(df, cutoff)

    mu, sigma = compute_mu_sigma(train)
    S0 = float(train["Close"].iloc[-1])

    prices = run_backtest(S0, mu, sigma, T, dt, n_sim)
    final_prices = prices[:, -1]

    real_final_price = float(test["Close"].iloc[-1])
    compare_to_actual(final_prices, real_final_price)

    plot_backtest(prices, test, ticker, cutoff)


if __name__ == "__main__":
    main()