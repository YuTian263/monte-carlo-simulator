from simulator import simulate_gbm
import numpy as np
import matplotlib.pyplot as plt


def analyze(final_prices, S0):
    p5 = np.percentile(final_prices, 5)
    p50 = np.percentile(final_prices, 50)
    p95 = np.percentile(final_prices, 95)

    print(f"5th percentile:  ${p5:.2f}")
    print(f"Median (50th):   ${p50:.2f}")
    print(f"95th percentile: ${p95:.2f}")

    prob_above_120 = (final_prices > 120).mean()
    print(f"P(price > 120): {prob_above_120:.2%}")

    VaR_95 = S0 - p5
    print(f"VaR (95%): ${VaR_95:.2f}")

    return p5, p50, p95


def plot_histogram(final_prices, p5, p50, p95):
    plt.hist(final_prices, bins=50, edgecolor="white", alpha=0.8)
    plt.axvline(p5, color="red", linestyle="--", label=f"5th percentile (${p5:.2f})")
    plt.axvline(p50, color="black", linestyle="-", label=f"Median (${p50:.2f})")
    plt.axvline(p95, color="green", linestyle="--", label=f"95th percentile (${p95:.2f})")
    plt.title("Distribution of Simulated Final Prices")
    plt.xlabel("Final Price ($)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.savefig("final_price_distribution.png", dpi=150)
    plt.show()


def main():
    np.random.seed(42)
    S0, mu, sigma, T, dt = 100, 0.08, 0.2, 1.0, 1/252
    n_sim = 1000

    prices = simulate_gbm(S0, mu, sigma, T, dt, n_sim)
    final_prices = prices[:, -1]

    p5, p50, p95 = analyze(final_prices, S0)
    plot_histogram(final_prices, p5, p50, p95)


if __name__ == "__main__":
    main()