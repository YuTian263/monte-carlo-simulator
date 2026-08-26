from simulator import simulate_gbm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_sensitivity(base_params, vary_param, values):
    results = []
    final_prices_by_value = {}

    for v in values:
        params = base_params.copy()
        params[vary_param] = v

        prices = simulate_gbm(**params)
        final_prices = prices[:, -1]
        final_prices_by_value[v] = final_prices

        results.append({
            vary_param: v,
            "mean": final_prices.mean(),
            "median": np.median(final_prices),
            "std": final_prices.std(),
            "VaR_95": params["S0"] - np.percentile(final_prices, 5),
        })

    return pd.DataFrame(results), final_prices_by_value


def plot_overlay(final_prices_by_value, label_prefix, title, filename):
    for value, final_prices in final_prices_by_value.items():
        plt.hist(final_prices, bins=50, alpha=0.5, label=f"{label_prefix} = {value}")

    plt.title(title)
    plt.xlabel("Final Price ($)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.savefig(filename, dpi=150)
    plt.show()


def main():
    np.random.seed(42)
    base_params = dict(S0=100, mu=0.08, sigma=0.2, T=1.0, dt=1/252, n_sim=1000)

    sigma_df, sigma_dist = run_sensitivity(base_params, "sigma", [0.10, 0.20, 0.40])
    print("Sensitivity to sigma (volatility):")
    print(sigma_df.round(2))

    mu_df, mu_dist = run_sensitivity(base_params, "mu", [0.02, 0.08, 0.14])
    print("\nSensitivity to mu (drift):")
    print(mu_df.round(2))

    plot_overlay(sigma_dist, "σ", "Final Price Distribution Across Volatility Levels", "sigma_sensitivity.png")
    plot_overlay(mu_dist, "μ", "Final Price Distribution Across Drift Levels", "mu_sensitivity.png")


if __name__ == "__main__":
    main()