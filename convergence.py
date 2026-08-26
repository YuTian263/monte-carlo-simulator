from simulator import simulate_gbm
import numpy as np
import matplotlib.pyplot as plt


def run_convergence(S0, mu, sigma, T, dt, n_sim_values):
    running_means = []

    for n in n_sim_values:
        prices = simulate_gbm(S0, mu, sigma, T, dt, n)
        running_means.append(prices[:, -1].mean())

    return running_means


def plot_convergence(n_sim_values, running_means, theoretical_mean):
    plt.plot(n_sim_values, running_means, marker="o", label="simulated mean")
    plt.axhline(theoretical_mean, color="gray", linestyle="--", label="theoretical mean")
    plt.xscale("log")
    plt.xlabel("Number of simulations (n_sim)")
    plt.ylabel("Mean final price ($)")
    plt.title("Convergence of the Monte Carlo Estimate")
    plt.legend()
    plt.savefig("convergence_plot.png", dpi=150)
    plt.show()


def main():
    np.random.seed(42)
    S0, mu, sigma, T, dt = 100, 0.08, 0.2, 1.0, 1/252
    n_sim_values = [10, 100, 1_000, 10_000, 100_000]

    running_means = run_convergence(S0, mu, sigma, T, dt, n_sim_values)
    theoretical_mean = S0 * np.exp(mu * T)

    plot_convergence(n_sim_values, running_means, theoretical_mean)


if __name__ == "__main__":
    main()