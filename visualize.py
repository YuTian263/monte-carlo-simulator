from simulator import simulate_gbm
import matplotlib.pyplot as plt  


prices = simulate_gbm(S0=100, mu=0.08, sigma=0.2, T=1.0, dt=1/252, n_sim=1000)
plt.plot(prices.T)
plt.title("Monte Carlo Simulation of Stock Price")
plt.xlabel("Trading day")
plt.ylabel("Price ($)")
plt.show()
plt.savefig("simulated_path.png", dpi=150)
