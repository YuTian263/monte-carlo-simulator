import numpy as np 


def simulate_gbm(S0, mu, sigma,T,dt, n_sim): 
    """
    Geometric Brownian Motion(GBM) Simulation 
    S0: initial price, mu: annual drift, sigma: annual volatility
    T: horizon in years, dt: time step size, n_sims: number of paths
    """

    n_steps = int(T/dt) 
    prices = np.zeros((n_sim, n_steps +1))
    prices[:,0] = S0 
    for t in range(1,n_steps + 1 ):
        Z = np.random.standard_normal(n_sim)
        prices[:,t]= prices[:,t-1] * np.exp((mu - 0.5  * sigma**2 ) * dt + sigma *np.sqrt(dt) * Z )
    return prices

def main():
    np.random.seed(42)
    S0, mu, sigma, T, dt = 100, 0.08, 0.2, 1.0, 1/252
    n_sim = 1000
    prices = simulate_gbm(S0, mu, sigma, T, dt, n_sim)
    final_prices = prices[:, -1]
    print(final_prices)
    print(f"Mean of final prices: {np.mean(final_prices)}")
    print(f"Standard deviation of final prices: {np.std(final_prices)}")
    print(f"Median of final prices: {np.median(final_prices)}")


if __name__ == "__main__":
    main()
        
       

