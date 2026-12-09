import math
import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    _HAS_JAX_NUMPYRO = True
except ImportError:  # pragma: no cover - allows cached-sample verification without JAX/NumPyro
    jax = None
    jnp = np
    numpyro = None
    dist = None
    MCMC = None
    NUTS = None
    _HAS_JAX_NUMPYRO = False

# ==============================================================================
# ADVERSARIAL QUEUE HARNESS: EMPIRICAL VERIFIER
# Architecture: M/G/c Queue (Markov Arrivals, General/Heavy-Tailed Service)
# Purpose: Empirically falsify heuristic capacity bounds against 
#          non-memoryless (Weibull) traffic flows.
# ==============================================================================

def general_queue_model(arrival_counts, service_times, num_connections):
    lambda_ = numpyro.sample("lambda_", dist.Gamma(concentration=2.0, rate=0.1))
    
    with numpyro.plate("N_arrivals", len(arrival_counts)):
        numpyro.sample("obs_arrivals", dist.Poisson(lambda_), obs=arrival_counts)

    k = numpyro.sample("weibull_k", dist.HalfNormal(2.0))
    scale = numpyro.sample("weibull_scale", dist.HalfNormal(5.0))
    
    with numpyro.plate("N_service", len(service_times)):
        numpyro.sample("obs_service_times", dist.Weibull(scale=scale, concentration=k), obs=service_times)

    mean_service_time = scale * jax.scipy.special.gamma(1.0 + (1.0 / k))
    mu = numpyro.deterministic("mu", 1.0 / mean_service_time)
    rho = numpyro.deterministic("rho", lambda_ / (num_connections * mu))

def sample_posterior_rho(
    arrival_counts,
    service_times,
    num_connections,
    num_warmup=1000,
    num_samples=2000,
    num_chains=2,
    rng_seed=0,
):
    """Run NUTS MCMC once on static traffic observations and return posterior rho samples."""
    if not _HAS_JAX_NUMPYRO:
        raise RuntimeError(
            "jax and numpyro are required for NUTS MCMC sampling; pass cached_rho_samples to run_empirical_verification."
        )
    print("\n[VERIFIER] Ingesting non-memoryless traffic data...")
    kernel = NUTS(general_queue_model)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True,
    )
    mcmc.run(jax.random.PRNGKey(rng_seed), arrival_counts, service_times, num_connections)
    samples = mcmc.get_samples()
    return samples["rho"]


def run_empirical_verification(
    arrival_counts,
    service_times,
    num_connections,
    proposed_bound_func,
    cached_rho_samples=None,
):
    if cached_rho_samples is not None:
        rho_samples = jnp.asarray(cached_rho_samples)
    else:
        rho_samples = sample_posterior_rho(arrival_counts, service_times, num_connections)

    p_saturation = float(jnp.mean(rho_samples >= 1.0))

    print(f"[VERIFIER] Empirical Probability of Saturation: {p_saturation * 100:.2f}%")
    print(f"[VERIFIER] 95% HDI for Traffic Intensity (rho): {jnp.percentile(rho_samples, jnp.array([2.5, 97.5]))}")

    is_stable_according_to_bound = bool(proposed_bound_func(rho_samples))

    if is_stable_according_to_bound and p_saturation > 0.05:
        print("\n[!] REJECTION: Proposed bound violated thermodynamic reality.")
        print("[!] Feedback to Generator: False Positive on Stability. Mutate bound.")
        return False
    elif not is_stable_according_to_bound and p_saturation < 0.01:
        print("\n[!] REJECTION: Proposed bound is overly restrictive (False Negative).")
        print("[!] Feedback to Generator: Mutate bound for higher capacity.")
        return False
    else:
        print("\n[+] VALIDATED: Proposed bound aligns with heavy-tailed reality.")
        return True

def llm_candidate_bound(rho_samples):
    p90_rho = jnp.percentile(rho_samples, 90.0)
    return p90_rho < 1.0

if __name__ == "__main__":
    true_lambda = 45.0
    k_true = 0.8
    scale_true = 0.05
    c = 3
    
    key = jax.random.PRNGKey(42)
    key_arr, key_srv = jax.random.split(key)
    
    simulated_arrivals = jax.random.poisson(key_arr, true_lambda, shape=(200,))
    U = jax.random.uniform(key_srv, shape=(2000,))
    simulated_service_times = scale_true * jnp.power(-jnp.log(U), 1.0 / k_true)
    
    print("=== BAYESIAN QUEUE: BOUND EVALUATION ===")
    print("Simulating Heavy-Tailed (Bursty) Traffic Dynamics...")
    
    success = run_empirical_verification(simulated_arrivals, simulated_service_times, c, llm_candidate_bound)
