"""
Quantum VaR extension (Part 8): Value at Risk via quantum amplitude estimation.

Pipeline:
  1. Fit a Student-t to recent portfolio losses and discretise it into 2**n bins.
  2. Build the "A operator": load the bin probabilities into n qubits
     (amplitudes = sqrt(probabilities)) and flag bins >= k on one extra qubit,
     so P(flag = 1) = P(loss >= threshold_k).
  3. Estimate that probability with Iterative Amplitude Estimation (IAE).
  4. Bisect over k to find the bin where the tail probability falls to 1 - conf.
  5. Compare the cost/precision trade-off with classical Monte Carlo.

Qiskit is imported inside the functions that need it, so the rest of the
project (and the dashboard, which only reads saved results) runs without it.

Limitations: noiseless simulator; coarse grid (bin width sets VaR precision);
the circuit sees one variable (total portfolio loss), not individual assets;
for 32 bins the exact tail is trivially computable classically, so this
demonstrates scaling rather than a practical advantage.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Discretised loss distribution (classical)
# ---------------------------------------------------------------------------

def discretise_losses(losses, n_qubits=5, coverage=0.999):
    """
    Fit a Student-t to `losses` (positive = loss, as decimals) and slice it
    into 2**n_qubits equal-width bins covering `coverage` of the distribution.

    Returns a dict with: probs, edges, nu, loc, scale, dist.
    `edges[k]` is the lower edge (loss threshold) of bin k.
    """
    nu, loc, scale = stats.t.fit(np.asarray(losses))
    dist = stats.t(nu, loc, scale)
    n_bins = 2 ** n_qubits
    tail = (1 - coverage) / 2
    edges = np.linspace(dist.ppf(tail), dist.ppf(1 - tail), n_bins + 1)
    probs = np.diff(dist.cdf(edges))
    probs = probs / probs.sum()
    return {"probs": probs, "edges": edges, "nu": nu, "loc": loc,
            "scale": scale, "dist": dist}


def exact_tail(probs, k):
    """P(loss >= lower edge of bin k) in the discretised distribution."""
    return float(np.sum(probs[k:]))


def classical_var_bin(probs, conf=0.99):
    """First bin whose tail probability is <= 1 - conf (the discretised VaR bin)."""
    target = 1 - conf
    return next(k for k in range(len(probs)) if exact_tail(probs, k) <= target)


# ---------------------------------------------------------------------------
# 2. Quantum circuit
# ---------------------------------------------------------------------------

def build_A(probs, k):
    """
    State preparation + comparator. Returns (circuit, objective_qubit_index).
    Measuring the objective qubit gives 1 with probability exact_tail(probs, k).
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, IntegerComparator

    n = int(np.log2(len(probs)))
    if 2 ** n != len(probs):
        raise ValueError("Number of bins must be a power of 2.")
    comparator = IntegerComparator(num_state_qubits=n, value=int(k), geq=True)
    qc = QuantumCircuit(comparator.num_qubits)
    qc.append(StatePreparation(np.sqrt(probs)), range(n))
    qc.append(comparator, range(comparator.num_qubits))
    return qc, n


def circuit_tail_probability(probs, k):
    """Exact P(flag = 1) from the statevector, to validate build_A."""
    from qiskit.quantum_info import Statevector
    qc, obj = build_A(probs, k)
    return float(Statevector(qc).probabilities([obj])[1])


def _sampler(shots=None, seed=None):
    """A sampler that works across Qiskit versions."""
    try:
        from qiskit.primitives import StatevectorSampler
        kwargs = {"seed": seed}
        if shots is not None:
            kwargs["default_shots"] = shots
        return StatevectorSampler(**kwargs)
    except ImportError:
        from qiskit.primitives import Sampler   # older Qiskit
        return Sampler(options={"shots": shots, "seed": seed} if shots else {"seed": seed})


# ---------------------------------------------------------------------------
# 3. Amplitude estimation
# ---------------------------------------------------------------------------

def qae_tail(probs, k, epsilon=0.001, alpha=0.05, shots=None, seed=42):
    """
    Estimate P(loss >= threshold_k) with Iterative Amplitude Estimation.
    Returns dict: estimate, ci_low, ci_high, ci_half_width, queries.
    """
    from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem

    A, obj = build_A(probs, k)
    problem = EstimationProblem(state_preparation=A, objective_qubits=[obj])
    iae = IterativeAmplitudeEstimation(epsilon_target=epsilon, alpha=alpha,
                                       sampler=_sampler(shots, seed))
    r = iae.estimate(problem)
    lo, hi = r.confidence_interval_processed
    return {"estimate": float(r.estimation), "ci_low": float(lo), "ci_high": float(hi),
            "ci_half_width": float(hi - lo) / 2, "queries": int(r.num_oracle_queries)}


# ---------------------------------------------------------------------------
# 4. VaR by bisection
# ---------------------------------------------------------------------------

def quantum_var(dist_info, conf=0.99, value=1_000_000, epsilon=0.001, seed=42):
    """
    Bisect over bins using QAE tail estimates. Returns (summary dict, steps DataFrame).
    """
    probs, edges = dist_info["probs"], dist_info["edges"]
    target = 1 - conf
    low, high, total_q, steps = 0, len(probs) - 1, 0, []

    while high - low > 1:
        mid = (low + high) // 2
        res = qae_tail(probs, mid, epsilon=epsilon, seed=seed)
        total_q += res["queries"]
        steps.append({"bin": mid, "threshold": edges[mid] * value,
                      "qae_tail": res["estimate"], "exact_tail": exact_tail(probs, mid),
                      "queries": res["queries"]})
        if res["estimate"] > target:
            low = mid
        else:
            high = mid

    k_classical = classical_var_bin(probs, conf)
    summary = {
        "quantum_var": edges[high] * value,
        "quantum_bin": high,
        "classical_var_discretised": edges[k_classical] * value,
        "classical_bin": k_classical,
        "continuous_t_var": dist_info["dist"].ppf(conf) * value,
        "bin_width": (edges[1] - edges[0]) * value,
        "total_queries": total_q,
    }
    return summary, pd.DataFrame(steps)


# ---------------------------------------------------------------------------
# 5. Cost vs precision: quantum vs Monte Carlo
# ---------------------------------------------------------------------------

def qae_convergence(probs, k, shots_list=(16, 32, 64, 128, 256, 512, 1024),
                    eps_list=(0.01, 0.001), seeds=range(5)):
    """Average QAE cost and precision over seeds, for each (shots, epsilon)."""
    p_exact = exact_tail(probs, k)
    rows = []
    for shots in shots_list:
        for eps in eps_list:
            for seed in seeds:
                r = qae_tail(probs, k, epsilon=eps, shots=shots, seed=seed)
                rows.append({"shots": shots, "eps": eps, "queries": r["queries"],
                             "abs_error": abs(r["estimate"] - p_exact),
                             "ci_half_width": r["ci_half_width"]})
    return (pd.DataFrame(rows).groupby(["shots", "eps"]).mean()
            .sort_values("queries").reset_index())


def mc_convergence(p_exact, sample_sizes=None, reps=200, seed=0):
    """
    Classical Monte Carlo on the same tail probability.
    Counting tail hits in N samples is a Binomial(N, p) draw, so we sample that
    directly. Includes the analytic 95% half-width 1.96 * sqrt(p(1-p)/N).
    """
    rng = np.random.default_rng(seed)
    sample_sizes = sample_sizes if sample_sizes is not None else np.logspace(2, 7, 11).astype(int)
    rows = []
    for n in sample_sizes:
        est = rng.binomial(n, p_exact, size=reps) / n
        rows.append({"samples": int(n), "abs_error": float(np.mean(np.abs(est - p_exact))),
                     "ci_half_width": 1.96 * np.sqrt(p_exact * (1 - p_exact) / n)})
    return pd.DataFrame(rows)


def mc_samples_to_match(p_exact, half_width):
    """Monte Carlo samples needed for a given 95% half-width."""
    return int(np.ceil((1.96 ** 2) * p_exact * (1 - p_exact) / half_width ** 2))