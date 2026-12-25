"""Probability sweep: each data qubit flips independently with probability p."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error

from src.circuit import build_bitflip_circuit

CSV_PATH = Path("results/noise_sweep.csv")
FIG_PATH = Path("figures/noise_sweep.png")


def theory(p):
    """Probability that at least two qubits flip: 3p^2(1-p) + p^3."""
    return 3 * p**2 - 2 * p**3


def logical_error_rate(p, shots, seed=42):
    """Return the fraction of runs that start in |0> and do not end in 000."""
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), "id")
    sim = AerSimulator(noise_model=noise, seed_simulator=seed)
    # Not transpiled: optimisation would remove the id gates and the noise with them.
    counts = sim.run(build_bitflip_circuit(noise_slot=True), shots=shots).result().get_counts()
    wrong = sum(n for key, n in counts.items() if key.split()[0] != "000")
    return wrong / shots


def run_noise_sweep(p_values, shots=20000):
    """Measure the error rate for each p, write the CSV and plot, return the table."""
    p_values = [float(p) for p in p_values]
    # Neighbouring Aer seeds (42, 43, ...) produce almost identical shots. Seeds are
    # spaced by more than the shot count so that the points are independent.
    measured = [
        logical_error_rate(p, shots, seed=42 + i * (shots + 1))
        for i, p in enumerate(p_values)
    ]
    table = pd.DataFrame({
        "p": p_values,
        "measured": measured,
        "theory": [theory(p) for p in p_values],
        "unprotected": p_values,
        "shots": shots,
    })
    CSV_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(CSV_PATH, index=False, float_format="%.6g")

    grid = np.linspace(min(p_values), max(p_values), 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, grid, "--", color="#777777", label="Unprotected qubit: $p$")
    ax.plot(grid, theory(grid), color="#1f77b4", label="Theory: $3p^2 - 2p^3$")
    ax.plot(table["p"], table["measured"], "o", color="#d62728",
            label=f"Simulated ({shots} shots)")
    ax.set_xlabel("Bit-flip probability per qubit, $p$")
    ax.set_ylabel("Logical error rate")
    ax.grid(alpha=0.3)
    ax.legend()
    FIG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIG_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return table
