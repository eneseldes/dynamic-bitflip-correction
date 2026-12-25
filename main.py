"""Run the whole project in order: python main.py"""

from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.circuit import build_bitflip_circuit
from src.noise_sweep import run_noise_sweep
from src.superposition import run_superposition_test

P_VALUES = [i / 20 for i in range(11)]  # 0, 0.05, ..., 0.5


def save_circuit_drawing(path="figures/circuit.png"):
    """Draw the circuit for the example of an error on d1."""
    Path(path).parent.mkdir(exist_ok=True)
    fig = build_bitflip_circuit(errors=[1]).draw("mpl", fold=-1)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    save_circuit_drawing()
    print("Circuit drawing: figures/circuit.png")

    print("\nSuperposition test")
    print(run_superposition_test().to_string(index=False))

    print("\nNoise sweep")
    print(run_noise_sweep(P_VALUES).to_string(index=False))

    print("\n16 error cases")
    if find_spec("src.experiments") is None:
        print("SKIPPED: src/experiments.py is not in the repository yet.")
        return
    from src.experiments import run_all_cases

    cases = run_all_cases()
    if cases is not None:
        print(cases)


if __name__ == "__main__":
    main()
