"""|+> test: does the syndrome measurement preserve the superposition?"""

from pathlib import Path

import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

from src.circuit import correct, encode, extract_syndrome

ERROR_CASES = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
CSV_PATH = Path("results/superposition.csv")


def build_superposition_circuit(errors=()):
    """Prepare |+>, run the code, undo the encoding and measure d0."""
    data = QuantumRegister(3, "d")
    anc = QuantumRegister(2, "a")
    syn = ClassicalRegister(2, "syn")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(data, anc, syn, out)

    qc.h(data[0])
    encode(qc, data)
    for q in errors:
        qc.x(data[q])
    extract_syndrome(qc, data, anc, syn)
    correct(qc, data, syn)

    # Inverse of the encoding: the same CX gates in reverse order.
    qc.cx(data[0], data[2])
    qc.cx(data[0], data[1])
    qc.h(data[0])
    qc.measure(data[0], out[0])
    return qc


def run_superposition_test(shots=1000):
    """Run the 8 error cases, write the results to CSV and return the table."""
    sim = AerSimulator(seed_simulator=42)
    rows = []
    for errors in ERROR_CASES:
        counts = sim.run(build_superposition_circuit(errors), shots=shots).result().get_counts()
        zeros = sum(n for key, n in counts.items() if key.split()[0] == "0")
        # The syndrome string is ordered "s1 s0"; reversing it gives "s0 s1".
        syndromes = sorted({key.split()[1][::-1] for key in counts})
        rows.append({
            "error": "+".join(f"d{q}" for q in errors) or "none",
            "syndrome_s0s1": "/".join(syndromes),
            "shots": shots,
            "measured_0": zeros,
            "measured_1": shots - zeros,
            "passed": zeros == shots,
        })
    table = pd.DataFrame(rows)
    CSV_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(CSV_PATH, index=False)
    return table
