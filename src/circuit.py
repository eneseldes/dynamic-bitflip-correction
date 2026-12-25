"""Dynamic circuit for the 3-qubit bit-flip code and its building blocks.

Qubits: data d0, d1, d2 and ancillas a0, a1.
Classical bits: syn (2 bits, syndrome) and out (3 bits, final measurement).

Qiskit prints bits from right to left: a result key reads "out syn", where
out = d2 d1 d0 and syn = s1 s0. For example, "000 01" means s0 = 1, s1 = 0.
"""

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

# Integer value of the syndrome (s0 + 2*s1) -> data qubit to correct.
# The value 0 means "no error", so it is not listed.
CORRECTIONS = {1: 0, 3: 1, 2: 2}


def encode(qc, data):
    """Spread the state of d0 over three qubits: a|0> + b|1> -> a|000> + b|111>."""
    qc.cx(data[0], data[1])
    qc.cx(data[0], data[2])


def extract_syndrome(qc, data, anc, syn):
    """Write the neighbour parities to the ancillas and measure them mid-circuit.

    s0 = d0 XOR d1, s1 = d1 XOR d2.
    """
    qc.cx(data[0], anc[0])
    qc.cx(data[1], anc[0])
    qc.cx(data[1], anc[1])
    qc.cx(data[2], anc[1])
    qc.measure(anc[0], syn[0])
    qc.measure(anc[1], syn[1])


def correct(qc, data, syn):
    """Apply X to the data qubit indicated by the measured syndrome."""
    for value, target in CORRECTIONS.items():
        with qc.if_test((syn, value)):
            qc.x(data[target])


def build_bitflip_circuit(errors=(), logical=0, noise_slot=False):
    """Return the full circuit: encoding, error, syndrome, correction, measurement.

    errors: data qubits that receive an X error, e.g. [0, 1].
    logical: initial state, 0 or 1.
    noise_slot: if True, place an id gate on every data qubit instead of an
        error; the noise model attaches to these gates.
    """
    if logical not in (0, 1):
        raise ValueError("logical must be 0 or 1")
    if noise_slot and errors:
        raise ValueError("errors cannot be combined with noise_slot=True")

    data = QuantumRegister(3, "d")
    anc = QuantumRegister(2, "a")
    syn = ClassicalRegister(2, "syn")
    out = ClassicalRegister(3, "out")
    qc = QuantumCircuit(data, anc, syn, out)

    if logical == 1:
        qc.x(data[0])
    encode(qc, data)
    qc.barrier()

    if noise_slot:
        qc.id(data)
    else:
        for q in errors:
            qc.x(data[q])
    qc.barrier()

    extract_syndrome(qc, data, anc, syn)
    qc.barrier()
    correct(qc, data, syn)
    qc.barrier()
    qc.measure(data, out)
    return qc
