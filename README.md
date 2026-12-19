# Trotter simulation of a quantum-dot spin chain

A small Qiskit project where I simulate how a flipped spin moves along a chain of
quantum-dot spins, and check how accurate Trotter circuits are compared with the
exact answer.

The spins are coupled by Heisenberg exchange, the same interaction used in the
Loss-DiVincenzo quantum-dot qubit proposal, extended here from 2 dots to a chain:

```
H = J * sum_i (X_i X_i+1 + Y_i Y_i+1 + delta * Z_i Z_i+1)
```

The chain starts as |1000>, with only the first spin flipped. Over time the flip
spreads along the chain as a spin wave (magnon).

## What the script does

1. Gets the exact time evolution by diagonalising H with NumPy.
2. Builds 1st order (Lie-Trotter) and 2nd order (Suzuki) Trotter circuits in Qiskit,
   compiles them to the gate set {CX, RZ, SX, X} and simulates them.
3. Compares each circuit with the exact state (infidelity and site probabilities)
   and counts its CNOTs and depth.
4. Two quick checks first: for 2 spins one Trotter step must be exact (the terms
   commute), and the total number of flipped spins must stay 1.

## Results (4 spins, J = 1, t = 1)

![benchmark](results/benchmark.png)

| | fitted slope of infidelity vs steps | theory |
|---|---|---|
| 1st order | -1.92 | -2 |
| 2nd order | -3.94 | -4 |

At a similar circuit cost of about 300 CNOTs, 2nd order reaches an infidelity of
2.7e-5 (16 steps, 296 CNOTs), while 1st order is at 3.8e-3 (32 steps, 334 CNOTs).
That is about 140x lower error for the same budget, so on this problem the extra
cost per step of the 2nd order formula is clearly worth it.

Spin wave moving along the chain (exact vs Trotter, step size 0.3):

![dynamics](results/dynamics_heatmaps.png)

All numbers are in [results/results.csv](results/results.csv).

## Run it

```
pip install -r requirements.txt
python trotter_spin_chain.py
```

Useful options: `--n 6` for a longer chain, `--delta 0` for the XX chain,
`--steps 4 8 16` to choose the step counts. Plots and the CSV are written to `outputs/`.
