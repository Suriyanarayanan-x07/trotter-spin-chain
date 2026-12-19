# Trotter simulation of a Heisenberg spin chain (quantum-dot spins) in Qiskit.
#
# H = J * sum_i (X_i X_i+1 + Y_i Y_i+1 + delta * Z_i Z_i+1)
#
# One spin is flipped at the start and it spreads along the chain as a spin wave.
# I compare 1st and 2nd order Trotter circuits against the exact answer
# (from diagonalising H) and check how the error and the CNOT count
# change with the number of Trotter steps.

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.synthesis import LieTrotter, SuzukiTrotter

BASIS = ["cx", "rz", "sx", "x"]
LABEL = {1: "1st order", 2: "2nd order"}
COLOR = {1: "tab:red", 2: "tab:blue"}


def hamiltonian(n, J=1.0, delta=1.0):
    terms = []
    for i in range(n - 1):
        terms += [("XX", [i, i + 1], J), ("YY", [i, i + 1], J), ("ZZ", [i, i + 1], J * delta)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def start_state(n, site=0):
    # Qiskit is little-endian, so qubit i is bit i of the index
    psi = np.zeros(2**n, dtype=complex)
    psi[1 << site] = 1
    return psi


def exact_evolver(H, psi0):
    # diagonalise once, then exp(-iHt) is cheap for any t
    w, v = np.linalg.eigh(H.to_matrix())
    c = v.conj().T @ psi0
    return lambda t: v @ (np.exp(-1j * w * t) * c)


def site_probs(psi, n):
    # probability that spin i is flipped
    p = np.abs(psi) ** 2
    idx = np.arange(len(p))
    return np.array([p[(idx >> i) & 1 == 1].sum() for i in range(n)])


def trotter(H, n, t, steps, order, site=0):
    method = LieTrotter(reps=steps) if order == 1 else SuzukiTrotter(order=2, reps=steps)
    qc = QuantumCircuit(n)
    qc.x(site)
    qc.append(PauliEvolutionGate(H, time=t, synthesis=method), range(n))
    # simulate the compiled circuit so the state and the gate count come from the same circuit
    qc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=0)
    ops = qc.count_ops()
    return Statevector(qc).data, ops.get("cx", 0), qc.depth()


def infidelity(a, b):
    return 1 - abs(np.vdot(a, b)) ** 2


def check(J, delta):
    # 2 sites: XX, YY and ZZ commute, so one Trotter step should already be exact
    H2 = hamiltonian(2, J, delta)
    psi, _, _ = trotter(H2, 2, 1.3, 1, 1)
    err = infidelity(psi, exact_evolver(H2, start_state(2))(1.3))
    assert err < 1e-10, err
    # the number of flipped spins is conserved
    H4 = hamiltonian(4, J, delta)
    total = site_probs(exact_evolver(H4, start_state(4))(2.0), 4).sum()
    assert abs(total - 1) < 1e-10, total
    print(f"check ok: 2-site error {err:.1e}, total flip probability {total:.6f}")


def dynamics(H, exact, n, T, dt, points, site):
    times = np.linspace(0, T, points)
    P = {"exact": [], 1: [], 2: []}
    for t in times:
        P["exact"].append(site_probs(exact(t), n))
        steps = max(1, int(np.ceil(t / dt)))  # keep the step size fixed
        for order in (1, 2):
            P[order].append(site_probs(trotter(H, n, t, steps, order, site)[0], n))
    return times, {k: np.array(v).T for k, v in P.items()}


def benchmark(H, exact, n, T, step_list, site):
    psi_ex = exact(T)
    p_ex = site_probs(psi_ex, n)
    rows = []
    for order in (1, 2):
        for r in step_list:
            psi, cx, depth = trotter(H, n, T, r, order, site)
            row = dict(order=order, steps=r, infidelity=infidelity(psi, psi_ex),
                       prob_error=float(np.max(np.abs(site_probs(psi, n) - p_ex))),
                       cx=cx, depth=depth)
            rows.append(row)
            print(f"order {order}  steps {r:3d}  infidelity {row['infidelity']:.2e}  "
                  f"prob error {row['prob_error']:.2e}  CX {cx:5d}  depth {depth:5d}")
    return rows


def slope(rows, order, key):
    # slope of log(error) vs log(steps), skipping points at machine precision
    pts = [(r["steps"], r[key]) for r in rows if r["order"] == order and r[key] > 1e-12]
    if len(pts) < 3:
        return float("nan")
    x, y = np.log(np.array(pts)).T
    return np.polyfit(x, y, 1)[0]


def plot_dynamics(times, P, n, T, dt, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, key in zip(axes, ["exact", 1, 2]):
        im = ax.imshow(P[key], aspect="auto", origin="lower", vmin=0, vmax=1,
                       extent=[0, T, -0.5, n - 0.5])
        ax.set_title("Exact" if key == "exact" else f"{LABEL[key]}, dt = {dt}")
        ax.set_xlabel("t (1/J)")
        ax.set_yticks(range(n))
    axes[0].set_ylabel("site")
    fig.colorbar(im, ax=axes, label="P(flipped)")
    fig.savefig(out / "dynamics_heatmaps.png", dpi=200, bbox_inches="tight")

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), sharey=True)
    for i, ax in enumerate(axes):
        ax.plot(times, P["exact"][i], "k-", lw=2, label="exact")
        ax.plot(times, P[1][i], "--", color=COLOR[1], label=LABEL[1])
        ax.plot(times, P[2][i], ":", color=COLOR[2], lw=2, label=LABEL[2])
        ax.set_title(f"site {i}")
        ax.set_xlabel("t")
    axes[0].set_ylabel("P(flipped)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "dynamics_traces.png", dpi=200, bbox_inches="tight")


def plot_benchmark(rows, out):
    def col(order, key):
        return np.array([r[key] for r in rows if r["order"] == order])

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 8))
    for order in (1, 2):
        s = col(order, "steps")
        style = dict(color=COLOR[order], marker="o" if order == 1 else "s", label=LABEL[order])
        a.loglog(s, np.maximum(col(order, "infidelity"), 1e-16), **style)
        b.loglog(s, np.maximum(col(order, "prob_error"), 1e-16), **style)
        c.plot(s, col(order, "cx"), **style)
        d.loglog(col(order, "cx"), np.maximum(col(order, "infidelity"), 1e-16), **style)

    # reference lines with the expected slopes
    for ax, key, slopes in [(a, "infidelity", {1: 2, 2: 4}), (b, "prob_error", {1: 1, 2: 2})]:
        for order, k in slopes.items():
            s, y = col(order, "steps"), col(order, key)
            ax.loglog(s, y[0] * (s / s[0]) ** -k, color="gray", ls=":", lw=1, label=f"slope -{k}")

    a.set(title="Infidelity vs Trotter steps", xlabel="steps", ylabel="1 - fidelity")
    b.set(title="Max site probability error vs steps", xlabel="steps", ylabel="max |dp|")
    c.set(title="CNOT count vs steps", xlabel="steps", ylabel="CNOTs")
    d.set(title="Accuracy vs cost", xlabel="CNOTs", ylabel="1 - fidelity")
    for ax in (a, b, c, d):
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description="Trotter simulation of a Heisenberg spin chain")
    p.add_argument("--n", type=int, default=4, help="number of spins")
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1.0, help="1 = Heisenberg, 0 = XX chain")
    p.add_argument("--T", type=float, default=3.0, help="time for the dynamics plots")
    p.add_argument("--Tbench", type=float, default=1.0, help="time for the error benchmark")
    p.add_argument("--dt", type=float, default=0.3, help="Trotter step for the dynamics plots")
    p.add_argument("--points", type=int, default=61)
    p.add_argument("--site", type=int, default=0, help="which spin starts flipped")
    p.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check(args.J, args.delta)

    H = hamiltonian(args.n, args.J, args.delta)
    exact = exact_evolver(H, start_state(args.n, args.site))

    print("\nDynamics")
    times, P = dynamics(H, exact, args.n, args.T, args.dt, args.points, args.site)
    plot_dynamics(times, P, args.n, args.T, args.dt, out)

    print(f"\nBenchmark at T = {args.Tbench}")
    rows = benchmark(H, exact, args.n, args.Tbench, args.steps, args.site)
    plot_benchmark(rows, out)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\nFitted slopes (error ~ steps^slope):")
    for order in (1, 2):
        print(f"  {LABEL[order]}: infidelity {slope(rows, order, 'infidelity'):.2f}, "
              f"prob error {slope(rows, order, 'prob_error'):.2f}")


if __name__ == "__main__":
    main()
