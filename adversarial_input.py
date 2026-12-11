"""
Adversarial noise on the INPUT DATA of a QNN classifier.

Question: for an input budget eps (L_inf, in units of each feature's standard
deviation), how does robust accuracy depend on circuit size Ng, and does
hardware noise change the answer?

Two encodings are compared:
  single   : features enter once, before the variational layers
  reupload : features enter again before every layer

For each trained model we measure accuracy on clean inputs, on inputs with
random-sign noise of size eps, and on inputs attacked with PGD (white-box,
noiseless gradients). A logistic regression gives the classical reference.

Hardware noise is the global depolarizing model f -> (1 - eps_hw)^Ng f with a
finite number of shots. The attacker does not adapt to it.

Training uses a small batched statevector simulator in torch, so that gradients
with respect to the inputs are exact. It is cross-checked against cudaq.
"""
import csv
import math
from multiprocessing import get_context

import cudaq
import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

# -----------------------------
# Parameters
# -----------------------------
n_qubits = 4                       # = number of features
layer_list = [1, 2, 4, 6, 8]
seeds = range(10)                  # each seed: new dataset and new initial angles
n_train, n_test = 300, 300
epochs, lr = 150, 0.05
eps_list = [0.1, 0.2, 0.3]         # attack budgets
pgd_steps, pgd_restarts = 20, 3
eps_hw, n_shots = 1e-3, 1000       # depolarizing probability per gate, shots
out_csv = "adversarial_input.csv"

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)           # seeds run in parallel processes

# -----------------------------
# Batched statevector simulator (qubit 0 = leftmost tensor axis)
# -----------------------------
PAULI = {
    "X": torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
    "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128),
    "Z": torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128),
}


def pauli_op(letter, qubits):
    out = torch.ones(1, 1, dtype=torch.complex128)
    for q in range(n_qubits):
        out = torch.kron(out, PAULI[letter] if q in qubits
                         else torch.eye(2, dtype=torch.complex128))
    return out


RY = [pauli_op("Y", [q]) for q in range(n_qubits)]
RZ = [pauli_op("Z", [q]) for q in range(n_qubits)]
BOND = {p: [pauli_op(p, [q, q + 1]) for q in range(n_qubits - 1)] for p in "XYZ"}


def rotate(psi, op, angle):
    """exp(-i angle/2 op) on a batch of states; angle is a scalar or (batch,)."""
    angle = torch.as_tensor(angle).reshape(-1, 1)
    return torch.cos(angle / 2) * psi - 1j * torch.sin(angle / 2) * (psi @ op.T)


def layer_matrix(th):
    """Trainable part of one layer as a matrix M, applied as psi @ M."""
    m = torch.eye(2**n_qubits, dtype=torch.complex128)
    for q in range(n_qubits):
        m = rotate(m, RY[q], th[q])
        m = rotate(m, RZ[q], th[n_qubits + q])
    for b in range(n_qubits - 1):
        for k, p in enumerate("XYZ"):
            m = rotate(m, BOND[p][b], th[2 * n_qubits + k])
    return m


def qnn(x, thetas, reupload):
    """<Z_0> for a batch x (batch, n_qubits); thetas is (layers, 2 n_qubits + 3)."""
    psi = torch.zeros(len(x), 2**n_qubits, dtype=torch.complex128)
    psi[:, 0] = 1
    for l, th in enumerate(thetas):
        if l == 0 or reupload:
            for q in range(n_qubits):
                psi = rotate(psi, RY[q], x[:, q])
        psi = psi @ layer_matrix(th)
    return ((psi.conj() * (psi @ RZ[0].T)).sum(1)).real


# -----------------------------
# The same circuit in cudaq
# -----------------------------
@cudaq.kernel
def qnn_kernel(x: list[float], th: list[float], n: int, layers: int, reupload: bool):
    q = cudaq.qvector(n)
    p = 2 * n + 3
    for l in range(layers):
        if l == 0 or reupload:
            for i in range(n):
                ry(x[i], q[i])
        for i in range(n):
            ry(th[l * p + i], q[i])
            rz(th[l * p + n + i], q[i])
        for i in range(n - 1):
            # XX
            cx(q[i], q[i + 1])
            rx(th[l * p + 2 * n], q[i])
            cx(q[i], q[i + 1])
            # YY
            rz(-math.pi / 2, q[i])
            rz(-math.pi / 2, q[i + 1])
            cx(q[i], q[i + 1])
            rx(th[l * p + 2 * n + 1], q[i])
            cx(q[i], q[i + 1])
            rz(math.pi / 2, q[i])
            rz(math.pi / 2, q[i + 1])
            # ZZ
            cx(q[i], q[i + 1])
            rz(th[l * p + 2 * n + 2], q[i + 1])
            cx(q[i], q[i + 1])


def check_against_cudaq():
    cudaq.set_target("qpp-cpu")
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for reupload in (False, True):
        x = torch.randn(5, n_qubits, generator=g)
        th = torch.randn(3, 2 * n_qubits + 3, generator=g)
        ours = qnn(x, th, reupload)
        for xi, fi in zip(x, ours):
            ref = cudaq.observe(qnn_kernel, cudaq.spin.z(0), xi.tolist(),
                                th.flatten().tolist(), n_qubits, 3, reupload).expectation()
            worst = max(worst, abs(ref - fi.item()))
    print(f"max |torch - cudaq| = {worst:.1e}")
    assert worst < 1e-5


def gate_count(layers, reupload):
    """One-qubit gates count 1, two-qubit gates count 2; idle gates not counted."""
    per_layer = 2 * n_qubits + 19 * (n_qubits - 1)
    return per_layer * layers + n_qubits * (layers if reupload else 1)


# -----------------------------
# Data, training, attack
# -----------------------------
def make_data(seed):
    x, y = make_classification(n_samples=n_train + n_test, n_features=n_qubits,
                               n_informative=n_qubits, n_redundant=0,
                               n_clusters_per_class=2, random_state=seed)
    x = (x - x[:n_train].mean(0)) / x[:n_train].std(0)
    x, y = torch.tensor(x), torch.tensor(2.0 * y - 1)    # labels are -1, +1
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def train(x, y, layers, reupload, seed):
    g = torch.Generator().manual_seed(seed)
    th = (0.5 * torch.randn(layers, 2 * n_qubits + 3, generator=g)).requires_grad_()
    log_scale = torch.tensor(1.0, requires_grad=True)
    opt = torch.optim.Adam([th, log_scale], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        margin = y * qnn(x, th, reupload) * log_scale.exp()
        torch.nn.functional.softplus(-margin).mean().backward()
        opt.step()
    return th.detach()


def pgd(f, x, y, eps):
    """Smallest margin y f(x + d) found with |d_i| <= eps."""
    best = y * f(x).detach()
    for r in range(pgd_restarts):
        d = torch.zeros_like(x) if r == 0 else eps * (2 * torch.rand_like(x) - 1)
        for _ in range(pgd_steps):
            d.requires_grad_()
            grad, = torch.autograd.grad((y * f(x + d)).sum(), d)
            d = (d.detach() - 0.25 * eps * grad.sign()).clamp(-eps, eps)
            best = torch.minimum(best, (y * f(x + d)).detach())
    return best


def accuracy(margin):
    return (margin > 0).double().mean().item()


def noisy_accuracy(margin, ng):
    """Expected accuracy of a majority vote over n_shots on the depolarized circuit."""
    m = (1 - eps_hw) ** ng * margin
    z = m * math.sqrt(n_shots) / torch.sqrt((1 - m**2).clamp_min(1e-12))
    return (0.5 * (1 + torch.erf(z / math.sqrt(2)))).mean().item()


def evaluate(f, x, y):
    xg = x.clone().requires_grad_()
    grad, = torch.autograd.grad(f(xg).sum(), xg)
    margins = {"clean": y * f(x).detach()}
    for eps in eps_list:
        margins[f"rand{eps}"] = y * f(x + eps * torch.sign(torch.randn_like(x))).detach()
        margins[f"adv{eps}"] = pgd(f, x, y, eps)
    return grad.abs().sum(1).mean().item(), margins


def run_seed(seed):
    torch.manual_seed(seed)
    rows = []
    xtr, ytr, xte, yte = make_data(seed)

    lr_model = LogisticRegression().fit(xtr.numpy(), ytr.numpy())
    w, b = torch.tensor(lr_model.coef_[0]), float(lr_model.intercept_[0])
    _, m = evaluate(lambda x: x @ w + b, xte, yte)
    rows.append(dict(model="logistic", layers=0, seed=seed, ng=0, sensitivity=float("nan"),
                     **{k: accuracy(v) for k, v in m.items()}))

    for reupload in (False, True):
        for layers in layer_list:
            th = train(xtr, ytr, layers, reupload, seed)
            sens, m = evaluate(lambda x: qnn(x, th, reupload), xte, yte)
            ng = gate_count(layers, reupload)
            rows.append(dict(model="reupload" if reupload else "single", layers=layers,
                             seed=seed, ng=ng, sensitivity=sens,
                             **{k: accuracy(v) for k, v in m.items()},
                             **{"hw_" + k: noisy_accuracy(v, ng) for k, v in m.items()}))
    print(f"seed {seed} done", flush=True)
    return rows


if __name__ == "__main__":
    check_against_cudaq()
    with get_context("spawn").Pool(len(seeds)) as pool:
        rows = [r for part in pool.map(run_seed, seeds) for r in part]

    fields = list(rows[-1])
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)

    cols = ["sensitivity", "clean"] + [f"{a}{e}" for e in eps_list for a in ("rand", "adv")]
    cols += ["hw_clean", f"hw_adv{eps_list[1]}"]
    print("\nmean over seeds")
    print(f"{'model':9s} {'L':>2s} {'Ng':>4s} " + " ".join(f"{c:>11s}" for c in cols))
    for model, layers in dict.fromkeys((r["model"], r["layers"]) for r in rows):
        sel = [r for r in rows if (r["model"], r["layers"]) == (model, layers)]
        vals = [np.mean([r.get(c, np.nan) for r in sel]) for c in cols]
        print(f"{model:9s} {layers:2d} {sel[0]['ng']:4d} " + " ".join(f"{v:11.3f}" for v in vals))
