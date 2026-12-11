"""
Generate data for scaling relations of a QNN trained on noisy inputs.

Analogue of E(Nit, Ng) in arXiv:2606.20153, with one more variable: the input
noise strength s, the root-mean-square perturbation per feature (features have
unit standard deviation).
  gauss : x + s * normal noise, redrawn at every iteration
  adv   : x + d with |d_i| <= s, d chosen by PGD to maximise the loss

The noise is present during training, so it can change both the convergence rate
and the converged loss. Loss is the mean squared error (y - <Z_0>)^2, y = +-1.
Curves and final metrics go to scaling_relations.npz; see fit_scaling.py.
"""
import itertools
from multiprocessing import get_context

import numpy as np
import torch
from sklearn.datasets import make_classification

from adversarial_input import RY, RZ, gate_count, layer_matrix, n_qubits, rotate

layer_list = [1, 2, 3, 4, 6, 8]
strengths = [0.0, 0.1, 0.2, 0.3, 0.4]
datasets = [0, 1]                  # two fixed classification problems
inits = range(8)                   # random initial angles per problem
n_train = n_test = 500
n_iter, lr = 300, 0.03
pgd_train, pgd_test = 3, 10        # PGD steps per training iteration / at test
out = "scaling_relations.npz"


def forward(x, mats, reupload):
    psi = torch.zeros(len(x), 2**n_qubits, dtype=torch.complex128)
    psi[:, 0] = 1
    for l, m in enumerate(mats):
        if l == 0 or reupload:
            for q in range(n_qubits):
                psi = rotate(psi, RY[q], x[:, q])
        psi = psi @ m
    return (psi.conj() * (psi @ RZ[0].T)).sum(1).real


def perturb(kind, s, x, y, mats, reupload, steps, gen):
    if s == 0:
        return x
    if kind == "gauss":
        return x + s * torch.randn(x.shape, generator=gen)
    mats = [m.detach() for m in mats]
    d = s * (2 * torch.rand(x.shape, generator=gen) - 1)
    for _ in range(steps):
        d.requires_grad_()
        grad, = torch.autograd.grad((y * forward(x + d, mats, reupload)).sum(), d)
        d = (d.detach() - (2 * s / steps) * grad.sign()).clamp(-s, s)
    return x + d


def run(job):
    data, init, reupload, layers, kind, s = job
    x, y = make_classification(n_samples=n_train + n_test, n_features=n_qubits,
                               n_informative=n_qubits, n_redundant=0,
                               n_clusters_per_class=2, random_state=data)
    x = torch.tensor((x - x[:n_train].mean(0)) / x[:n_train].std(0))
    y = torch.tensor(2.0 * y - 1)
    xtr, ytr, xte, yte = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
    gen = torch.Generator().manual_seed(init)
    th = (0.5 * torch.randn(layers, 2 * n_qubits + 3, generator=gen)).requires_grad_()
    opt = torch.optim.Adam([th], lr=lr)
    curve = []
    for _ in range(n_iter):
        opt.zero_grad()
        mats = [layer_matrix(t) for t in th]
        xn = perturb(kind, s, xtr, ytr, mats, reupload, pgd_train, gen)
        loss = ((ytr - forward(xn, mats, reupload)) ** 2).mean()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    with torch.no_grad():
        mats = [layer_matrix(t) for t in th]
    final = []
    for k, strength in [("gauss", 0.0), (kind, s)]:
        f = forward(perturb(k, strength, xte, yte, mats, reupload, pgd_test, gen), mats, reupload)
        f = f.detach()
        final += [((yte - f) ** 2).mean().item(), (yte * f > 0).double().mean().item()]
    return curve, final


if __name__ == "__main__":
    jobs = [j for j in itertools.product(datasets, inits, (False, True), layer_list,
                                         ("gauss", "adv"), strengths)
            if not (j[4] == "adv" and j[5] == 0)                 # s = 0 is run once
            and not (j[2] and j[3] == 1)]                        # 1 layer: same circuit
    print(len(jobs), "runs", flush=True)
    with get_context("spawn").Pool(16) as pool:
        res = pool.map(run, jobs, chunksize=4)
    np.savez_compressed(
        out, data=[j[0] for j in jobs], init=[j[1] for j in jobs],
        reupload=[j[2] for j in jobs], layers=[j[3] for j in jobs],
        kind=[j[4] for j in jobs], s=[j[5] for j in jobs],
        ng=[gate_count(j[3], j[2]) for j in jobs],
        curve=np.array([r[0] for r in res]),
        final=np.array([r[1] for r in res]))     # clean loss, clean acc, noisy loss, noisy acc
    print("saved", out)
