"""
Fit scaling relations to scaling_relations.npz.

  loss(Nit)   = Linf + alpha exp(-mu Nit)                      (paper, Eq. 6)
  Linf(Ng, s) = L0 + beta exp(-kappa Ng) + c s^a R^b           (Eq. 7 + input noise)
  mu(Ng, s)   = mu0 Ng^-lambda exp(-g s)                       (Eq. 8 + input noise)

R is the number of data uploads. Curves are averaged over initial angles.
The converged loss is the mean of the last 20 iterations.
"""
import numpy as np
from scipy.optimize import curve_fit

d = np.load("scaling_relations.npz")
S = np.unique(d["s"])
LAYERS = np.unique(d["layers"])


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cells(data, reup, kind):
    """One row per (layers, s): layers, uploads, Ng, s, Linf, mu, fit R2, final metrics."""
    rows = []
    for L in LAYERS:
        for s in S:
            up = reup and L > 1
            k = "gauss" if s == 0 else kind
            m = ((d["data"] == data) & (d["reupload"] == up) & (d["layers"] == L)
                 & (d["kind"] == k) & (d["s"] == s))
            c = d["curve"][m].mean(0)
            t = np.arange(len(c))
            f = lambda t, a, mu, b: b + a * np.exp(-mu * t)
            p, _ = curve_fit(f, t, c, p0=(c[0] - c[-1], 0.03, c[-1]), maxfev=20000)
            rows.append([L, L if up else 1, d["ng"][m][0], s, c[-20:].mean(), p[1],
                         r2(c, f(t, *p)), *d["final"][m].mean(0)])
    return np.array(rows)


def linf(X, L0, beta, kappa, c, a, b):
    ng, s, R = X
    return L0 + beta * np.exp(-kappa * ng) + c * s**a * R**b


def mu_model(X, logmu0, lam, g):
    ng, s = X
    return logmu0 - lam * np.log(ng) - g * s


for reup in (False, True):
    for kind in ("gauss", "adv"):
        for data in np.unique(d["data"]):
            T = cells(data, reup, kind)
            L, R, ng, s, y, mu, fit = T.T[:7]
            print(f"\n=== {'reupload' if reup else 'single'} | {kind} | dataset {data} | "
                  f"exp-fit R2 min {fit.min():.3f} median {np.median(fit):.3f}")
            for name, col in (("Linf", 4), ("mu", 5), ("test acc under noise", 10), ("clean test acc", 8)):
                print(f" {name} (rows: layers {LAYERS.tolist()}, cols: s {S.tolist()})")
                for row in T[:, col].reshape(len(LAYERS), -1):
                    print("   " + " ".join(f"{v:7.4f}" for v in row))
            lo = [0, 0, 1e-4, 0, .3, -1]; hi = [2, 20, .2, 20, 4, 4]
            f = linf if reup else (lambda X, a0, a1, a2, a3, a4: linf(X, a0, a1, a2, a3, a4, 0))
            n = 6 if reup else 5
            kw = dict(p0=[.3, .5, .02, 1, 1.5, .5][:n], bounds=(lo[:n], hi[:n]), maxfev=50000)
            X = np.array([ng, s, R])
            p, cov = curve_fit(f, X, y, **kw)
            tr = s < S[-1]
            q, _ = curve_fit(f, X[:, tr], y[tr], **kw)
            err = np.abs(f(X[:, ~tr], *q) - y[~tr])
            print(" Linf fit:", " ".join(f"{k}={v:.3g}+-{e:.1g}" for k, v, e in
                                           zip("L0 beta kappa c a b".split(), p, np.sqrt(np.diag(cov)))),
                  f"R2={r2(y, f(X, *p)):.3f} | predicting held-out s={S[-1]}: "
                  f"mean abs err {err.mean():.3f} (Linf there ~{y[~tr].mean():.2f})")
            p, cov = curve_fit(mu_model, X[:2], np.log(mu))
            print(" mu fit:", " ".join(f"{k}={v:.3g}+-{e:.1g}" for k, v, e in
                                         zip("logmu0 lambda g".split(), p, np.sqrt(np.diag(cov)))),
                  f"R2={r2(np.log(mu), mu_model(X[:2], *p)):.3f}")
