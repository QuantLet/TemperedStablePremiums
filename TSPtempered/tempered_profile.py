"""Profile of the log-tempered-stable fit over the tempering (= tail index of X) lambda."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma as G
from tempered import cf_cts, fft_cf, scale_proxy, ks
from stable_premiums import Sampler, premiums, limited_mc, limited_exact

loss = pd.read_csv("danish.csv")["loss"].to_numpy(float); y = np.log(loss)
r = json.load(open("results.json")); o = json.load(open("results_tempered.json"))
g_ref = r["cecf"][2]
t = 0.1 * np.arange(1, 11) / g_ref                      # common frequencies for every model
ecf = np.exp(1j * np.outer(t, y)).mean(axis=1)

def model(a, C, lam, m, N=2 ** 15, hf=0.01):
    return fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, hf * scale_proxy(a, C), N)

def Q(a, C, lam, m):
    x, f, _, _ = model(a, C, lam, m); w = f[x >= 0]; S = w.sum()
    return 1e3 if S <= 1e-12 else float(np.sum(np.abs(ecf - (np.exp(1j * np.outer(t, x[x >= 0])) @ w) / S) ** 2))

def fit_fixed(lam, start):
    un = lambda p: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), lam, p[2])
    a, C, _, m = start
    p0 = [np.log(a / (2 - a)), np.log(C), m]
    best = None
    for da in (0, -1.5, 1.5):
        rr = minimize(lambda p: Q(*un(p)), np.array(p0) + [da, 0, 0], method="Nelder-Mead",
                      options=dict(xatol=1e-7, fatol=1e-13, maxiter=4000))
        if best is None or rr.fun < best.fun: best = rr
    return np.array(un(best.x)), best.fun

p = o["params"]; start = (p["alpha"], p["C"], p["lam"], p["m"])
Ls = r["desc"]["L"]; hill = o["hill"]
rows = []
for lam in [1e-6, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0]:
    th, q = fit_fixed(lam, start); start = tuple(th)
    x, f, cdf, _ = model(*th, N=2 ** 18, hf=0.002)
    st = Sampler(x, cdf, 0.0)
    row = dict(lam=lam, alpha=th[0], C=th[1], m=th[3], Q=q, KS=ks(st, y), P_below_u=st.mass_below)
    for pp in ("99", "99.5", "99.9"):
        row["exc" + pp] = float(1 - st.cdf(np.log(r["tail"][pp]["threshold"])))
    for Ln in ("q99.5", "max"):
        runs = [premiums(limited_mc(st, Ls[Ln], 1_000_000, np.random.default_rng(1000 + s))) for s in range(5)]
        for k in ("Net", "Variance", "Standard deviation", "Esscher"):
            row[f"{k} {Ln}"] = float(np.mean([z[k] for z in runs]))
    if lam > 1:   # unlimited mean, deterministic from the FFT density (finite iff lam > 1)
        a_, C_, l_, m_ = th
        EeY = np.exp(m_ + C_ * G(-a_) * ((l_ - 1) ** a_ - l_ ** a_ + a_ * l_ ** (a_ - 1)))   # phi(-i)
        dens = np.gradient(cdf, x); lo = x < 0
        low = np.trapezoid(np.exp(x[lo]) * dens[lo], x[lo])
        row["E[X] unlimited"] = float((EeY - low) / (1 - st.mass_below))
    rows.append(row); print({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
json.dump(dict(rows=rows, hill=hill, freq=t.tolist()), open("results_tempered_profile.json", "w"), indent=2, default=float)
