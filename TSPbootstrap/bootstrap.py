"""
Nonparametric bootstrap of parameters and premiums (B replicates, parallel).
Each replicate resamples the 2,167 losses, re-estimates
  - log-stable (Kogon-Williams), log-stable (conditional ECF),
  - log-tempered-stable (conditional ECF), lognormal (truncated MLE),
and recomputes premiums at the full-sample payment limits (contract terms are fixed).
"""
import json, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import gamma as G
from scipy import stats
from stable_premiums import kogon_williams, fft_density, Sampler, premiums, limited_mc, truncnorm_mle, cf_s1
from tempered import cf_cts, fft_cf, scale_proxy

loss = pd.read_csv("danish.csv")["loss"].to_numpy(float)
R = json.load(open("results.json")); T = json.load(open("results_tempered_final.json"))
FREQ = np.array(json.load(open("results_tempered_profile.json"))["freq"])
LS = {k: R["desc"]["L"][k] for k in ("q99.5", "q99.9", "max")}
TH_S = np.array(R["cecf"]); P = T["params"]; TH_T = np.array([P["alpha"], P["C"], P["lam"], P["m"]])
N_MC = 200_000


def cecf_obj(cf, center, h, ecf):
    x, f, _, _ = fft_cf(cf, center, h, 2 ** 14)
    w = f[x >= 0]; S = w.sum()
    if not np.isfinite(S) or S <= 1e-12:
        return 1e3
    return float(np.sum(np.abs(ecf - (np.exp(1j * np.outer(FREQ, x[x >= 0])) @ w) / S) ** 2))


def fit_stable(ecf, start):
    un = lambda p: (0.2 + 1.8 / (1 + np.exp(-p[0])), np.tanh(p[1]), np.exp(p[2]), p[3])
    def f(p):
        a, b, g, d = un(p)
        return cecf_obj(lambda t: cf_s1(t, a, b, g, d), d, 0.02 * g, ecf)
    a, b, g, d = start
    p0 = [np.log((a - 0.2) / (2 - a)), np.arctanh(min(b, 0.995)), np.log(g), d]
    r = minimize(f, p0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12, maxiter=3000))
    return np.array(un(r.x)), r.fun


def fit_tempered(ecf, start):
    un = lambda p: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), p[3])
    def f(p):
        a, C, lam, m = un(p)
        if abs(a - 1) < 1e-3:
            return 1e3
        return cecf_obj(lambda t: cf_cts(t, a, C, lam, m), m, 0.02 * scale_proxy(a, C), ecf)
    best = None
    for a, C, lam, m in (start, (1.3, 0.48, 0.6, 0.04)):          # 2nd start: other side of the flat ridge
        p0 = [np.log(a / (2 - a)), np.log(C), np.log(lam), m]
        r = minimize(f, p0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return np.array(un(best.x)), best.fun


def prem_all(smp, seed):
    out = {}
    for Ln, L in LS.items():
        out[Ln] = premiums(limited_mc(smp, L, N_MC, np.random.default_rng(seed)))   # common random numbers
    return out


def one(b):
    rng = np.random.default_rng(10_000 + b)
    xb = loss[rng.integers(0, len(loss), len(loss))]
    yb = np.log(xb)
    ecf = np.exp(1j * np.outer(FREQ, yb)).mean(axis=1)
    res = {"b": b}
    # empirical
    res["Empirical"] = {Ln: premiums(np.minimum(xb, L)) for Ln, L in LS.items()}
    # log-stable KW
    th, _ = kogon_williams(yb)
    x, _, c, _ = fft_density(th); res["KW"] = dict(theta=th.tolist(), prem=prem_all(Sampler(x, c, 0.0), b))
    # log-stable CECF
    th, q = fit_stable(ecf, TH_S)
    x, _, c, _ = fft_density(th); res["StableCECF"] = dict(theta=th.tolist(), Q=q, prem=prem_all(Sampler(x, c, 0.0), b))
    # log-tempered-stable
    th, q = fit_tempered(ecf, TH_T)
    a, C, lam, m = th
    x, _, c, _ = fft_cf(lambda t: cf_cts(t, a, C, lam, m), m, 0.002 * scale_proxy(a, C))
    st = Sampler(x, c, 0.0)
    EX = np.nan
    if lam > 1:
        EeY = np.exp(m + C * G(-a) * ((lam - 1) ** a - lam ** a + a * lam ** (a - 1)))
        lo = x < 0; low = np.trapezoid(np.exp(x[lo]) * np.gradient(c, x)[lo], x[lo])
        EX = (EeY - low) / (1 - st.mass_below)
    res["Tempered"] = dict(theta=th.tolist(), Q=q, EX=float(EX), prem=prem_all(st, b))
    # lognormal (truncated MLE)
    mu, sd = truncnorm_mle(yb, 0.0)
    gx = np.linspace(-15, mu + 60 * sd, 400001)
    res["Lognormal"] = dict(theta=[mu, sd], prem=prem_all(Sampler(gx, stats.norm.cdf(gx, mu, sd), 0.0), b))
    # Hill estimate (k = 200)
    s = np.sort(xb)[::-1]; res["hill200"] = float(1 / np.mean(np.log(s[:200] / s[200])))
    return res


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    t0 = time.time(); out = []
    with Pool(16) as pool:
        for i, r in enumerate(pool.imap_unordered(one, range(B))):
            out.append(r)
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{B}  {time.time()-t0:.0f}s", flush=True)
                json.dump(out, open("bootstrap.json", "w"), default=float)
    json.dump(out, open("bootstrap.json", "w"), default=float)
    print("done", time.time() - t0)
