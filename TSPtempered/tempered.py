"""
Log-tempered-stable severity: Y = ln X ~ spectrally positive classical tempered stable (CTS),
  ln phi(t) = i t m + C Gamma(-a) [ (lam - i t)^a - lam^a + i t a lam^(a-1) ],  1<a<2, C>0, lam>=0.
E(Y)=m, Var(Y)=C Gamma(2-a) lam^(a-2). lam -> 0 gives the stable law with beta = 1.
Right tail: P(Y>y) ~ y^(-a-1) e^(-lam y)  =>  P(X>x) ~ x^(-lam) (ln x)^(-a-1): Pareto-type, tail index lam.
Fitted by the threshold-conditional ECF (same frequencies as for the stable model); density by FFT.
"""
import json
import numpy as np, pandas as pd
from scipy.special import gamma as G
from scipy.optimize import minimize
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_premiums import Sampler, premiums, limited_mc, limited_exact, cf_s1

PI = np.pi


def cf_cts(t, a, C, lam, m):
    t = np.asarray(t, float)
    z = (lam - 1j * t) ** a - lam ** a + 1j * t * a * lam ** (a - 1)
    return np.exp(1j * t * m + C * G(-a) * z)


def fft_cf(cf, center, h, N=2 ** 18):
    k = np.arange(N); s = 1.0 / (h * N); t = 2 * PI * s * (k - N / 2); sg = (-1.0) ** k
    f = np.real(s * sg * np.fft.fft(sg * cf(t) * np.exp(-1j * t * center)))
    x = center + (k - N / 2) * h
    neg = float(-f[f < 0].sum() * h); f[f < 0] = 0
    cdf = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * h)])
    return x, f, cdf, neg


def scale_proxy(a, C):        # stable scale with the same Levy density near 0
    return (-C * G(-a) * np.cos(PI * a / 2)) ** (1 / a)


def fit_cecf(y, a_thr, start, g0, n_freq=10):
    t = 0.1 * np.arange(1, n_freq + 1) / g0
    ecf = np.exp(1j * np.outer(t, y)).mean(axis=1)

    def unpack(p):
        return 1.0 + 1.0 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), p[3]

    def obj(p):
        a, C, lam, m = unpack(p)
        sc = scale_proxy(a, C)
        x, f, _, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, 0.01 * sc, 2 ** 15)
        w = f[x >= a_thr]; S = w.sum()
        if not np.isfinite(S) or S <= 1e-12:
            return 1e3
        phi = (np.exp(1j * np.outer(t, x[x >= a_thr])) @ w) / S
        return float(np.sum(np.abs(ecf - phi) ** 2))

    a, C, lam, m = start
    best = None
    for l0 in (lam, 0.3, 1.0, 1.5, 2.5):
        p0 = [np.log((a - 1) / (2 - a)), np.log(C), np.log(l0), m]
        r = minimize(obj, p0, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-12, maxiter=6000, maxfev=12000))
        if best is None or r.fun < best.fun:
            best = r
    return np.array(unpack(best.x)), best.fun


def ks(smp, d):
    d = np.sort(d); n = len(d); e = np.arange(1, n + 1) / n; F = smp.cdf(d)
    return float(np.max(np.maximum(abs(e - F), abs(e - 1 / n - F))))


if __name__ == "__main__":
    r = json.load(open("results.json"))
    loss = pd.read_csv("danish.csv")["loss"].to_numpy(float); y = np.log(loss)
    a_s, b_s, g_s, d_s = r["cecf"]                       # stable CECF fit as start
    C0 = -g_s ** a_s / (G(-a_s) * np.cos(PI * a_s / 2))
    th, q = fit_cecf(y, 0.0, (a_s, C0, 0.05, d_s), g_s)
    a, C, lam, m = th
    sc = scale_proxy(a, C)
    x, f, cdf, neg = fft_cf(lambda t: cf_cts(t, a, C, lam, m), m, 0.002 * sc)
    st = Sampler(x, cdf, 0.0)
    out = dict(params=dict(alpha=a, C=C, lam=lam, m=m), cecf_obj=q, stable_cecf_obj=r["cecf_obj"],
               KS=ks(st, y), neg_mass=neg, grid=[float(x[0]), float(x[-1])],
               mass=float(cdf[-1]), P_below_u=float(st.mass_below))
    print(out)

    # tail: exceedance probabilities + Hill estimate of the empirical tail index
    for p in r["tail"]:
        r["tail"][p]["tempered"] = float(1 - st.cdf(np.log(r["tail"][p]["threshold"])))
    out["tail"] = r["tail"]
    xs = np.sort(loss)[::-1]
    out["hill"] = {k: float(1 / np.mean(np.log(xs[:k] / xs[k]))) for k in (50, 100, 200, 300)}

    # premiums for every limit
    Ls = r["desc"]["L"]; out["premiums"] = {}
    for Ln, L in Ls.items():
        runs = [premiums(limited_mc(st, L, 1_000_000, np.random.default_rng(1000 + s))) for s in range(10)]
        out["premiums"][Ln] = {k: float(np.mean([z[k] for z in runs])) for k in runs[0]}
        out["premiums"][Ln + " sd"] = {k: float(np.std([z[k] for z in runs], ddof=1)) for k in runs[0]}
        out["premiums"][Ln + " exact net"] = float(limited_exact(st, L)[0])

    # unlimited premiums: finite iff lam > 1 (mean) / lam > 2 (variance)
    dens = np.gradient(st.c, st.x)
    mY = st.x <= 60
    EX = np.trapezoid(np.exp(st.x[mY]) * dens[mY], st.x[mY])
    out["unlimited"] = dict(EX=float(EX), empirical_mean=float(loss.mean()),
                            mean_finite=bool(lam > 1), variance_finite=bool(lam > 2))
    json.dump(out, open("results_tempered.json", "w"), indent=2, default=float)

    # figure: tail calibration
    ps = sorted(out["tail"], key=float); thr = [out["tail"][p]["threshold"] for p in ps]
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, lab, c, mk in [("empirical", "Empirical", "black", "o"), ("stable_cecf", "Log-stable", "#2e75b6", "D"),
                            ("tempered", "Log-tempered-stable", "#2a9d8f", "s"), ("lognormal", "Lognormal", "#c55a11", "^")]:
        ax.loglog(thr, [out["tail"][p][key] for p in ps], marker=mk, color=c, label=lab)
    ax.set_xlabel("loss threshold (million DKK)"); ax.set_ylabel("P(X > x)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    fig.tight_layout(); fig.savefig("fig_tail_tempered.png", dpi=200, transparent=True, bbox_inches="tight")
