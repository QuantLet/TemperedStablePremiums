"""
Severity models for losses observed above a reporting threshold u, with a common interface.

Every fitted model exposes
  logpdf(x)  : log density of X | X >= u      (x >= u)
  cdf(x)     : CDF of X | X >= u
  sampler    : stable_premiums.Sampler on the log scale (for Monte Carlo premiums)
  k          : number of free parameters
  params     : dict of estimates

Models
  Lognormal            truncated MLE
  Log-stable (KW)      Kogon-Williams regression on the log-losses
  Log-stable (CECF)    threshold-conditional ECF
  Log-tempered-stable  threshold-conditional ECF (spectrally positive CTS on log-losses)
  GPD                  MLE of the generalized Pareto law of X - u
  Burr XII             truncated MLE
  Lognormal-Pareto     composite model (Scollnik 2007, continuity at theta), truncated MLE
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma as G
from stable_premiums import (kogon_williams, fft_density, Sampler, truncnorm_mle, cecf_fit, cf_s1)
from tempered import cf_cts, fft_cf, scale_proxy

YMAX = 700.0          # log-scale end point carrying the residual mass (exp(700) ~ 1e304)


def _grid_sampler(a_thr, cdf_y, y_hi):
    """Sampler from a conditional log-scale CDF evaluated on a fine grid; residual mass at YMAX."""
    y = np.concatenate([np.linspace(a_thr, a_thr + 1.0, 20001)[:-1],
                        np.linspace(a_thr + 1.0, y_hi, 200001)])
    c = np.clip(cdf_y(y), 0, 1)
    c = np.maximum.accumulate(c)
    y = np.append(y, YMAX); c = np.append(c, 1.0)
    return Sampler(y, c, a_thr)


class Fitted:
    def __init__(self, name, k, params, logpdf, cdf, sampler, extra=None):
        self.name, self.k, self.params = name, k, params
        self.logpdf, self.cdf, self.sampler = logpdf, cdf, sampler
        self.extra = extra or {}


# ---------------------------------------------------------------- lognormal
def fit_lognormal(x, u):
    a = np.log(u); mu, sd = truncnorm_mle(np.log(x), a)
    S = stats.norm.sf(a, mu, sd)
    lp = lambda z: stats.norm.logpdf(np.log(z), mu, sd) - np.log(z) - np.log(S)
    cy = lambda y: (stats.norm.cdf(y, mu, sd) - (1 - S)) / S
    return Fitted("Lognormal", 2, dict(mu=mu, sigma=sd), lp, lambda z: cy(np.log(z)),
                  _grid_sampler(a, cy, mu + 60 * sd))


# ---------------------------------------------------------------- FFT-based log models
def _fft_fitted(name, k, params, xg, pdf, cdf, u, extra=None):
    a = np.log(u)
    smp = Sampler(xg, cdf, a)
    S = 1 - smp.mass_below
    tot = cdf[-1]
    def lp(z):
        f = np.interp(np.log(z), xg, pdf, left=0.0, right=0.0) / tot
        return np.log(np.maximum(f, 1e-300)) - np.log(z) - np.log(S)
    return Fitted(name, k, params, lp, lambda z: smp.cdf(np.log(z)), smp, extra)


def fit_stable_kw(x, u):
    th, it = kogon_williams(np.log(x))
    xg, pdf, cdf, _ = fft_density(th)
    return _fft_fitted("Log-stable (KW)", 4, dict(zip("alpha beta gamma delta".split(), th)), xg, pdf, cdf, u,
                       dict(iter=it))


def fit_stable_cecf(x, u, init=None):
    y = np.log(x)
    if init is None:
        init, _ = kogon_williams(y)
    th, q = cecf_fit(y, np.log(u), np.asarray(init))
    xg, pdf, cdf, _ = fft_density(th)
    return _fft_fitted("Log-stable (CECF)", 4, dict(zip("alpha beta gamma delta".split(), th)), xg, pdf, cdf, u,
                       dict(Q=q))


def _q_tempered(t, ecf, a_thr, a, C, lam, m):
    if abs(a - 1) < 1e-3 or not np.isfinite(C * lam):
        return 1e3
    xg, f, _, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, 0.01 * scale_proxy(a, C), 2 ** 15)
    w = f[xg >= a_thr]; S = w.sum()
    if not np.isfinite(S) or S <= 1e-12:
        return 1e3
    return float(np.sum(np.abs(ecf - (np.exp(1j * np.outer(t, xg[xg >= a_thr])) @ w) / S) ** 2))


def fit_tempered(x, u, g_ref, starts=None, lam_grid=(0.3, 0.6, 0.9, 1.2, 1.6, 2.2, 3.0), stable_start=None):
    """Threshold-conditional ECF fit of the log-tempered-stable law.
    Frequencies t_k = 0.1 k / g_ref, k = 1..10 (g_ref = scale of the log-stable CECF fit).
    starts: list of (alpha, C, lam, m); if None, a profile over lam_grid supplies them."""
    y = np.log(x); a_thr = np.log(u)
    t = 0.1 * np.arange(1, 11) / g_ref
    ecf = np.exp(1j * np.outer(t, y)).mean(axis=1)
    Q = lambda a, C, lam, m: _q_tempered(t, ecf, a_thr, a, C, lam, m)
    un = lambda p: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), p[3])
    if starts is None:
        a_s, _, g_s, d_s = stable_start
        cand = []
        for a0 in (min(a_s, 1.9), 0.8, 1.3):
            C0 = -g_s ** a0 / (G(-a0) * np.cos(np.pi * a0 / 2))
            for lam in lam_grid:
                unf = lambda p, lam=lam: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), lam, p[2])
                r = minimize(lambda p: Q(*unf(p)), [np.log(a0 / (2 - a0)), np.log(C0), d_s],
                             method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-13, maxiter=2500))
                cand.append((r.fun, unf(r.x)))
        cand.sort(key=lambda z: z[0])
        starts = [c[1] for c in cand[:4]]
    best = None
    for a, C, lam, m in starts:
        p0 = [np.log(a / (2 - a)), np.log(C), np.log(max(lam, 1e-3)), m]
        r = minimize(lambda p: Q(*un(p)), p0, method="Nelder-Mead",
                     options=dict(xatol=1e-8, fatol=1e-14, maxiter=8000))
        if best is None or r.fun < best.fun:
            best = r
    a, C, lam, m = un(best.x)
    xg, f, cdf, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, 0.002 * scale_proxy(a, C))
    return _fft_fitted("Log-tempered-stable", 4, dict(alpha=a, C=C, lam=lam, m=m), xg, f, cdf, u,
                       dict(Q=best.fun, freq=t.tolist()))


# ---------------------------------------------------------------- GPD on X - u
def fit_gpd(x, u):
    xi, _, sc = stats.genpareto.fit(x - u, floc=0)
    lp = lambda z: stats.genpareto.logpdf(z - u, xi, 0, sc)
    cdf = lambda z: stats.genpareto.cdf(z - u, xi, 0, sc)
    cy = lambda y: stats.genpareto.cdf(np.exp(y) - u, xi, 0, sc)
    return Fitted("GPD", 2, dict(xi=xi, sigma=sc, tail_index=1 / xi if xi > 0 else np.inf), lp, cdf,
                  _grid_sampler(np.log(u), cy, np.log(u) + 120))


# ---------------------------------------------------------------- Burr XII, truncated
def fit_burr(x, u):
    lx = np.log(x)
    def nll(p):
        c, d, s = np.exp(p)
        return -(stats.burr12.logpdf(x, c, d, 0, s).sum() - len(x) * stats.burr12.logsf(u, c, d, 0, s))
    best = None
    for p0 in ([np.log(1.5), np.log(0.8), np.log(np.median(x))], [0.0, 0.0, np.log(u)],
               [np.log(3), np.log(0.3), np.log(u)]):
        r = minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    c, d, s = np.exp(best.x)
    Su = stats.burr12.sf(u, c, d, 0, s)
    lp = lambda z: stats.burr12.logpdf(z, c, d, 0, s) - np.log(Su)
    cdf = lambda z: 1 - stats.burr12.sf(z, c, d, 0, s) / Su
    cy = lambda y: cdf(np.exp(y))
    return Fitted("Burr XII", 3, dict(c=c, d=d, scale=s, tail_index=c * d), lp, cdf,
                  _grid_sampler(np.log(u), cy, np.log(u) + 120))


# ---------------------------------------------------------------- composite lognormal-Pareto
def _comp_parts(mu, s, th, al):
    F1 = stats.norm.cdf((np.log(th) - mu) / s)
    f1 = stats.norm.pdf((np.log(th) - mu) / s) / (th * s)
    r = (al / th) / (al / th + f1 / F1)          # continuity of the density at theta
    return r, F1


def _comp_logpdf_raw(z, mu, s, th, al):
    r, F1 = _comp_parts(mu, s, th, al)
    z = np.asarray(z, float)
    body = np.log(r) - np.log(F1) + stats.norm.logpdf(np.log(z), mu, s) - np.log(z)
    tail = np.log(1 - r) + np.log(al) + al * np.log(th) - (al + 1) * np.log(z)
    return np.where(z <= th, body, tail)


def _comp_cdf_raw(z, mu, s, th, al):
    r, F1 = _comp_parts(mu, s, th, al)
    z = np.asarray(z, float)
    body = r * stats.norm.cdf((np.log(z) - mu) / s) / F1
    tail = r + (1 - r) * (1 - (th / np.maximum(z, th)) ** al)
    return np.where(z <= th, body, tail)


def fit_composite(x, u):
    def unpack(p):
        return p[0], np.exp(p[1]), u * (1 + np.exp(p[2])), np.exp(p[3])     # theta > u
    def nll(p):
        mu, s, th, al = unpack(p)
        Fu = _comp_cdf_raw(u, mu, s, th, al)
        if not (0 <= Fu < 1):
            return 1e12
        v = _comp_logpdf_raw(x, mu, s, th, al).sum() - len(x) * np.log(1 - Fu)
        return -v if np.isfinite(v) else 1e12
    best = None
    ly = np.log(x)
    for qth in (0.5, 0.7, 0.85, 0.95):
        th0 = np.quantile(x, qth)
        p0 = [ly.mean() - 1, np.log(ly.std()), np.log(th0 / u - 1), np.log(1.5)]
        r = minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    mu, s, th, al = unpack(best.x)
    Fu = float(_comp_cdf_raw(u, mu, s, th, al)); r_, _ = _comp_parts(mu, s, th, al)
    lp = lambda z: _comp_logpdf_raw(z, mu, s, th, al) - np.log(1 - Fu)
    cdf = lambda z: (_comp_cdf_raw(z, mu, s, th, al) - Fu) / (1 - Fu)
    cy = lambda y: cdf(np.exp(y))
    return Fitted("Lognormal-Pareto", 4, dict(mu=mu, sigma=s, theta=th, alpha=al, r=float(r_),
                                              tail_weight=float((1 - r_) / (1 - Fu)), tail_index=al), lp, cdf,
                  _grid_sampler(np.log(u), cy, np.log(u) + 120))


# ---------------------------------------------------------------- goodness of fit
def gof(m, x):
    """Log-likelihood, AIC, BIC and the Kolmogorov-Smirnov distance (exact with tied observations:
    both data sets are rounded, so the supremum is taken over left and right limits of the ECDF)."""
    xs = np.sort(x); n = len(xs)
    v, cnt = np.unique(xs, return_counts=True)
    F = m.cdf(v)
    right = np.cumsum(cnt) / n; left = right - cnt / n
    ks = float(np.max(np.maximum(np.abs(right - F), np.abs(left - F))))
    ll = float(np.sum(m.logpdf(xs)))
    return dict(loglik=ll, AIC=2 * m.k - 2 * ll, BIC=float(np.log(n) * m.k - 2 * ll), KS=ks)


# ---------------------------------------------------------------- FFT-based maximum likelihood
def _cts_grid(a, C, lam, m, y_lo, y_hi, N):
    """FFT grid for the CTS law covering [y_lo, y_hi] and +-40 standard deviations; returns (centre, h)."""
    sd = np.sqrt(C * G(2 - a) * lam ** (a - 2))
    W = max(40 * sd, (y_hi - m) + 10 * sd, (m - y_lo) + 10 * sd)
    return m, 2 * W / N


def _tempered_nll_factory(y, a_thr, N=2 ** 17):
    def nll(a, C, lam, m):
        if abs(a - 1) < 1e-3 or not (0 < a < 2) or C <= 0 or lam <= 0:
            return 1e12
        c0, h = _cts_grid(a, C, lam, m, a_thr, y.max(), N)
        if not np.isfinite(h) or h <= 0:
            return 1e12
        xg, f, cdf, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), c0, h, N)
        if not np.all(np.isfinite(f)) or cdf[-1] <= 0:
            return 1e12
        Fa = np.interp(a_thr, xg, cdf) / cdf[-1]
        fy = np.interp(y, xg, f, left=0.0, right=0.0) / cdf[-1]
        if Fa >= 1 or np.any(fy <= 0):
            return 1e12
        return -(np.sum(np.log(fy)) - len(y) * np.log(1 - Fa))
    return nll


def fit_tempered_ml(x, u, start, profile=True, lam_grid=np.round(np.arange(0.5, 2.51, 0.1), 2)):
    """Maximum likelihood for the log-tempered-stable law observed above u. The density is the FFT inversion
    of the characteristic function (N = 2^17), linearly interpolated at the log-losses.
    profile=True: because the likelihood has a flat ridge in (alpha, lambda), lambda is first profiled on a
    grid (alpha, C, m re-estimated; forward and backward warm-start sweeps, best of both), and the best
    profile point is refined without restrictions. profile=False: multi-start Nelder-Mead from `start`."""
    y = np.log(x); a_thr = np.log(u)
    nll = _tempered_nll_factory(y, a_thr)
    un = lambda q: (2 / (1 + np.exp(-q[0])), np.exp(q[1]), np.exp(q[2]), q[3])
    to_q = lambda a, C, lam, m: [np.log(a / (2 - a)), np.log(C), np.log(max(lam, 1e-3)), m]
    prof = None
    starts = [to_q(*s_) for s_ in start]
    if profile:
        unf = lambda p, lam: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), lam, p[2])
        a0, C0, _, m0 = start[0]
        fixed = lambda p_, lam: minimize(lambda p: nll(*unf(p, lam)), p_, method="Nelder-Mead",
                                         options=dict(xatol=1e-6, fatol=1e-8, maxiter=3000))
        res = {float(l): None for l in lam_grid}
        for order in (list(lam_grid), list(lam_grid)[::-1]):
            warm = [np.log(a0 / (2 - a0)), np.log(C0), m0]
            for lam in order:
                cands = [fixed(warm, lam)]
                if res[float(lam)] is None:              # both sides of the singular point alpha = 1
                    cands.append(fixed([np.log(0.5 / 1.5), np.log(C0), m0 + 0.5], lam))
                    cands.append(fixed([np.log(1.5 / 0.5), np.log(C0), m0 - 0.3], lam))
                r = min(cands, key=lambda z: z.fun)
                if res[float(lam)] is None or r.fun < res[float(lam)].fun:
                    res[float(lam)] = r
                warm = list(res[float(lam)].x)
        prof = []
        for lam in lam_grid:
            a, C, _, m = unf(res[float(lam)].x, lam)
            prof.append(dict(lam=float(lam), alpha=a, C=C, m=m, loglik=-res[float(lam)].fun))
        p = max(prof, key=lambda z: z["loglik"])
        starts.insert(0, to_q(p["alpha"], p["C"], p["lam"], p["m"]))
    best = None
    for q0 in starts:
        r = minimize(lambda q: nll(*un(q)), q0, method="Nelder-Mead",
                     options=dict(xatol=1e-8, fatol=1e-10, maxiter=8000))
        if best is None or r.fun < best.fun:
            best = r
    for _ in range(3):
        r = minimize(lambda q: nll(*un(q)), best.x, method="Nelder-Mead",
                     options=dict(xatol=1e-8, fatol=1e-10, maxiter=8000))
        if r.fun > best.fun - 1e-6:
            break
        best = r
    a, C, lam, m = un(best.x)
    extra = dict(loglik_fft=-best.fun)
    if prof is not None:
        ll = max(-best.fun, max(z["loglik"] for z in prof))
        ok = [z["lam"] for z in prof if 2 * (ll - z["loglik"]) <= 3.841]
        extra.update(profile=prof, lr_interval=[min(ok), max(ok)] if ok else None)
    c0, h = _cts_grid(a, C, lam, m, a_thr, np.log(x).max(), 2 ** 18)
    xg, f, cdf, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), c0, h)
    return _fft_fitted("Log-tempered-stable (ML)", 4, dict(alpha=a, C=C, lam=lam, m=m), xg, f, cdf, u, extra)


def fit_stable_ml(x, u, start):
    """Maximum likelihood for the log-stable law observed above u (FFT density)."""
    y = np.log(x); a_thr = np.log(u)
    un = lambda p: (0.2 + 1.8 / (1 + np.exp(-p[0])), np.tanh(p[1]), np.exp(p[2]), p[3])
    def nll(p):
        a, b, g, d = un(p)
        xg, f, cdf, _ = fft_density((a, b, g, d), N=2 ** 16, h=0.005 * g)
        Fa = np.interp(a_thr, xg, cdf) / cdf[-1]
        fy = np.interp(y, xg, f) / cdf[-1]
        if Fa >= 1 or np.any(fy <= 0):
            return 1e12
        return -(np.sum(np.log(fy)) - len(y) * np.log(1 - Fa))
    a, b, g, d = start
    best = None
    for db in (0.0, -1.0):
        p0 = [np.log((a - 0.2) / (2 - a + 1e-6)), np.arctanh(np.clip(b, -0.995, 0.995)) + db, np.log(g), d]
        r = minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=6000))
        if best is None or r.fun < best.fun:
            best = r
    th = np.array(un(best.x))
    xg, pdf, cdf, _ = fft_density(th)
    return _fft_fitted("Log-stable (ML)", 4, dict(zip("alpha beta gamma delta".split(), th)), xg, pdf, cdf, u,
                       dict(nll=best.fun))
