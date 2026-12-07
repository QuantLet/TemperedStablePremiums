"""
Alpha-stable (log-stable) severity model and Monte Carlo insurance premiums.

Pipeline (Section 5 of the ArtVP draft):
  1. McCulloch (1986) quantile estimator      -> initial values
  2. Kogon-Williams (1998) regression (ECF)   -> final S1 parameters
  3. FFT inversion of the characteristic fn   -> density / CDF on a grid
  4. Monte Carlo (inverse FFT-CDF)            -> premiums under 8 principles

Usage:
  python stable_premiums.py danish.csv           # real data (column 'loss')
  python stable_premiums.py --demo                # synthetic check
"""
import sys, json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy import stats

PI = np.pi

# ---------------------------------------------------------------------------
# 1. McCulloch tables (from cod_3.docx; row alpha=0.9 of phi5 fixed: it was
#    shifted by one column in the SAS listing)
# ---------------------------------------------------------------------------
NA = np.array([2.439, 2.5, 2.6, 2.7, 2.8, 3.0, 3.2, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 25.0])
NB = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
PHI1_ALPHA = np.array([
    [2.000, 2.000, 2.000, 2.000, 2.000, 2.000, 2.000],
    [1.916, 1.924, 1.924, 1.924, 1.924, 1.924, 1.924],
    [1.808, 1.813, 1.829, 1.829, 1.829, 1.829, 1.829],
    [1.729, 1.730, 1.737, 1.745, 1.745, 1.745, 1.745],
    [1.664, 1.663, 1.663, 1.668, 1.676, 1.676, 1.676],
    [1.563, 1.560, 1.553, 1.548, 1.547, 1.547, 1.547],
    [1.484, 1.480, 1.471, 1.460, 1.448, 1.438, 1.438],
    [1.391, 1.386, 1.378, 1.364, 1.337, 1.318, 1.318],
    [1.279, 1.273, 1.266, 1.250, 1.210, 1.184, 1.150],
    [1.128, 1.121, 1.114, 1.101, 1.067, 1.027, 0.973],
    [1.029, 1.021, 1.014, 1.004, 0.974, 0.935, 0.874],
    [0.896, 0.892, 0.887, 0.883, 0.855, 0.823, 0.769],
    [0.818, 0.812, 0.806, 0.801, 0.780, 0.756, 0.691],
    [0.698, 0.695, 0.692, 0.689, 0.676, 0.656, 0.595],
    [0.593, 0.590, 0.588, 0.586, 0.579, 0.563, 0.513]])
PHI2_BETA = np.array([
    [0.0, 2.160, 1.000, 1.000, 1.000, 1.000, 1.000],
    [0.0, 1.592, 3.390, 1.000, 1.000, 1.000, 1.000],
    [0.0, 0.759, 1.800, 1.000, 1.000, 1.000, 1.000],
    [0.0, 0.482, 1.048, 1.694, 1.000, 1.000, 1.000],
    [0.0, 0.360, 0.760, 1.232, 2.229, 1.000, 1.000],
    [0.0, 0.253, 0.518, 0.823, 1.575, 1.000, 1.000],
    [0.0, 0.203, 0.410, 0.632, 1.244, 1.906, 1.000],
    [0.0, 0.165, 0.332, 0.499, 0.943, 1.560, 1.000],
    [0.0, 0.136, 0.271, 0.404, 0.689, 1.230, 2.195],
    [0.0, 0.109, 0.216, 0.323, 0.539, 0.827, 1.917],
    [0.0, 0.096, 0.190, 0.284, 0.472, 0.693, 1.759],
    [0.0, 0.082, 0.163, 0.243, 0.412, 0.601, 1.596],
    [0.0, 0.074, 0.174, 0.220, 0.377, 0.546, 1.482],
    [0.0, 0.064, 0.128, 0.191, 0.330, 0.478, 1.362],
    [0.0, 0.056, 0.112, 0.167, 0.285, 0.428, 1.274]])
GA = np.round(np.arange(0.5, 2.01, 0.1), 1)
GB = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
PHI3 = np.array([
    [2.588, 3.073, 4.534, 6.636, 9.144], [2.337, 2.635, 3.542, 4.808, 6.247],
    [2.189, 2.392, 3.004, 3.844, 4.775], [2.098, 2.244, 2.676, 3.265, 3.912],
    [2.040, 2.149, 2.461, 2.886, 3.356], [2.000, 2.085, 2.311, 2.624, 2.973],
    [1.980, 2.040, 2.205, 2.435, 2.696], [1.965, 2.007, 2.125, 2.294, 2.491],
    [1.955, 1.984, 2.067, 2.188, 2.333], [1.946, 1.967, 2.022, 2.106, 2.211],
    [1.939, 1.952, 1.988, 2.045, 2.116], [1.933, 1.940, 1.962, 1.997, 2.043],
    [1.927, 1.930, 1.943, 1.961, 1.987], [1.921, 1.922, 1.927, 1.936, 1.947],
    [1.914, 1.915, 1.916, 1.918, 1.921], [1.908, 1.908, 1.908, 1.908, 1.908]])
PHI5 = np.array([
    [0, -0.061, -0.279, -0.659, -1.198], [0, -0.078, -0.272, -0.581, -0.997],
    [0, -0.089, -0.262, -0.520, -0.853], [0, -0.096, -0.250, -0.469, -0.742],
    [0, -0.099, -0.237, -0.424, -0.652], [0, -0.098, -0.223, -0.383, -0.576],
    [0, -0.095, -0.208, -0.346, -0.508], [0, -0.090, -0.192, -0.310, -0.447],
    [0, -0.084, -0.173, -0.276, -0.390], [0, -0.075, -0.154, -0.241, -0.335],
    [0, -0.066, -0.134, -0.206, -0.283], [0, -0.056, -0.111, -0.170, -0.232],
    [0, -0.043, -0.088, -0.132, -0.179], [0, -0.030, -0.061, -0.092, -0.123],
    [0, -0.017, -0.032, -0.049, -0.064], [0, 0, 0, 0, 0]])

_ia = RegularGridInterpolator((NA, NB), PHI1_ALPHA)
_ib = RegularGridInterpolator((NA, NB), PHI2_BETA)
_i3 = RegularGridInterpolator((GA, GB), PHI3)
_i5 = RegularGridInterpolator((GA, GB), PHI5)


def mcculloch(x):
    """McCulloch (1986). Returns S1 parameters (alpha, beta, gamma, delta)."""
    q05, q25, q50, q75, q95 = np.quantile(x, [.05, .25, .5, .75, .95])
    na = (q95 - q05) / (q75 - q25)
    nb = (q95 + q05 - 2 * q50) / (q95 - q05)
    pt = (np.clip(na, NA[0], NA[-1]), np.clip(abs(nb), 0, 1))
    alpha = 2.0 if na < NA[0] else float(_ia(pt))
    beta = float(np.sign(nb) * min(float(_ib(pt)), 1.0))
    pt2 = (np.clip(alpha, 0.5, 2.0), abs(beta))
    gamma = (q75 - q25) / float(_i3(pt2))
    zeta = q50 + gamma * np.sign(beta) * float(_i5(pt2))       # S0 location
    delta = zeta if alpha == 1 else zeta - beta * gamma * np.tan(PI * alpha / 2)
    return np.array([alpha, beta, gamma, delta])


# ---------------------------------------------------------------------------
# 2. Kogon-Williams (1998) regression estimator, iterated (Borak et al. 2005)
# ---------------------------------------------------------------------------
def kogon_williams(x, init=None, tol=1e-8, maxiter=100):
    """Returns S1 parameters and the number of iterations."""
    a, b, g, d1 = mcculloch(x) if init is None else init
    a = min(max(a, 0.1), 2.0)
    d0 = d1 + b * g * np.tan(PI * a / 2)                         # S0 location
    u = 0.1 + 0.1 * np.arange(10)
    for it in range(1, maxiter + 1):
        xs = (x - d0) / g
        ecf = np.exp(1j * np.outer(u, xs)).mean(axis=1)
        # (i) alpha and scale from the modulus
        yk = np.log(-np.log(np.abs(ecf)))
        A = np.column_stack([np.ones(10), np.log(u)])
        c0, a1 = np.linalg.lstsq(A, yk, rcond=None)[0]
        a1 = min(max(a1, 0.1), 2.0)
        g1 = np.exp(c0 / a1)
        # (ii) beta and location from the phase (S0 form)
        zk = np.angle(ecf)
        vk = g1 * u * (np.abs(g1 * u) ** (a1 - 1) - 1) * np.tan(PI * a1 / 2)
        b1, dd = np.linalg.lstsq(np.column_stack([vk, u]), zk, rcond=None)[0]
        b1 = float(np.clip(b1, -1, 1))
        g_new, d0_new = g * g1, d0 + g * dd
        err = (a1 - a) ** 2 + (b1 - b) ** 2 + (g_new - g) ** 2 + (d0_new - d0) ** 2
        a, b, g, d0 = a1, b1, g_new, d0_new
        if err < tol:
            break
    delta = d0 - b * g * np.tan(PI * a / 2)
    return np.array([a, b, g, delta]), it


# ---------------------------------------------------------------------------
# 3. FFT density and CDF (S1 characteristic function)
# ---------------------------------------------------------------------------
def cf_s1(t, a, b, g, d):
    t = np.asarray(t, float)
    at = np.abs(t)
    if abs(a - 1) > 1e-12:
        w = np.tan(PI * a / 2)
        return np.exp(-(g * at) ** a * (1 - 1j * b * np.sign(t) * w) + 1j * d * t)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(at > 0, np.log(at), 0.0)
    return np.exp(-g * at * (1 + 1j * b * 2 / PI * np.sign(t) * lg) + 1j * d * t)


def fft_density(theta, N=2 ** 18, h=None, center=None):
    """Density of S1(theta) on x_k = center + (k - N/2) h, k = 0..N-1,
    via the discretised Fourier inversion (Menn & Rachev 2006 / ArtVP eq. 11)."""
    a, b, g, d = theta
    h = 0.002 * g if h is None else h
    center = d if center is None else center
    k = np.arange(N)
    s = 1.0 / (h * N)                                   # frequency step
    t = 2 * PI * s * (k - N / 2)
    sign = (-1.0) ** k
    phi = cf_s1(t, a, b, g, d) * np.exp(-1j * t * center)   # recentre
    f = s * sign * np.fft.fft(sign * phi)
    x = center + (k - N / 2) * h
    pdf = np.real(f)
    neg = pdf < 0
    pdf[neg] = 0.0                                      # round-off only
    cdf = np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * h)])
    return x, pdf, cdf, dict(neg_mass=float(-np.real(f)[neg].sum() * h),
                             total_mass=float(cdf[-1]))


# ---------------------------------------------------------------------------
# 4. Monte Carlo premiums
# ---------------------------------------------------------------------------
def premiums(z, a_ev=0.2, a_var=0.2, a_sd=0.2, a_exp=0.01, a_ess=0.01, eps=(0.95, 0.99)):
    m, v = z.mean(), z.var()
    out = {
        "Net": m,
        "Expected value": (1 + a_ev) * m,
        "Variance": m + a_var * v,
        "Standard deviation": m + a_sd * np.sqrt(v),
        "Exponential": np.log(np.mean(np.exp(a_exp * z))) / a_exp,
        "Mean value (v=x^2)": np.sqrt(np.mean(z ** 2)),
    }
    for e in eps:
        out[f"Percentile {int(e*100)}%"] = np.quantile(z, e, method="inverted_cdf")
    w = np.exp(a_ess * z)
    out["Esscher"] = np.mean(z * w) / np.mean(w)
    return out


class Sampler:
    """Inverse-CDF sampler from an FFT grid, conditional on Y >= y_min."""

    def __init__(self, x, cdf, y_min=-np.inf):
        cdf = cdf / cdf[-1]
        F0 = np.interp(y_min, x, cdf) if np.isfinite(y_min) else 0.0
        keep = x >= y_min if np.isfinite(y_min) else np.ones_like(x, bool)
        self.x = np.concatenate([[y_min], x[keep]]) if np.isfinite(y_min) else x
        c = np.concatenate([[F0], cdf[keep]]) if np.isfinite(y_min) else cdf
        self.c = (c - F0) / (1 - F0)
        self.c, idx = np.unique(self.c, return_index=True)  # strictly increasing
        self.x = self.x[idx]
        self.mass_below = F0

    def cdf(self, y):
        return np.interp(y, self.x, self.c, left=0.0, right=1.0)

    def ppf(self, u):
        return np.interp(u, self.c, self.x)


def limited_mc(sampler, L, n, rng):
    """Z = min(exp(Y), L); tail mass beyond log L is sent to L (never resampled)."""
    u = rng.random(n)
    pL = sampler.cdf(np.log(L))
    y = sampler.ppf(np.minimum(u, pL))
    return np.where(u > pL, L, np.minimum(np.exp(y), L))


def limited_exact(sampler, L, n_grid=200001):
    """Deterministic check: moments of Z by integrating the survival function."""
    z = np.linspace(0, L, n_grid)
    S = 1 - sampler.cdf(np.log(np.maximum(z, 1e-300)))
    EZ = np.trapezoid(S, z)
    EZ2 = np.trapezoid(2 * z * S, z)
    return EZ, EZ2


def truncnorm_mle(y, a):
    """MLE of N(mu, sd) for data observed only above a (lognormal conditional on X>=u)."""
    from scipy.optimize import minimize
    def nll(p):
        m, s_ = p[0], np.exp(p[1])
        return -(stats.norm.logpdf(y, m, s_).sum() - len(y) * stats.norm.logsf(a, m, s_))
    r = minimize(nll, [y.mean(), np.log(y.std())], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-10))
    return float(r.x[0]), float(np.exp(r.x[1]))


# ---------------------------------------------------------------------------
def run(y, label, u_thr, L_levels, n_sim=1_000_000, seeds=range(10), out=None):
    res = {"label": label, "n": int(len(y))}
    th_mc = mcculloch(y)
    th_kw, it = kogon_williams(y)
    res["mcculloch"] = th_mc.tolist()
    res["kogon_williams"] = th_kw.tolist()
    res["kw_iter"] = it
    mu, sd = truncnorm_mle(y, np.log(u_thr))
    res["gauss"] = [mu, sd]
    res["gauss_moments"] = [float(y.mean()), float(y.std(ddof=1))]

    x, pdf, cdf, diag = fft_density(th_kw)
    res["fft_diag"] = diag
    # validate FFT against scipy's numerical integration at a few points
    chk = np.linspace(th_kw[3] - 3 * th_kw[2], th_kw[3] + 8 * th_kw[2], 7)
    ref = stats.levy_stable.pdf(chk, th_kw[0], th_kw[1], loc=th_kw[3], scale=th_kw[2])
    res["fft_vs_scipy_maxabs"] = float(np.max(np.abs(np.interp(chk, x, pdf) - ref)))

    a_thr = np.log(u_thr)
    st = Sampler(x, cdf, y_min=a_thr)
    gx = np.linspace(a_thr - 10 * sd, mu + 60 * sd, 400001)
    gs = Sampler(gx, stats.norm.cdf(gx, mu, sd), y_min=a_thr)
    res["P(Y<log u) stable"] = st.mass_below
    res["P(Y<log u) gauss"] = gs.mass_below

    # goodness of fit of the threshold-conditional models
    ys = np.sort(y)
    emp = np.arange(1, len(ys) + 1) / len(ys)
    for nm, smp in [("stable", st), ("gauss", gs)]:
        F = smp.cdf(ys)
        res[f"KS {nm}"] = float(np.max(np.maximum(np.abs(emp - F), np.abs(emp - 1 / len(ys) - F))))

    X = np.exp(y)
    res["premiums"] = {}
    for Lname, L in L_levels.items():
        block = {}
        zemp = np.minimum(X, L)
        block["Empirical"] = {k: float(v) for k, v in premiums(zemp).items()}
        for nm, smp in [("Log-stable", st), ("Lognormal", gs)]:
            runs = []
            for s in seeds:
                rng = np.random.default_rng(1000 + s)
                runs.append(premiums(limited_mc(smp, L, n_sim, rng)))
            keys = runs[0].keys()
            block[nm] = {k: float(np.mean([r[k] for r in runs])) for k in keys}
            block[nm + " sd"] = {k: float(np.std([r[k] for r in runs], ddof=1)) for k in keys}
            EZ, EZ2 = limited_exact(smp, L)
            block[nm + " exact"] = {"Net": EZ, "Mean value (v=x^2)": float(np.sqrt(EZ2))}
        res["premiums"][f"{Lname} (L={L:.4f})"] = block
    return res, (x, pdf, st, gs)


def estimator_study(theta, n, R=500, seed=7):
    """Monte Carlo study of the McCulloch and Kogon-Williams estimators."""
    rng = np.random.default_rng(seed)
    a, b, g, d = theta
    est = {"McCulloch": [], "Kogon-Williams": []}
    for r in range(R):
        s = stats.levy_stable.rvs(a, b, loc=d, scale=g, size=n, random_state=rng)
        est["McCulloch"].append(mcculloch(s))
        est["Kogon-Williams"].append(kogon_williams(s)[0])
    out = {}
    for k, v in est.items():
        v = np.array(v)
        out[k] = {"mean": v.mean(0).tolist(), "bias": (v.mean(0) - theta).tolist(),
                  "rmse": np.sqrt(((v - theta) ** 2).mean(0)).tolist()}
    return out



# ---------------------------------------------------------------------------
# 5. Robustness: threshold-conditional ECF refinement (Draft 2 idea)
# ---------------------------------------------------------------------------
def cecf_fit(y, a_thr, init, n_freq=10):
    """Minimise sum_k |ECF(t_k) - phi_u(t_k; theta)|^2, phi_u = CF of Y | Y>=a_thr."""
    from scipy.optimize import minimize
    g0 = init[2]
    t = 0.1 * np.arange(1, n_freq + 1) / g0
    ecf = np.exp(1j * np.outer(t, y)).mean(axis=1)

    def unpack(p):
        a = 0.2 + 1.8 / (1 + np.exp(-p[0]))
        b = np.tanh(p[1])
        return np.array([a, b, np.exp(p[2]), p[3]])

    def obj(p):
        th = unpack(p)
        x, pdf, cdf, _ = fft_density(th, N=2 ** 15, h=0.01 * th[2])
        m = x >= a_thr
        w = pdf[m]
        S = w.sum()
        if S <= 1e-12:
            return 1e3
        phi = (np.exp(1j * np.outer(t, x[m])) @ w) / S
        return float(np.sum(np.abs(ecf - phi) ** 2))

    a, b, g, d = init
    p0 = [np.log((a - 0.2) / (2 - a + 1e-6)), np.arctanh(np.clip(b, -0.995, 0.995)), np.log(g), d]
    best = None
    for da in (0, -0.5, 0.5):
        for db in (0, -0.5):
            r = minimize(obj, np.array(p0) + [da, db, 0, 0], method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-12, maxiter=4000, maxfev=8000))
            if best is None or r.fun < best.fun:
                best = r
    return unpack(best.x), best.fun


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        true = np.array([1.75, 0.9, 0.5, 0.3])
        rng = np.random.default_rng(1)
        y = stats.levy_stable.rvs(*true[:2], loc=true[3], scale=true[2], size=2167, random_state=rng)
        y = y[y >= 0]
        print("true", true)
        print("McCulloch", mcculloch(y))
        print("KW", kogon_williams(y))
    else:
        import pandas as pd
        loss = pd.read_csv(sys.argv[1])["loss"].to_numpy(float)
        y = np.log(loss)
        Ls = {f"q{p}": float(np.quantile(loss, p / 100, method="inverted_cdf"))
              for p in (95, 99, 99.5, 99.9)}
        Ls["max"] = float(loss.max())
        res, _ = run(y, "Danish fire, log-losses", 1.0, Ls)
        res["estimator_study"] = estimator_study(np.array(res["kogon_williams"]), len(y))
        json.dump(res, open("results.json", "w"), indent=2)
        print(json.dumps(res, indent=1)[:4000])
