"""Final log-tempered-stable fit (free 4-parameter CECF from the profile optimum) and premiums."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma as G
from tempered import cf_cts, fft_cf, scale_proxy, ks
from stable_premiums import Sampler, premiums, limited_mc, limited_exact
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

loss = pd.read_csv("danish.csv")["loss"].to_numpy(float); y = np.log(loss)
r = json.load(open("results.json")); pr = json.load(open("results_tempered_profile.json"))
t = np.array(pr["freq"]); ecf = np.exp(1j * np.outer(t, y)).mean(axis=1)

def Q(a, C, lam, m):
    x, f, _, _ = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, 0.01 * scale_proxy(a, C), 2 ** 15)
    w = f[x >= 0]; S = w.sum()
    return 1e3 if S <= 1e-12 else float(np.sum(np.abs(ecf - (np.exp(1j * np.outer(t, x[x >= 0])) @ w) / S) ** 2))

un = lambda p: (2 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), p[3])
best = None
for row in sorted(pr["rows"], key=lambda z: z["Q"])[:4]:          # 4 best profile points as starts
    p0 = [np.log(row["alpha"] / (2 - row["alpha"])), np.log(row["C"]), np.log(max(row["lam"], 1e-3)), row["m"]]
    rr = minimize(lambda p: Q(*un(p)), p0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-14, maxiter=8000))
    if best is None or rr.fun < best.fun: best = rr
a, C, lam, m = un(best.x)
x, f, cdf, neg = fft_cf(lambda tt: cf_cts(tt, a, C, lam, m), m, 0.002 * scale_proxy(a, C))
st = Sampler(x, cdf, 0.0)
EeY = np.exp(m + C * G(-a) * ((lam - 1) ** a - lam ** a + a * lam ** (a - 1))) if lam > 1 else np.inf
lo = x < 0; low = np.trapezoid(np.exp(x[lo]) * np.gradient(cdf, x)[lo], x[lo])
out = dict(params=dict(alpha=a, C=C, lam=lam, m=m), Q=best.fun, Q_stable_same_freq=pr["rows"][0]["Q"],
           KS=ks(st, y), P_below_u=st.mass_below, neg_mass=neg,
           EX_unlimited=float((EeY - low) / (1 - st.mass_below)), mean_sample=float(loss.mean()),
           hill=pr["hill"])
out["tail"] = {p: dict(v, tempered=float(1 - st.cdf(np.log(v["threshold"])))) for p, v in r["tail"].items()}
out["premiums"] = {}
for Ln, L in r["desc"]["L"].items():
    runs = [premiums(limited_mc(st, L, 1_000_000, np.random.default_rng(1000 + s))) for s in range(10)]
    out["premiums"][Ln] = {k: float(np.mean([z[k] for z in runs])) for k in runs[0]}
    out["premiums"][Ln + " sd"] = {k: float(np.std([z[k] for z in runs], ddof=1)) for k in runs[0]}
    out["premiums"][Ln + " exact net"] = float(limited_exact(st, L)[0])
json.dump(out, open("results_tempered_final.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("tail", "premiums")}, indent=1, default=float))

ps = sorted(out["tail"], key=float); thr = [out["tail"][p]["threshold"] for p in ps]
fig, ax = plt.subplots(figsize=(6, 4))
for key, lab, c, mk in [("empirical", "Empirical", "black", "o"), ("stable_cecf", "Log-stable", "#2e75b6", "D"),
                        ("tempered", "Log-tempered-stable", "#2a9d8f", "s"), ("lognormal", "Lognormal", "#c55a11", "^")]:
    ax.loglog(thr, [out["tail"][p][key] for p in ps], marker=mk, color=c, label=lab)
ax.set_xlabel("loss threshold (million DKK)"); ax.set_ylabel("P(X > x)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2); [ax.spines[s].set_visible(False) for s in ("top", "right")]
fig.tight_layout(); fig.savefig("fig_tail_tempered.png", dpi=200, transparent=True, bbox_inches="tight")
