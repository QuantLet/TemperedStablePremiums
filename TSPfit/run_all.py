"""Runs every simulation for Section 6 and writes results.json + figures."""
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_premiums import *

loss = pd.read_csv("danish.csv")["loss"].to_numpy(float)
y = np.log(loss)
Ls = {f"q{p}": float(np.quantile(loss, p / 100, method="inverted_cdf")) for p in (95, 99, 99.5, 99.9)}
Ls["max"] = float(loss.max())

def ks(smp, data):
    d = np.sort(data); n = len(d); e = np.arange(1, n + 1) / n; F = smp.cdf(d)
    return float(np.max(np.maximum(abs(e - F), abs(e - 1 / n - F))))

desc = dict(n=len(loss), mean=loss.mean(), median=np.median(loss), sd=loss.std(ddof=1),
            skew=stats.skew(loss), kurt=stats.kurtosis(loss, fisher=False), max=loss.max(),
            mean_log=y.mean(), sd_log=y.std(ddof=1), skew_log=stats.skew(y),
            kurt_log=stats.kurtosis(y, fisher=False), L=Ls)

# ---- main: KW on log-losses -------------------------------------------------
res, (x, pdf, st, gs) = run(y, "Danish log-losses (KW)", 1.0, Ls)
res["desc"] = {k: (float(v) if not isinstance(v, dict) else v) for k, v in desc.items()}
print("KW:", res["kogon_williams"], "KS", res["KS stable"], res["KS gauss"])

# tail calibration
tail = {}
for p in (90, 95, 97.5, 99, 99.5, 99.9):
    q = float(np.quantile(loss, p / 100, method="inverted_cdf"))
    tail[str(p)] = dict(threshold=q, empirical=float(np.mean(loss > q)),
                        stable=float(1 - st.cdf(np.log(q))), lognormal=float(1 - gs.cdf(np.log(q))))
res["tail"] = tail

# ---- robustness: conditional-ECF refinement --------------------------------
th_c, qobj = cecf_fit(y, 0.0, np.array(res["kogon_williams"]))
xc, pc, cc, _ = fft_density(th_c)
stc = Sampler(xc, cc, 0.0)
res["cecf"] = th_c.tolist(); res["cecf_obj"] = qobj; res["KS cecf"] = ks(stc, y)
res["premiums_cecf"] = {}
for Ln, L in Ls.items():
    runs = [premiums(limited_mc(stc, L, 1_000_000, np.random.default_rng(1000 + s))) for s in range(10)]
    res["premiums_cecf"][Ln] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
for p in tail:
    tail[p]["stable_cecf"] = float(1 - stc.cdf(np.log(tail[p]["threshold"])))
print("CECF:", th_c, "KS", res["KS cecf"])

# ---- appendix: stable fitted directly to raw losses -------------------------
th_raw_mc = mcculloch(loss)
th_raw, _ = kogon_williams(loss)
xr, pr, cr, dr = fft_density(th_raw)
rs = Sampler(xr, cr, 1.0)          # condition on X >= 1, on the raw scale
L = Ls["q99.5"]
zr = []
for s in range(10):
    rng = np.random.default_rng(1000 + s); u = rng.random(1_000_000); pL = rs.cdf(L)
    zr.append(premiums(np.where(u > pL, L, np.minimum(rs.ppf(np.minimum(u, pL)), L))))
res["raw"] = dict(mcculloch=th_raw_mc.tolist(), kogon_williams=th_raw.tolist(),
                  P_negative=float(np.interp(0, xr, cr)), P_below_1=float(rs.mass_below),
                  KS=ks(rs, loss), grid_max=float(xr[-1]),
                  premiums_q995={k: float(np.mean([r[k] for r in zr])) for k in zr[0]})
print("raw:", th_raw)

# ---- estimator Monte Carlo study ------------------------------------------
res["estimator_study"] = estimator_study(np.array(res["kogon_williams"]), len(y), R=500)

json.dump(res, open("results.json", "w"), indent=2, default=float)

# ---- figures ---------------------------------------------------------------
a, b, g, d = res["kogon_williams"]; mu, sd = res["gauss"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(y, bins=80, density=True, color="#d9d9d9", edgecolor="white", label="Danish log-losses")
m = (x >= 0) & (x <= 6)
ax[0].plot(x[m], pdf[m] / (1 - st.mass_below), color="#1f4e79", lw=2, label="Log-stable (FFT, KW)")
gx = np.linspace(0, 6, 600)
ax[0].plot(xc[(xc>=0)&(xc<=6)], pc[(xc>=0)&(xc<=6)]/(1-stc.mass_below), color="#2e75b6", lw=1.5, ls=":", label="Log-stable (FFT, CECF)")
ax[0].plot(gx, stats.norm.pdf(gx, mu, sd) / (1 - gs.mass_below), color="#c55a11", lw=2, ls="--",
           label="Gaussian (lognormal)")
ax[0].set_xlabel("log loss (log million DKK)"); ax[0].set_ylabel("density"); ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
ax[0].set_title("Threshold-conditional density")
ps = sorted(tail, key=float)
th = [tail[p]["threshold"] for p in ps]
for key, lab, c, mk in [("empirical", "Empirical", "black", "o"), ("stable", "Log-stable", "#1f4e79", "s"),
                        ("stable_cecf", "Log-stable CECF", "#2e75b6", "D"), ("lognormal", "Lognormal", "#c55a11", "^")]:
    ax[1].loglog(th, [tail[p][key] for p in ps], marker=mk, color=c, label=lab)
ax[1].set_xlabel("loss threshold (million DKK)"); ax[1].set_ylabel("P(X > x)")
ax[1].set_title("Upper-tail exceedance probabilities"); ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
for s in ("top", "right"):
    ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("fig_fit.png", dpi=200, transparent=True, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 4))
Lv = list(Ls.values())
for nm, c, ls_ in [("Empirical", "black", "-"), ("Log-stable", "#1f4e79", "-"), ("Lognormal", "#c55a11", "--")]:
    ax.plot(Lv, [res["premiums"][k][nm]["Net"] for k in res["premiums"]], marker="o", color=c, ls=ls_, label=nm)
ax.set_xscale("log"); ax.set_xlabel("payment limit L (million DKK)"); ax.set_ylabel("net premium E[min(X,L)]")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2); [ax.spines[s].set_visible(False) for s in ("top", "right")]
fig.tight_layout(); fig.savefig("fig_limit.png", dpi=200, transparent=True, bbox_inches="tight")
print("done")
