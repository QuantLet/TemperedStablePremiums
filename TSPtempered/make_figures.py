"""Redraws fig_fit, fig_limit and fig_tail_tempered from saved results (no re-estimation).
Transparent background, legends below the axes."""
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_premiums import fft_density, Sampler

LEG = dict(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
SAVE = dict(dpi=200, transparent=True, bbox_inches="tight")
r = json.load(open("results.json")); o = json.load(open("results_tempered_final.json"))
y = np.log(pd.read_csv("danish.csv")["loss"].to_numpy(float))
clean = lambda a: [a.spines[s].set_visible(False) for s in ("top", "right")]

# --- fig_fit: densities and tail
x, pdf, cdf, _ = fft_density(r["kogon_williams"]); st = Sampler(x, cdf, 0.0)
xc, pc, cc, _ = fft_density(r["cecf"]); stc = Sampler(xc, cc, 0.0)
mu, sd = r["gauss"]; Fg0 = stats.norm.cdf(0, mu, sd)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].hist(y, bins=80, density=True, color="#d9d9d9", edgecolor="white", label="Danish log-losses")
m = (x >= 0) & (x <= 6); mc = (xc >= 0) & (xc <= 6); gx = np.linspace(0, 6, 600)
ax[0].plot(x[m], pdf[m] / (1 - st.mass_below), color="#1f4e79", lw=2, label="Log-stable (FFT, KW)")
ax[0].plot(xc[mc], pc[mc] / (1 - stc.mass_below), color="#2e75b6", lw=1.5, ls=":", label="Log-stable (FFT, CECF)")
ax[0].plot(gx, stats.norm.pdf(gx, mu, sd) / (1 - Fg0), color="#c55a11", lw=2, ls="--", label="Gaussian (lognormal)")
ax[0].set_xlabel("log loss (log million DKK)"); ax[0].set_ylabel("density")
ax[0].set_title("Threshold-conditional density"); ax[0].legend(ncol=2, **LEG)
tail = r["tail"]; ps = sorted(tail, key=float); th = [tail[p]["threshold"] for p in ps]
for key, lab, c, mk in [("empirical", "Empirical", "black", "o"), ("stable", "Log-stable (KW)", "#1f4e79", "s"),
                        ("stable_cecf", "Log-stable (CECF)", "#2e75b6", "D"), ("lognormal", "Lognormal", "#c55a11", "^")]:
    ax[1].loglog(th, [tail[p][key] for p in ps], marker=mk, color=c, label=lab)
ax[1].set_xlabel("loss threshold (million DKK)"); ax[1].set_ylabel("P(X > x)")
ax[1].set_title("Upper-tail exceedance probabilities"); ax[1].legend(ncol=2, **LEG)
[clean(a) for a in ax]; fig.tight_layout(); fig.savefig("fig_fit.png", **SAVE)

# --- fig_limit: net premium vs payment limit
fig, ax = plt.subplots(figsize=(6, 4.2))
keys = list(r["premiums"]); Lv = [float(k.split("=")[1].rstrip(")")) for k in keys]
for nm, c, ls_ in [("Empirical", "black", "-"), ("Log-stable", "#1f4e79", "-"), ("Lognormal", "#c55a11", "--")]:
    ax.plot(Lv, [r["premiums"][k][nm]["Net"] for k in keys], marker="o", color=c, ls=ls_,
            label="Log-stable (KW)" if nm == "Log-stable" else nm)
ax.plot(Lv, [r["premiums_cecf"][k.split(" ")[0]]["Net"] for k in keys], marker="D", color="#2e75b6", label="Log-stable (CECF)")
ax.plot(Lv, [o["premiums"][k.split(" ")[0]]["Net"] for k in keys], marker="s", color="#2a9d8f", label="Log-tempered-stable")
ax.set_xscale("log"); ax.set_xlabel("payment limit L (million DKK)"); ax.set_ylabel("net premium E[min(X,L)]")
ax.legend(ncol=3, **LEG); clean(ax); fig.tight_layout(); fig.savefig("fig_limit.png", **SAVE)

# --- fig_tail_tempered
t2 = o["tail"]; ps = sorted(t2, key=float); thr = [t2[p]["threshold"] for p in ps]
fig, ax = plt.subplots(figsize=(6, 4.2))
for key, lab, c, mk in [("empirical", "Empirical", "black", "o"), ("stable_cecf", "Log-stable", "#2e75b6", "D"),
                        ("tempered", "Log-tempered-stable", "#2a9d8f", "s"), ("lognormal", "Lognormal", "#c55a11", "^")]:
    ax.loglog(thr, [t2[p][key] for p in ps], marker=mk, color=c, label=lab)
ax.set_xlabel("loss threshold (million DKK)"); ax.set_ylabel("P(X > x)")
ax.legend(ncol=2, **LEG); clean(ax); fig.tight_layout(); fig.savefig("fig_tail_tempered.png", **SAVE)
print("figures written")
