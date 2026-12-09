"""Figure for the benchmark section: exceedance probabilities (top) and profile log-likelihood of lambda (bottom)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = os.environ.get("BENCH_OUT", ".")
D = {k: json.load(open(os.path.join(SRC, f"results_bench_{k}.json"))) for k in ("danish", "norwegian")}
STY = [("Lognormal", "Lognormal", "#c55a11", "^", "--"), ("GPD", "GPD", "#7f7f7f", "v", ":"),
       ("Burr XII", "Burr XII", "#9467bd", "P", ":"), ("Lognormal-Pareto", "Lognormal-Pareto", "#8c564b", "X", ":"),
       ("Log-stable (CECF)", "Log-stable (CECF)", "#2e75b6", "D", "-"),
       ("Log-tempered-stable (ML)", "Log-tempered-stable (ML)", "#2a9d8f", "s", "-")]

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for j, (key, title) in enumerate((("danish", "Danish fire"), ("norwegian", "Norwegian fire"))):
    d = D[key]; ps = sorted(d["tail_thresholds"], key=float); thr = [d["tail_thresholds"][p] for p in ps]
    a = ax[0, j]
    a.loglog(thr, [d["tail_empirical"][p] for p in ps], "o-", color="black", label="Empirical", lw=2)
    for m, lab, c, mk, ls in STY:
        a.loglog(thr, [d["models"][m]["tail"][p] for p in ps], marker=mk, color=c, ls=ls, label=lab)
    a.set_title(f"{title}: upper-tail exceedance probabilities"); a.set_xlabel("loss threshold x")
    a.set_ylabel(r"$P(X>x\mid X\geq u)$")
    b = ax[1, j]
    pr = d["models"]["Log-tempered-stable (ML)"]["extra"]["profile"]
    lam = np.array([p["lam"] for p in pr]); ll = np.array([p["loglik"] for p in pr])
    ll = ll - ll.max()
    b.plot(lam, ll, "s-", color="#2a9d8f", label="profile log-likelihood")
    b.axhline(-3.841 / 2, color="grey", ls="--", lw=1, label="95% likelihood-ratio cut-off")
    for k, c in (("200", "#c55a11"), ("500", "#9467bd")):
        b.axvline(d["hill"][k], color=c, ls=":", lw=1.5, label=f"Hill, k={k}")
    b.axvline(1 / d["models"]["GPD"]["params"]["xi"], color="#7f7f7f", ls="-.", lw=1.2, label="GPD 1/ξ")
    b.set_ylim(max(ll.min(), -15), 1); b.set_xlabel(r"tempering parameter $\lambda$ (tail index of X)")
    b.set_ylabel("log-likelihood (max = 0)"); b.set_title(f"{title}: profile log-likelihood of λ")
for a in ax.ravel():
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
ax[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(SRC, "fig_bench.png"), dpi=200, transparent=True, bbox_inches="tight")
print("ok")
