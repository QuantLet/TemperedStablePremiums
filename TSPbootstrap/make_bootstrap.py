"""Bootstrap tables and figures -> section6_bootstrap.tex, fig_boot_*.png"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = json.load(open("bootstrap.json")); R = json.load(open("results.json"))
T = json.load(open("results_tempered_final.json"))
n = len(B)
MODELS = [("Empirical", "Empirical", "black"), ("KW", "Log-stable (KW)", "#7f7f7f"),
          ("StableCECF", "Log-stable (CECF)", "#2e75b6"), ("Tempered", "Log-tempered-stable", "#2a9d8f"),
          ("Lognormal", "Lognormal", "#c55a11")]
PRINC = ["Net", "Variance", "Standard deviation", "Mean value (v=x^2)", "Percentile 99%", "Esscher"]
PLAB = {"Mean value (v=x^2)": "Mean value", "Percentile 99%": "Percentile 99\\%", "Standard deviation": "Std. deviation"}
LIM = {"q99.5": "99.5\\% quantile", "q99.9": "99.9\\% quantile", "max": "maximum"}
ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
full = {  # full-sample point estimates
    "Empirical": lambda L, p: R["premiums"][[k for k in R["premiums"] if k.startswith(L + " ")][0]]["Empirical"][p],
    "KW": lambda L, p: R["premiums"][[k for k in R["premiums"] if k.startswith(L + " ")][0]]["Log-stable"][p],
    "StableCECF": lambda L, p: R["premiums_cecf"][L][p],
    "Tempered": lambda L, p: T["premiums"][L][p],
    "Lognormal": lambda L, p: R["premiums"][[k for k in R["premiums"] if k.startswith(L + " ")][0]]["Lognormal"][p],
}
get = lambda m, L, p: np.array([(b[m] if m == "Empirical" else b[m]["prem"])[L][p] for b in B])

# ---------- parameter table
th = lambda m, i: np.array([b[m]["theta"][i] for b in B])
par_rows = []
for m, lab, names, pt in [("KW", "Log-stable (KW)", [r"\alpha", r"\beta", r"\gamma", r"\delta"], R["kogon_williams"]),
                          ("StableCECF", "Log-stable (CECF)", [r"\alpha", r"\beta", r"\gamma", r"\delta"], R["cecf"]),
                          ("Tempered", "Log-tempered-stable", [r"\alpha", "C", r"\lambda", "m"], list(T["params"].values())),
                          ("Lognormal", "Lognormal", [r"\mu", r"\sigma"], R["gauss"])]:
    for i, nm in enumerate(names):
        v = th(m, i); lo, hi = ci(v)
        par_rows.append(f"{lab if i == 0 else ''} & ${nm}$ & {pt[i]:.4f} & {np.std(v, ddof=1):.4f} & [{lo:.4f}, {hi:.4f}]\\\\")
    par_rows.append(r"\hline")
lam = th("Tempered", 2); EX = np.array([b["Tempered"]["EX"] for b in B]); hill = np.array([b["hill200"] for b in B])
share_mean = np.mean(lam >= 1)

# ---------- premium table
prem_rows = []
for L in ("q99.5", "max"):
    prem_rows.append(r"\multicolumn{6}{l}{\emph{Payment limit: %s}}\\" % LIM[L])
    for p in PRINC:
        cells = []
        for m, _, _ in MODELS:
            lo, hi = ci(get(m, L, p))
            cells.append(f"\\begin{{tabular}}[c]{{@{{}}c@{{}}}}{full[m](L, p):.3f}\\\\[-2pt]\\scriptsize[{lo:.2f}, {hi:.2f}]\\end{{tabular}}")
        prem_rows.append(f"{PLAB.get(p, p)} & " + " & ".join(cells) + "\\\\")
    prem_rows.append(r"\hline")

# coverage-type summary: does model CI contain empirical point estimate?
cover = {}
for m, _, _ in MODELS[1:]:
    hits = tot = 0
    for L in ("q99.5", "q99.9", "max"):
        for p in PRINC:
            lo, hi = ci(get(m, L, p)); e = full["Empirical"](L, p)
            hits += lo <= e <= hi; tot += 1
    cover[m] = (hits, tot)

# ---------- figures
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(lam, bins=40, color="#2a9d8f", alpha=0.8, edgecolor="white", label=r"bootstrap $\hat\lambda$ (tempered)")
ax[0].hist(hill, bins=40, color="#9e9e9e", alpha=0.6, edgecolor="white", label="bootstrap Hill (k=200)")
ax[0].axvline(T["params"]["lam"], color="#1b6b61", lw=2)
ax[0].axvline(1, color="black", ls=":", lw=1); ax[0].text(1.01, ax[0].get_ylim()[1] * 0.9, "finite mean", fontsize=8)
ax[0].set_xlabel("tail index of X"); ax[0].set_ylabel("frequency"); ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=9)
ax[0].set_title("Tail index: tempering parameter vs Hill")
al = th("Tempered", 0)
sc = ax[1].scatter(lam, al, s=8, c="#2a9d8f", alpha=0.6)
ax[1].scatter([T["params"]["lam"]], [T["params"]["alpha"]], c="black", s=40, marker="x", label="full sample")
ax[1].set_xlabel(r"$\hat\lambda$"); ax[1].set_ylabel(r"$\hat\alpha$"); ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
ax[1].set_title(r"Joint bootstrap distribution of $(\hat\lambda,\hat\alpha)$")
for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig("fig_boot_lambda.png", dpi=200, transparent=True, bbox_inches="tight")

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, (L, p) in zip(axes.flat, [("q99.5", "Net"), ("q99.5", "Variance"), ("q99.5", "Esscher"),
                                   ("max", "Net"), ("max", "Variance"), ("max", "Esscher")]):
    for j, (m, lab, c) in enumerate(MODELS):
        lo, hi = ci(get(m, L, p)); pt = full[m](L, p)
        ax.plot([lo, hi], [j, j], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(pt, j, "o", color=c, ms=6)
    e = full["Empirical"](L, p); lo, hi = ci(get("Empirical", L, p))
    ax.axvspan(lo, hi, color="black", alpha=0.07)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([m[1] for m in MODELS] if ax in axes[:, 0] else [])
    ax.invert_yaxis(); ax.set_title(f"{p}, L = {LIM[L].replace(chr(92), '')}", fontsize=10)
    if L == "max" and p != "Net":
        ax.set_xscale("log")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
fig.legend(handles=[Line2D([], [], color="0.3", marker="o", lw=0, label="full-sample premium"),
                    Line2D([], [], color="0.3", lw=2.5, label="95% bootstrap interval"),
                    Patch(color="black", alpha=0.07, label="empirical 95% interval")],
           frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
fig.tight_layout(); fig.savefig("fig_boot_premiums.png", dpi=200, transparent=True, bbox_inches="tight")

# ---------- LaTeX
tex = r"""
\subsection{Parameter uncertainty}
Table~\ref{tab:bootpar} reports bootstrap standard errors and 95\%% percentile intervals of the parameters
($B=%d$ replicates). The tempering parameter, i.e.\ the tail index of the losses, has the interval
[%.3f, %.3f]; in %.1f\%% of the replicates $\hat\lambda\ge1$, so that the unlimited net premium is finite.
The bootstrap Hill estimates (200 upper order statistics) lie in [%.3f, %.3f]. Figure~\ref{fig:bootlambda} shows
that the bootstrap distribution of $\hat\lambda$ is bimodal. The replicates fall on two branches of the conditional
ECF criterion: one with $\hat\alpha>1$ and $\hat\lambda$ roughly between 0.4 and 0.9, close to the untempered stable
law, and one with $\hat\alpha<1$ and $\hat\lambda$ roughly between 1.0 and 1.4, close to the Hill estimates. The
full-sample estimate lies on the second branch. Within each branch $\hat\alpha$ and $\hat\lambda$ trade off against
each other, which explains the flat profile in Table~\ref{tab:prof}.

\begin{table}[ht]\centering
\caption{Full-sample estimates, bootstrap standard errors and 95\%% percentile intervals ($B=%d$).}
\label{tab:bootpar}
\begin{tabular}{llccc}\hline
Model & Parameter & Estimate & s.e. & 95\%% interval\\\hline
%s
\end{tabular}\end{table}

\begin{figure}[ht]\centering
\includegraphics[width=\textwidth]{fig_boot_lambda.png}
\caption{Left: bootstrap distributions of the tempering parameter $\hat\lambda$ and of the Hill estimator.
Right: joint bootstrap distribution of $(\hat\lambda,\hat\alpha)$. \\quantlet{TSPbootstrap}}
\label{fig:bootlambda}\end{figure}

Table~\ref{tab:bootprem} and Figure~\ref{fig:bootprem} give the premiums with their 95\%% bootstrap intervals.
The intervals of the tempered model contain the empirical premium in %d of %d cases (six principles, three limits),
against %d for the log-stable CECF model, %d for the Kogon--Williams log-stable model and %d for the lognormal model.
Under the maximum observed loss as limit, the log-stable intervals for the variance and Esscher premiums lie far
above the empirical values, whereas the lognormal point estimates lie below the empirical ones for every principle.

\begin{table}[ht]\centering\small
\caption{Premiums (full-sample estimates) with 95\%% bootstrap percentile intervals in brackets.
$a=0.2$ (variance, standard deviation), $a=0.01$ (Esscher), $v(z)=z^2$ (mean value).}
\label{tab:bootprem}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}\hline
Principle & Empirical & Log-stable (KW) & Log-stable (CECF) & Log-tempered-stable & Lognormal\\\hline
%s
\end{tabular}\end{table}

\begin{figure}[ht]\centering
\includegraphics[width=\textwidth]{fig_boot_premiums.png}
\caption{Premiums and 95\%% bootstrap intervals; the grey band is the bootstrap interval of the empirical premium. \\quantlet{TSPbootstrap}}
\label{fig:bootprem}\end{figure}
""" % (n, *ci(lam), 100 * share_mean, *ci(hill), n, "\n".join(par_rows),
       cover["Tempered"][0], cover["Tempered"][1], cover["StableCECF"][0], cover["KW"][0], cover["Lognormal"][0],
       "\n".join(prem_rows))
open("section6_bootstrap.tex", "w").write(tex)
print("lambda CI", ci(lam), "share>=1", share_mean, "hill CI", ci(hill), "EX CI", ci(EX[np.isfinite(EX)]), "cover", cover)
