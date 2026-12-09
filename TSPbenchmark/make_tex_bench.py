"""LaTeX tables for the benchmark comparison (results_bench_{danish,norwegian}.json -> section_bench_tables.tex)."""
import json, os, sys
import numpy as np

SRC = os.environ.get("BENCH_OUT", ".")
D = {k: json.load(open(os.path.join(SRC, f"results_bench_{k}.json"))) for k in ("danish", "norwegian")}
ORDER = ["Lognormal", "GPD", "Burr XII", "Lognormal-Pareto", "Log-stable (KW)", "Log-stable (CECF)",
         "Log-stable (ML)", "Log-tempered-stable", "Log-tempered-stable (ML)"]
LAB = {"Lognormal": "Lognormal", "GPD": "GPD", "Burr XII": "Burr XII", "Lognormal-Pareto": "Lognormal--Pareto",
       "Log-stable (KW)": "Log-stable (KW)", "Log-stable (CECF)": "Log-stable (CECF)",
       "Log-stable (ML)": "Log-stable (ML)", "Log-tempered-stable": "Log-tempered-stable (CECF)",
       "Log-tempered-stable (ML)": "Log-tempered-stable (ML)"}


def tail_index(name, p):
    if name == "Lognormal":
        return r"$\infty$"
    if name.startswith("Log-stable"):
        return r"$\infty$" if p["alpha"] > 1.9999 else "0"
    if name == "GPD":
        return f"{1 / p['xi']:.2f}"
    if name == "Burr XII":
        return f"{p['c'] * p['d']:.2f}"
    if name == "Lognormal-Pareto":
        return f"{p['alpha']:.2f}"
    return f"{p['lam']:.2f}"


def cv_stats(d, m):
    ls = [c["res"][m]["logscore"] for c in d["cv"]]
    return float(np.mean(ls))


def lev_err(d, m, Ln):
    e = [abs(c["res"][m]["lev"][Ln] / c["res"][m]["lev_test"][Ln] - 1) for c in d["cv"]]
    return 100 * float(np.mean(e))


out = []
# ---------------------------------------------------------------- fit table
out.append(r"""\begin{table}[ht]\centering\footnotesize
\caption{In-sample fit and out-of-sample log score. $\ell$: maximised (ML) or attained (KW, CECF) log-likelihood
of $X\mid X\ge u$; KS: Kolmogorov--Smirnov distance; CV: mean test-fold log score per observation in 5-fold
cross-validation ($\times 10^{3}$, relative to the best model; larger is better); $\hat\lambda$: tail index of $X$
($\infty$: all moments finite; 0: no power-type tail, Proposition~\ref{prop:logstable}).}
\label{tab:bench}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}\hline
Model & $k$ & $\ell$ & AIC & BIC & KS & CV & $\hat\lambda$\\\hline""")
for key, title in (("danish", "Danish fire ($n=2167$, $u=1$)"), ("norwegian", "Norwegian fire ($n=9181$, $u=0.5$)")):
    d = D[key]
    out.append(r"\multicolumn{8}{l}{\emph{" + title + r"}}\\")
    aics = {m: d["models"][m]["gof"]["AIC"] for m in ORDER}
    bics = {m: d["models"][m]["gof"]["BIC"] for m in ORDER}
    cvs = {m: cv_stats(d, m) for m in ORDER}
    best_cv = max(cvs.values()); ba = min(aics.values()); bb = min(bics.values())
    for m in ORDER:
        g = d["models"][m]["gof"]
        A = f"{g['AIC']:.1f}"; B = f"{g['BIC']:.1f}"
        if aics[m] == ba: A = r"\textbf{" + A + "}"
        if bics[m] == bb: B = r"\textbf{" + B + "}"
        c = 1000 * (cvs[m] - best_cv)
        C = r"\textbf{0.0}" if c == 0 else f"{c:.1f}"
        out.append(f"{LAB[m]} & {d['models'][m]['k']} & {g['loglik']:.1f} & {A} & {B} & {g['KS']:.4f} & {C} & "
                   f"{tail_index(m, d['models'][m]['params'])}\\\\")
    hill = d["hill"]
    out.append(r"\multicolumn{8}{l}{\scriptsize Hill estimates, $k=100,200,500$: " +
               ", ".join(f"{hill[k]:.2f}" for k in ("100", "200", "500")) + r"}\\")
out.append(r"\hline\end{tabular}\end{table}")

# ---------------------------------------------------------------- tail table
SEL = ["Lognormal", "GPD", "Burr XII", "Lognormal-Pareto", "Log-stable (CECF)", "Log-tempered-stable",
       "Log-tempered-stable (ML)"]
SH = {"Lognormal": "LN", "GPD": "GPD", "Burr XII": "Burr", "Lognormal-Pareto": "LN--Par",
      "Log-stable (CECF)": "LS", "Log-tempered-stable": "LTS (CECF)", "Log-tempered-stable (ML)": "LTS (ML)"}
out.append(r"""\begin{table}[ht]\centering\footnotesize
\caption{Empirical and fitted exceedance probabilities $P(X>x\mid X\ge u)$ (\%) at empirical quantiles $x$.
LN: lognormal; LN--Par: lognormal--Pareto; LS: log-stable; LTS: log-tempered-stable.}
\label{tab:benchtail}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lc""" + "c" * (len(SEL) + 1) + r"""}\hline
Quantile & $x$ & Emp. & """ + " & ".join(SH[m] for m in SEL) + r"\\\hline")
for key, title in (("danish", "Danish"), ("norwegian", "Norwegian")):
    d = D[key]
    out.append(r"\multicolumn{" + str(len(SEL) + 3) + r"}{l}{\emph{" + title + r"}}\\")
    for p in ("97.5", "99", "99.5", "99.9"):
        row = [f"{p}\\%", f"{d['tail_thresholds'][p]:.2f}", f"{100 * d['tail_empirical'][p]:.3f}"]
        row += [f"{100 * d['models'][m]['tail'][p]:.3f}" for m in SEL]
        out.append(" & ".join(row) + r"\\")
out.append(r"\hline\end{tabular}\end{table}")

# ---------------------------------------------------------------- premium table
PR = [("Net", "Net"), ("Variance", "Var."), ("Standard deviation", "SD"), ("Mean value (v=x^2)", "MV"),
      ("Percentile 99%", "P99"), ("Esscher", "Ess.")]
out.append(r"""\begin{table}[ht]\centering\footnotesize
\caption{Premiums of $Z_L=\min(X,L)$ under six principles (Monte Carlo, 10 seeds of $10^6$ draws), and
the mean absolute relative error (\%) of the fitted limited expected value $E(Z_L)$ against the test-fold
empirical value in 5-fold cross-validation (CV err.). $a=0.2$ (variance, standard deviation), $a=0.01$ (Esscher).}
\label{tab:benchprem}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l""" + "c" * (len(PR) + 1) + r"""}\hline
Model & """ + " & ".join(p[1] for p in PR) + r" & CV err.\\\hline")
for key, title in (("danish", "Danish"), ("norwegian", "Norwegian")):
    d = D[key]
    for Ln, Lt in (("q99.5", "99.5\\% quantile"), ("max", "maximum")):
        out.append(r"\multicolumn{" + str(len(PR) + 2) + r"}{l}{\emph{" + title + f", $L$ = {Lt} ({d['L'][Ln]:.2f})" + r"}}\\")
        e = d["premiums_empirical"][Ln]
        out.append("Empirical & " + " & ".join(f"{e[k]:.3f}" for k, _ in PR) + r" & --\\")
        for m in SEL:
            pm = d["models"][m]["premiums"][Ln]
            out.append(f"{LAB[m]} & " + " & ".join(f"{pm[k]:.3f}" for k, _ in PR) + f" & {lev_err(d, m, Ln):.2f}\\\\")
out.append(r"\hline\end{tabular}\end{table}")

open(os.path.join(SRC, "section_bench_tables.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
