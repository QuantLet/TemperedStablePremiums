"""Appends the log-tempered-stable subsection to section6.tex."""
import json
r = json.load(open("results.json")); o = json.load(open("results_tempered_final.json"))
pr = json.load(open("results_tempered_profile.json"))
f4 = lambda v: f"{v:.4f}"; p = o["params"]
rows = ["Net", "Expected value", "Variance", "Standard deviation", "Exponential",
        "Mean value (v=x^2)", "Percentile 95%", "Percentile 99%", "Esscher"]
lab = {"Mean value (v=x^2)": "Mean value", "Percentile 95%": "Percentile 95\\%", "Percentile 99%": "Percentile 99\\%"}
tab = []
for L in ("q99.5", "q99.9", "max"):
    k = [k for k in r["premiums"] if k.startswith(L + " ")][0]
    tab.append(r"\multicolumn{5}{l}{\emph{%s}}\\" % k.replace("q", "quantile ").replace("max (", "maximum (").replace("L=", "$L=").replace(")", "$)"))
    for q in rows:
        tab.append(f"{lab.get(q, q)} & {f4(r['premiums'][k]['Empirical'][q])} & {f4(r['premiums_cecf'][L][q])} & {f4(o['premiums'][L][q])} & {f4(r['premiums'][k]['Lognormal'][q])}\\\\")
prof = "\n".join(f"{z['lam']:.1f} & {z['alpha']:.3f} & {1e4*z['Q']:.2f} & {100*z['exc99.9']:.3f} & {f4(z['Net q99.5'])} & {f4(z['Variance q99.5'])}\\\\" for z in pr["rows"])
tl = "\n".join(f"{q}\\% & {v['threshold']:.2f} & {100*v['empirical']:.3f} & {100*v['stable_cecf']:.3f} & {100*v['tempered']:.3f} & {100*v['lognormal']:.3f}\\\\" for q, v in o["tail"].items())
txt = r"""

\subsection{A tempered extension}
The over-estimation of the far tail has a simple cause. If $Y=\ln X$ is stable with $\beta>-1$, then
$P(X>x)\sim c\,(\ln x)^{-\alpha}$, which decays more slowly than any power of $x$; hence $E(X)=\infty$ and
the fitted tail must eventually exceed the empirical one. We therefore temper the right tail of $Y$ exponentially
and model $Y$ by a spectrally positive classical tempered stable (CTS) law \\citep{koponen95,rosinski07},
\begin{equation}
\ln E\left(e^{itY}\right)= itm + C\,\Gamma(-\alpha)\left[(\lambda-it)^{\alpha}-\lambda^{\alpha}+it\alpha\lambda^{\alpha-1}\right],
\qquad 0<\alpha<2,\ \alpha\neq1,\ C>0,\ \lambda>0,
\end{equation}
with $E(Y)=m$. As $\lambda\to0$ this tends to the stable law with $\beta=1$, so the stable model is nested.
The tail becomes $P(Y>y)\sim c\,y^{-\alpha-1}e^{-\lambda y}$, i.e.
$P(X>x)\sim c\,x^{-\lambda}(\ln x)^{-\alpha-1}$: the severity is Pareto-type with tail index $\lambda$,
so $E(X^{r})<\infty$ exactly for $r<\lambda$, and $E(X)=\varphi_Y(-i)$ in closed form when $\lambda>1$.
The characteristic function is explicit, so the FFT density, the conditional ECF estimator and the Monte Carlo
scheme of the previous subsections apply unchanged (same ten frequencies, threshold $u=1$).

The estimates are $\hat\alpha=%s$, $\hat C=%s$, $\hat\lambda=%s$, $\hat m=%s$. The conditional ECF objective
falls from $%s\times10^{-4}$ for the stable law to $%s\times10^{-4}$ (KS $=%s$). The estimated tail index
$\hat\lambda=%s>1$ gives a finite unlimited net premium, $E(X\mid X\ge u)=%s$ (sample mean %s), while the
variance remains infinite ($\hat\lambda<2$). Hill estimates of the tail index of the Danish data lie between
%.2f and %.2f for 50 to 300 upper order statistics, consistent with a finite mean and an infinite variance.

Table~\ref{tab:prof} shows that the ECF criterion is flat for $\lambda$ between about 0.6 and 1.1: the
tempering parameter is only weakly identified by low-frequency characteristic-function information,
and premiums under large limits must be read together with this profile.

\begin{table}[ht]\centering
\caption{Profile of the log-tempered-stable fit over $\lambda$ ($\alpha$, $C$, $m$ re-estimated).
$\lambda\approx0$ is the stable law with $\beta=1$. Premiums at $L=%s$.}
\label{tab:prof}
\begin{tabular}{cccccc}\hline
$\lambda$ & $\hat\alpha$ & $Q\times10^{4}$ & $P(X>144.66)$ (\%%) & Net & Variance\\\hline
%s
\hline\end{tabular}\end{table}

\begin{table}[ht]\centering
\caption{Exceedance probabilities $P(X>x)$ (\%%) for the stable and tempered stable log-models.}
\label{tab:tailts}
\begin{tabular}{lccccc}\hline
Quantile & $x$ & Empirical & Log-stable & Log-tempered-stable & Lognormal\\\hline
%s
\hline\end{tabular}\end{table}

\begin{table}[ht]\centering
\caption{Premiums under three payment limits (log-stable and log-tempered-stable fitted by conditional ECF).
Monte Carlo means over 10 seeds of $10^{6}$ draws; across-seed standard deviations of the tempered model are below %s.}
\label{tab:premts}
\begin{tabular}{lcccc}\hline
Principle & Empirical & Log-stable & Log-tempered-stable & Lognormal\\\hline
%s
\hline\end{tabular}\end{table}

\begin{figure}[ht]\centering
\includegraphics[width=0.7\textwidth]{fig_tail_tempered.png}
\caption{Empirical and fitted exceedance probabilities: stable, tempered stable and Gaussian models for the log-loss. \\quantlet{TSPtempered}}
\label{fig:tailts}\end{figure}

The tempered model reproduces the empirical exceedance probability at the 99.9\%% quantile
(%s\%% against %s\%%), whereas the stable law overstates it about elevenfold and the lognormal understates it
about threefold. Its premiums stay close to the empirical ones for every limit, including the maximum observed loss,
while the stable premiums under the variance, mean-value and Esscher principles grow without bound as $L$ increases.
""" % (f4(p["alpha"]), f4(p["C"]), f4(p["lam"]), f4(p["m"]), f"{1e4*o['Q_stable_same_freq']:.2f}", f"{1e4*o['Q']:.2f}",
       f4(o["KS"]), f4(p["lam"]), f4(o["EX_unlimited"]), f4(o["mean_sample"]), min(o["hill"].values()), max(o["hill"].values()),
       f4(r["desc"]["L"]["q99.5"]), prof, tl,
       f"{max(max(o['premiums'][L + ' sd'].values()) for L in ('q99.5','q99.9','max')):.2f}", "\n".join(tab),
       f"{100*o['tail']['99.9']['tempered']:.3f}", f"{100*o['tail']['99.9']['empirical']:.3f}")
open("section6.tex", "a").write(txt)
print("appended")

# body without the \section heading, for article.tex
s = open("section6.tex").read().replace("\\section{Numerical Examples}\n", "", 1)
open("section6_body.tex", "w").write(s)
