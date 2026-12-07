"""Builds section6.tex (Numerical examples) from results.json."""
import json
r = json.load(open("results.json"))
d = r["desc"]
f4 = lambda v: f"{v:.4f}"
def sci(v):
    m, e = f"{v:.1e}".split("e"); return f"{m}\\times 10^{{{int(e)}}}"
K = r["kogon_williams"]; M = r["mcculloch"]; C = r["cecf"]; G = r["gauss"]
Lkey = [k for k in r["premiums"] if k.startswith("q99.5")][0]
P = r["premiums"][Lkey]; PC = r["premiums_cecf"]["q99.5"]
rows = ["Net", "Expected value", "Variance", "Standard deviation", "Exponential",
        "Mean value (v=x^2)", "Percentile 95%", "Percentile 99%", "Esscher"]
lab = {"Mean value (v=x^2)": "Mean value ($v(x)=x^2$)", "Percentile 95%": "Percentile ($\\varepsilon=0.95$)",
       "Percentile 99%": "Percentile ($\\varepsilon=0.99$)"}

T = []
T.append(r"""\section{Numerical Examples}

\subsection{Data}
We use the Danish fire insurance losses (R package \texttt{evir}, data set \texttt{danish}): %d losses
recorded between 3 January 1980 and 31 December 1990, in millions of DKK, supplied by Copenhagen Reinsurance.
Only losses of at least $u=1$ million DKK are reported. The sample mean is %s, the median %s and the maximum %s;
skewness and kurtosis equal %.2f and %.2f. On the log scale the mean is %s and the standard deviation %s,
while skewness (%.2f) and kurtosis (%.2f) remain far from Gaussian values.
We therefore model the log-loss $Y=\ln X$ by an alpha-stable law, $X=e^{Y}$ (a log-stable severity),
and take a Gaussian law for $Y$ (i.e.\ a lognormal severity) as benchmark.
""" % (d["n"], f4(d["mean"]), f4(d["median"]), f4(d["max"]), d["skew"], d["kurt"],
       f4(d["mean_log"]), f4(d["sd_log"]), d["skew_log"], d["kurt_log"]))

T.append(r"""
\subsection{Parameter estimates}
Table~\ref{tab:par} reports the McCulloch estimates, used as starting values, and the Kogon--Williams (KW)
estimates obtained with the iterative algorithm of Section 5.1 (tolerance $10^{-8}$, convergence after %d iterations).
Because the data are observed only above the reporting threshold, the empirical characteristic function
of the sample is that of the \emph{truncated} law. We therefore also estimate the untruncated law by minimising the distance between the empirical characteristic function and the characteristic
function of $Y\mid Y\ge \ln u$, computed on the FFT grid at the same ten frequencies (conditional ECF, CECF).
The Gaussian benchmark is fitted by maximum likelihood for the normal law truncated at $\ln u=0$.

\begin{table}[ht]\centering
\caption{Parameter estimates for the Danish log-losses ($S(\alpha,\beta,\gamma,\delta;1)$).
KS is the Kolmogorov--Smirnov distance between the empirical CDF and the fitted CDF conditional on $X\ge u$.}
\label{tab:par}
\begin{tabular}{lccccc}\hline
Method & $\alpha$ & $\beta$ & $\gamma$ & $\delta$ & KS\\\hline
McCulloch & %s & %s & %s & %s & --\\
Kogon--Williams & %s & %s & %s & %s & %s\\
CECF & %s & %s & %s & %s & %s\\\hline
Gaussian (truncated MLE) & \multicolumn{4}{c}{$\mu=%s,\ \sigma=%s$} & %s\\\hline
\end{tabular}\end{table}

Both stable fits give $\alpha<2$ and a maximal positive skewness ($\beta\approx 1$). The KW estimate
($\hat\alpha=%s$) has the heavier tail; the CECF estimate ($\hat\alpha=%s$) accounts for truncation and
provides the closest fit to the empirical distribution (KS $=%s$, against %s for KW and %s for the lognormal).
""" % (r["kw_iter"], *map(f4, M), *map(f4, K), f4(r["KS stable"]), *map(f4, C), f4(r["KS cecf"]),
       f4(G[0]), f4(G[1]), f4(r["KS gauss"]), f4(K[0]), f4(C[0]), f4(r["KS cecf"]), f4(r["KS stable"]),
       f4(r["KS gauss"])))

T.append(r"""
\subsection{FFT density and Monte Carlo design}
The density of $Y$ is computed with the FFT scheme of Section 5.2 on $N=2^{18}$ points with step
$h=0.002\,\gamma$ (domain $\pm 262\gamma$). The total mass on the grid is $1-%s$; no negative
ordinates beyond round-off occur, and the FFT density agrees with direct numerical integration
\\citep{nolan97} to within $%s$. Claims are simulated by inverting the FFT distribution function
conditional on $Y\ge \ln u$.

Because $E(e^{Y})=\infty$ for every non-Gaussian stable law with $\beta>-1$, premiums are computed for the
limited payment $Z=\min(X,L)$. The tail mass beyond $\ln L$ is assigned to the point mass at $L$; draws
are never discarded or capped arbitrarily. The main limit is the empirical 99.5\%% quantile,
$L=%s$ million DKK. For each model we use $10^6$ draws and 10 independent seeds; Monte Carlo
standard deviations across seeds are below $%s$ for every premium at this limit. The simulated net premium
is checked against $E(Z)=\int_0^L P(Z>z)\,dz$ computed deterministically from the FFT distribution
(%s versus %s).
Loadings: $a=0.2$ for the expected-value, variance and standard-deviation principles; $a=0.01$
for the exponential and Esscher principles; $v(x)=x^2$ for the mean-value principle.
""" % (sci(1 - r["fft_diag"]["total_mass"]), sci(r["fft_vs_scipy_maxabs"]), f4(d["L"]["q99.5"]),
       f"{max(P['Log-stable sd'].values()):.3f}", f4(P["Log-stable"]["Net"]), f4(P["Log-stable exact"]["Net"])))

body = "\n".join(f"{lab.get(k, k)} & {f4(P['Empirical'][k])} & {f4(P['Log-stable'][k])} & {f4(PC[k])} & {f4(P['Lognormal'][k])}\\\\"
                 for k in rows)
T.append(r"""
\subsection{Premiums}
\begin{table}[ht]\centering
\caption{Premiums for $Z=\min(X,L)$, $L=%s$ million DKK (empirical 99.5\%% quantile).
Monte Carlo means over 10 seeds of $10^6$ draws. ``Empirical'' is computed directly from the 2,167 observed losses.}
\label{tab:prem}
\begin{tabular}{lcccc}\hline
Principle & Empirical & Log-stable (KW) & Log-stable (CECF) & Lognormal\\\hline
%s
\hline\end{tabular}\end{table}
""" % (f4(d["L"]["q99.5"]), body))

sens = []
for k in r["premiums"]:
    short = k.split(" ")[0]; Lv = k.split("=")[1].rstrip(")")
    b = r["premiums"][k]; c = r["premiums_cecf"][short]
    name = {"q95": "95\\%", "q99": "99\\%", "q99.5": "99.5\\%", "q99.9": "99.9\\%", "max": "max"}[short]
    for pr, pl in [("Net", "Net"), ("Variance", "Variance")]:
        sens.append(f"{name} & {float(Lv):.2f} & {pl} & {f4(b['Empirical'][pr])} & {f4(b['Log-stable'][pr])} & {f4(c[pr])} & {f4(b['Lognormal'][pr])}\\\\")
T.append(r"""
\begin{table}[ht]\centering
\caption{Sensitivity of the net and variance premiums to the payment limit $L$.}
\label{tab:sens}
\begin{tabular}{llccccc}\hline
Quantile & $L$ & Principle & Empirical & Log-stable (KW) & Log-stable (CECF) & Lognormal\\\hline
%s
\hline\end{tabular}\end{table}
""" % "\n".join(sens))

tl = "\n".join(f"{p}\\% & {v['threshold']:.2f} & {100*v['empirical']:.3f} & {100*v['stable']:.3f} & {100*v['stable_cecf']:.3f} & {100*v['lognormal']:.3f}\\\\"
               for p, v in r["tail"].items())
T.append(r"""
\begin{table}[ht]\centering
\caption{Empirical and fitted exceedance probabilities $P(X>x)$ (\%%).}
\label{tab:tail}
\begin{tabular}{lccccc}\hline
Quantile & $x$ & Empirical & Log-stable (KW) & Log-stable (CECF) & Lognormal\\\hline
%s
\hline\end{tabular}\end{table}

\begin{figure}[ht]\centering
\includegraphics[width=\textwidth]{fig_fit.png}
\caption{Left: Danish log-losses and fitted densities conditional on $X\ge 1$. Right: empirical and fitted exceedance probabilities. \\quantlet{TSPfit}}
\label{fig:fit}\end{figure}
""" % tl)

es = r["estimator_study"]
er = "\n".join(f"{m} & " + " & ".join(f"{es[m]['bias'][i]:.4f} ({es[m]['rmse'][i]:.4f})" for i in range(4)) + "\\\\"
               for m in es)
T.append(r"""
\subsection{Accuracy of the estimators}
To assess the estimators at the sample size of the application, we simulate 500 samples of size %d from
$S(%s,%s,%s,%s;1)$ (the KW estimates) with the Chambers--Mallows--Stuck algorithm and re-estimate the parameters.

\begin{table}[ht]\centering
\caption{Bias and RMSE (in parentheses) of the estimators, 500 replications, $n=%d$.}
\label{tab:mcstudy}
\begin{tabular}{lcccc}\hline
Method & $\alpha$ & $\beta$ & $\gamma$ & $\delta$\\\hline
%s
\hline\end{tabular}\end{table}
""" % (d["n"], *[f"{v:.3f}" for v in K], d["n"], er))

R = r["raw"]
T.append(r"""
\subsection{Why the log scale: stable fit to the raw losses}
Fitting the stable law directly to the losses gives KW estimates
$\hat\alpha=%s$, $\hat\beta=%s$, $\hat\gamma=%s$, $\hat\delta=%s$. With $\hat\alpha<1$ the fitted law has no
finite mean, so every premium principle in Section 4 is undefined unless payments are limited; moreover the
fitted law assigns probability %.4f to negative losses. For completeness, with $L=%s$ the net and variance premiums
of the conditional raw-scale model are %s and %s.
""" % (*map(f4, R["kogon_williams"]), R["P_negative"], f4(d["L"]["q99.5"]),
       f4(R["premiums_q995"]["Net"]), f4(R["premiums_q995"]["Variance"])))

open("section6.tex", "w").write("\n".join(T))
print("written section6.tex")
