"""
Benchmark comparison: log-stable / log-tempered-stable against lognormal, GPD, Burr XII and the
composite lognormal-Pareto model, on the Danish and the Norwegian fire data.

  python benchmarks.py danish      -> results_bench_danish.json
  python benchmarks.py norwegian   -> results_bench_norwegian.json

Full-sample fit: log-likelihood, AIC, BIC, KS, tail exceedances, Monte Carlo premiums
(8 principles, limited payments min(X, L) at empirical quantiles of X).
Out of sample: 5-fold cross-validation (random folds, fixed seed): mean test log score, test KS,
and the error of the limited expected value E[min(X, L)] against the test-fold empirical value.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from models import (fit_lognormal, fit_stable_kw, fit_stable_cecf, fit_tempered, fit_gpd, fit_burr,
                    fit_composite, fit_stable_ml, fit_tempered_ml, gof)
from stable_premiums import premiums, limited_mc, limited_exact

DATA = {"danish": ("danish.csv", 1.0), "norwegian": ("norwegian.csv", 0.5)}
QS = (95, 99, 99.5, 99.9)
OUT = os.environ.get("BENCH_OUT", ".")


def fit_all(x, u, temp_starts=None, ml_starts=None):
    out = [fit_lognormal(x, u), fit_gpd(x, u), fit_burr(x, u), fit_composite(x, u)]
    kw = fit_stable_kw(x, u); out.append(kw)
    th = [kw.params[k] for k in "alpha beta gamma delta".split()]
    sc = fit_stable_cecf(x, u, th); out.append(sc)
    ps = sc.params
    tc = fit_tempered(x, u, ps["gamma"], starts=temp_starts,
                      stable_start=(ps["alpha"], ps["beta"], ps["gamma"], ps["delta"]))
    out.append(tc)
    out.append(fit_stable_ml(x, u, (ps["alpha"], ps["beta"], ps["gamma"], ps["delta"])))
    P = tc.params
    st = [(P["alpha"], P["C"], P["lam"], P["m"])] + (ml_starts or [])
    out.append(fit_tempered_ml(x, u, st, profile=ml_starts is None))
    return out


def limits(x):
    Ls = {f"q{p}": float(np.quantile(x, p / 100, method="inverted_cdf")) for p in QS}
    Ls["max"] = float(x.max())
    return Ls


def cv_fold(arg):
    name, k, seed = arg
    f, u = DATA[name]
    x = pd.read_csv(f)["loss"].to_numpy(float)
    idx = np.random.default_rng(seed).permutation(len(x)); folds = np.array_split(idx, 5)
    te = np.sort(folds[k]); tr = np.setdiff1d(idx, te)
    xtr, xte = x[tr], x[te]
    Ls = limits(x)                                   # contract limits fixed at full-sample values
    P = json.load(open(os.path.join(OUT, f"results_bench_{name}.json")))["models"]["Log-tempered-stable"]["params"]
    starts = [(P["alpha"], P["C"], P["lam"], P["m"]), (1.3, P["C"], 0.6, P["m"]), (0.8, P["C"], 1.5, P["m"])]
    res = {}
    Q = json.load(open(os.path.join(OUT, f"results_bench_{name}.json")))["models"]["Log-tempered-stable (ML)"]["params"]
    for m in fit_all(xtr, u, starts, ml_starts=[(Q["alpha"], Q["C"], Q["lam"], Q["m"])]):
        g = gof(m, xte)
        lev = {Ln: float(limited_exact(m.sampler, L)[0]) for Ln, L in Ls.items()}
        res[m.name] = dict(logscore=g["loglik"] / len(xte), KS=g["KS"], params=m.params,
                           lev=lev, lev_test={Ln: float(np.minimum(xte, L).mean()) for Ln, L in Ls.items()})
    return dict(fold=k, n_test=len(xte), res=res)


def main(name):
    f, u = DATA[name]
    x = pd.read_csv(f)["loss"].to_numpy(float)
    t0 = time.time()
    temp_starts = None
    if name == "danish":                             # reuse the published optimum as a start
        P = json.load(open("results_tempered_final.json"))["params"]
        temp_starts = [(P["alpha"], P["C"], P["lam"], P["m"])]
    models = fit_all(x, u, temp_starts)
    print("fitted", time.time() - t0, flush=True)
    Ls = limits(x)
    xs = np.sort(x)[::-1]
    out = dict(dataset=name, n=len(x), u=u, L=Ls,
               desc=dict(mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)),
                         max=float(x.max())),
               hill={k: float(1 / np.mean(np.log(xs[:k] / xs[k]))) for k in (50, 100, 200, 300, 500)},
               models={})
    thr = {str(p): float(np.quantile(x, p / 100, method="inverted_cdf")) for p in (90, 95, 97.5, 99, 99.5, 99.9)}
    out["tail_empirical"] = {p: float(np.mean(x > q)) for p, q in thr.items()}
    out["tail_thresholds"] = thr
    out["premiums_empirical"] = {Ln: {k: float(v) for k, v in premiums(np.minimum(x, L)).items()}
                                 for Ln, L in Ls.items()}
    for m in models:
        d = dict(k=m.k, params={k: float(v) for k, v in m.params.items()}, extra=m.extra, gof=gof(m, x),
                 tail={p: float(1 - m.cdf(np.array([q]))[0]) for p, q in thr.items()}, premiums={},
                 lev_exact={})
        for Ln, L in Ls.items():
            runs = [premiums(limited_mc(m.sampler, L, 1_000_000, np.random.default_rng(1000 + s)))
                    for s in range(10)]
            d["premiums"][Ln] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            d["premiums"][Ln + " sd"] = {k: float(np.std([r[k] for r in runs], ddof=1)) for k in runs[0]}
            d["lev_exact"][Ln] = float(limited_exact(m.sampler, L)[0])
        out["models"][m.name] = d
        print(m.name, {k: round(v, 4) for k, v in d["gof"].items()}, d["params"], flush=True)
    json.dump(out, open(os.path.join(OUT, f"results_bench_{name}.json"), "w"), indent=2, default=float)
    print("full sample done", time.time() - t0, flush=True)

    with Pool(5) as pool:
        cv = pool.map(cv_fold, [(name, k, 2026) for k in range(5)])
    out["cv"] = cv
    json.dump(out, open(os.path.join(OUT, f"results_bench_{name}.json"), "w"), indent=2, default=float)
    print("cv done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
