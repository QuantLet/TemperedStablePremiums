# TemperedStablePremiums

Code for *Stable and Tempered Stable Log-Severity Models for Computing Insurance Premiums*.

| Quantlet | Content | Run |
|---|---|---|
| `TSPfit` | McCulloch, Kogon–Williams and conditional-ECF stable fits; FFT density; Monte Carlo premiums; lognormal benchmark | `python run_all.py` |
| `TSPtempered` | Log-tempered-stable model: fit, profile over the tail index, premiums | `python tempered.py && python tempered_profile.py && python tempered_final.py` |
| `TSPbootstrap` | Bootstrap intervals for parameters and premiums | `python bootstrap.py 500 && python make_bootstrap.py` |
| `TSPbenchmark` | Comparison with lognormal, GPD, Burr XII and lognormal–Pareto models; FFT maximum likelihood and profile likelihood of the tail index; Danish and Norwegian fire data; 5-fold cross-validation | `python benchmarks.py danish && python benchmarks.py norwegian && python make_tex_bench.py && python make_fig_bench.py` |

Data: Danish fire insurance losses, 1980–1990 (R package `evir`, data set `danish`), in million DKK; Norwegian fire insurance losses, 1972–1992 (R package `ReIns`, data set `norwegianfire`), in million NOK.
Requirements: Python 3, numpy, scipy, pandas, matplotlib.
