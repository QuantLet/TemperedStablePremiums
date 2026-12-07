# TemperedStablePremiums

Code for *Stable and Tempered Stable Log-Severity Models for Computing Insurance Premiums*.

| Quantlet | Content | Run |
|---|---|---|
| `TSPfit` | McCulloch, Kogon–Williams and conditional-ECF stable fits; FFT density; Monte Carlo premiums; lognormal benchmark | `python run_all.py` |
| `TSPtempered` | Log-tempered-stable model: fit, profile over the tail index, premiums | `python tempered.py && python tempered_profile.py && python tempered_final.py` |
| `TSPbootstrap` | Bootstrap intervals for parameters and premiums | `python bootstrap.py 500 && python make_bootstrap.py` |

Data: Danish fire insurance losses, 1980–1990 (R package `evir`, data set `danish`), in million DKK.
Requirements: Python 3, numpy, scipy, pandas, matplotlib.
