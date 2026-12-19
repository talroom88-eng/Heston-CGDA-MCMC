# Bayesian Calibration of Heston American Puts

This repository contains Python code and data for calibrating the Heston model to American put prices. The pricing surrogate retains the semi-analytic European put value and learns the early-exercise premium. During posterior sampling, a symmetric gate evaluates uncertainty at both the current and proposed states. It routes proposals through delayed acceptance or directly to the full-order pricing solver.

The examples below check the pricing routines, reconstruct the empirical sample from the cleaned quotes, and inspect a saved Markov chain Monte Carlo (MCMC) result. Each example runs independently from the repository root. Full experiment runs require the path and cache settings described below.

## Getting started

Keep `code/` and `data/` side by side. In a fresh Python environment, install the packages used by the scripts.

```bash
python -m pip install numpy scipy pandas matplotlib openpyxl
```

The examples below were checked with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and pandas 2.2.3. Matplotlib supports plotting and openpyxl reads the original workbook.

### 1. Check the pricing routines

Run this example in Python from the repository root. It evaluates a European put with strike one and solves a small American put problem on a grid with 12 variance intervals and 48 log-moneyness intervals.

```python
import sys
import numpy as np

sys.path.insert(0, "code")
from core import converged_surface
from reference import Grid, solve

mu = (1.15, 0.0348, 0.44, -0.55)  # kappa, theta, sigma, rho
european, _ = converged_surface([0.04], [0.0], 0.25, mu)
_, prices, _ = solve(mu, Grid(nv=12, nx=48), T=0.25, dt=0.005, outputs=[0.25])
assert np.isclose(european[0, 0], 0.03330702, rtol=0, atol=1e-7)
assert prices[0.25].shape == (13, 49) and np.isfinite(prices[0.25]).all()
print(round(float(european[0, 0]), 8), prices[0.25].shape)
```

Expected output is `0.03330702 (13, 49)`. The small grid provides a quick implementation check. The benchmark scripts set their own grids and tolerances.

### 2. Reconstruct the daily calibration panel

The empirical study uses 2024 soybean meal futures and options from the Dalian Commodity Exchange (DCE). The cleaned put file contains **9,672 quotes on 241 trading days**. The daily calibration script retains dates with at least two distinct underlying futures contracts and at least 25 quotes with a recorded strike.

```python
import pandas as pd

quotes = pd.read_csv("data/dce_soymeal_2024_clean_puts.csv", parse_dates=["date"])
by_day = quotes.groupby("date")
eligible = (by_day["symbol"].transform("nunique") >= 2) & (
    by_day["K"].transform("count") >= 25
)
panel = quotes.loc[eligible]
assert (len(quotes), quotes["date"].nunique()) == (9672, 241)
assert (len(panel), panel["date"].nunique()) == (9467, 232)
print(len(panel), panel["date"].nunique())
```

Expected output is `9467 232`. This check starts with the cleaned CSV. The raw workbook and the matched futures settlements are inputs to the separate data audit.

### 3. Inspect a saved MCMC result

The interior benchmark records four chains of 2,500 iterations each. The following example checks the retained draw count and reports the number of full-order model evaluations from the archived summary.

```python
import json
from pathlib import Path

path = Path("data/results_json/qf_long_interior_cgda.json")
result = json.loads(path.read_text(encoding="utf-8"))
draws = result["n_chains"] * (result["n_steps_per_chain"] - result["burn_in"])
assert draws == result["post_burnin_draws"] == 9000
print(draws, result["fom_calls"])
```

Expected output is `9000 3071`. This example reads the saved estimates without rerunning the sampler.

## Data files

| Path | Contents |
| --- | --- |
| `data/raw/m_opt.xlsx` | DCE daily option quotes for 2024, including calls and puts |
| `data/DCE_soymeal_2024_daily_v1.0.csv` | Daily underlying futures prices and trading activity |
| `data/dce_soymeal_2024_clean_puts.csv` | Cleaned put quotes matched to futures settlements and expiries |
| `data/results_json/` | Experiment summaries in JSON and selected draws and chains in NumPy NPZ archives |

In the cleaned panel, `F` is the futures settlement price, `K` is the strike, `opt_settle` is the option settlement price, and `tau` is time to maturity in years. Prices and strikes are in CNY per metric ton. Use of the market data is subject to the provider's terms.

## Code guide

All paths in this table are relative to `code/`.

| Task | Main files |
| --- | --- |
| European pricing and American finite-difference solver | `core.py`, `reference.py` |
| Quadrature-weighted proper orthogonal decomposition and coefficient regression | `rom.py`, `pipeline.py` |
| Four-parameter training data, emulation error and conformal calibration | `run_large_scale_20261129_v6.py`, `run_stat_v20_part1_emulation_uq.py` |
| Interior and Feller-violating MCMC benchmarks | `run_qf_long_interior_cgda.py`, `run_qf_long_fv_suite.py` |
| Daily market calibration and the March 15 posterior analysis | `run_empirical_dce_20261129_v8.py`, `run_qf_long_dce_mar15.py` |
| Raw-data audit, early-exercise premium and matched-sample comparisons | `run_qf_v3_empirical_suite.py`, `run_qf_v4_p0_fixes.py` |
| Figure generation | `plot_qf_v4_figures.py`, `plot_qf_v5_polish_figures.py` |

## Running the experiments

Use a working copy so that new runs cannot overwrite the archived results. The base emulation pipeline writes to `data/`, `models/`, `logs/` and `results/`. Create the output directories before running its stages.

```bash
python -c "from pathlib import Path; [Path(d).mkdir(exist_ok=True) for d in ('models', 'logs', 'results')]"
python code/pipeline.py provenance
python code/pipeline.py data
python code/pipeline.py train
```

The provenance stage records the configuration, parameter designs and software environment. The data stage generates pricing surfaces. The training stage saves fitted models, raw and projected predictions, and `results/model_metrics.json`. The larger benchmark and empirical studies have separate entry points.

### Paths and intermediate files

Several experiment and plotting scripts retain paths from the original computing environment. Before running them, align the input and output locations across scripts. The directory constants in `code/paths.py` provide a common reference.

- **Four-parameter benchmark.** Run `python code/run_large_scale_20261129_v6.py --stage data` to generate `large_scale_4d_data_v6.npz`. The generator writes relative to the current working directory. Some MCMC and plotting scripts look in the parent of the repository. Point all readers to the generated file.
- **Market calibration.** In `run_empirical_dce_20261129_v8.py`, set the cleaned CSV path to the file under `data/` and choose writable output directories. The script builds `dce_futures_opt_surrogate_data_v8.npz` when the cache is absent. Use the same location in the empirical comparison and MCMC scripts.
- **Workbook and figures.** In `run_qf_v3_empirical_suite.py`, set `RAW_XLSX = ROOT / "data" / "raw" / "m_opt.xlsx"`. Check the root and figure paths in the plotting scripts before generating PDFs.

The two intermediate caches above are generated separately from the archived NPZ files in `data/results_json/`. The three quick checks run without those caches.
