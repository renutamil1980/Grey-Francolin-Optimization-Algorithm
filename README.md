# Grey Francolin Optimization Algorithm (GFOA)

Code and raw results for the manuscript **"Grey Francolin Optimization Algorithm (GFOA)"** ([journal / DOI to be added]).

## Contents
```
code/mh/            framework (core.py), proposed algorithms (proposed2.py), competitors (comparators.py),
                    32 classical functions (classical.py), 8 engineering problems (engineering.py), registry2.py
code/experiments/   run_suite.py (all benchmark/engineering runs), run_sens.py (sensitivity), run_trace.py (2-D traces)
code/analysis/      statistics (Wilcoxon, Friedman, Nemenyi) and plotting
code/figures/       flowcharts, behaviour maps, qualitative plots, engineering schematics
code/manuscript/    builds the manuscript, List of Figures and List of Tables (.docx)
results/figures/    every figure of the paper (PNG, 300 dpi, text at 14 pt at the printed size)
results/tables/     every table of the paper (CSV)
raw/                one .npz per (experiment, function, algorithm): best values, curves, best x, time, diversity
```

## Quick start
```bash
pip install -r requirements.txt
cd code
python experiments/run_suite.py ../raw/suite 4      # resumable; skips finished jobs
python experiments/run_sens.py ../raw/sens P2
python manuscript/algo_ms.py ../out P2
```
Raw files are included, so the last command alone regenerates all figures, tables and the .docx files.

## Using the optimiser
```python
import numpy as np
from mh.core import run
from mh.proposed2 import GFOA
f, x, curve, div = run(GFOA, lambda x: np.sum(x**2), -100*np.ones(30), 100*np.ones(30), max_fe=30000, seed=1)
```

## Protocol (as run)
- Algorithms: GFOA, SHO, WaOA, PO, ParrotO, HO, NRBO, CPO, SBOA. Competitors are re-implementations from the published equations, not the authors' code.
- Classical functions: 32 functions, **shifted** f(x − o), o ~ U(±30 % of half-range), seed 2026+1000·fid+D; 20 runs, 15,000 FE, N = 30.
  Unshifted check: 5 runs. F22 uses floor(x²); F23 includes noise.
- CEC 2017 D = 30 (29 functions), CEC 2021 D = 10 and 20: 1,000·D FE, 10 runs (opfunu 1.0.1).
- Scalability: 12 functions at D = 100 (10 runs) and D = 1000 (5 runs), 15,000 FE.
- Engineering: 8 problems, static penalty, 20 runs, 15,000 FE; feasible = max violation ≤ 1e-6.
- Run seeds are shared by all algorithms; statistics: paired Wilcoxon signed-rank (α = 0.05), Friedman, Nemenyi CD.
- The proposed algorithms' constants were fixed on CEC 2022 (development set), never on the test problems.
- Budgets and run counts are smaller than the official CEC rules (10,000·D FE, 51 runs); re-run with those before strong claims.

## Citation
[Add the BibTeX entry of the published article.]

## Licence
MIT.
