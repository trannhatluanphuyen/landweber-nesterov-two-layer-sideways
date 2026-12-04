# Landweber iteration with Nesterov acceleration for the sideways time-fractional advection–dispersion problem in a two-layer porous medium: certified bands and discrepancy-based stopping

Code and reference results for the numerical experiments of the article of the same title by

* **Duc Toan Truong** (Van Lang University, Ho Chi Minh City, Vietnam)
* **Kiet Ho** (Van Lang University, Ho Chi Minh City, Vietnam)
* **Thanh Ngo Vo Ke** (HUTECH University, Ho Chi Minh City, Vietnam)
* **Le Thi Huong Que** (Nghe An University, Vinh City, Vietnam)
* **Tran Nhat Luan** (VinUniversity, Hanoi, Vietnam), corresponding author, luan.tn@vinuni.edu.vn

Repository: <https://github.com/trannhatluanphuyen/landweber-nesterov-two-layer-sideways>

The code computes the certified pointwise bands of Landweber iteration and of its Nesterov-accelerated variant,
the discrepancy indices, the data-free half-widths and rates, and all other numbers, figures and tables of
Section 6 of the article.

## Contents

```
run_all.py                 one-command reproduction (quick / full / --compare)
requirements.txt           NumPy, SciPy, Matplotlib
src/engine.py              propagator P(x, eta) of the two-layer model (frequency domain)
src/core5.py               quadrature of the half-widths, Landweber/Nesterov filters, FFT grid, discrepancy principle
src/run5.py                computation stages (kernel, dataB, exB, exA, qx, semi, dp, rates, eff, precond, timing,
                           checks, saturation, energy, poly, counts) and merge into res5.json
src/plot5.py               figures (PDF and EPS with embedded fonts, PNG at 600 dpi)
src/tables5.py             tables (LaTeX tabular, 4 significant digits)
src/README_numerics.md     description of every stage and of every key of res5.json
data/parameters.json       model parameters and the definitions of Examples A and B
data/exampleB_record.csv   the record psi^delta(t) of Example B (smooth part and noise term), t >= 0
results_reference/res5.json  reference results used in the article
figures/                   Figure_1 ... Figure_6 of the article (PDF, EPS, PNG 600 dpi)
notebooks/colab.ipynb      Google Colab notebook
notebooks/colab_single_file.py  self-contained script (code and reference results embedded)
LICENSE                    MIT
```

## Running on your computer

```
python -m pip install -r requirements.txt
python run_all.py quick        # about 5 minutes
python run_all.py full         # everything from scratch (about 50 minutes on one core)
python run_all.py --compare    # compare results/ with results_reference/
```

* `quick` recomputes the stages whose arrays are drawn in the figures (`dataB`, `exB`, `qx` for alpha = 0.6),
  takes all other numbers from `results_reference/res5.json`, draws Figures 1–6, writes `results/tables5.tex`
  and compares the recomputed stages with the reference values.
* `full` runs all stages for alpha = 0.6 and 0.9 and the alpha-independent stages (energy test, residual
  polynomials, iteration counts for alpha = 0.3, 0.6, 0.9), merges them into `results/res5.json`, draws the
  figures, writes the tables and compares every number with the reference (relative tolerance `--rtol`,
  default 1e-6). Wall-clock times (stage `timing`) are machine dependent and are not compared, nor are the round-off
  diagnostics `max_imag` and `diff_vs_closed` (of order 1e-19 and 1e-13).
* Outputs are written to `results/` (or `--out DIR`): `parts/` (stage results), `figures/`, `tables5.tex`,
  `compare_report.txt`. The exit status is 0 when the comparison finds no difference.

Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2 on Linux; on this configuration the
recomputed results agree with the reference results to the last printed digit (see `compare_report.txt`).

## Running on Google Colab

* Open `notebooks/colab.ipynb` in Colab
  (<https://colab.research.google.com/github/trannhatluanphuyen/landweber-nesterov-two-layer-sideways/blob/main/notebooks/colab.ipynb>)
  and run the cells: the notebook clones the repository, runs `run_all.py quick` and shows the figures.
* Without GitHub access: upload `notebooks/colab_single_file.py` to Colab and run
  `%run colab_single_file.py quick` (or `full`). The script unpacks the embedded code and reference results into
  `./lnts_colab` and runs the same pipeline.

## Figures and tables of the article

| article | content | code (`src/plot5.py`, `src/run5.py`) | data (`results/parts/`) |
|---|---|---|---|
| Fig. 1 | record of Example B | `fig_data` | `dataB_a0.6` |
| Fig. 2 | certified bands, Example B | `fig_bandframes` | `exB_a0.6` |
| Fig. 3 | half-widths versus k | `fig_semiconv` | `qx_a0.6`, `semi_a0.6`, `exB_a0.6` |
| Fig. 4 | discrepancy indices, Example A | `fig_counts` | `exA_a0.6`, `rates_a0.6` |
| Fig. 5 | discrepancy principle and the two bands | `fig_dp` | `dp_a0.6` |
| Fig. 6 | data-free half-widths and rates | `fig_rates` | `rates_a0.6`, `exA_a0.6` |
| Table 1 | half-widths and residual band at k*, Example B | stage `exB` | `exB_a0.6` (`band`, `resband`) |
| Table 2 | discrepancy indices, Example A | stages `exA`, `counts` | `exA_a0.6`, `counts_a0` |
| Table 3 | saturation test | stage `saturation` | `saturation_a0.6` (`slopes`, `pred_exponent`) |

Numbers quoted in the text of Section 6 come from the stages `kernel` (constants), `dataB` (rho_min),
`semi` (minimisers), `timing` (computing times), `precond` (preconditioning), `eff` (comparison with the optimal
error), `checks`, `energy` and `poly` (verification); `src/README_numerics.md` lists all keys.

## How to cite

D.T. Truong, K. Ho, T.N.V. Ke, L.T.H. Que, T.N. Luan, Landweber iteration with Nesterov acceleration for the
sideways time-fractional advection–dispersion problem in a two-layer porous medium: certified bands and
discrepancy-based stopping, manuscript (2026).

## License

MIT License, copyright (c) 2026 Duc Toan Truong, Kiet Ho, Thanh Ngo Vo Ke, Le Thi Huong Que, Tran Nhat Luan.
See `LICENSE`.
