# Numerical details: stages, keys of res5.json, settings

Everything here is reproducible with Python 3 / NumPy 2.x / SciPy 1.18 / Matplotlib 3.11. Lemma, theorem and figure numbers refer to the paper.

## Files
| file | content |
|---|---|
| `core5.py` | kernel access (engine `engine.py`), log-modulus quadrature on QX (`Spec`), Landweber closed-form filter, Nesterov filter recursion on QX (`nesterov_qx`), optimal error `Eopt` (illustration), residual band `Bres`, FFT-grid helpers (`Grid`), Landweber DP by bisection (`lw_dp`), Nesterov DP for many noise levels at once (`nesterov_dp_multi`), Example A inlet/noise |
| `run5.py` | driver: `python3 run5.py <alpha> <stage,...>`; `python3 run5.py 0 energy,poly,counts`; `python3 run5.py merge` |
| `plot5.py` | all figures (PDF and EPS with embedded fonts, PNG 600 dpi): `python3 plot5.py [name ...]` |
| `tables5.py` | writes `tables5.tex` (plain `tabular`, 4 significant digits) |
| `results/parts/<stage>_a<alpha>.json/.npz` | raw stage output; `results/res5.json` = merge of all json parts |

Run order: `kernel, dataB, exB, exA, qx, semi, dp, rates, eff, precond, timing, checks` (for alpha = 0.6; for 0.9 the subset
`kernel, dataB, exB, exA, qx, semi`), then `0 energy,poly,counts`, `0.6 saturation`, `merge`, `plot5.py`, `tables5.py`.

## Setting
d1 = 1.2, v1 = 0.6, d2 = 0.4, v2 = 1.0, ell = 0.8, L = 1.6, n_* = 0.7, s = 1.25; alpha = 0.6 (main), 0.9 (second),
0.3 (iteration counts only). omega = 1 (||T|| = 1, Lemma 2.4). Nesterov momentum (k-1)/(k+beta) with phi_0 = 0,
phi_1 = T* psi (Kindermann 2021 convention; checked against his Gegenbauer representation, `poly`), beta in {1, 2, 4}
(beta = 2 main) and beta = 6 in the saturation test. Discrepancy principle: first k with ||T phi_k - psi^delta|| <= tau delta,
tau = 1.1 (main), also 1.01, 1.5, 2.
* QX quadrature (all data-free quantities): eta in [0, 1e80], 2000 linear points on [0,1) + 200001 log points, log-moduli
  from the engine; Delta_k = (2pi)^{-1/2}[delta ||q_k P(x)|| + rho ||(1-q_k) Q (1+eta^2)^{-s/2}||] computed as
  delta*S_j + rho*A_j (S, A data free).  Tails beyond 1e80: concentration 2X^{1-2s}/(2s-1) (|Q| <= 1, |1-q_k| <= 1),
  flux engine bound; both < 1e-70.  Nesterov on QX: q-recursion on the points with lambda > e^{-120}, linearisation
  q_k = q_k'(0) lambda below (rel. error < e^{-120} k^2).
* FFT grid (everything with data): t in [-100, 100), N = 2^16, dt = 3.05e-3, |eta| <= 1029.4.  Continuous FT samples
  `Grid.fwd`, inverse `Grid.inv`; norms by Riemann sums (Parseval).
* Example A (verification, inlet known): phi_A(t) = t e^{1-t} 1_{t>0} + 0.6 (t-5)_+ e^{1-(t-5)/1.5}, analytic FT;
  rho_A = ceil_{0.5}(1.5 ||phi_A||_{H^s}); data psi_A^delta = T phi_A + delta*0.85 n/||n|| with
  n(t) = [sin 2.7t + 0.6 sin(6.1t+1) + 0.4 sin 11.3t] e^{-t/30} 1_{t>0}.  Noise levels 10^{-j/4}, j = 4..32.
  Exact c_A(x,t), d_x c_A(x,t) from a 16x finer grid (N = 2^20, |eta| <= 16470); truncation bound reported.
* Example B (explicit record, inlet unknown): psi^delta(t) = sum_{j=1}^4 a_j t^{m_j} e^{-t/T_j} + kappa n_B(t), t > 0,
  m = (2,3,5,8), n_B(t) = sin(4.1t) e^{-t/20} + 0.45 sin(9.4t+0.3) e^{-t/8} - 0.25 sin(15.2t) e^{-t/40},
  kappa = 0.85 delta/||n_B||_{L2(0,inf)}, delta = 1e-3.  Coefficients: least-squares fit (T_j in [0.7, 50]) on (0, 80) to the
  simulated record of a hidden smooth inlet (two releases), rounded to 4 significant digits; the formula is the data.
  rho_min = min{||phi||_{H^s}: ||T phi - psi^delta|| <= delta} (Tikhonov-H^s + discrepancy, 1-D search);
  rho = smallest multiple of 0.5 >= 1.5 rho_min.

## Keys of `res5.json`
Top level: `params`; `energy`, `poly`, `counts` (alpha independent); `alphas` -> {"0.6": {...stages}, "0.9": {...}};
the saturation stage is under `alphas["0.6"]["saturation"]`.

* `kernel`: `G0`, `gamma1`, `gamma2`; `theta`, `kappa0`, `kappa1` (dict over x); `normT_QX`, `normT_FFT` (= sup sigma);
  `min_logP0_QX` (= 0, attained at `argmin_eta_QX` = 0); `max_increase_log|P|_in_x` (monotonicity of |P(x,eta)| in x, 161 x
  values, eta <= 1e40); `max_log|Q|` (<= 0 means |Q| <= 1); `ode_check`, `ode_max_relerr` (engine P, d_xP vs. an independent
  ODE solve of Y' = A_j Y with the DtN condition at x = L); `eta_max_fft`, `dt`, `T0`, `N`.
* `energy` (Lemma 2.4, 300 random parameter sets, alpha in (0.05,0.99)): `max_increase_of_log|P|_in_x`, `min_log|P(0)|`,
  `max_log|Q|`, `n_violations`.
* `poly` (Lemma 3.1, lambda in {0} U logspace(-14,0,40001), beta in {1,2,4,6}): `gegenbauer_maxdiff_k5/k20` (recursion vs.
  Kindermann's closed form), per k in {10,100,1000,4000}: `max_abs_r`, `min_r`, `max_q`, `markov_ratio` = sup|1-r_k|/min(2,2k^2 lambda),
  `k_sup_r_sqrtlam` = k sup|r_k| lambda^{1/2}, `k2_sup_r_lam` = k^2 sup|r_k| lambda.
* `dataB`: `coef` (a_j, T_j, m_j, kappa, `noise_norm_formula`), `fit_resid_L2_0_80` (misfit to the hidden record),
  `noise_L2_grid`, `psi_L2`, `psi_max`, `psi_tmax`, `rho_min`, `tik_param`, `rho`, `rho_over_rhomin`, `Lc` = ln(rho/delta),
  `hidden` (H^s norm of the hidden inlet and its data distance; diagnostic only, not for the paper).
* `exB`: `kstar_LW[tau]`, `kstar_NE[beta][tau]`; `k_frames` (Landweber k shown in the band frames); `band[x]`:
  `LW_k<k>` = (Delta, Delta^(1)) at the frame k, `LW_tau<tau>`, `NE_tau<tau>` = (Delta, Delta^(1)) at the DP index;
  `resband[LW|NE]`: `phik_Hs` (= ||phi_{k*}||_{H^s}), `resid_over_delta`, `B[x]` = (B_x, B_x^(1)) residual band of Theorem 4.1(iv).
* `exA`: `HsA`, `rho`, `Hs_grid`, `y_L2`, `trunc_bound["x_j"]` (bound for the part of c_A beyond the fine grid);
  `LW["<delta>_<tau>"]`: `k`, `err["x_j"]` = sup_t |d_x^j c_{k*} - d_x^j c_A| (whole window), `phik_Hs`;
  `NE["<beta>_<delta>_<tau>"]`: `k` (and `err`, `phik_Hs` for beta = 2); `LW_resid_monotone`, `LW_resid_maxincrease`.
* `qx` (npz arrays): `kLW`, `LW_x<x>` (rows (S0,A0,S1,A1) per k), `kNE_b<beta>`, `NE_b<beta>_x<x>`; json: Nesterov filter
  extrema on QX (`qmax`, `rmax`, `rmin`).  Delta_k(x) = delta*S0 + rho*A0, Delta_k^(1)(x) = delta*S1 + rho*A1.
* `semi` (delta = 1e-3, rho = rho_B): per "x_j": `LW_kopt` (continuous minimiser), `LW_min`, `LW_flat_k` (k-range with
  Delta <= 1.2 min), `NE<beta>_kopt`, `NE<beta>_min`, `NE<beta>_flat_k` (on the Nesterov k-grid, 40 points/decade).
* `dp` (Example A, alpha = 0.6): per "<delta>_<tau>": `kLW`, `kNE` (beta = 2); for x in {0,0.4,0.8,1.2} (suffix `_flux` for
  j = 1): `DeltaLW_x`, `DeltaNE_x` (band at k*), `effLW_x`, `effNE_x` = Delta_{k*}/min_k Delta_k, `errratio_x` = true error/band
  (Landweber), `errratioNE_x`, `resband_x` (B_x((tau+1)delta, rho+||phi_{k*}||_{H^s})), `resband_over_Delta_x`;
  `max_errratio_LW`, `max_errratio_NE`.
* `rates` (data free, rho = rho_A, `deltas` = logspace(-1,-30,59)): per "x_j" lists over delta: `LW_prior` (Delta at the a
  priori k(delta) of Corollary 5.6(i), `k_LW_prior`), `LW_min`, `LW_kopt`, `E` (optimal error, illustration), `NE_prior`, `NE_min`,
  `NE_kopt` (NaN where k > 1e6), `comp_*` (compensated by rho^{1-theta} delta^theta L^kappa_j, x > 0; by rho L^{-(2s-1-j alpha)/alpha},
  x = 0), slopes `slope_*_1e-20_1e-30`, `slope_pred_at_1e-30` = theta - kappa/L; DP with Example A data: `dA`, `DP_LW`, `DP_NE`,
  `minLW_A`, `minNE_A`, `comp_DP_LW`, `comp_DP_NE`; `theta`, `kappa`, `log_exponent` (x = 0).
* `eff` (QX at half density, verified < 3e-7 rel.; npz: `x` = 0:0.1:1.5, `d` = 1e-1..1e-30, `prior_j<j>`, `opt_j<j>` = Delta/E_j, `kopt_j<j>`); json: min/max.
* `precond` (Table T5; step omega_r (1+eta^2)^r sigma^2, `omega_r<r>` = 1/sup, here 1): per "r<r>_<ex>_<delta>": `kLW`, `kNE`, `LW_D<j>_x<x>`, `NE_D<j>_x<x>`.
* `timing`: per case "<ex>_<delta>": `a_closed_form` (k, sec), `b_LW_time` (time-domain Landweber, one FFT pair per step,
  `diff_vs_closed` relative sup difference to the closed form), `c_NE_time` (time-domain Nesterov, 3 FFTs per step),
  `d_NE_spectral`, `d_LW_spectral` (recursions on the spectra, no FFT in the loop), `fft_pair_sec`.
* `checks`: `attainment` (extremal pair for (x,j,k,t0) on the FFT grid; `ratio` = actual error of the k-th time-domain iterate /
  discrete Delta; `grid_over_QX`; `inlet_Hs_over_rho`, `noise_over_delta`, `max_imag`, `neg_time_fraction` = share of
  ||phi||^2 in t < 0), `quad_conv` (+ `quad_max_rel_double/half`), `fft_doubling` (base / 2T / 2N: rho_min_B, k*_B, Example A k*,
  sup error at x = 0), `NE_rk_fft` (max|r_k|, min r_k on the FFT grid, k <= 5000).
* `counts` (alpha in {0.3,0.6,0.9}, Example A, tau = 1.1): `G0`, `rho`, `counts[delta]`: `kLW`, `kNE`, `kopt_LW_x04`,
  `k_prior_LW`, `k_prior_NE`.
* `saturation` (alpha = 0.6, phi^ = sigma^{2mu} w^, w(t) = t^2 e^{-t}/||.||, ||noise|| = delta, tau = 1.1): per `mu<mu>`:
  `LW`, `Tik`, `NE2.0`, `NE6.0` -> per delta: `k` (or Tikhonov `a`), `err[x]` (sup error at x = 0, 0.4); `pred_exponent[x]`
  = (2mu+theta)/(2mu+1); `slopes["<meth>_x<x>"]` (LS fit over 1e-12 <= delta <= 1e-5).

## Figures (PDF/EPS with embedded TrueType fonts, PNG at 600 dpi, 6.3 in wide, fonts 8-9 pt, Okabe-Ito colours)
Paper figures: Figure 1 = `fig_data` (record of Example B), Figure 2 = `fig_bandframes` (Example B, alpha = 0.6, k = 1, k*/10,
k*, 10^4 k*), Figure 3 = `fig_semiconv` (Delta_k versus k), Figure 4 = `fig_counts`, Figure 5 = `fig_dp`, Figure 6 = `fig_rates`.
Additional (not in the paper): `fig_bandframes_flux`, `fig_eff`, `fig_saturation`.

## Tables (`tables5.tex`)
T1 parameters/constants, T1b theta and kappa_j, T2 k* vs delta (Ex. A), T2b alpha-dependence of k*, T2c a priori and worst-case
indices, T2d CPU time, T3 Example B half-widths at k* (alpha = 0.6, 0.9), T4 DP across tau, T5 preconditioning, T6 saturation slopes.

## Implementation notes
* Band frames use k = 1, k*/10, k*, 10^4 k* (k*/100 rounds to 1; noise widening of the band becomes visible only near 10^4 k*).
* Preconditioner implemented as omega_r Lambda^{+2r} T* (the admissible, accelerating sign; Lambda^{-2r} slows the iteration).
* Example B coefficients: powers (2,3,5,8) and T_j in [0.7, 50] (a kink at t = 0 or very short time scales make rho_min
  explode for alpha = 0.9); exponential terms only (a t^{-1-alpha} tail would wrap around the T0 = 100 window).
* Nesterov half-widths on QX only up to k = 1e6 (rates/eff Nesterov curves stop where the needed k exceeds 1e6).
