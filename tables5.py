"""tables5.tex: plain tabular environments, 4 significant digits.  Usage: python3 tables5.py"""
import json, os
import numpy as np
OUT = os.environ.get('LNTS_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')); PARTS = f'{OUT}/parts'
def J(st, a='0.6'):
    p = f'{PARTS}/{st}_a{a}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def f4(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)): return '--'
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and abs(v) < 1e7): return f'{int(v)}'
    s = f'{v:.4g}'
    if 'e' in s:
        m, e = s.split('e'); return f'${m}\\times10^{{{int(e)}}}$'
    return s
def fe(v):   # float in exponent notation, 4 sig
    if v is None: return '--'
    m, e = f'{v:.3e}'.split('e'); return f'${float(m):.4g}\\times10^{{{int(e)}}}$'
def dl(d): return f'$10^{{{int(round(np.log10(d)))}}}$'
L = []
def tab(caption, label, cols, head, rows):
    L.append(f'% {caption}\n% label: {label}')
    L.append('\\begin{tabular}{' + cols + '}\n\\hline')
    L.append(head + ' \\\\\n\\hline')
    for r in rows: L.append(' & '.join(r) + ' \\\\')
    L.append('\\hline\n\\end{tabular}\n')

# ---------------------------------------------------------------------------- T1 parameters and derived constants
K6, K9 = J('kernel', '0.6'), J('kernel', '0.9')
B6, B9 = J('dataB', '0.6'), J('dataB', '0.9'); A6, A9 = J('exA', '0.6'), J('exA', '0.9')
rows = [['$d_1,\\ v_1,\\ d_2,\\ v_2$', '1.2, 0.6, 0.4, 1.0', '1.2, 0.6, 0.4, 1.0'],
        ['$\\ell,\\ L,\\ n_*,\\ s$', '0.8, 1.6, 0.7, 1.25', '0.8, 1.6, 0.7, 1.25'],
        ['$\\gamma_1,\\ \\gamma_2$', f"{f4(K6['gamma1'])}, {f4(K6['gamma2'])}", f"{f4(K9['gamma1'])}, {f4(K9['gamma2'])}"],
        ['$G_0$', f4(K6['G0']), f4(K9['G0'])],
        ['$\\|T\\|=\\sup_\\eta\\sigma(\\eta)$ (QX / FFT grid)', f"{f4(K6['normT_QX'])} / {f4(K6['normT_FFT'])}", f"{f4(K9['normT_QX'])} / {f4(K9['normT_FFT'])}"],
        ['$\\omega$', '1', '1'],
        ['Example B: $\\varrho_{\\min}(\\psi^\\delta)$, $\\varrho$, $\\mathcal L$', f"{f4(B6['rho_min'])}, {f4(B6['rho'])}, {f4(B6['Lc'])}", f"{f4(B9['rho_min'])}, {f4(B9['rho'])}, {f4(B9['Lc'])}"],
        ['Example A: $\\|\\varphi_A\\|_{H^s}$, $\\varrho_A$', f"{f4(A6['HsA'])}, {f4(A6['rho'])}" if A6 else '--', f"{f4(A9['HsA'])}, {f4(A9['rho'])}" if A9 else '--']]
tab('T1: parameters and derived constants', 'tab:par', 'lcc', 'quantity & $\\alpha=0.6$ & $\\alpha=0.9$', rows)
rows = []
for x in ['0.0', '0.2', '0.4', '0.6', '0.8', '1.0', '1.2', '1.4']:
    rows.append([x, f4(K6['theta'][x]), f4(K6['kappa0'][x]), f4(K6['kappa1'][x]), f4(K9['kappa0'][x]), f4(K9['kappa1'][x])])
tab('T1b: Hoelder exponent theta(x) (alpha independent) and log exponents kappa_0, kappa_1', 'tab:theta', 'cccccc',
    '$x$ & $\\theta(x)$ & $\\kappa_0$ ($\\alpha=0.6$) & $\\kappa_1$ ($\\alpha=0.6$) & $\\kappa_0$ ($\\alpha=0.9$) & $\\kappa_1$ ($\\alpha=0.9$)', rows)

# ---------------------------------------------------------------------------- T2 iteration counts
S6 = J('semi', '0.6'); R6 = J('rates', '0.6')
if A6:
    rows = []
    for d in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        key = f'{d:.6g}_1.1'
        r = [dl(d), f4(A6['LW'][key]['k'])] + [f4(A6['NE'][f'{b}_{key}']['k']) for b in ['1.0', '2.0', '4.0']]
        rows.append(r)
    tab('T2: discrepancy indices k_* (tau = 1.1), Example A, alpha = 0.6', 'tab:counts', 'ccccc',
        '$\\delta$ & Landweber & Nesterov $\\beta=1$ & $\\beta=2$ & $\\beta=4$', rows)
C = J('counts', '0')
if C:
    rows = []
    for d in ['0.01', '0.001', '0.0001', '1e-05', '1e-06']:
        r = [dl(float(d))]
        for a in ['0.3', '0.6', '0.9']:
            c = C[f'alpha{a}']['counts'][d]; r += [f4(c['kLW']), f4(c['kNE'])]
        rows.append(r)
    tab('T2b: alpha dependence of k_* (Example A, tau = 1.1); LW / Nesterov beta=2', 'tab:counts_alpha', 'ccccccc',
        '$\\delta$ & \\multicolumn{2}{c}{$\\alpha=0.3$} & \\multicolumn{2}{c}{$\\alpha=0.6$} & \\multicolumn{2}{c}{$\\alpha=0.9$} \\\\\n & LW & Nest. & LW & Nest. & LW & Nest.', rows)
    rows = []
    for d in ['0.01', '0.001', '0.0001', '1e-05', '1e-06']:
        r = [dl(float(d))]
        for a in ['0.3', '0.6', '0.9']:
            c = C[f'alpha{a}']['counts'][d]; r += [f4(c['k_prior_LW']), f4(c['kopt_LW_x04'])]
        rows.append(r)
    tab('T2c: data-free indices: a priori k(delta) of Corollary 5.6(i) and k_opt(0.4) minimising Delta_k(0.4) (Landweber, rho_A)', 'tab:kprior', 'ccccccc',
        '$\\delta$ & \\multicolumn{2}{c}{$\\alpha=0.3$} & \\multicolumn{2}{c}{$\\alpha=0.6$} & \\multicolumn{2}{c}{$\\alpha=0.9$} \\\\\n & $k(\\delta)$ & $k_{\\rm opt}(0.4)$ & $k(\\delta)$ & $k_{\\rm opt}(0.4)$ & $k(\\delta)$ & $k_{\\rm opt}(0.4)$', rows)
T = J('timing', '0.6')
if T:
    rows = []
    for key, lab in [('B_0.001', 'B, $10^{-3}$'), ('A_0.001', 'A, $10^{-3}$'), ('A_0.0001', 'A, $10^{-4}$'), ('A_1e-05', 'A, $10^{-5}$')]:
        r = T[key]
        rows.append([lab, f"{f4(r['a_closed_form']['k'])}", f4(r['a_closed_form']['sec']), f4(r['d_LW_spectral']['sec']), f4(r['b_LW_time']['sec']),
                     f"{f4(r['c_NE_time']['k'])}", f4(r['d_NE_spectral']['sec']), f4(r['c_NE_time']['sec'])])
    tab('T2d: CPU time in seconds (N = 2^16, one core); (a) closed form + bisection, (s) spectral recursion, (t) time-domain iteration with FFT pairs',
        'tab:cpu', 'lccccccc', 'data, $\\delta$ & $k_*^{\\rm LW}$ & LW (a) & LW (s) & LW (t) & $k_*^{\\rm Nest}$ & Nest. (s) & Nest. (t)', rows)

# ---------------------------------------------------------------------------- T3 Example B bands at k_*
for a, EB in [('0.6', J('exB', '0.6')), ('0.9', J('exB', '0.9'))]:
    if not EB: continue
    kL = EB['kstar_LW']['1.1']; kN = EB['kstar_NE']['2.0']['1.1']; rows = []
    for x in ['0.0', '0.2', '0.4', '0.6', '0.8', '1.0', '1.2', '1.4']:
        b = EB['band'][x]; rb = EB['resband']
        rows.append([x, f4(b['LW_tau1.1'][0]), f4(b['NE_tau1.1'][0]), f4(rb['LW']['B'][x][0]), f4(b['LW_tau1.1'][1]), f4(b['NE_tau1.1'][1]), f4(rb['LW']['B'][x][1])])
    tab(f'T3 (alpha = {a}): Example B, certified half-widths at the DP index (tau = 1.1): Landweber k_* = {kL}, Nesterov (beta = 2) k_* = {kN}; residual band B_x of Theorem 4.1(iv) for Landweber',
        f'tab:bandsB_a{a}', 'ccccccc', '$x$ & $\\Delta_{k_*}$ LW & $\\Delta_{k_*}$ Nest. & $B_x$ LW & $\\Delta^{(1)}_{k_*}$ LW & $\\Delta^{(1)}_{k_*}$ Nest. & $B^{(1)}_x$ LW', rows)

# ---------------------------------------------------------------------------- T4 DP across tau
D4 = J('dp', '0.6')
if D4:
    rows = []
    for d in ['0.01', '0.0001', '1e-06']:
        for tau in ['1.01', '1.1', '1.5', '2.0']:
            r = D4[f'{d}_{tau}']
            rows.append([dl(float(d)), tau, f4(r['kLW']), f4(r['kNE']), f4(r['effLW_0.4']), f4(r['effNE_0.4']), f4(r['errratio_0.0']), f4(r['errratio_0.4']), f4(r['errratio_0.8'])])
    tab('T4: discrepancy principle, Example A (alpha = 0.6): k_*, ratio Delta_{k_*}(0.4)/min_k Delta_k(0.4), and true error / band sup_t|c_{k_*}-c_A| / Delta_{k_*}(x) (Landweber)',
        'tab:dp', 'ccccccccc', '$\\delta$ & $\\tau$ & $k_*^{\\rm LW}$ & $k_*^{\\rm Nest}$ & eff. LW & eff. Nest. & $x=0$ & $x=0.4$ & $x=0.8$', rows)

# ---------------------------------------------------------------------------- T5 preconditioning
P = J('precond', '0.6')
if P:
    rows = []
    for ex in ['B_0.001', 'A_0.01', 'A_0.0001', 'A_1e-06']:
        for r in ['0.0', '0.5', '1.0']:
            q = P[f'r{r}_{ex}']
            rows.append([('B' if ex[0] == 'B' else 'A') + ', ' + dl(q['d']), r, f4(q['kLW']), f4(q['kNE']), f4(q['LW_D0_x0.0']), f4(q['LW_D0_x0.4']), f4(q['LW_D0_x0.8']), f4(q['NE_D0_x0.4'])])
    tab('T5: Hilbert-scale preconditioning omega_r Lambda^{2r} T^* (symbol omega_r(1+eta^2)^r, omega_r = 1 here): DP indices (tau = 1.1) and half-widths at k_*', 'tab:precond', 'cccccccc',
        'data, $\\delta$ & $r$ & $k_*^{\\rm LW}$ & $k_*^{\\rm Nest}$ & $\\Delta_{k_*}(0)$ LW & $\\Delta_{k_*}(0.4)$ LW & $\\Delta_{k_*}(0.8)$ LW & $\\Delta_{k_*}(0.4)$ Nest.', rows)

# ---------------------------------------------------------------------------- T6 saturation slopes
Sa = J('saturation', '0.6')
if Sa:
    rows = []
    for mu in ['0.25', '0.5', '1.0', '2.0']:
        s = Sa[f'mu{mu}']; sl = s['slopes']
        for x in ['0.0', '0.4']:
            rows.append([mu, x, f4(s['pred_exponent'][x])] + [f4(sl.get(f'{m}_x{x}')) for m in ['LW', 'NE2.0', 'NE6.0', 'Tik']])
    tab('T6: saturation test, fitted slopes of the DP error vs delta (1e-12 <= delta <= 1e-5) against the order-optimal exponent (2mu+theta)/(2mu+1)',
        'tab:sat', 'ccccccc', '$\\mu$ & $x$ & $\\frac{2\\mu+\\theta}{2\\mu+1}$ & Landweber & Nest. $\\beta=2$ & Nest. $\\beta=6$ & Tikhonov', rows)

open(f'{OUT}/tables5.tex', 'w').write('% Paper 5 tables (generated by tables5.py from parts/*.json; 4 significant digits)\n\n' + '\n'.join(L))
print('written tables5.tex', len(L))
