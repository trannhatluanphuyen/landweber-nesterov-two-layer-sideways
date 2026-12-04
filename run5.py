"""Paper numerics driver.
Usage:  python3 run5.py <alpha> <stage>[,<stage>...]      stages: kernel, dataB, exA, exB, qx, rates, eff, precond, timing, checks
        python3 run5.py 0 energy|poly|counts|saturation    (alpha-independent / multi-alpha stages)
        python3 run5.py merge                              -> res5.json
Each stage writes parts/<stage>_a<alpha>.json (numbers) and parts/<stage>_a<alpha>.npz (arrays for figures).
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core5 import *
from scipy.optimize import least_squares
from scipy.integrate import quad

OUT = os.environ.get('LNTS_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')); PARTS = f'{OUT}/parts'; os.makedirs(PARTS, exist_ok=True)
XT = [round(0.2*i, 1) for i in range(8)]                 # table grid 0, 0.2, ..., 1.4
XF = [0.0, 0.4, 0.8, 1.2]                                # figure grid
XALL = sorted(set(XT+XF+[1.5]))
TAUS = [1.01, 1.1, 1.5, 2.0]; TAU0 = 1.1
DA = [float(10**(-j/4)) for j in range(4, 33)]           # Example A noise levels 1e-1 ... 1e-8
DA_TAB = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
DELTA_B = 1e-3
BETAS = [1.0, 2.0, 4.0]
KGRID_LW = np.unique(np.round(np.logspace(0, 12, 481)))
def kgrid_ne(K): return np.unique(np.round(np.logspace(0, np.log10(K), int(40*np.log10(K))+1))).astype(int)
ALPHA = None


def sig4(v): return float(f'{v:.4g}')
def J(o):
    if isinstance(o, dict): return {str(k): J(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [J(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return J(o.tolist())
    return o
def save(stage, R, S=None):
    tag = f'{stage}_a{ALPHA}'
    json.dump(J(R), open(f'{PARTS}/{tag}.json', 'w'), indent=1)
    if S: np.savez_compressed(f'{PARTS}/{tag}.npz', **S)
    print('saved', tag, flush=True)
def load(stage, a=None):
    a = ALPHA if a is None else a
    return json.load(open(f'{PARTS}/{stage}_a{a}.json'))
def loadz(stage, a=None):
    a = ALPHA if a is None else a
    return dict(np.load(f'{PARTS}/{stage}_a{a}.npz', allow_pickle=True))
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


# ============================================================================ kernel facts, Lemma 2.4 (main sets)
def stage_kernel(al):
    e = make_engine(al); g = Grid(e); R = {}
    R['G0'] = e.Th0; R['gamma1'] = e.th1; R['gamma2'] = e.th2
    R['theta'] = {x: theta(e, x) for x in XALL}; R['kappa0'] = {x: kappa(e, x, 0) for x in XALL}
    R['kappa1'] = {x: kappa(e, x, 1) for x in XALL}
    # sup sigma (=||T||) on QX and on the FFT grid
    lK0 = e._logs(0.0)[0]
    R['min_logP0_QX'] = float(lK0.min()); R['argmin_eta_QX'] = float(e.QX[np.argmin(lK0)])
    R['normT_QX'] = float(np.exp(-lK0.min())); R['normT_FFT'] = float(g.lam.max()**0.5)
    # monotonicity of |P(x,eta)| in x and |Q| <= 1 (log-moduli on QX, 161 x-values)
    xs = np.linspace(0, e.l2, 161); prev = None; worst = -np.inf; qmax = -np.inf
    for x in xs:
        lK = e._logs(float(x))[1]; lR = e._logs(float(x))[3]
        m = np.isfinite(lK) & (e.QX < 1e40)
        if prev is not None: worst = max(worst, float(np.max((lK-prev)[m])))
        qmax = max(qmax, float(np.max(lR[m]))); prev = lK
        e._cache.pop(float(x), None)
    R['max_increase_log|P|_in_x'] = worst; R['max_log|Q|'] = qmax
    # ODE check of P and d_x P (state Y = (c^, n dc^/dx), DtN at x = L)
    from scipy.integrate import solve_ivp
    P = PAR; chk = []
    for eta in [0.3, 2.0, 15.0]:
        z = (1j*eta)**al; k2 = (np.sqrt(P['v2']**2+4*P['d2']*z)-P['v2'])/(2*P['d2'])
        def rhs(x, Y):
            d, v, n = (P['d2'], P['v2'], P['ns']) if x > P['ell'] else (P['d1'], P['v1'], 1.0)
            return [Y[1]/n, n*z/d*Y[0]+v/d*Y[1]]
        s1 = solve_ivp(rhs, [P['L'], P['ell']], np.array([1.0, -P['ns']*k2], complex), rtol=1e-12, atol=1e-14)
        s2 = solve_ivp(rhs, [P['ell'], 0], s1.y[:, -1], rtol=1e-12, atol=1e-14, dense_output=True)
        for x in [0.0, 0.4]:
            Y = s2.sol(x); K = e.K(x, np.array([eta]))[0]; dK = e.dK(x, np.array([eta]))[0]
            chk.append(dict(eta=eta, x=x, relerr_P=abs(Y[0]-K)/abs(K), relerr_dP=abs(Y[1]-dK)/abs(dK)))
    R['ode_check'] = chk; R['ode_max_relerr'] = max(max(c['relerr_P'], c['relerr_dP']) for c in chk)
    R['eta_max_fft'] = float(np.abs(g.z).max()); R['dt'] = g.dt; R['T0'] = g.T; R['N'] = g.N
    log('kernel', {k: v for k, v in R.items() if k not in ('ode_check',)})
    save('kernel', R)


def stage_energy():
    """Lemma 2.4 on 300 random parameter sets (log-moduli, no overflow)."""
    rng = np.random.default_rng(5); worst = -np.inf; minP0 = np.inf; maxQ = -np.inf; viol = 0
    Z = np.concatenate([np.linspace(0, 1e-3, 50)[:-1], np.logspace(-3, 12, 3000)])
    for trial in range(300):
        d1, d2 = rng.uniform(0.05, 3, 2); v1, v2 = rng.uniform(0.01, 3, 2); a = rng.uniform(0.1, 2); b = a+rng.uniform(0.1, 2)
        ns = rng.uniform(0.1, 5); al = rng.uniform(0.05, 0.99)
        e = Engine(d1, v1, d2, v2, a, b, ns, al, N=2**6, p=1.0); e.QX = Z; e.XMAX = Z[-1]
        prev = None; bad = False
        for x in np.linspace(0, b, 81):
            lK0, lK, _, lR, _ = e._logs(float(x)); m = np.isfinite(lK)
            if prev is not None:
                inc = float(np.max((lK-prev)[m])); worst = max(worst, inc); bad |= inc > 1e-10
            maxQ = max(maxQ, float(np.max(lR[np.isfinite(lR)]))); prev = lK
        minP0 = min(minP0, float(np.min(lK0[np.isfinite(lK0)]))); viol += bad
    R = {'n_sets': 300, 'max_increase_of_log|P|_in_x': worst, 'min_log|P(0)|': minP0, 'max_log|Q|': maxQ,
         'n_violations': int(viol), 'eta_grid': '0..1e12 (3049 pts)', 'x_grid': '81 points on [0,L]'}
    log('energy', R); save('energy', R)


def stage_poly():
    """Nesterov residual polynomials (Lemma 3.1)."""
    from scipy.special import eval_gegenbauer
    lam = np.concatenate([[0.0], np.logspace(-14, 0, 40001)]); R = {}
    for beta in [1.0, 2.0, 4.0, 6.0]:
        r0 = np.ones_like(lam); r1 = 1-lam; rec = {}
        for k in range(1, 4000):
            a = (k-1)/(k+beta); r2 = (1-lam)*(r1+a*(r1-r0)); r0, r1 = r1, r2; kk = k+1
            if kk in (5, 20):   # Gegenbauer representation (Kindermann 2021, Thm 1)
                ga = (beta+1)/2; s = np.sqrt(1-lam)
                rg = (1-lam)**((kk+1)/2)*eval_gegenbauer(kk-1, ga, s)/eval_gegenbauer(kk-1, ga, 1.0)
                rec[f'gegenbauer_maxdiff_k{kk}'] = float(np.max(np.abs(rg-r1)))
            if kk in (10, 100, 1000, 4000):
                q = 1-r1; lp = lam[1:]; rp = r1[1:]
                mk = np.minimum(2, 2*kk**2*lam)
                rec[f'k{kk}'] = dict(max_abs_r=float(np.abs(r1).max()), min_r=float(r1.min()), max_q=float(q.max()),
                                     markov_ratio=float(np.max(np.abs(q[1:])/mk[1:])),
                                     k_sup_r_sqrtlam=float(kk*np.max(np.abs(rp)*lp**0.5)),
                                     k2_sup_r_lam=float(kk**2*np.max(np.abs(rp)*lp)))
        R[f'beta{beta}'] = rec; log('poly', beta, rec)
    save('poly', R)


# ============================================================================ Example B: explicit data
def phiH_hat(z):    # hidden inlet (only used to construct the explicit formula; not reported in the paper)
    return C2PI*(1.2*np.e/2/(0.5+1j*z)**2+0.5*np.e**2/2.25*2*np.exp(-7j*z)/(4/3+1j*z)**3)


MB = (2, 3, 5, 8)
def psiB_formula(t, C):
    tp = np.clip(t, 0, None)
    sm = sum(C[f'a{j+1}']*tp**MB[j]*np.exp(-tp/C[f'T{j+1}']) for j in range(4))
    nz = C['kappa']*nB(tp)
    return np.where(t > 0, sm+nz, 0.0), np.where(t > 0, sm, 0.0), np.where(t > 0, nz, 0.0)


def nB(t):
    return np.sin(4.1*t)*np.exp(-t/20)+0.45*np.sin(9.4*t+0.3)*np.exp(-t/8)-0.25*np.sin(15.2*t)*np.exp(-t/40)


def rho_min(g, yh, d):
    """min ||phi||_{H^s} s.t. ||T phi - y|| <= d  (Tikhonov-H^s with discrepancy, 1-D search)."""
    def res(la):
        q = 1/(1+np.exp(la)*g.w*g.M**2); return g.L2((1-q)*yh)
    la = brentq(lambda la: res(la)-d, -120, 40, xtol=1e-13)
    q = 1/(1+np.exp(la)*g.w*g.M**2)
    return g.Hs(q*g.P0*yh), float(np.exp(la))


def stage_dataB(al):
    e = make_engine(al); g = Grid(e); t = g.t; R = {}
    y0 = g.inv(phiH_hat(g.z)/g.P0)                      # forward data of the hidden inlet
    m = (t > 0) & (t < 80); tt = t[m]; yy = y0[m]; w = np.sqrt(g.dt)
    def basis(lT):
        T = np.exp(lT); return np.stack([tt**MB[j]*np.exp(-tt/T[j]) for j in range(4)], 1)
    def res(lT):
        B = basis(lT); a, *_ = np.linalg.lstsq(B, yy, rcond=None); return (B@a-yy)*w
    best = None
    for init in [(2, 1.5, 1.2, 1.5), (3, 2, 1.5, 2), (1.5, 1, 2, 2.5), (4, 2.5, 1.0, 1.8), (2.5, 3, 2, 1.2), (6, 3, 1.5, 1), (1, 1, 1, 1)]:
        r = least_squares(res, np.log(init), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000,
                          bounds=(np.log(0.7)*np.ones(4), np.log(50)*np.ones(4)))   # time scales T_j in [0.7, 50]
        if best is None or r.cost < best.cost: best = r
    B = basis(best.x); a, *_ = np.linalg.lstsq(B, yy, rcond=None); T = np.exp(best.x)
    C = {}
    for j in range(4): C[f'a{j+1}'] = sig4(a[j]); C[f'T{j+1}'] = sig4(T[j]); C[f'm{j+1}'] = MB[j]
    nn = np.sqrt(quad(lambda s: nB(s)**2, 0, 2000, limit=4000)[0])
    C['kappa'] = sig4(0.85*DELTA_B/nn); C['noise_norm_formula'] = C['kappa']*nn
    fe, fs, fn = psiB_formula(t, C); yh = g.fwd(fe)
    rmin, ad = rho_min(g, yh, DELTA_B)
    rho = float(np.ceil(1.5*rmin*2)/2)
    # hidden inlet: is it admissible for the formula data?  (diagnostic only)
    hid_res = g.L2(phiH_hat(g.z)/g.P0-yh); hid_Hs = g.Hs(phiH_hat(g.z))
    R = dict(coef=C, delta=DELTA_B, fit_resid_L2_0_80=float(np.sqrt(2*best.cost)), noise_L2_grid=g.L2(g.fwd(fn)),
             psi_L2=g.L2(yh), psi_max=float(fe.max()), psi_tmax=float(t[np.argmax(fe)]),
             rho_min=rmin, tik_param=ad, rho=rho, rho_over_rhomin=rho/rmin, Lc=float(np.log(rho/DELTA_B)),
             hidden=dict(Hs=hid_Hs, data_dist=hid_res, data_dist_over_delta=hid_res/DELTA_B))
    log('dataB', R)
    S = dict(t=t[(t > -1) & (t < 40)], f=fe[(t > -1) & (t < 40)], fs=fs[(t > -1) & (t < 40)], fn=fn[(t > -1) & (t < 40)])
    save('dataB', R, S)


def dataB_yh(g, al):
    C = load('dataB', al)['coef']; fe, fs, fn = psiB_formula(g.t, C); return g.fwd(fe)


# ============================================================================ Example B: DP, bands, frames
def stage_exB(al):
    e = make_engine(al); g = Grid(e); sp = Spec(e, XALL); D = load('dataB', al); rho = D['rho']; d = DELTA_B
    yh = dataB_yh(g, al); t = g.t; R = {}; S = {}
    it = np.where((t >= -2) & (t <= 15))[0][::2]; S['t'] = t[it]
    # DP indices
    kL = {tau: lw_dp(g, yh, tau, d) for tau in TAUS}
    kN = {}
    for beta in BETAS:
        o = nesterov_dp_multi(g, yh, 0*yh, [d], TAUS, beta)
        kN[beta] = {tau: o[(d, tau)][0] for tau in TAUS}
        if beta == 2.0: qN = {tau: o[(d, tau)][1] for tau in TAUS}
    R['kstar_LW'] = kL; R['kstar_NE'] = kN
    log('exB kstar', kL, kN)
    k0 = kL[TAU0]; kn0 = kN[2.0][TAU0]
    # frames: k in {1, k*/10, k*, 100 k*, 10^4 k*} (Landweber)
    kfr = sorted(set([1, max(1, int(round(k0/10))), k0, 100*k0, 10**4*k0]))
    R['k_frames'] = kfr
    for x in XF:
        for j in [0, 1]:
            Pj = g.Pj(x, j)
            for k in kfr:
                S[f'c_x{x}_j{j}_k{k}'] = g.inv(lw_q(g, k)*Pj*yh)[it]
            S[f'cN_x{x}_j{j}'] = g.inv(qN[TAU0]*Pj*yh)[it]
    # band half-widths at all frames and at k* (both methods): data-free
    band = {}
    for x in XALL:
        rec = {}
        for k in kfr:
            S0, A0, S1, A1 = sp.lw_comps(x, k); rec[f'LW_k{k}'] = (d*S0+rho*A0, d*S1+rho*A1)
        band[x] = rec
    # Nesterov band at k*: QX recursion
    outN, ext = nesterov_qx(sp, 2.0, [kN[2.0][tau] for tau in TAUS], XALL)
    for x in XALL:
        for tau in TAUS:
            S0, A0, S1, A1 = outN[kN[2.0][tau]][x]; band[x][f'NE_tau{tau}'] = (d*S0+rho*A0, d*S1+rho*A1)
        for tau in TAUS:
            S0, A0, S1, A1 = sp.lw_comps(x, kL[tau]); band[x][f'LW_tau{tau}'] = (d*S0+rho*A0, d*S1+rho*A1)
    R['band'] = band
    # residual band (Theorem 4.1(iv)) at k*, tau0
    rb = {}
    for meth, q in [('LW', lw_q(g, k0)), ('NE', qN[TAU0])]:
        Hk = g.Hs(q*g.P0*yh); resid = g.L2((1-q)*yh)
        rb[meth] = dict(phik_Hs=Hk, resid_over_delta=resid/d,
                        B={x: [Bres(sp, x, j, (TAU0+1)*d, rho+Hk)[0] for j in [0, 1]] for x in XALL})
    R['resband'] = rb
    # table T3 printout
    for x in XT:
        log(f'x={x}: LW Delta={band[x][f"LW_tau{TAU0}"]}, NE Delta={band[x][f"NE_tau{TAU0}"]}, resband LW {rb["LW"]["B"][x]}')
    save('exB', R, S)


# ============================================================================ Example A
def exact_A(al, xs, N_f=2**20):
    """exact c_A(x,t), d_x c_A(x,t) on the base grid via a 16x finer grid (eta_max 16x larger) + truncation bounds."""
    ef = make_engine(al, N=N_f); gf = Grid(ef); ph = phiA_hat(gf.z); step = N_f//NFFT
    out = {}
    for x in xs:
        for j in [0, 1]:
            v = gf.inv(gf.Pj(x, j)/gf.P0*ph)[::step]           # c = F^{-1}[Q_j phi^]
            if x == 0.0 and j == 0: v = phiA(gf.t[::step])
            out[(x, j)] = v
    # truncation bound (2pi)^{-1/2} 2 int_{eta>eta_max,f} |Q_j||phi^| on QX
    sp = Spec(ef, xs); Z = sp.Z; zf = np.abs(gf.z).max(); tb = {}
    for x in xs:
        lK, ldK, lR, ldR = sp.L[x]
        for j in [0, 1]:
            f = np.exp(ldR if j else lR)*np.abs(phiA_hat(Z)); mm = Z > zf
            tb[(x, j)] = 0.0 if (x == 0 and j == 0) else float(C2PI*2*np.trapezoid(f[mm], Z[mm]))
    return out, tb


def stage_exA(al):
    e = make_engine(al); g = Grid(e); sp = Spec(e, XALL); t = g.t; R = {}; S = {}
    HsA = phiA_Hs(e); rho = float(np.ceil(1.5*HsA*2)/2)
    nh = g.fwd(noiseA(t)); nh = 0.85*nh/g.L2(nh)
    y0 = phiA_hat(g.z)/g.P0
    R.update(HsA=HsA, rho=rho, Hs_grid=g.Hs(phiA_hat(g.z)), y_L2=g.L2(y0))
    XE = [0.0, 0.4, 0.8, 1.2]
    ex, tb = exact_A(al, XE); R['trunc_bound'] = {f'{x}_{j}': v for (x, j), v in tb.items()}
    S['t'] = t[(t >= -2) & (t <= 15)]
    for (x, j), v in ex.items(): S[f'exact_x{x}_j{j}'] = v[(t >= -2) & (t <= 15)]
    S['psiA'] = g.inv(y0)[(t >= -2) & (t <= 15)]; S['noiseA'] = g.inv(nh)[(t >= -2) & (t <= 15)]
    def errs(q, d):
        yh = y0+d*nh; o = {}
        for x in XE:
            for j in [0, 1]:
                o[f'{x}_{j}'] = float(np.max(np.abs(g.inv(q*g.Pj(x, j)*yh)-ex[(x, j)])))
        return o
    # Landweber DP
    LW = {}
    for d in DA:
        for tau in TAUS:
            yh = y0+d*nh; k = lw_dp(g, yh, tau, d); q = lw_q(g, k)
            LW[f'{d:.6g}_{tau}'] = dict(d=d, tau=tau, k=k, err=errs(q, d), phik_Hs=g.Hs(q*g.P0*yh))
        log('exA LW', d, {tau: LW[f'{d:.6g}_{tau}']['k'] for tau in TAUS})
    R['LW'] = LW
    # Nesterov DP (all d, tau in one recursion per beta)
    NE = {}
    for beta in BETAS:
        o = nesterov_dp_multi(g, y0, nh, DA, TAUS, beta, kmax=2*10**6, want_q=(beta == 2.0))
        for (d, tau), (k, q) in o.items():
            rec = dict(d=d, tau=tau, k=k)
            if q is not None:
                rec['err'] = errs(q, d); rec['phik_Hs'] = g.Hs(q*g.P0*(y0+d*nh))
            NE[f'{beta}_{d:.6g}_{tau}'] = rec
        log('exA NE beta', beta, [o[(d, TAU0)][0] for d in DA_TAB if (d, TAU0) in o])
    R['NE'] = NE
    # DP residual monotone for Landweber (check on k = 0..2000 at d = 1e-3)
    yh = y0+1e-3*nh; rs = np.array([lw_resid(g, yh, k) for k in range(0, 2001, 5)])
    R['LW_resid_monotone'] = bool(np.all(np.diff(rs) <= 1e-15)); R['LW_resid_maxincrease'] = float(np.max(np.diff(rs)))
    save('exA', R, S)


# ============================================================================ QX: semi-convergence, bands at k*, k_opt
def stage_qx(al):
    """data-free band components: Landweber on KGRID_LW; Nesterov beta in {1,2,4} on a log grid up to KMAX plus all
    DP indices of Examples A and B.  Stores S_j(x,k), A_j(x,k) so that Delta = delta S + rho A for any (delta, rho)."""
    e = make_engine(al); sp = Spec(e, XALL); S = {}; R = {}
    A = load('exA', al); B = load('exB', al)
    S['kLW'] = KGRID_LW
    for x in XALL:
        S[f'LW_x{x}'] = np.array([sp.lw_comps(x, k) for k in KGRID_LW])
    log('qx LW done')
    KMAX = 10**6
    for beta in BETAS:
        extra = [v['k'] for kk, v in A['NE'].items() if kk.startswith(f'{beta}_') and v['k'] is not None]
        extra += list(B['kstar_NE'][str(beta)].values())
        kg = np.unique(np.concatenate([kgrid_ne(KMAX), np.array([int(k) for k in extra if k is not None], int)]))
        out, ext = nesterov_qx(sp, beta, kg, XALL, log=log)
        S[f'kNE_b{beta}'] = kg
        for x in XALL: S[f'NE_b{beta}_x{x}'] = np.array([out[k][x] for k in kg])
        R[f'NE_b{beta}_filter_extrema'] = ext
        log('qx NE beta', beta, ext)
    save('qx', R, S)


def lw_kopt(sp, x, j, d, rho, k0=None):
    """continuous minimiser of the Landweber half-width over log k."""
    f = lambda lk: (lambda c: d*c[2*j]+rho*c[2*j+1])(sp.lw_comps(x, np.exp(lk)))
    gr = np.linspace(0, 2*np.log(rho/d)+8, 80); v = np.array([f(a) for a in gr]); i = int(np.argmin(v))
    r = minimize_scalar(f, bounds=(gr[max(i-1, 0)], gr[min(i+1, 79)]), method='bounded', options={'xatol': 1e-4})
    return float(np.exp(r.x)), float(r.fun)


def stage_semi(al):
    """semi-convergence summary at delta = 1e-3, rho = rho_B (Example B)."""
    e = make_engine(al); sp = Spec(e, XALL); Q = loadz('qx', al); rho = load('dataB', al)['rho']
    d = DELTA_B; R = {'rho': rho, 'delta': d}
    for x in XALL:
        for j in [0, 1]:
            rec = {}
            kopt, mn = lw_kopt(sp, x, j, d, rho); rec['LW_kopt'] = kopt; rec['LW_min'] = mn
            V = d*Q[f'LW_x{x}'][:, 2*j]+rho*Q[f'LW_x{x}'][:, 2*j+1]; kg = Q['kLW']
            ok = V <= 1.2*mn; rec['LW_flat_k'] = [float(kg[ok].min()), float(kg[ok].max())]
            for beta in BETAS:
                kg = Q[f'kNE_b{beta}']; V = d*Q[f'NE_b{beta}_x{x}'][:, 2*j]+rho*Q[f'NE_b{beta}_x{x}'][:, 2*j+1]
                i = int(np.argmin(V)); ok = V <= 1.2*V[i]
                rec[f'NE{beta}_kopt'] = int(kg[i]); rec[f'NE{beta}_min'] = float(V[i])
                rec[f'NE{beta}_flat_k'] = [int(kg[ok].min()), int(kg[ok].max())]
            R[f'{x}_{j}'] = rec
            log('semi', x, j, rec)
    save('semi', R)



# ============================================================================ DP behaviour across delta and tau (Table T4, fig_dp)
def stage_dp(al):
    e = make_engine(al); sp = Spec(e, XALL); A = load('exA', al); Q = loadz('qx', al); rho = A['rho']; R = {}
    dA = sorted({v['d'] for v in A['LW'].values()}, reverse=True); XD = [0.0, 0.4, 0.8, 1.2]
    mins = {}
    for x in XD:
        for d in dA:
            for j in [0, 1]:
                VN = d*Q[f'NE_b2.0_x{x}'][:, 2*j]+rho*Q[f'NE_b2.0_x{x}'][:, 2*j+1]
                mins[(x, j, d)] = (lw_kopt(sp, x, j, d, rho)[1], float(VN.min()))
    kN = Q['kNE_b2.0']
    for d in dA:
        for tau in TAUS:
            a = A['LW'][f'{d:.6g}_{tau}']; n = A['NE'][f'2.0_{d:.6g}_{tau}']
            rec = dict(d=d, tau=tau, kLW=a['k'], kNE=n['k'])
            for x in XD:
                for j in [0, 1]:
                    c = sp.lw_comps(x, a['k']); bl = d*c[2*j]+rho*c[2*j+1]
                    ii = np.where(kN == n['k'])[0]
                    bn = float(d*Q[f'NE_b2.0_x{x}'][ii[0], 2*j]+rho*Q[f'NE_b2.0_x{x}'][ii[0], 2*j+1]) if len(ii) else np.nan
                    sfx = f'{x}' if j == 0 else f'{x}_flux'
                    rec[f'DeltaLW_{sfx}'] = bl; rec[f'DeltaNE_{sfx}'] = bn
                    rec[f'effLW_{sfx}'] = bl/mins[(x, j, d)][0]; rec[f'effNE_{sfx}'] = bn/mins[(x, j, d)][1]
                    rec[f'errratio_{sfx}'] = a['err'][f'{x}_{j}']/bl
                    if 'err' in n: rec[f'errratioNE_{sfx}'] = n['err'][f'{x}_{j}']/bn
                    rec[f'resband_{sfx}'] = Bres(sp, x, j, (tau+1)*d, rho+a['phik_Hs'])[0]
                    rec[f'resband_over_Delta_{sfx}'] = rec[f'resband_{sfx}']/bl
            R[f'{d:.6g}_{tau}'] = rec
        log('dp', d, {k: round(v, 3) for k, v in R[f'{d:.6g}_1.1'].items() if k.startswith(('eff', 'errratio_')) and 'flux' not in k})
    R['max_errratio_LW'] = max(v for r in R.values() for k, v in r.items() if k.startswith('errratio_'))
    R['max_errratio_NE'] = max(v for r in R.values() if isinstance(r, dict) for k, v in r.items() if k.startswith('errratioNE_'))
    save('dp', R)

# ============================================================================ rates (data-free) + efficiency
DR = [float(v) for v in np.logspace(-1, -30, 59)]
def stage_rates(al):
    e = make_engine(al); sp = Spec(e, XALL); A = load('exA', al); rho = A['rho']; Q = loadz('qx', al)
    R = {'rho': rho, 'deltas': DR}; S = {}
    for x in XF:
        for j in [0, 1]:
            rec = {k: [] for k in ['LW_prior', 'LW_min', 'LW_kopt', 'E', 'NE_prior', 'NE_min', 'NE_kopt', 'k_LW_prior', 'k_NE_prior']}
            kgN = Q['kNE_b2.0']; VN = Q[f'NE_b2.0_x{x}']
            for d in DR:
                kp = k_apriori(e, rho, d, 'LW'); c = sp.lw_comps(x, kp)
                rec['LW_prior'].append(d*c[2*j]+rho*c[2*j+1]); rec['k_LW_prior'].append(kp)
                ko, mn = lw_kopt(sp, x, j, d, rho); rec['LW_min'].append(mn); rec['LW_kopt'].append(ko)
                E, th = Eopt(sp, x, j, d/rho); rec['E'].append(rho*E)
                kn = k_apriori(e, rho, d, 'NE'); rec['k_NE_prior'].append(kn)
                V = d*VN[:, 2*j]+rho*VN[:, 2*j+1]; i = int(np.argmin(V))
                if kn <= kgN[-1] and i < len(kgN)-1:
                    ii = int(np.argmin(np.abs(np.log(kgN)-np.log(kn))))
                    rec['NE_prior'].append(float(V[ii])); rec['NE_min'].append(float(V[i])); rec['NE_kopt'].append(int(kgN[i]))
                else:
                    rec['NE_prior'].append(np.nan); rec['NE_min'].append(np.nan); rec['NE_kopt'].append(np.nan)
            # discrepancy principle with Example A data (tau = 1.1): half-widths at the data-driven index
            dA = sorted({v['d'] for v in A['LW'].values()}, reverse=True); rec['dA'] = dA
            rec['DP_LW'] = []; rec['DP_NE'] = []; rec['minNE_A'] = []; rec['minLW_A'] = []
            for dd in dA:
                k = A['LW'][f'{dd:.6g}_{TAU0}']['k']; c = sp.lw_comps(x, k); rec['DP_LW'].append(dd*c[2*j]+rho*c[2*j+1])
                kn = A['NE'][f'2.0_{dd:.6g}_{TAU0}']['k']; ii = np.where(kgN == kn)[0]
                rec['DP_NE'].append(float(dd*VN[ii[0], 2*j]+rho*VN[ii[0], 2*j+1]) if len(ii) else np.nan)
                rec['minLW_A'].append(lw_kopt(sp, x, j, dd, rho)[1])
                V = dd*VN[:, 2*j]+rho*VN[:, 2*j+1]; rec['minNE_A'].append(float(V.min()))
            Lc = np.log(rho/np.array(DR)); th = theta(e, x); ka = kappa(e, x, j)
            if x > 0:
                pred = rho**(1-th)*np.array(DR)**th*Lc**ka
                pA = rho**(1-th)*np.array(dA)**th*np.log(rho/np.array(dA))**ka
                rec['comp_DP_LW'] = list(np.array(rec['DP_LW'])/pA); rec['comp_DP_NE'] = list(np.array(rec['DP_NE'])/pA)
                for kk in ['LW_prior', 'LW_min', 'E']:
                    v = np.array(rec[kk]); rec[f'comp_{kk}'] = list(v/pred)
                    ld = np.log(np.array(DR)); lv = np.log(v)
                    rec[f'slope_{kk}_1e-20_1e-30'] = float(np.polyfit(ld[np.array(DR) <= 1e-20], lv[np.array(DR) <= 1e-20], 1)[0])
                rec['slope_pred_at_1e-30'] = th-ka/Lc[-1]
            else:
                ex = (2*e.p-1-j*e.g)/e.g; pred = rho*Lc**(-ex)
                rec['comp_DP_LW'] = list(np.array(rec['DP_LW'])/(rho*np.log(rho/np.array(dA))**(-ex)))
                for kk in ['LW_prior', 'LW_min', 'E']:
                    rec[f'comp_{kk}'] = list(np.array(rec[kk])/pred)
                rec['log_exponent'] = -ex
            rec['theta'] = th; rec['kappa'] = ka
            R[f'{x}_{j}'] = rec
            log('rates', x, j, 'comp LW_prior', rec.get('comp_LW_prior', [None])[-1], 'slope', rec.get('slope_LW_prior_1e-20_1e-30'))
    save('rates', R)


XEFF = [round(0.1*i, 1) for i in range(16)]
DEFF = [float(10**-k) for k in range(1, 31)]
def stage_eff(al):
    e = make_engine(al, N=2**8, qx=0.5); sp = Spec(e, XEFF); A = load('exA', al); rho = A['rho']; S = {}; R = {'rho': rho}   # QX halved: rel. change < 3e-7 (checks)
    for j in [0, 1]:
        Hp = np.full((len(XEFF), len(DEFF)), np.nan); Ho = Hp.copy(); Kopt = Hp.copy()
        for ix, x in enumerate(XEFF):
            for idd, d in enumerate(DEFF):
                E, _ = Eopt(sp, x, j, d/rho); E *= rho
                kp = k_apriori(e, rho, d, 'LW'); c = sp.lw_comps(x, kp); Hp[ix, idd] = (d*c[2*j]+rho*c[2*j+1])/E
                ko, mn = lw_kopt(sp, x, j, d, rho); Ho[ix, idd] = mn/E; Kopt[ix, idd] = ko
            log('eff', j, x, Hp[ix, [0, 9, 29]], Ho[ix, [0, 9, 29]])
        S[f'prior_j{j}'] = Hp; S[f'opt_j{j}'] = Ho; S[f'kopt_j{j}'] = Kopt
        R[f'j{j}'] = dict(prior_min=float(np.nanmin(Hp)), prior_max=float(np.nanmax(Hp)), opt_min=float(np.nanmin(Ho)),
                          opt_max=float(np.nanmax(Ho)),
                          prior_max_x_pos=float(np.nanmax(Hp[1:])), opt_max_x_pos=float(np.nanmax(Ho[1:])))
    S['x'] = np.array(XEFF); S['d'] = np.array(DEFF)
    save('eff', R, S)


# ============================================================================ Hilbert-scale preconditioning (Table T5)
def stage_precond(al):
    e = make_engine(al); g = Grid(e); sp = Spec(e, XALL); R = {}
    D = load('dataB', al); rhoB = D['rho']; yB = dataB_yh(g, al)
    A = load('exA', al); rhoA = A['rho']; nh = g.fwd(noiseA(g.t)); nh = 0.85*nh/g.L2(nh); y0 = phiA_hat(g.z)/g.P0
    cases = [('B', DELTA_B, yB, rhoB)]+[('A', d, y0+d*nh, rhoA) for d in [1e-2, 1e-4, 1e-6]]
    for r in [0.0, 0.5, 1.0]:
        # preconditioned step: lambda_r = omega_r (1+eta^2)^r sigma^2, omega_r = 1/sup_eta (1+eta^2)^r sigma^2 (so ||.|| = 1)
        llam = sp.llam+r*np.log1p(sp.Z**2); lom = -np.max(llam); llam = llam+lom
        lamg = np.exp(lom)*g.lam*(1+g.z**2)**r
        R[f'omega_r{r}'] = float(np.exp(lom)); R[f'eta_sup_r{r}'] = float(sp.Z[np.argmax(llam)])
        for nm, d, yh, rho in cases:
            kL = lw_dp(g, yh, TAU0, d, lam=lamg)
            o = nesterov_dp_multi(g, yh, 0*yh, [d], [TAU0], 2.0, lam=lamg, want_q=False); kN = o[(d, TAU0)][0]
            outN, _ = nesterov_qx(sp, 2.0, [kN], [0.0, 0.4, 0.8], llam=llam)
            rec = dict(r=r, ex=nm, d=d, kLW=kL, kNE=kN)
            for x in [0.0, 0.4, 0.8]:
                c = sp.lw_comps(x, kL, llam); rec[f'LW_D0_x{x}'] = d*c[0]+rho*c[1]; rec[f'LW_D1_x{x}'] = d*c[2]+rho*c[3]
                c = outN[kN][x]; rec[f'NE_D0_x{x}'] = d*c[0]+rho*c[1]; rec[f'NE_D1_x{x}'] = d*c[2]+rho*c[3]
            R[f'r{r}_{nm}_{d:g}'] = rec; log('precond', rec)
    save('precond', R)


# ============================================================================ CPU time (Example B and Example A)
def stage_timing(al):
    e = make_engine(al); g = Grid(e); R = {}
    D = load('dataB', al); yB = dataB_yh(g, al)
    nh = g.fwd(noiseA(g.t)); nh = 0.85*nh/g.L2(nh); y0 = phiA_hat(g.z)/g.P0
    cases = [('B', DELTA_B, yB)]+[('A', d, y0+d*nh) for d in [1e-3, 1e-4, 1e-5]]
    N = g.N; m = 1/g.P0                                  # T symbol
    for nm, d, yh in cases:
        rec = {}
        # (a) closed form + bisection
        t0 = time.perf_counter(); k = lw_dp(g, yh, TAU0, d); q = lw_q(g, k); phik = g.inv(q*g.P0*yh)
        rec['a_closed_form'] = dict(k=k, sec=time.perf_counter()-t0)
        # time-domain iterations, one FFT pair per step (rfft/irfft); psi in time domain
        psi = g.inv(yh)
        def F(f): return np.fft.rfft(f)
        def Fi(F_): return np.fft.irfft(F_, n=N)
        mh = m[:N//2+1]; lamh = np.abs(mh)**2; wts = np.full(N//2+1, 2.0); wts[0] = 1; wts[-1] = 1
        Psi = F(psi); h = Fi(np.conj(mh)*Psi)                         # T* psi (time domain), once
        nrm = lambda R_: np.sqrt(np.sum(wts*np.abs(R_)**2)/N*g.dt)    # Parseval for rfft
        # (b) Landweber
        t0 = time.perf_counter(); ph = np.zeros(N); k = 0
        while True:
            Ph = F(ph)
            if nrm(mh*Ph-Psi) <= TAU0*d: break
            ph = ph+h-Fi(lamh*Ph); k += 1
        rec['b_LW_time'] = dict(k=k, sec=time.perf_counter()-t0, diff_vs_closed=float(np.max(np.abs(ph-phik))/np.max(np.abs(phik))))
        # (c) Nesterov beta = 2
        t0 = time.perf_counter(); ph0 = np.zeros(N); ph = h.copy(); k = 1
        while True:
            Ph = F(ph)
            if nrm(mh*Ph-Psi) <= TAU0*d: break
            a = (k-1)/(k+2.0); z = ph+a*(ph-ph0); Zh = F(z)
            ph0, ph = ph, z+h-Fi(lamh*Zh); k += 1
        rec['c_NE_time'] = dict(k=k, sec=time.perf_counter()-t0, ffts_per_step=3)
        # (c') Nesterov with one FFT pair per step: iterate the spectra (z^ = phi^ + a(phi^ - phi0^))
        t0 = time.perf_counter(); P0h = np.zeros(N//2+1, complex); Ph = np.conj(mh)*Psi; k = 1; Hh = Ph.copy()
        while True:
            if nrm(mh*Ph-Psi) <= TAU0*d: break
            a = (k-1)/(k+2.0); Zh = Ph+a*(Ph-P0h); P0h, Ph = Ph, Zh+Hh-lamh*Zh; k += 1
        phN = Fi(Ph); rec['d_NE_spectral'] = dict(k=k, sec=time.perf_counter()-t0)
        # (d) Landweber spectral recursion (no FFT inside the loop)
        t0 = time.perf_counter(); Ph = np.zeros(N//2+1, complex); Hh = np.conj(mh)*Psi; k = 0
        while nrm(mh*Ph-Psi) > TAU0*d:
            Ph = Ph+Hh-lamh*Ph; k += 1
        rec['d_LW_spectral'] = dict(k=k, sec=time.perf_counter()-t0)
        # one FFT pair cost
        t0 = time.perf_counter()
        for _ in range(200): Fi(F(ph))
        rec['fft_pair_sec'] = (time.perf_counter()-t0)/200
        R[f'{nm}_{d:g}'] = rec; log('timing', nm, d, rec)
    save('timing', R)


# ============================================================================ checks
def stage_checks(al):
    R = {}; e = make_engine(al); g = Grid(e); D = load('dataB', al); rho = D['rho']; d = DELTA_B
    B = load('exB', al); k0 = B['kstar_LW'][str(TAU0)]
    # (1) worst-case attainment on the FFT grid: extremal pair, actual time-domain Landweber
    att = []
    for x, j, k, t0i in [(0.4, 0, k0, 2.0), (0.0, 0, k0, 5.0), (0.8, 1, k0//10+1, 3.0)]:
        it0 = int(np.argmin(np.abs(g.t-t0i))); t0 = g.t[it0]
        q = lw_q(g, k); Pj = g.Pj(x, j); Qj = Pj/g.P0; ph = np.exp(1j*g.z*t0)
        a1 = q*Pj*ph; a2 = (1-q)*Qj*ph
        nh = d*np.conj(a1)/g.L2(a1); w = 1/g.w
        fh = -rho*np.conj(a2)*w/np.sqrt(np.sum(np.abs(a2)**2*w)*g.dz)
        nh[g.nyq] = 0; fh[g.nyq] = 0
        Dgrid = C2PI*(d*g.L2(a1)+rho*np.sqrt(np.sum(np.abs(a2)**2*w)*g.dz))
        f = g.inv(fh); n = g.inv(nh)
        imag = float(max(np.max(np.abs(np.imag(np.fft.ifft(fh/g.ph)))), np.max(np.abs(np.imag(np.fft.ifft(nh/g.ph))))))
        psi = g.inv(fh/g.P0)+n                          # data in the time domain
        # k Landweber steps in the time domain, one FFT pair each
        yh = g.fwd(psi); hk = np.conj(1/g.P0)*yh; P = np.zeros_like(yh)
        phk = np.zeros(g.N)
        for _ in range(min(k, 20000)):
            Ph = g.fwd(phk); phk = phk+g.inv(hk-g.lam*Ph)
        if k > 20000: phk = g.inv(q*g.P0*yh)
        rec = g.inv(q*Pj*yh) if k > 20000 else g.inv(Pj/g.P0*g.fwd(phk))
        err = rec[it0]-g.inv(Qj*fh)[it0]
        sp = Spec(e, [x]); c = sp.lw_comps(x, k); Dqx = d*c[2*j]+rho*c[2*j+1]
        att.append(dict(x=x, j=j, k=k, t0=float(t0), err=float(err), Delta_grid=Dgrid, ratio=float(err/Dgrid),
                        Delta_QX=Dqx, grid_over_QX=Dgrid/Dqx, inlet_Hs_over_rho=g.Hs(fh)/rho, noise_over_delta=g.L2(nh)/d,
                        max_imag=imag, neg_time_fraction=float(np.sum(f[g.t < 0]**2)/np.sum(f**2)),
                        steps_time_domain=min(k, 20000)))
        log('attain', att[-1])
    R['attainment'] = att
    # (2) quadrature convergence (QX halved / doubled): Landweber and Nesterov half-widths, E_j
    conv = []
    sps = {f: Spec(make_engine(al, N=2**8, qx=f), [0.0, 0.4, 0.8, 1.2]) for f in [0.5, 1.0, 2.0]}
    for x in [0.0, 0.4, 0.8, 1.2]:
        for k in [10, k0, 10**4, 10**6]:
            v = {f: np.array(s.lw_comps(x, k)) for f, s in sps.items()}
            conv.append(dict(meth='LW', x=x, k=k, rel_half=float(np.max(np.abs(v[0.5]/v[1.0]-1))), rel_double=float(np.max(np.abs(v[2.0]/v[1.0]-1)))))
        E = {f: [Eopt(s, x, j, d/rho)[0] for j in [0, 1]] for f, s in sps.items()}
        conv.append(dict(meth='E', x=x, rel_half=float(np.max(np.abs(np.array(E[0.5])/np.array(E[1.0])-1))),
                         rel_double=float(np.max(np.abs(np.array(E[2.0])/np.array(E[1.0])-1)))))
    vN = {}
    for f, s in sps.items():
        o, _ = nesterov_qx(s, 2.0, [10, 100, 1000, 10000], [0.0, 0.4, 0.8, 1.2]); vN[f] = o
    for x in [0.0, 0.4, 0.8, 1.2]:
        for k in [10, 100, 1000, 10000]:
            a = np.array(vN[1.0][k][x])
            conv.append(dict(meth='NE2', x=x, k=k, rel_half=float(np.max(np.abs(np.array(vN[0.5][k][x])/a-1))),
                             rel_double=float(np.max(np.abs(np.array(vN[2.0][k][x])/a-1)))))
    R['quad_conv'] = conv
    R['quad_max_rel_double'] = max(c['rel_double'] for c in conv); R['quad_max_rel_half'] = max(c['rel_half'] for c in conv)
    log('quad conv', R['quad_max_rel_double'], R['quad_max_rel_half'])
    # (3) FFT window / resolution doubling: Example B rho_min, k*; Example A k*, errors at d = 1e-4
    fft = {}
    for nm, T, N in [('base', T0, NFFT), ('2T', 2*T0, 2*NFFT), ('2N', T0, 2*NFFT)]:
        ee = make_engine(al, N=N, T=T); gg = Grid(ee); yh = dataB_yh(gg, al)
        rm, _ = rho_min(gg, yh, d); kL = lw_dp(gg, yh, TAU0, d)
        o = nesterov_dp_multi(gg, yh, 0*yh, [d], [TAU0], 2.0, want_q=False); kN = o[(d, TAU0)][0]
        nh = gg.fwd(noiseA(gg.t)); nh = 0.85*nh/gg.L2(nh); y0 = phiA_hat(gg.z)/gg.P0
        rr = {}
        for dA in [1e-2, 1e-4, 1e-6]:
            kA = lw_dp(gg, y0+dA*nh, TAU0, dA); q = lw_q(gg, kA)
            rec = gg.inv(q*gg.P0*(y0+dA*nh)); errA = float(np.max(np.abs(rec-phiA(gg.t))))
            rr[f'{dA:g}'] = dict(k=kA, err_x0=errA)
        fft[nm] = dict(T0=T, N=N, rhomin_B=rm, kLW_B=kL, kNE_B=kN, A=rr)
        log('fft', nm, fft[nm])
    R['fft_doubling'] = fft
    # (4) |r_k| <= 1 on the FFT grid (Nesterov beta = 2, up to k = 5000)
    lam = g.lam; q0 = np.zeros_like(lam); q1 = lam.copy(); mx = 0; mn = 1
    for k in range(1, 5000):
        a = (k-1)/(k+2.0); q0, q1 = q1, lam+(1-lam)*(q1+a*(q1-q0)); mx = max(mx, float(np.max(np.abs(1-q1)))); mn = min(mn, float(np.min(1-q1)))
    R['NE_rk_fft'] = dict(max_abs_r=mx, min_r=mn)
    save('checks', R)


# ============================================================================ alpha-dependence of counts
def stage_counts():
    R = {}
    for al in [0.3, 0.6, 0.9]:
        e = make_engine(al); g = Grid(e); sp = Spec(e, [0.4])
        HsA = phiA_Hs(e); rho = float(np.ceil(1.5*HsA*2)/2)
        nh = g.fwd(noiseA(g.t)); nh = 0.85*nh/g.L2(nh); y0 = phiA_hat(g.z)/g.P0
        ds = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
        o = nesterov_dp_multi(g, y0, nh, ds, [TAU0], 2.0, want_q=False)
        rec = {}
        for d in ds:
            kL = lw_dp(g, y0+d*nh, TAU0, d); ko, mn = lw_kopt(sp, 0.4, 0, d, rho)
            rec[f'{d:g}'] = dict(kLW=kL, kNE=o[(d, TAU0)][0], kopt_LW_x04=ko, k_prior_LW=k_apriori(e, rho, d, 'LW'),
                     k_prior_NE=k_apriori(e, rho, d, 'NE'))
        R[f'alpha{al}'] = dict(G0=e.Th0, rho=rho, counts=rec); log('counts', al, rec)
    save('counts', R)


# ============================================================================ saturation (Proposition 5.7)
MUS = [0.25, 0.5, 1.0, 2.0]
DS_SAT = [float(10**(-j/2)) for j in range(4, 25)]       # 1e-2 ... 1e-12
def stage_saturation(al):
    e = make_engine(al); g = Grid(e); R = {}; tau = TAU0
    wh = C2PI*2/(1+1j*g.z)**3          # w(t) = t^2 e^{-t}, t > 0
    wh = wh/g.L2(wh)                     # ||w|| = 1 = rho
    nh = g.fwd(noiseA(g.t)); nh = nh/g.L2(nh)
    for mu in MUS:
        fh = g.lam**mu*wh; y0 = fh/g.P0
        ex = {x: g.inv(g.Pj(x, 0)/g.P0*fh) for x in [0.0, 0.4]}
        def err(q, d): return {x: float(np.max(np.abs(g.inv(q*g.Pj(x, 0)*(y0+d*nh))-ex[x]))) for x in [0.0, 0.4]}
        rec = {'LW': {}, 'Tik': {}, 'NE2.0': {}, 'NE6.0': {}}
        for d in DS_SAT:
            yh = y0+d*nh; k = lw_dp(g, yh, tau, d); rec['LW'][f'{d:.6g}'] = dict(k=k, err=err(lw_q(g, k), d))
            def rt(la):
                q = g.lam/(g.lam+np.exp(la)); return g.L2((1-q)*yh)-tau*d
            if g.L2(yh) <= tau*d: la = 50.0
            else: la = brentq(rt, -300, 50, xtol=1e-12)
            q = g.lam/(g.lam+np.exp(la)); rec['Tik'][f'{d:.6g}'] = dict(a=float(np.exp(la)), err=err(q, d))
        for beta in [2.0, 6.0]:
            o = nesterov_dp_multi(g, y0, nh, DS_SAT, [tau], beta, kmax=3*10**5)
            for dd in DS_SAT:
                k, q = o[(dd, tau)]
                rec[f'NE{beta}'][f'{dd:.6g}'] = dict(k=k, err=err(q, dd) if q is not None else None)
        th = {x: theta(e, x) for x in [0.0, 0.4]}
        rec['pred_exponent'] = {x: (2*mu+th[x])/(2*mu+1) for x in [0.0, 0.4]}
        # fitted slopes over 1e-12 <= d <= 1e-5 (where available)
        sl = {}
        for m_ in ['LW', 'Tik', 'NE2.0', 'NE6.0']:
            for x in [0.0, 0.4]:
                pts = [(np.log(float(dd)), np.log(v['err'][x]))
                       for dd, v in rec[m_].items() if v.get('err') and float(dd) <= 1e-5]
                if len(pts) >= 4:
                    a = np.array(pts); sl[f'{m_}_x{x}'] = float(np.polyfit(a[:, 0], a[:, 1], 1)[0])
        rec['slopes'] = sl
        R[f'mu{mu}'] = rec; log('saturation', mu, sl, rec['pred_exponent'])
    save('saturation', R)


# ============================================================================ merge
def merge():
    res = dict(params=dict(PAR, T0=T0, N=NFFT, omega=1.0, tau_main=TAU0, taus=TAUS, betas=BETAS,
                           momentum='(k-1)/(k+beta) (Kindermann 2021), phi_1 = T* psi'), alphas={})
    for f in sorted(os.listdir(PARTS)):
        if not f.endswith('.json'): continue
        st, a = f[:-5].rsplit('_a', 1)
        if a == '0': res[st] = json.load(open(f'{PARTS}/{f}'))
        else: res['alphas'].setdefault(a, {})[st] = json.load(open(f'{PARTS}/{f}'))
    json.dump(res, open(f'{OUT}/res5.json', 'w'), indent=1); print('merged', list(res), list(res['alphas']))


if __name__ == '__main__':
    if sys.argv[1] == 'merge': merge(); sys.exit()
    ALPHA = float(sys.argv[1]) if sys.argv[1] != '0' else 0
    for st in sys.argv[2].split(','):
        t0 = time.time()
        if ALPHA == 0:
            {'energy': stage_energy, 'poly': stage_poly, 'counts': stage_counts}[st]()
        else:
            globals()[f'stage_{st}'](ALPHA)
        log('stage', st, 'done in %.1f s' % (time.time()-t0))
