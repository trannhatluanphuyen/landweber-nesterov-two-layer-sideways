"""Core routines for Paper numerics: Landweber / Nesterov iteration for the sideways problem of the
time-fractional ADE in a two-layer porous medium.

Paper notation:  d_j, v_j (dispersion, velocity), ell (interface), L (sensor), n_* (porosity ratio n_2/n_1),
alpha (Caputo order), s (Sobolev index), P(x,eta) propagator from the sensor (c^ = P psi^), Q = P(x)/P(0),
Q_1 = d_x P(x)/P(0), sigma = 1/|P(0)|, lambda = omega sigma^2 (omega = 1), q_k filter, r_k = 1 - q_k residual polynomial.
Engine (engine.py, same folder) names: a1=d1, b1=v1, a2=d2, b2=v2, l1=ell, l2=L, kt=n_*, g=alpha, p=s;
engine K = P, dK = d_x P, _logs(x) = (log|P(0)|, log|P(x)|, log|d_xP(x)|, log|Q|, log|Q_1|) on the quadrature grid QX.

Fourier convention  w^(eta) = (2 pi)^{-1/2} int w(t) e^{-i eta t} dt.
Two discretisations:
  * QX  : eta in [0, 1e80] (2000 linear + 200001 logarithmic points), log-moduli; all data-free quantities
          (band half-widths Delta_k, optimal error E_j).  Integrands are even in eta: int_R = 2 int_0^inf.
  * FFT : t in [-T0, T0), N points, eta_m = 2 pi fftfreq; everything that involves data.
"""
import numpy as np, warnings, importlib.util as _u
from scipy.optimize import minimize_scalar, brentq
warnings.filterwarnings('ignore')
import os as _os
_s = _u.spec_from_file_location("engine", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "engine.py"))
_m = _u.module_from_spec(_s); _s.loader.exec_module(_m); Engine = _m.Engine

PAR = dict(d1=1.2, v1=0.6, d2=0.4, v2=1.0, ell=0.8, L=1.6, ns=0.7, s=1.25)
T0, NFFT = 100.0, 2**16
C2PI = 1/np.sqrt(2*np.pi)


def make_engine(alpha, N=NFFT, T=T0, qx=1.0, par=PAR):
    P = par
    e = Engine(P['d1'], P['v1'], P['d2'], P['v2'], P['ell'], P['L'], P['ns'], alpha, T=T, N=N, p=P['s'])
    if qx != 1.0:
        n1, n2 = int(round(2000*qx)), int(round(200000*qx))
        e.QX = np.concatenate([np.linspace(0, 1, n1+1)[:-1], np.logspace(0, 80, n2+1)]); e.XMAX = e.QX[-1]
        e._cache = {}
    return e


def theta(e, x):          # Hoelder exponent theta(x) = 1 - G(x)/G_0
    return 1.0 - e.tau(x)


def kappa(e, x, j):       # log exponent kappa_j(x) = 1/alpha - 1/2 - 2 s (1-theta)/alpha + j
    return 1/e.g - 0.5 - 2*e.p*(1-theta(e, x))/e.g + j


def ell_log(rho, d):
    return np.log(rho/d)


def k_apriori(e, rho, d, meth='LW'):
    """a priori index of Corollary 5.6(i): (rho/delta)^2 Lc^{-4s/alpha} (Landweber), (rho/delta) Lc^{-2s/alpha} (Nesterov)."""
    Lc = np.log(rho/d)
    if meth == 'LW':
        return float(np.ceil(np.exp(2*np.log(rho/d)-(4*e.p/e.g)*np.log(Lc))))
    return float(np.ceil(np.exp(np.log(rho/d)-(2*e.p/e.g)*np.log(Lc))))


# ============================================================================ QX (data-free) quantities
class Spec:
    """Log-moduli on QX for a set of x values; band half-width components for any filter."""
    def __init__(self, e, xs):
        self.e = e; self.Z = e.QX; s = e.p
        self.lw = -s*np.log1p(self.Z**2)                 # log (1+eta^2)^{-s}
        self.lK0 = e._logs(0.0)[0]
        self.llam = -2*self.lK0                          # log lambda, omega = 1
        self.L = {}
        for x in xs: self.add(x)

    def add(self, x):
        if x in self.L: return
        lK0, lK, ldK, lR, ldR = self.e._logs(x)
        g = lambda a: np.where(np.isfinite(a), a, -1e4)
        self.L[x] = (g(lK), g(ldK), g(lR), g(ldR))

    def tails(self, x):
        """analytic tails beyond eta = XMAX (rigorous-type bounds): bias integrals
        int_{|eta|>X} |Q_j|^2 (1+eta^2)^{-s} with |1-q| <= 1 (LW) or <= 1 (Nesterov, |r_k|<=1).
        concentration: |Q| <= 1 (Lemma 2.4)  ->  2 X^{1-2s}/(2s-1);
        flux: power-law extrapolation of the local exponent of |Q_1|^2 w at the end of the grid (bounded by
        the engine constant bound otherwise).  Noise terms: q_k |P(x)| <= 2k^2/|P(0)| = 0 to double precision."""
        X = self.e.XMAX; s = self.e.p; g = self.e.g
        t0 = 2*X**(1-2*s)/(2*s-1)
        t1 = (2*self.e.Dconst/self.e.ms)**2*2*X**(1+g-2*s)/(2*s-1-g)
        return t0, t1

    def comps(self, x, lq, lr, mask=None):
        """S_j = (2pi)^{-1/2} ||q P^{(j)}(x)||, A_j = (2pi)^{-1/2} ||(1-q) Q_j (1+eta^2)^{-s/2}||, j = 0, 1.
        lq = log|q|, lr = log|1-q| on QX.  Returns (S0, A0, S1, A1)."""
        lK, ldK, lR, ldR = self.L[x]; Z = self.Z
        t0, t1 = self.tails(x)
        S0 = 2*np.trapezoid(np.exp(2*(lq+lK)), Z); S1 = 2*np.trapezoid(np.exp(2*(lq+ldK)), Z)
        A0 = 2*np.trapezoid(np.exp(2*(lr+lR)+self.lw), Z)+t0; A1 = 2*np.trapezoid(np.exp(2*(lr+ldR)+self.lw), Z)+t1
        return C2PI*np.sqrt(S0), C2PI*np.sqrt(A0), C2PI*np.sqrt(S1), C2PI*np.sqrt(A1)

    # ---- Landweber filter (closed form, real k >= 0 allowed)
    def lw_logs(self, k, llam=None):
        llam = self.llam if llam is None else llam
        lam = np.exp(llam)
        lr = k*np.log1p(-np.minimum(lam, 1-1e-16))
        with np.errstate(divide='ignore'):
            lq = np.where(k*lam < 1e-8, np.log(k)+llam if k > 0 else -np.inf, np.log(-np.expm1(lr)))
        return lq, lr

    def lw_comps(self, x, k, llam=None):
        return self.comps(x, *self.lw_logs(k, llam))

    def tik_logs(self, a):     # Tikhonov q = lam/(lam + a)
        tt = np.log(a)-self.llam
        return -np.logaddexp(0, tt), -np.logaddexp(0, -tt)


def nesterov_qx(sp, beta, kset, xs, llam=None, cut=-120.0, log=None):
    """Nesterov (Kindermann convention: momentum (k-1)/(k+beta)) filter on QX via the q-recursion
       q_0 = 0, q_1 = lam, q_{k+1} = lam + (1-lam)[q_k + a_k (q_k - q_{k-1})],  a_k = (k-1)/(k+beta)
    run on the points with log(lam) > cut (natural log); elsewhere q_k = d_k lam with d_k = q_k'(0)
    (relative error O(k^2 lam) <= e^{cut} k^2).  Returns dict k -> {x: (S0,A0,S1,A1)} and the filter extrema."""
    llam = sp.llam if llam is None else llam
    kset = sorted(set(int(k) for k in kset)); K = kset[-1]
    m = llam > cut; lam = np.exp(llam[m])
    q0 = np.zeros_like(lam); q1 = lam.copy(); d0, d1 = 0.0, 1.0
    out = {}; qmax = 0.0; rmax = 0.0; rmin = 1.0
    ks = set(kset)
    def snap(k, q, d):
        lq = np.full_like(llam, -np.inf); lr = np.zeros_like(llam)
        with np.errstate(divide='ignore'):
            lq[m] = np.log(np.abs(q)); lr[m] = np.log(np.abs(1-q))
        lq[~m] = np.log(d)+llam[~m]; lr[~m] = np.log1p(-d*np.exp(llam[~m]))
        out[k] = {x: sp.comps(x, lq, lr) for x in xs}
    if 0 in ks:
        out[0] = {x: sp.comps(x, np.full_like(llam, -np.inf), np.zeros_like(llam)) for x in xs}
    if 1 in ks: snap(1, q1, d1)
    for k in range(1, K):
        a = (k-1)/(k+beta)
        q2 = lam+(1-lam)*(q1+a*(q1-q0)); d2 = 1+d1+a*(d1-d0)
        q0, q1, d0, d1 = q1, q2, d1, d2
        kk = k+1
        if kk % 50 == 0 or kk in ks:
            qmax = max(qmax, float(q1.max())); r = 1-q1; rmax = max(rmax, float(np.abs(r).max())); rmin = min(rmin, float(r.min()))
        if kk in ks:
            snap(kk, q1, d1)
            if log and kk % 10000 == 0: log(f'  nesterov beta={beta} k={kk}')
    return out, dict(qmax=qmax, rmax=rmax, rmin=rmin)


# ============================================================================ optimal error (illustration)
def _trap_tail(e, lF):
    Z = e.QX; F = np.exp(lF); val = np.trapezoid(F, Z)
    k = (lF[-1]-lF[-50])/(np.log(Z[-1])-np.log(Z[-50]))
    if np.isfinite(k) and k < -1 and np.isfinite(lF[-1]): val += F[-1]*Z[-1]/(-k-1)
    return 2*val


def _lr(sp, x, j):
    lK, ldK, lR, ldR = sp.L[x]; return ldR if j == 1 else lR


def dcrit(sp, x, j):
    e = sp.e; lr = _lr(sp, x, j); lw1 = -sp.lw
    return float(np.sqrt(_trap_tail(e, 2*lr-2*sp.lK0-2*lw1)/_trap_tail(e, 2*lr-lw1)))


def Eopt(sp, x, j, d):
    """E_j(x) for rho = 1, delta = d (Melkman-Micchelli):
       E^2 = (2pi)^{-1} min_{th in [0,1)} int |Q_j|^2 / (th d^-2 sigma^2 + (1-th)(1+eta^2)^s)."""
    e = sp.e; lr = _lr(sp, x, j); lw1 = -sp.lw; lK0 = sp.lK0
    def lphi(tl):
        th = 1/(1+np.exp(-tl))
        lD = np.logaddexp(np.log(th)-2*np.log(d)-2*lK0, np.log1p(-th)+lw1)
        return np.log(_trap_tail(e, 2*lr-lD)/(2*np.pi))
    if d >= dcrit(sp, x, j):
        return float(np.sqrt(_trap_tail(e, 2*lr-lw1)/(2*np.pi))), 0.0
    grid = np.linspace(-80, 40, 61); vals = np.array([lphi(g) for g in grid]); i = int(np.argmin(vals))
    r = minimize_scalar(lphi, bounds=(grid[max(i-1, 0)], grid[min(i+1, 60)]), method='bounded', options={'xatol': 1e-10})
    return float(np.sqrt(np.exp(r.fun))), float(1/(1+np.exp(-r.x)))


def Bres(sp, x, j, a, b):
    """residual band B_x(a, b) = (2pi)^{-1/2} min_U [ a (int_{eta<=U} |P^{(j)}(x)|^2)^{1/2} + b (int_{eta>U} |Q_j|^2 w)^{1/2} ]
    (|Q_j|^2 sigma^{-2} = |P^{(j)}(x)|^2)."""
    lK, ldK, lR, ldR = sp.L[x]; Z = sp.Z
    lp, lq = (ldK, ldR) if j == 1 else (lK, lR)
    f1 = np.exp(2*lp); f2 = np.exp(2*lq+sp.lw)
    c1 = np.concatenate([[0], np.cumsum(0.5*(f1[1:]+f1[:-1])*np.diff(Z))])
    c2 = np.concatenate([[0], np.cumsum(0.5*(f2[1:]+f2[:-1])*np.diff(Z))]); tail = c2[-1]-c2+sp.tails(x)[j]/2
    with np.errstate(invalid='ignore'):
        v = a*np.sqrt(2*c1)+b*np.sqrt(2*np.maximum(tail, 0))
    v = np.where(np.isfinite(v), v, np.inf); i = int(np.argmin(v))
    return float(C2PI*v[i]), float(Z[i])


def u_delta(e, rho, d):
    Lc = np.log(rho/d)
    return brentq(lambda u: e.Th0*u+(2*e.p/e.g)*np.log1p(u)-Lc, 1e-12, Lc/e.Th0+1)


# ============================================================================ FFT grid
class Grid:
    def __init__(self, e):
        self.e = e; self.t = e.t; self.z = e.xi; self.dt = e.dt; self.N = e.N; self.T = e.T
        self.dz = 2*np.pi/(self.N*self.dt)
        self.P0 = e.K(0.0); self.M = np.abs(self.P0); self.lam = 1/self.M**2
        self.w = (1+self.z**2)**e.p
        self.ph = np.exp(1j*self.z*self.T)
        self.nyq = np.argmax(np.abs(self.z))

    def fwd(self, f):            # continuous FT samples from time samples
        return self.dt*C2PI*self.ph*np.fft.fft(f)

    def inv(self, fh):           # time samples from continuous FT samples
        return np.real(np.fft.ifft(fh/self.ph))*self.N*self.dz*C2PI

    def L2(self, fh): return float(np.sqrt(np.sum(np.abs(fh)**2)*self.dz))
    def Hs(self, fh): return float(np.sqrt(np.sum(self.w*np.abs(fh)**2)*self.dz))
    def ip(self, a, b): return float(np.real(np.sum(a*np.conj(b)))*self.dz)

    def Pj(self, x, j):          # P(x) or d_x P(x) on the grid
        return self.e.dK(x) if j == 1 else self.e.K(x)


def lw_resid(g, yh, k, lam=None):
    lam = g.lam if lam is None else lam
    return g.L2(np.exp(k*np.log1p(-np.minimum(lam, 1-1e-16)))*yh)


def lw_dp(g, yh, tau, d, lam=None):
    """discrepancy index of Landweber, closed form + doubling/bisection (residual nonincreasing)."""
    if g.L2(yh) <= tau*d: return 0
    lo, hi = 0, 1
    while lw_resid(g, yh, hi, lam) > tau*d: lo, hi = hi, 2*hi
    while hi-lo > 1:
        mid = (lo+hi)//2
        if lw_resid(g, yh, mid, lam) > tau*d: lo = mid
        else: hi = mid
    return hi


def lw_q(g, k, lam=None):
    lam = g.lam if lam is None else lam
    return -np.expm1(k*np.log1p(-np.minimum(lam, 1-1e-16)))


def nesterov_dp_multi(g, y0, nh, ds, taus, beta, kmax=10**7, lam=None, want_q=True):
    """Nesterov recursion on the FFT grid for the data y = y0 + d*nh, all d in ds simultaneously.
    Real data => Hermitian spectra; the recursion runs on eta >= 0 only (weights 2 for eta > 0); the even filter q is
    mapped back to the full grid.  Returns {(d,tau): (k*, q_{k*} on the full grid)} (first k with ||r_k y|| <= tau d)."""
    lam = g.lam if lam is None else lam
    N = g.N; h = N//2                                   # indices 0..N/2-1 carry eta >= 0; index N/2 is -eta_nyq
    wt = np.full(h, 2.0); wt[0] = 1.0; wt *= g.dz
    lamh, y0h, nhh = lam[:h], y0[:h], nh[:h]
    def full(qh):
        q = np.empty(N); q[:h] = qh; q[h] = qh[-1]; q[h+1:] = qh[1:][::-1]; return q
    A0, B0, C0 = np.abs(y0h)**2*wt, np.real(y0h*np.conj(nhh))*wt, np.abs(nhh)**2*wt
    res = lambda a, b, c, d: np.sqrt(max(a+2*d*b+d*d*c, 0.0))
    pend = {(d, t) for d in ds for t in taus}; out = {}
    a, b, c = A0.sum(), B0.sum(), C0.sum()
    for (d, t) in list(pend):
        if res(a, b, c, d) <= t*d: out[(d, t)] = (0, np.zeros(N)); pend.discard((d, t))
    q0 = np.zeros_like(lamh); q1 = lamh.copy(); k = 1
    while pend and k <= kmax:
        r2 = (1-q1)**2
        a, b, c = np.dot(r2, A0), np.dot(r2, B0), np.dot(r2, C0)
        for (d, t) in list(pend):
            if res(a, b, c, d) <= t*d:
                out[(d, t)] = (k, full(q1) if want_q else None); pend.discard((d, t))
        al = (k-1)/(k+beta)
        q2 = lamh+(1-lamh)*(q1+al*(q1-q0)); q0, q1 = q1, q2; k += 1
    for key in pend: out[key] = (np.nan, None)
    return out


# ============================================================================ examples
def phiA_hat(z):
    """Example A inlet phi_A(t) = t e^{1-t} 1_{t>0} + 0.6 (t-5)_+ e^{1-(t-5)/1.5}; continuous FT."""
    return C2PI*np.e*(1/(1+1j*z)**2+0.6*np.exp(-5j*z)/(2/3+1j*z)**2)


def phiA(t):
    tp = np.clip(t, 0, None); t5 = np.clip(t-5, 0, None)
    return np.where(t > 0, tp*np.exp(1-tp), 0.0)+0.6*t5*np.exp(1-t5/1.5)


def noiseA(t):
    tp = np.clip(t, 0, None)
    return np.where(t > 0, (np.sin(2.7*tp)+0.6*np.sin(6.1*tp+1)+0.4*np.sin(11.3*tp))*np.exp(-tp/30), 0.0)


def phiA_Hs(e):
    Z = e.QX; v = np.abs(phiA_hat(Z))**2*(1+Z**2)**e.p
    # |phi^|^2 ~ C eta^-4 at infinity: tail int_X^inf C eta^{2s-4} added analytically
    val = np.trapezoid(v, Z); val += v[-1]*Z[-1]/(3-2*e.p)
    return float(np.sqrt(2*val))
