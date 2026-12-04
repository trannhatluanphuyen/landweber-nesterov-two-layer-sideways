"""Parametrized simulation engine for the two-layer time-fractional ADE sideways problem.

Notation of the engine (independent of the papers): a1,b1,a2,b2 (dispersion, velocity), l1<l2,
kt (porosity ratio), g (fractional order), xi (frequency).  K(x,xi): u^(x,xi)=K(x,xi) g^(xi).
"""
import numpy as np

class Engine:
    def __init__(self, a1, b1, a2, b2, l1, l2, kt, g, T=120.0, N=2**17, p=1.0, seed=2024, frac=0.7):
        self.a1, self.b1, self.a2, self.b2, self.l1, self.l2, self.kt, self.g = a1, b1, a2, b2, l1, l2, kt, g
        self.p = p; self.frac = frac
        self.T, self.N = T, N; self.dt = 2*T/N
        self.t = -T + self.dt*np.arange(N)
        self.xi = 2*np.pi*np.fft.fftfreq(N, self.dt)
        self.rho = kt*np.sqrt(a1/a2)
        self.B = l1*b1/(2*a1) + (l2-l1)*b2/(2*a2)
        self.c0 = 0.5*(1-np.exp(-b1*l1/a1))
        self.ms = self.c0*np.exp(-self.B)
        self.Dconst = (2+self.rho)*max(b1/a1, 1/np.sqrt(a1), 1/np.sqrt(a2))
        cg = np.cos(g*np.pi/4)
        self.th1, self.th2 = cg/np.sqrt(a1), cg/np.sqrt(a2)
        self.Th0 = self.th1*l1 + self.th2*(l2-l1)
        rng = np.random.default_rng(seed); nz = np.fft.fft(rng.uniform(-1, 1, N)); self.nz = nz/self.nrm(nz)
        self.QX = np.concatenate([np.linspace(0, 1, 2001)[:-1], np.logspace(0, 80, 200001)]); self.XMAX = self.QX[-1]
        self._cache = {}
        self._Kgrid = {}

    # ---------------- basic tools
    def nrm(self, fh): return np.sqrt(np.sum(np.abs(np.fft.ifft(fh))**2)*self.dt)
    def sup(self, fh): return np.max(np.abs(np.fft.ifft(fh)))
    def Theta(self, x):
        return self.th1*(self.l1-x) + self.th2*(self.l2-self.l1) if x <= self.l1 else self.th2*(self.l2-x)
    def tau(self, x): return self.Theta(x)/self.Th0

    def _parts(self, xx):
        a1, b1, a2, b2, kt, g = self.a1, self.b1, self.a2, self.b2, self.kt, self.g
        z = (1j*xx)**g; s1 = np.sqrt(b1**2+4*a1*z); s2 = np.sqrt(b2**2+4*a2*z)
        k2 = (s2-b2)/(2*a2); c = (b1+2*a1*kt*k2)/s1; s = s1/(2*a1)
        return k2, c, s

    def K(self, x, xx=None):
        xx = self.xi if xx is None else xx
        k2, c, s = self._parts(xx); a1, b1, l1, l2 = self.a1, self.b1, self.l1, self.l2
        if x <= l1:
            L = l1-x; return np.exp(b1*(x-l1)/(2*a1))*np.exp((l2-l1)*k2)*(np.cosh(s*L)+c*np.sinh(s*L))
        return np.exp((l2-x)*k2)

    def dK(self, x, xx=None):
        xx = self.xi if xx is None else xx
        k2, c, s = self._parts(xx); a1, b1, l1, l2 = self.a1, self.b1, self.l1, self.l2
        if x <= l1:
            L = l1-x; pre = np.exp(b1*(x-l1)/(2*a1))*np.exp((l2-l1)*k2)
            return (b1/(2*a1))*self.K(x, xx)-pre*s*(np.sinh(s*L)+c*np.cosh(s*L))
        return -k2*self.K(x, xx)

    def Kg(self, x):
        if x not in self._Kgrid: self._Kgrid[x] = (self.K(x), self.dK(x))
        return self._Kgrid[x]

    # ---------------- log-magnitudes on the huge quadrature grid (stable)
    def _logs(self, x):
        if x in self._cache: return self._cache[x]
        a1, b1, a2, b2, l1, l2 = self.a1, self.b1, self.a2, self.b2, self.l1, self.l2
        xx = self.QX; k2, c, s = self._parts(xx)
        den = (1+c)+(1-c)*np.exp(-2*s*l1)
        lK0 = -b1*l1/(2*a1)+(l2-l1)*k2.real+(s*l1).real+np.log(np.abs(0.5*den))
        if x <= l1:
            L = l1-x; E1 = np.exp(-2*s*L)
            lK = b1*(x-l1)/(2*a1)+(l2-l1)*k2.real+(s*L).real+np.log(np.abs(0.5*((1+c)+(1-c)*E1)))
            Kn = 0.5*((1+c)+(1-c)*E1); Fp = 0.5*s*((1+c)-(1-c)*E1)
            ldK = b1*(x-l1)/(2*a1)+(l2-l1)*k2.real+(s*L).real+np.log(np.abs((b1/(2*a1))*Kn-Fp))
            base = b1*x/(2*a1)-(s*x).real-np.log(np.abs(den))
            lR = base+np.log(np.abs((1+c)+(1-c)*E1))
            ldR = base+np.log(np.abs((b1/(2*a1))*((1+c)+(1-c)*E1)-s*((1+c)-(1-c)*E1)))
        else:
            lK = ((l2-x)*k2).real; ldK = lK+np.log(np.abs(k2)+1e-300)
            lR = lK-lK0; ldR = lR+np.log(np.abs(k2)+1e-300)
        self._cache[x] = (lK0, lK, ldK, lR, ldR); return self._cache[x]

    # ---------------- certified band half-widths (sup-norm), as in the band theorem
    def delta(self, meth, par, eps, x, E):
        p, g = self.p, self.g
        lM, lK, ldK, lR, ldR = self._logs(x); QX = self.QX; w = -(p/2)*np.log1p(QX**2)
        with np.errstate(all='ignore'):
            if meth == 'T':
                ins = QX <= par; lq = np.where(ins, 0.0, -np.inf); l1q = np.where(ins, -np.inf, 0.0)
            else:
                pw = 2 if meth == 'Tik' else 1; tt = np.log(par)+pw*lM
                lq = -np.logaddexp(0, tt); l1q = -np.logaddexp(0, -tt)
            I1 = 2*np.trapezoid(np.exp(2*(lq+lK)), QX); I2 = 2*np.trapezoid(np.exp(2*(l1q+lR+w)), QX)
            J1 = 2*np.trapezoid(np.exp(2*(lq+ldK)), QX); J2 = 2*np.trapezoid(np.exp(2*(l1q+ldR+w)), QX)
        I2 += self.ms**-2*2*self.XMAX**(1-2*p)/(2*p-1)
        J2 += (2*self.Dconst/self.ms)**2*2*self.XMAX**(1+g-2*p)/(2*p-1-g)
        c = 1/np.sqrt(2*np.pi)
        return c*(eps*np.sqrt(I1)+E*np.sqrt(I2)), c*(eps*np.sqrt(J1)+E*np.sqrt(J2))

    def optimise(self, meth, eps, x, E, which='u'):
        grid = np.logspace(-0.5, 4, 240) if meth == 'T' else np.logspace(-40, 3, 430)
        k = 0 if which == 'u' else 1
        vals = np.array([self.delta(meth, a, eps, x, E)[k] for a in grid])
        i = int(np.nanargmin(vals)); return float(grid[i]), float(vals[i])

    # ---------------- regularized solutions on the FFT grid
    def filt(self, meth, par):
        if meth == 'T': return (np.abs(self.xi) <= par)*1.0
        M = np.abs(self.Kg(0.0)[0]); pw = 2 if meth == 'Tik' else 1
        return 1/(1+par*M**pw)

    def setup_inlet(self, f):
        """f: inlet samples u(0,t) on self.t. Returns exact data hat g."""
        self.f = f; self.fh = np.fft.fft(f); self.gh = self.fh/self.Kg(0.0)[0]
        self.Hp = np.sqrt(np.sum((1+self.xi**2)**self.p*np.abs(self.fh)**2)*self.dt/self.N)
        self.L2f = np.sqrt(np.sum(f**2)*self.dt)
        return self.gh

    def noisy(self, eps): return self.gh + self.frac*eps*self.nz

    def exact(self, x, flux=False):
        K, dK = self.Kg(x); return np.real(np.fft.ifft((dK if flux else K)*self.gh))

    def recon(self, meth, par, eps, x, flux=False):
        K, dK = self.Kg(x); return np.real(np.fft.ifft(self.filt(meth, par)*(dK if flux else K)*self.noisy(eps)))
