"""Figures for the paper (PDF and EPS with embedded TrueType fonts, no Type 3; PNG at 600 dpi).
Usage: python3 plot5.py [name ...].  Sized for a text width of 6.3 in; fonts 8-9 pt at 100 %.
Okabe-Ito palette; depth colours ordered by grey level (black, blue, vermillion, sky blue) so that the
figures remain readable in greyscale; no transparency (EPS-safe).  Same data as the original figures."""
import sys, json, os as _os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import BoundaryNorm, ListedColormap
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = _os.environ.get('LNTS_OUT', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'results')); PARTS = f'{OUT}/parts'
FIG = _os.environ.get('LNTS_FIG', _os.path.join(OUT, 'figures')); _os.makedirs(FIG, exist_ok=True)
OI = dict(k='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442', blue='#0072B2',
          verm='#D55E00', purple='#CC79A7', grey='#8C8C8C')
XC = {0.0: OI['k'], 0.4: OI['blue'], 0.8: OI['verm'], 1.2: OI['sky']}   # grey levels 0, 0.34, 0.47, 0.62
MC = {'LW': OI['blue'], 'NE1.0': OI['sky'], 'NE2.0': OI['verm'], 'NE4.0': OI['purple'], 'NE6.0': OI['purple'],
      'Tik': OI['orange']}
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 9,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.linewidth': 0.6, 'lines.linewidth': 1.3,
    'axes.grid': True, 'grid.color': '0.9', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'legend.frameon': True, 'legend.framealpha': 1.0, 'legend.edgecolor': '0.85', 'legend.fancybox': False,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06, 'figure.dpi': 100,
    'pdf.fonttype': 42, 'ps.fonttype': 42})
W = 6.3
TAU0 = '1.1'


def J(stage, a='0.6'): return json.load(open(f'{PARTS}/{stage}_a{a}.json'))
def Z(stage, a='0.6'): return dict(np.load(f'{PARTS}/{stage}_a{a}.npz', allow_pickle=True))
def save(fig, name, dpi=600):
    for ext in ('pdf', 'eps'): fig.savefig(f'{FIG}/{name}.{ext}')
    fig.savefig(f'{FIG}/{name}.png', dpi=dpi); plt.close(fig); print('saved', name)
def light(c, a):
    """opaque colour equal to c drawn with opacity a on white (replaces transparency, EPS-safe)"""
    from matplotlib.colors import to_rgb
    return tuple(1-a*(1-v) for v in to_rgb(c))
def plab(ax, s, x=-0.02, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontweight='bold', fontsize=10, ha='right', va='bottom')
def fmt_k(k):
    k = int(k)
    if k >= 10**4:
        e = int(np.floor(np.log10(k))); m = k/10**e
        return f'{m:.1f}' + r'$\times10^{%d}$' % e if abs(m-round(m)) > 1e-9 else (r'$10^{%d}$' % e if round(m) == 1 else f'{int(round(m))}' + r'$\times10^{%d}$' % e)
    return f'{k}'


# =========================================================================== data
def fig_data():
    B = Z('dataB')
    fig, ax = plt.subplots(1, 1, figsize=(0.55*W, 2.2))
    t = B['t']; m = (t >= 0) & (t <= 30)
    ax.plot(t[m], B['f'][m], color=OI['blue'], lw=1.4, label=r'record $\psi^\delta(t)$')
    ax.plot(t[m], 1e2*B['fn'][m], color=OI['orange'], lw=0.8, label=r'noise term $\times 10^{2}$')
    ax.set_xlabel('$t$'); ax.set_xlim(0, 30); ax.legend(loc='center right')
    save(fig, 'fig_data')


# =========================================================================== band frames
def fig_bandframes(j, a='0.6'):
    S = Z('exB', a); R = J('exB', a); t = S['t']; m = (t >= 0) & (t <= 15)
    k0 = R['kstar_LW'][TAU0]; kN = R['kstar_NE']['2.0'][TAU0]
    ks = [k for k in R['k_frames'] if k != 100*k0]               # 1, k*/10, k*, 10^4 k*
    xs = [0.0, 0.4, 0.8, 1.2]
    fig, axs = plt.subplots(4, 4, figsize=(W, 5.6), sharex=True, gridspec_kw=dict(hspace=0.1, wspace=0.2))
    ttl = [r'$k=1$', r'$k=%d\approx k_*/10$' % ks[1], r'$k=k_*=%d$' % k0, r'$k=10^4k_*$']
    sym = r'\Delta^{(1)}_k' if j else r'\Delta_k'
    for r, x in enumerate(xs):
        col = XC[x]
        v0 = S[f'c_x{x}_j{j}_k{k0}'][m]; D0 = R['band'][str(x)][f'LW_k{k0}'][j]
        ylo, yhi = v0.min()-2.2*D0, v0.max()+3.6*D0
        for c, k in enumerate(ks):
            ax = axs[r, c]; v = S[f'c_x{x}_j{j}_k{k}'][m]; D = R['band'][str(x)][f'LW_k{k}'][j]
            ax.fill_between(t[m], v-D, v+D, color=light(col, 0.2), lw=0)
            ax.plot(t[m], v+D, color=light(col, 0.8), lw=0.5); ax.plot(t[m], v-D, color=light(col, 0.8), lw=0.5)
            ax.plot(t[m], v, color=col, lw=1.3)
            if k == k0:
                ax.plot(t[m], S[f'cN_x{x}_j{j}'][m], color=OI['purple'], lw=1.1, ls=(0, (3, 1.2)))
            over = (v+D).max() > yhi or (v-D).min() < ylo
            ax.text(0.97, 0.95, r'$%s=%s$' % (sym, f'{D:.3g}'), transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    color='k', bbox=dict(fc='white', ec='none', pad=0.6))
            if over:
                ax.annotate('', xy=(0.08, 0.99), xytext=(0.08, 0.80), xycoords='axes fraction',
                            arrowprops=dict(arrowstyle='->', color=col, lw=0.9))
            ax.set_ylim(ylo, yhi); ax.set_xlim(0, 15)
            if r == 0: ax.set_title(ttl[c], fontsize=9)
            if c > 0: ax.tick_params(labelleft=False)
            if r == 3:
                ax.set_xlabel('$t$'); ax.set_xticks([0, 5, 10, 15]); ax.set_xticklabels(['0', '5', '10', '15' if c == 3 else ''])
        axs[r, 0].set_ylabel(r'$x=%.1f$' % x)
    q = r'\partial_x c' if j else 'c'
    handles = [Patch(color=light(OI['grey'], 0.35), label=r'band $%s_k\pm%s(x)$' % (q, sym)),
               Line2D([], [], color=OI['grey'], lw=1.3, label=r'Landweber $%s_k$' % q),
               Line2D([], [], color=OI['purple'], lw=1.1, ls=(0, (3, 1.2)), label=r'Nesterov $\beta=2$, $k_*=%d$' % kN),
               Line2D([], [], color=OI['grey'], lw=0, marker=r'$\uparrow$', ms=8, label='band leaves the frame')]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.03), handlelength=1.6, columnspacing=1.0)
    save(fig, 'fig_bandframes' + ('_flux' if j else '') + ('' if a == '0.6' else f'_a{a}'))


# =========================================================================== semi-convergence
def fig_semiconv():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.3)); axs = axs[None, :]
    for r, a in enumerate(['0.6']):
        Q = Z('qx', a); B = J('exB', a); rho = J('dataB', a)['rho']; d = 1e-3; SM = J('semi', a)
        kL = Q['kLW']; kN = Q['kNE_b2.0']
        for j in [0, 1]:
            ax = axs[r, j]
            for x in [0.0, 0.4, 0.8, 1.2]:
                VL = d*Q[f'LW_x{x}'][:, 2*j]+rho*Q[f'LW_x{x}'][:, 2*j+1]
                VN = d*Q[f'NE_b2.0_x{x}'][:, 2*j]+rho*Q[f'NE_b2.0_x{x}'][:, 2*j+1]
                mL = kL <= 3e7; mN = kN <= 3e7
                ax.loglog(kL[mL], VL[mL], color=XC[x], lw=1.3)
                ax.loglog(kN[mN], VN[mN], color=XC[x], lw=1.1, ls=(0, (3.5, 1.5)))
                s = SM[f'{x}_{j}']
                ax.plot(s['LW_kopt'], s['LW_min'], 'o', ms=4, mfc='white', mec=XC[x], mew=1.1, zorder=5)
                ax.plot(s['NE2.0_kopt'], s['NE2.0_min'], 's', ms=3.6, mfc='white', mec=XC[x], mew=1.1, zorder=5)
                k0 = B['kstar_LW'][TAU0]; kn0 = B['kstar_NE']['2.0'][TAU0]
                D0 = B['band'][str(x)][f'LW_tau{TAU0}'][j]; DN = B['band'][str(x)][f'NE_tau{TAU0}'][j]
                ax.plot(k0, D0, 'v', ms=5, color=XC[x], zorder=6); ax.plot(kn0, DN, '^', ms=5, color=XC[x], zorder=6)
            ax.set_xlim(1, 3e7); ax.set_ylim(None, 30 if j == 0 else 60)
            ax.set_xticks([1, 1e2, 1e4, 1e6])
            ax.set_xlabel('iteration $k$')
            ax.set_ylabel(r'$\Delta_k(x)$' if j == 0 else r'$\Delta^{(1)}_k(x)$')
            ax.set_title((r'concentration' if j == 0 else 'flux') + r', $\alpha=%s$' % a, loc='left', fontsize=9)
            plab(ax, 'abcd'[2*r+j], -0.14)
    hx = [Line2D([], [], color=XC[x], lw=1.3, label=r'$x=%.1f$' % x) for x in [0.0, 0.4, 0.8, 1.2]]
    hm = [Line2D([], [], color='k', lw=1.3, label='Landweber'), Line2D([], [], color='k', lw=1.1, ls=(0, (3.5, 1.5)), label=r'Nesterov $\beta=2$'),
          Line2D([], [], ls='', marker='o', mfc='white', mec='k', label=r'$k_{\rm opt}(x)$ (LW)'),
          Line2D([], [], ls='', marker='s', mfc='white', mec='k', ms=3.6, label=r'$k_{\rm opt}(x)$ (Nest.)'),
          Line2D([], [], ls='', marker='v', color='k', label=r'DP $k_*$ (LW), $\tau=1.1$'),
          Line2D([], [], ls='', marker='^', color='k', label=r'DP $k_*$ (Nest.)')]
    fig.legend(handles=hx+hm, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.42), fontsize=9, columnspacing=1.0)
    save(fig, 'fig_semiconv')


# =========================================================================== iteration counts
def fig_counts():
    A = J('exA'); rho = A['rho']; K = J('kernel'); s, al = 1.25, 0.6
    DA = sorted({v['d'] for v in A['LW'].values()}, reverse=True)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.3, width_ratios=[1.35, 1]))
    ax = axs[0]
    kl = np.array([A['LW'][f'{d:.6g}_{TAU0}']['k'] for d in DA]); ax.loglog(DA, kl, 'o-', color=MC['LW'], ms=3, lw=1.2, label='Landweber')
    for beta, mk in [(1.0, 'D'), (2.0, 's'), (4.0, '^')]:
        kn = np.array([A['NE'][f'{beta}_{d:.6g}_{TAU0}']['k'] for d in DA], float)
        ax.loglog(DA, kn, mk+'-', color=MC[f'NE{beta}'] if beta != 4.0 else OI['purple'], ms=3, lw=1.0, label=r'Nesterov $\beta=%g$' % beta)
    Dd = np.array(DA); Lc = np.log(rho/Dd)
    bL = (rho/Dd)**2*Lc**(-4*s/al); bN = (rho/Dd)*Lc**(-2*s/al)
    i0 = DA.index(min(DA, key=lambda d: abs(np.log(d/1e-4))))
    ax.loglog(Dd, bL*kl[i0]/bL[i0], color=MC['LW'], lw=0.8, ls=':', label=r'$(\varrho/\delta)^2\mathcal{L}^{-4s/\alpha}$ (scaled)')
    kn2 = np.array([A['NE'][f'2.0_{d:.6g}_{TAU0}']['k'] for d in DA], float)
    ax.loglog(Dd, bN*kn2[i0]/bN[i0], color=MC['NE2.0'], lw=0.8, ls=':', label=r'$(\varrho/\delta)\mathcal{L}^{-2s/\alpha}$ (scaled)')
    Rr = J('rates'); Dr = np.array(Rr['deltas']); mr = Dr >= 1e-8
    ax.loglog(Dr[mr], np.array(Rr['0.4_0']['LW_kopt'])[mr], color='0.35', lw=1.1, ls='-.', label=r'worst-case $k_{\rm opt}(0.4)$, LW')
    ax.invert_xaxis(); ax.set_xlabel(r'noise level $\delta$'); ax.set_ylabel(r'index $k$', labelpad=7)
    ha_, la_ = ax.get_legend_handles_labels(); plab(ax, 'a', -0.17)
    ax = axs[1]
    for beta, mk in [(1.0, 'D'), (2.0, 's'), (4.0, '^')]:
        kn = np.array([A['NE'][f'{beta}_{d:.6g}_{TAU0}']['k'] for d in DA], float)
        ax.loglog(np.sqrt(kl), kn, mk, color=MC[f'NE{beta}'] if beta != 4.0 else OI['purple'], ms=3.5, mfc='none', label=r'$\beta=%g$' % beta)
    xx = np.array([1, 1e5]); ax.loglog(xx, xx, color='0.5', lw=0.8, ls='--')
    ax.set_xlabel(r'$\sqrt{k_*}$ (Landweber)'); ax.set_ylabel(r'$k_*$ (Nesterov)', labelpad=7); ax.legend(loc='upper left', fontsize=9)
    ax.text(1.2e2, 25, r'$k_*^{\rm Nest}=\sqrt{k_*^{\rm LW}}$', color='0.35', fontsize=9, ha='left', va='center')
    ax.set_xlim(2, 1e4); ax.set_ylim(2, 1e5); plab(ax, 'b', -0.22)
    fig.legend(ha_, la_, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.36), fontsize=9, labelspacing=0.25)
    save(fig, 'fig_counts')


# =========================================================================== DP behaviour
def fig_dp():
    D = J('dp'); dA = sorted({v['d'] for k, v in D.items() if isinstance(v, dict)}, reverse=True)
    g = lambda d, tau, key: D[f'{d:.6g}_{tau}'][key]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw=dict(wspace=0.42))
    for x in [0.0, 0.4, 0.8, 1.2]:
        axs[0].semilogx(dA, [g(d, TAU0, f'effLW_{x}') for d in dA], color=XC[x], lw=1.3)
        axs[0].semilogx(dA, [g(d, TAU0, f'effNE_{x}') for d in dA], color=XC[x], lw=1.0, ls=(0, (3.5, 1.5)))
        axs[0].semilogx(dA, [g(d, TAU0, f'resband_over_Delta_{x}')*g(d, TAU0, f'effLW_{x}') for d in dA], color=XC[x], lw=1.1, ls=(0, (1, 1.1)))
        axs[2].semilogx(dA, [g(d, TAU0, f'errratio_{x}') for d in dA], color=XC[x], lw=1.2, marker='o', ms=2.4)
    ax = axs[0]; ax.invert_xaxis(); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'band at $k_*$ $/\ \min_k\Delta_k(x)$')
    ax.set_ylim(1, None); ax.set_title(r'DP vs best $k$ ($\tau=1.1$)', loc='left', fontsize=9); plab(ax, 'a', -0.22)
    ax.legend(handles=[Line2D([], [], color='k', label=r'$\Delta_{k_*}$, LW'), Line2D([], [], color='k', ls=(0, (3.5, 1.5)), label=r'$\Delta_{k_*}$, Nest.'),
                       Line2D([], [], color='k', ls=(0, (1, 1.1)), label=r'$B_x$, LW')],
              loc='upper left', handlelength=1.8, labelspacing=0.25)
    taus = ['1.01', '1.1', '1.5', '2.0']; tc = [OI['k'], OI['blue'], OI['verm'], OI['orange']]
    tl = ['-', (0, (5, 1.5)), '-.', (0, (1, 1.1))]
    for tau, c, ls in zip(taus, tc, tl):
        axs[1].semilogx(dA, [g(d, tau, 'effLW_0.4') for d in dA], color=c, lw=1.3, ls=ls, label=r'$\tau=%s$' % tau)
    ax = axs[1]; ax.invert_xaxis(); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'$\Delta_{k_*}(0.4)\ /\ \min_k\Delta_k(0.4)$')
    ax.set_ylim(1, None); ax.legend(loc='upper left', handlelength=1.4, labelspacing=0.25)
    ax.set_title(r'LW, effect of $\tau$', loc='left', fontsize=9); plab(ax, 'b', -0.22)
    ax = axs[2]; ax.invert_xaxis(); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'$\sup_t|c_{k_*}-c_A|\,/\,\Delta_{k_*}(x)$')
    ax.set_ylim(0, 1.05); ax.axhline(1, color='0.4', lw=0.7, ls='--')
    ax.set_title('Example A: error / band', loc='left', fontsize=9); plab(ax, 'c', -0.22)
    fig.legend(handles=[Line2D([], [], color=XC[x], lw=1.3, label=r'$x=%.1f$' % x) for x in [0.0, 0.4, 0.8, 1.2]],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.16))
    save(fig, 'fig_dp')


# =========================================================================== rates
def fig_rates():
    R = J('rates'); A = J('exA'); rho = R['rho']; D = np.array(R['deltas']); K = J('kernel')
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(wspace=0.55)); axs = axs[None, :]
    DA = sorted({v['d'] for v in A['LW'].values()}, reverse=True)
    for j in [0]:
        ax = axs[j, 0]
        for x in [0.4, 0.8, 1.2]:
            r = R[f'{x}_{j}']
            ax.loglog(D, r['LW_prior'], color=XC[x], lw=1.3)
            ax.loglog(D, r['E'], color=XC[x], lw=0.9, ls=(0, (1, 1.2)))
            ax.loglog(D, np.array(r['NE_prior'], float), color=XC[x], lw=1.0, ls=(0, (3.5, 1.5)))
            th = r['theta']; ref = 3*np.array(r['LW_prior'])[-1]*(D/D[-1])**th
            ax.loglog(D, ref, color=light(XC[x], 0.5), lw=0.6)
            ax.text(D[-1]*0.1, ref[-1], r'$\delta^{%.2f}$' % th, color=XC[x], fontsize=9, ha='left', va='center')
            ax.loglog(r['dA'], r['DP_LW'], 'o', ms=2.6, mfc='white', mec=XC[x], mew=0.8, zorder=5)
        ax.invert_xaxis(); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'$\Delta_k(x)$' if j == 0 else r'$\Delta^{(1)}_k(x)$')
        ax.set_xlim(10, 1e-46); ax.set_xticks([1e0, 1e-20, 1e-40])
        ax.set_title(('concentration' if j == 0 else 'flux') + r', $x>0$', loc='left', fontsize=9); plab(ax, 'a', -0.25)
        # compensated (delta <= 1e-6, where k(delta) >> 1)
        ax = axs[j, 1]; mD = D <= 1e-6
        for x in [0.4, 0.8, 1.2]:
            r = R[f'{x}_{j}']
            ax.semilogx(D[mD], np.array(r['comp_LW_prior'])[mD], color=XC[x], lw=1.3)
            ax.semilogx(D[mD], np.array(r['comp_LW_min'])[mD], color=XC[x], lw=0.8, ls='--')
            ax.semilogx(D[mD], np.array(r['comp_E'])[mD], color=XC[x], lw=0.9, ls=(0, (1, 1.2)))
            dA = np.array(r['dA']); mA = dA <= 1e-6
            ax.semilogx(dA[mA], np.array(r['comp_DP_LW'])[mA], 'o', ms=2.6, mfc='white', mec=XC[x], mew=0.8, zorder=5)
        ax.set_yscale('log'); ax.invert_xaxis(); ax.set_xlabel(r'$\delta$')
        from matplotlib.ticker import NullFormatter as _NF; ax.yaxis.set_minor_formatter(_NF())
        ax.set_xticks([1e-6, 1e-14, 1e-22, 1e-30])
        ax.set_ylabel(r'$\Delta\,/\,\varrho^{1-\theta}\delta^{\theta}\mathcal{L}^{\varsigma_%d}$' % j)
        ax.set_title('compensated', loc='left', fontsize=9); plab(ax, 'b', -0.3)
        # x = 0, log rate
        ax = axs[j, 2]; r = R[f'0.0_{j}']; Lc = np.log(rho/D)
        ax.loglog(Lc, r['LW_prior'], color=XC[0.0], lw=1.3)
        ax.loglog(Lc, np.array(r['NE_prior'], float), color=XC[0.0], lw=1.0, ls=(0, (3.5, 1.5)))
        ax.loglog(Lc, r['E'], color=XC[0.0], lw=0.9, ls=(0, (1, 1.2)))
        ax.loglog(np.log(rho/np.array(r['dA'])), r['DP_LW'], 'o', ms=2.6, mfc='white', mec='k', mew=0.8)
        ex = r['log_exponent']; ref = 1.8*r['LW_prior'][-1]*(Lc/Lc[-1])**ex
        ax.loglog(Lc, ref, color=OI['purple'], lw=0.9)
        i5 = int(np.argmin(abs(Lc-4.0)))
        ax.text(Lc[i5], ref[i5]/30, r'$\mathcal{L}^{%.2f}$' % ex, color=OI['purple'], fontsize=9, ha='left', va='top')
        from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
        ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50])); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel(r'$\mathcal{L}=\ln(\varrho/\delta)$'); ax.set_ylabel(r'$\Delta_k(0)$' if j == 0 else r'$\Delta^{(1)}_k(0)$')
        ax.set_title(r'inlet $x=0$', loc='left', fontsize=9); plab(ax, 'c', -0.3)
    hx = [Line2D([], [], color=XC[x], lw=1.3, label=r'$x=%.1f$' % x) for x in [0.0, 0.4, 0.8, 1.2]]
    hm = [Line2D([], [], color='0.4', lw=1.3, label=r'Landweber, a priori $k(\delta)$'),
          Line2D([], [], color='0.45', lw=1.0, ls=(0, (3.5, 1.5)), label=r'Nesterov, a priori $k(\delta)$'),
          Line2D([], [], color='0.45', lw=0.8, ls='--', label=r'Landweber, best $k$'),
          Line2D([], [], color='0.45', lw=0.9, ls=(0, (1, 1.2)), label=r'optimal error $E_{\rm opt}(x)$'),
          Line2D([], [], ls='', marker='o', ms=3.5, mfc='white', mec='0.45', label=r'LW + DP, Example A ($\tau=1.1$)')]
    fig.legend(handles=hx+hm, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.36), fontsize=9)
    save(fig, 'fig_rates')


# =========================================================================== efficiency (illustration)
def fig_eff():
    S = Z('eff'); R = J('rates'); x = S['x']; d = S['d']; ld = -np.log10(d)
    fig = plt.figure(figsize=(W, 2.9)); gs = fig.add_gridspec(2, 3, height_ratios=[0.07, 1], hspace=0.08, wspace=0.34)
    specs = [('opt_j0', r'LW at $k_{\rm opt}(x)$', [1, 1.01, 1.02, 1.03, 1.04, 1.06, 1.08, 1.1], 'cividis_r', None),
             ('prior_j0', r'LW at a priori $k(\delta)$', [1, 1.1, 1.25, 1.5, 2, 3, 5], 'YlOrBr', 1e-5)]
    for i, (key, ttl, lev, cmn, dmax) in enumerate(specs):
        ax = fig.add_subplot(gs[1, i]); cax = fig.add_subplot(gs[0, i])
        V = S[key].copy(); cols = slice(None) if dmax is None else (d <= dmax)
        cm = plt.get_cmap(cmn, len(lev)-1); norm = BoundaryNorm(lev, cm.N)
        cs = ax.contourf(ld[cols], x, np.clip(V[:, cols], lev[0], lev[-1]*0.999), levels=lev, cmap=cm, norm=norm)
        ax.contour(ld[cols], x, V[:, cols], levels=lev, colors='white', linewidths=0.35)
        ax.set_xlabel(r'$-\log_{10}\delta$'); ax.grid(False); ax.set_ylabel('$x$' if i == 0 else '')
        cb = fig.colorbar(cs, cax=cax, orientation='horizontal'); cax.xaxis.set_ticks_position('top')
        cax.set_title(ttl + r': $\Delta_k(x)/E_{\rm opt}(x)$', fontsize=9, pad=16); cb.ax.tick_params(labelsize=8.5 if i == 0 else 9)
        cb.set_ticks([1, 1.04, 1.08] if i == 0 else [1, 1.25, 2, 5])
        plab(ax, 'ab'[i], -0.06, 1.0)
    ax = fig.add_subplot(gs[1, 2]); D = np.array(R['deltas'])
    for xx in [0.0, 0.4, 0.8, 1.2]:
        r = R[f'{xx}_0']; m = D <= 1e-4
        ax.semilogx(D[m], (np.array(r['LW_min'])/np.array(r['E']))[m], color=XC[xx], lw=1.2)
        ax.semilogx(D[m], (np.array(r['NE_min'], float)/np.array(r['E']))[m], color=XC[xx], lw=1.0, ls=(0, (3.5, 1.5)))
    ax.invert_xaxis(); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'$\min_k\Delta_k(x)/E_{\rm opt}(x)$'); ax.set_xticks([1e-5, 1e-15, 1e-25])
    ax.legend(handles=[Line2D([], [], color=XC[xx], label=r'$x=%.1f$' % xx) for xx in [0.0, 0.4, 0.8, 1.2]] +
              [Line2D([], [], color='k', label='LW'), Line2D([], [], color='k', ls=(0, (3.5, 1.5)), label='Nest.')],
              ncol=2, loc='upper right', handlelength=1.4, columnspacing=0.6, labelspacing=0.2, fontsize=8.6)
    ax.set_ylim(0.995, 1.09); plab(ax, 'c', -0.24, 1.0)
    save(fig, 'fig_eff')


# =========================================================================== saturation
def fig_saturation():
    R = J('saturation'); mus = ['0.25', '0.5', '1.0', '2.0']
    fig, axs = plt.subplots(2, 4, figsize=(W, 3.9), sharex=True, sharey='row', gridspec_kw=dict(hspace=0.12, wspace=0.08))
    meths = [('LW', 'Landweber', MC['LW'], 'o'), ('NE2.0', r'Nesterov $\beta=2$', MC['NE2.0'], 's'),
             ('NE6.0', r'Nesterov $\beta=6$', OI['purple'], '^'), ('Tik', 'Tikhonov', OI['orange'], 'D')]
    for c, mu in enumerate(mus):
        rec = R[f'mu{mu}']
        for r, x in enumerate(['0.0', '0.4']):
            ax = axs[r, c]
            for m, lab, col, mk in meths:
                pts = sorted((float(dd), v['err'][x]) for dd, v in rec[m].items() if v.get('err'))
                if pts:
                    q = np.array(pts); ax.loglog(q[:, 0], q[:, 1], '-', marker=mk, color=col, ms=2.4, lw=0.9, mfc='white', mew=0.7)
            pe = rec['pred_exponent'][x]; q = np.array(sorted((float(k), v['err'][x]) for k, v in rec['LW'].items()))
            dd = np.array([1e-12, 1e-3]); ax.loglog(dd, 0.25*q[0, 1]*(dd/1e-12)**pe, color='0.3', lw=0.8, ls='--')
            ax.text(0.95, 0.95, r'$%.2f$' % pe, transform=ax.transAxes, ha='right', va='top', fontsize=9, color='0.3')
            if r == 0: ax.set_title(r'$\mu=%s$' % mu, fontsize=9)
            if r == 1: ax.set_xlabel(r'$\delta$'); ax.set_xticks([1e-3, 1e-7, 1e-11])
            if c == 0: ax.set_ylabel(r'DP error, $x=%s$' % x)
    axs[0, 0].invert_xaxis()
    from matplotlib.ticker import NullFormatter as _NF
    for ax in axs.flat: ax.yaxis.set_minor_formatter(_NF())
    hm = [Line2D([], [], color=col, marker=mk, ms=3.5, mfc='white', lw=0.9, label=lab) for m, lab, col, mk in meths]
    hm.append(Line2D([], [], color='0.3', lw=0.8, ls='--', label=r'slope $(2\mu+\theta)/(2\mu+1)$'))
    fig.legend(handles=hm, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.14), columnspacing=1.0)
    save(fig, 'fig_saturation')


if __name__ == '__main__':
    names = sys.argv[1:] or ['data', 'bandframes', 'semiconv', 'counts', 'dp', 'rates', 'eff', 'saturation']
    for n in names:
        if n == 'bandframes': fig_bandframes(0); fig_bandframes(1)
        else: globals()['fig_'+n]()
