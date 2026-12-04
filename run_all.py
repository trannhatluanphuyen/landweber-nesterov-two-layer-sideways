#!/usr/bin/env python3
"""Reproduce the numerical results, figures and tables of the paper

  Landweber iteration with Nesterov acceleration for the sideways time-fractional
  advection-dispersion problem in a two-layer porous medium: certified bands and
  discrepancy-based stopping.

Usage
  python run_all.py quick      # ~5 min: recompute the arrays behind the figures (alpha = 0.6:
                               # stages dataB, exB, qx), take all other numbers from
                               # results_reference/res5.json, draw Figures 1-6, write the tables,
                               # and compare the recomputed stages with the reference
  python run_all.py full       # all stages from scratch (alpha = 0.6, 0.9 and the alpha-independent
                               # stages), merge into results/res5.json, figures, tables, comparison
  python run_all.py --compare  # only compare results/ with results_reference/

Options
  --out DIR     output folder (default: results/)
  --rtol R      relative tolerance of the comparison (default 1e-6)

Outputs: DIR/parts/*.json|*.npz (stage results), DIR/res5.json (full mode), DIR/figures/
(Figure_1..6 as PDF, EPS and 600-dpi PNG), DIR/tables5.tex, DIR/compare_report.txt.
"""
import argparse, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')
REF = os.path.join(HERE, 'results_reference', 'res5.json')

# figure number in the paper -> name used by src/plot5.py
FIGURES = {1: 'fig_data', 2: 'fig_bandframes', 3: 'fig_semiconv', 4: 'fig_counts', 5: 'fig_dp', 6: 'fig_rates'}
PLOT_ARGS = ['data', 'bandframes', 'semiconv', 'counts', 'dp', 'rates']

FULL_PLAN = [('0.6', 'kernel,dataB,exB,exA,qx,semi,dp,rates,eff,precond,timing,checks,saturation'),
             ('0.9', 'kernel,dataB,exB,exA,qx,semi'),
             ('0', 'energy,poly,counts')]
QUICK_PLAN = [('0.6', 'dataB,exB,qx')]
# wall-clock times and quantities derived from them are machine dependent; max_imag (imaginary part
# left by the inverse FFT, ~1e-19) and diff_vs_closed (~1e-13) are pure round-off diagnostics
SKIP_COMPARE = ('timing', 'sec', 'fft_pair', 'max_imag', 'diff_vs_closed')


def run(cmd, env):
    print('$', ' '.join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=SRC, env=env)
    print(f'  done in {time.time() - t0:.1f} s', flush=True)


def split_reference(parts):
    """write the stage results of res5.json as parts/<stage>_a<alpha>.json"""
    ref = json.load(open(REF))
    os.makedirs(parts, exist_ok=True)
    for a, stages in ref['alphas'].items():
        for st, v in stages.items():
            json.dump(v, open(os.path.join(parts, f'{st}_a{a}.json'), 'w'), indent=1)
    for st in ('energy', 'poly', 'counts'):
        json.dump(ref[st], open(os.path.join(parts, f'{st}_a0.json'), 'w'), indent=1)


def walk(a, b, path, rtol, out, n):
    if any(s in path for s in SKIP_COMPARE):
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{path}/{k}: missing in one of the files')
            else:
                walk(a[k], b[k], f'{path}/{k}', rtol, out, n)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: length {len(a)} vs {len(b)}'); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{path}[{i}]', rtol, out, n)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        n[0] += 1
        if abs(a - b) > rtol * max(abs(a), abs(b), 1e-300):
            out.append(f'{path}: {a!r} vs reference {b!r}')
    else:
        n[0] += 1
        if a != b:
            out.append(f'{path}: {a!r} vs reference {b!r}')


def compare(outdir, rtol, stages=None):
    """compare DIR/parts/*.json (or the given stages) with the reference; returns number of differences"""
    ref = json.load(open(REF))
    parts = os.path.join(outdir, 'parts')
    lines, total, checked = [], 0, 0
    for f in sorted(os.listdir(parts)):
        if not f.endswith('.json'):
            continue
        st, a = f[:-5].rsplit('_a', 1)
        if stages is not None and (a, st) not in stages:
            continue
        r = ref[st] if a == '0' else ref['alphas'].get(a, {}).get(st)
        if r is None:
            continue
        diffs, n = [], [0]
        walk(json.load(open(os.path.join(parts, f))), r, '', rtol, diffs, n)
        checked += n[0]; total += len(diffs)
        lines.append(f'{f}: {n[0]} values compared, {len(diffs)} differ (rtol {rtol:g})')
        lines += ['    ' + d for d in diffs[:20]]
    lines.append(f'TOTAL: {checked} values compared, {total} differ')
    rep = '\n'.join(lines)
    print(rep)
    open(os.path.join(outdir, 'compare_report.txt'), 'w').write(rep + '\n')
    return total


def figures(env, outdir):
    run([sys.executable, 'plot5.py'] + PLOT_ARGS, env)
    fd = os.path.join(outdir, 'figures')
    for k, name in FIGURES.items():
        for ext in ('pdf', 'eps', 'png'):
            shutil.copyfile(os.path.join(fd, f'{name}.{ext}'), os.path.join(fd, f'Figure_{k}.{ext}'))
    run([sys.executable, 'tables5.py'], env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', nargs='?', default='quick', choices=['quick', 'full'])
    ap.add_argument('--compare', action='store_true', help='only compare results with the reference')
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--rtol', type=float, default=1e-6)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    env = dict(os.environ, LNTS_OUT=out, LNTS_FIG=os.path.join(out, 'figures'), MPLBACKEND='Agg')
    if a.compare:
        sys.exit(1 if compare(out, a.rtol) else 0)
    parts = os.path.join(out, 'parts')
    t0 = time.time()
    if a.mode == 'quick':
        split_reference(parts)
        for al, st in QUICK_PLAN:
            run([sys.executable, 'run5.py', al, st], env)
        figures(env, out)
        nd = compare(out, a.rtol, stages={(al, s) for al, st in QUICK_PLAN for s in st.split(',')})
    else:
        if os.path.isdir(parts):
            shutil.rmtree(parts)
        os.makedirs(parts)
        for al, st in FULL_PLAN:
            run([sys.executable, 'run5.py', al, st], env)
        run([sys.executable, 'run5.py', 'merge'], env)
        figures(env, out)
        nd = compare(out, a.rtol)
    print(f'finished in {(time.time() - t0) / 60:.1f} min; outputs in {out}')
    sys.exit(1 if nd else 0)


if __name__ == '__main__':
    main()
