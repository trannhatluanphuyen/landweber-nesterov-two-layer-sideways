"""Regenerate notebooks/colab_single_file.py, a self-contained script that embeds src/, run_all.py and
results_reference/res5.json (gzip + base64).  Usage: python notebooks/make_colab_single_file.py"""
import base64, io, os, tarfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ['run_all.py', 'requirements.txt', 'results_reference/res5.json'] + \
        [f'src/{f}' for f in sorted(os.listdir(os.path.join(ROOT, 'src'))) if f.endswith('.py')]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for f in FILES:
        tar.add(os.path.join(ROOT, f), arcname=f)
b64 = base64.b64encode(buf.getvalue()).decode()
lines = [b64[i:i + 100] for i in range(0, len(b64), 100)]
TEMPLATE = '''#!/usr/bin/env python3
"""Self-contained reproduction script (for Google Colab or any machine with Python 3, NumPy, SciPy, Matplotlib).

Paper: Landweber iteration with Nesterov acceleration for the sideways time-fractional advection-dispersion
problem in a two-layer porous medium: certified bands and discrepancy-based stopping
(D.T. Truong, K. Ho, T.N.V. Ke, L.T.H. Que, T.N. Luan).
Repository: https://github.com/trannhatluanphuyen/landweber-nesterov-two-layer-sideways

Usage:  python colab_single_file.py [quick|full]      (default: quick, about 5 minutes)
In Colab: upload this file and run  %%run colab_single_file.py quick   (shows the figures inline)
The embedded package (src/, run_all.py, results_reference/res5.json) is unpacked into ./lnts_colab;
outputs are written to ./lnts_colab/results (figures in results/figures, tables in results/tables5.tex).
"""
import base64, io, os, subprocess, sys, tarfile

PAYLOAD = (
%s
)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'quick'
    root = os.path.abspath('lnts_colab')
    os.makedirs(root, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz') as tar:
        tar.extractall(root, filter='data') if sys.version_info >= (3, 12) else tar.extractall(root)
    rc = subprocess.call([sys.executable, os.path.join(root, 'run_all.py'), mode])
    fig = os.path.join(root, 'results', 'figures')
    try:
        from IPython.display import Image, display
        get_ipython  # noqa: F821  (only inside IPython/Colab)
        for k in range(1, 7):
            display(Image(filename=os.path.join(fig, 'Figure_%%d.png' %% k), width=700))
    except Exception:
        print('figures:', fig)
    if rc:
        sys.exit(rc)


if __name__ == '__main__':
    main()
'''
out = TEMPLATE % '\n'.join(f"    '{l}'" for l in lines)
open(os.path.join(ROOT, 'notebooks', 'colab_single_file.py'), 'w').write(out)
print('written', len(out), 'bytes')
