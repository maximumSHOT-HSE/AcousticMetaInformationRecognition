#!/usr/bin/env python3
"""Local XeLaTeX + Biber build, no latexmk or Python packages required."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def check():
    required = ['xelatex', 'biber', 'kpsewhich', 'fc-match']
    missing = [tool for tool in required if not shutil.which(tool)]
    if missing:
        raise RuntimeError('Missing commands: ' + ', '.join(missing) + '\nSee LOCAL_BUILD.md.')
    for package in ['extreport.cls', 'polyglossia.sty', 'biblatex.sty',
                    'gost-numeric.bbx', 'algorithm.sty', 'algpseudocode.sty', 'ragged2e.sty']:
        if subprocess.run(['kpsewhich', package], capture_output=True).returncode:
            raise RuntimeError('Missing TeX package: ' + package)
    for font in ['Times New Roman', 'Arial', 'Courier New']:
        family = subprocess.check_output(['fc-match', '-f', '%{family}', font], text=True)
        if font.lower() not in family.lower():
            raise RuntimeError(f'Font {font!r} unavailable (fontconfig fallback: {family}). See LOCAL_BUILD.md.')
    print('XeLaTeX, Biber, TeX packages and fonts: OK', flush=True)


def run(command, output):
    print('+ ' + ' '.join(command), flush=True)
    with output.open('w') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print('\n'.join(output.read_text(errors='replace').splitlines()[-50:]), file=sys.stderr)
        raise RuntimeError(f'Build failed (exit {result.returncode}); log: {output}')


def aux_hash(folder):
    digest = hashlib.sha256()
    for file in sorted(folder.rglob('*')):
        if file.suffix in {'.aux', '.toc', '.lof', '.lot', '.out', '.bbl'}:
            digest.update(str(file.relative_to(folder)).encode())
            digest.update(file.read_bytes())
    return digest.digest()


def build(target):
    folder = ROOT / 'build' / target
    folder.mkdir(parents=True, exist_ok=True)
    for subdir in ['Dissertation', 'Synopsis', 'common', 'biblio']:
        (folder / subdir).mkdir(exist_ok=True)
    tex = ['xelatex', '-interaction=nonstopmode', '-halt-on-error',
           '-file-line-error', '-synctex=1', '-output-directory=' + str(folder), target + '.tex']
    run(tex, folder / 'xelatex-pass-1.txt')
    if (folder / (target + '.bcf')).exists():
        run(['biber', '--input-directory=' + str(folder),
             '--output-directory=' + str(folder), target], folder / 'biber-console.txt')
    previous = aux_hash(folder)
    for pass_number in range(2, 8):
        run(tex, folder / f'xelatex-pass-{pass_number}.txt')
        current = aux_hash(folder)
        if current == previous:
            break
        previous = current
    else:
        raise RuntimeError('Cross-reference files did not stabilize after 7 passes; inspect the TeX log.')
    log = (folder / (target + '.log')).read_text(errors='replace')
    warnings = [line.strip() for line in log.splitlines()
                if 'Warning:' in line or 'Overfull' in line or 'Missing character' in line]
    (folder / 'warnings.txt').write_text('\n'.join(warnings)+'\n')
    pdf = folder / (target + '.pdf')
    if not pdf.exists():
        raise RuntimeError('PDF not produced')
    print(f'PDF: {pdf}\nWarnings: {folder / "warnings.txt"}', flush=True)


def sources():
    return {str(p): p.stat().st_mtime_ns for p in ROOT.rglob('*')
            if p.is_file() and 'build' not in p.relative_to(ROOT).parts
            and p.suffix.lower() in {'.tex', '.bib', '.png', '.jpg', '.jpeg', '.pdf', '.eps'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', default='dissertation', choices=['dissertation', 'synopsis'])
    parser.add_argument('--check', action='store_true', help='Check tools/fonts without building')
    parser.add_argument('--watch', action='store_true', help='Rebuild when project sources change')
    args = parser.parse_args()
    check()
    if args.check:
        return
    snapshot = sources()
    build(args.target)
    if args.watch:
        print('Watching sources; Ctrl+C to stop.', flush=True)
        while True:
            time.sleep(1)
            current = sources()
            if current != snapshot:
                snapshot = current
                try:
                    build(args.target)
                except RuntimeError as error:
                    print(error, file=sys.stderr)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
