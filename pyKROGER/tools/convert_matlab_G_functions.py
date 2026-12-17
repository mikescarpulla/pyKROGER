"""Translate KROGER G thermochemistry functions (MATLAB G_<substance>.m) into Python.

The G functions are copyrighted and are not distributed with KROGER or
pyKROGER.  Whoever has the MATLAB files can make the Python versions that
pyKROGER loads (pykroger.thermo) with this tool; write them into a folder
git ignores (G_thermo_local/, the default):

    python tools/convert_matlab_G_functions.py <folder with G_*.m> [<output folder>]

The translator handles the structure of the KROGER G-function template
(workflow_helpers/G_file_template_dont_edit_me.m): constants, the P_units
if/elseif chain, reshaping of T and P_tot, masked Shomate expressions,
min(cat(3, ...), [], 3) over phases, and the Inf for masked-out values.
It is not a general MATLAB translator: check a translated file against
MATLAB (``--check`` compares with Octave when octave-cli is installed).
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HEADER = '"""Translated from {source} by tools/convert_matlab_G_functions.py (do not commit: copyrighted data)."""\n\nimport numpy as np\n\n\n'


def _strip_comment(line):
    out = []
    in_string = False
    for k, ch in enumerate(line):
        if ch == "'":
            previous = line[k - 1] if k else ' '
            if not in_string and (previous.isalnum() or previous in ')].\''):
                out.append(ch)       # transpose
                continue
            in_string = not in_string
        if ch == '%' and not in_string:
            break
        out.append(ch)
    return ''.join(out).rstrip()


def _statements(text):
    lines = [_strip_comment(line) for line in text.replace('\r', '').split('\n')]
    joined = []
    buffer = ''
    for line in lines:
        if line.rstrip().endswith('...'):
            buffer += line.rstrip()[:-3] + ' '
            continue
        joined.append(buffer + line)
        buffer = ''
    statements = []
    for line in joined:
        for part in re.split(r';(?=(?:[^\']*\'[^\']*\')*[^\']*$)', line):
            if part.strip():
                statements.append(part.strip())
    return statements


def _expression(expr):
    expr = expr.strip()
    expr = re.sub(r'min\(\s*cat\(\s*3\s*,(.*?)\)\s*,\s*\[\]\s*,\s*3\s*\)',
                  lambda m: 'np.min(np.stack([' + ', '.join(re.split(r'[\s,]+', m.group(1).strip())) + ']), axis=0)', expr)
    expr = re.sub(r'min\(\s*\[(.*?)\]\s*,\s*\[\]\s*,\s*2\s*\)',
                  lambda m: 'np.min(np.concatenate([' + ', '.join(re.split(r'[\s,]+', m.group(1).strip())) + '], axis=1), axis=1, keepdims=True)', expr)
    expr = expr.replace('.*', '*').replace('./', '/').replace('.^', '**').replace('^', '**')
    expr = expr.replace('~=', '!=').replace('&&', ' and ').replace('||', ' or ')
    expr = re.sub(r'\bInf\b', 'np.inf', expr)
    expr = re.sub(r'\bNaN\b', 'np.nan', expr)
    expr = re.sub(r'\bpi\b', 'np.pi', expr)
    for name in ('log', 'exp', 'sqrt', 'log10', 'abs'):
        expr = re.sub(r'(?<![\w.])' + name + r'\(', 'np.' + name + '(', expr)
    expr = re.sub(r'\bisnan\(', 'np.isnan(', expr)
    expr = re.sub(r'zeros\(\s*size\(\s*(\w+)\s*\)\s*\)', r'np.zeros(\1.shape)', expr)
    expr = re.sub(r"strcmp\(\s*(\w+)\s*,\s*('[^']*')\s*\)", r'\1 == \2', expr)
    return expr


def translate(text, source='MATLAB'):
    """Python source of one MATLAB G function."""
    out = [HEADER.format(source=source)]
    indent = 0

    def emit(line):
        out.append('    ' * indent + line + '\n')

    for statement in _statements(text):
        s = statement.strip()
        m = re.match(r'function\s*\[?\s*(\w+)\s*\]?\s*=\s*(\w+)\s*\((.*)\)', s)
        if m:
            emit(f'def {m.group(2)}({m.group(3)}):')
            indent += 1
            result = m.group(1)
            continue
        if re.match(r'^end$', s):
            indent -= 1
            if indent == 0:
                out.append('    return ' + result + '\n')
            continue
        m = re.match(r'^(if|elseif|while)\s+(.*)$', s)
        if m:
            keyword = {'if': 'if', 'elseif': 'elif', 'while': 'while'}[m.group(1)]
            if keyword == 'elif':
                indent -= 1
            emit(f'{keyword} {_expression(m.group(2))}:')
            indent += 1
            continue
        if s == 'else':
            indent -= 1
            emit('else:')
            indent += 1
            continue
        m = re.match(r"^error\((.*)\)$", s)
        if m:
            emit(f'raise ValueError({m.group(1)})')
            continue
        m = re.match(r'^(\w+)\s*=\s*\1\(:\)\'$', s)
        if m:
            emit(f'{m.group(1)} = np.atleast_1d(np.asarray({m.group(1)}, dtype=float)).reshape(1, -1)')
            continue
        m = re.match(r'^(\w+)\s*=\s*\1\(:\)$', s)
        if m:
            emit(f'{m.group(1)} = np.atleast_1d(np.asarray({m.group(1)}, dtype=float)).reshape(-1, 1)')
            continue
        m = re.match(r'^(\w+)\s*=\s*size\(\s*(\w+)\s*,\s*([12])\s*\)$', s)
        if m:
            emit(f'{m.group(1)} = {m.group(2)}.shape[{int(m.group(3)) - 1}]')
            continue
        m = re.match(r'^(\w+)\s*=\s*(\w+)\s*\*\s*ones\(\s*1\s*,\s*(\w+)\s*\)$', s)
        if m:
            emit(f'{m.group(1)} = {m.group(2)} @ np.ones((1, {m.group(3)}))')
            continue
        m = re.match(r'^(\w+)\s*=\s*ones\(\s*(\w+)\s*,\s*1\s*\)\s*\*\s*(\w+)$', s)
        if m:
            emit(f'{m.group(1)} = np.ones(({m.group(2)}, 1)) @ {m.group(3)}')
            continue
        m = re.match(r'^(\w+)\((.*)\)\s*=\s*(.*)$', s)
        if m and '==' not in m.group(1):
            emit(f'{m.group(1)}[{_expression(m.group(2))}] = {_expression(m.group(3))}')
            continue
        m = re.match(r'^(\w+)\s*=\s*(.*)$', s)
        if m:
            emit(f'{m.group(1)} = {_expression(m.group(2))}')
            continue
        if s in ('clear all', 'clc'):
            continue
        raise ValueError(f'cannot translate: {s}')
    return ''.join(out)


def check(m_file, py_file):
    """Max relative difference between the MATLAB file (run in Octave) and its translation."""
    name = os.path.splitext(os.path.basename(m_file))[0]
    T = np.array([300.0, 500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2100])
    with tempfile.TemporaryDirectory() as work:
        out = os.path.join(work, 'out.txt')
        script = (f"addpath('{os.path.dirname(os.path.abspath(m_file))}'); T = [{' '.join(map(str, T))}];"
                  f" g = {name}(T, 1, 0.3, 'atm'); fid = fopen('{out}', 'w'); fprintf(fid, '%.17g\\n', g); fclose(fid);")
        subprocess.run(['octave-cli', '-q', '--eval', script], check=True, capture_output=True)
        reference = np.loadtxt(out)
    namespace = {}
    exec(compile(open(py_file).read(), py_file, 'exec'), namespace)
    value = np.asarray(namespace[name](T, 1, 0.3, 'atm'), dtype=float).ravel()
    finite = np.isfinite(reference)
    if not np.array_equal(finite, np.isfinite(value)):
        return np.inf
    return float(np.max(np.abs(value[finite] - reference[finite]) / np.maximum(np.abs(reference[finite]), 1e-300)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='folder with the MATLAB G_*.m files')
    parser.add_argument('output', nargs='?', default='G_thermo_local', help='output folder (default G_thermo_local)')
    parser.add_argument('--check', action='store_true', help='compare every translation with Octave')
    parser.add_argument('--overwrite', action='store_true', help='replace existing Python files')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    for m_file in sorted(glob.glob(os.path.join(args.source, 'G_*.m'))):
        name = os.path.splitext(os.path.basename(m_file))[0]
        if 'template' in name:
            continue
        py_file = os.path.join(args.output, name + '.py')
        if os.path.exists(py_file) and not args.overwrite:
            print(f'{name}: {py_file} exists (use --overwrite)')
            continue
        try:
            with open(m_file, encoding='latin-1') as handle:
                source = translate(handle.read(), os.path.basename(m_file))
        except ValueError as error:
            print(f'{name}: not translated ({error})')
            continue
        with open(py_file, 'w') as handle:
            handle.write(source)
        message = f'{name}: written to {py_file}'
        if args.check:
            message += f'  (max rel. difference to Octave {check(m_file, py_file):.1e})'
        print(message)


if __name__ == '__main__':
    sys.exit(main())
