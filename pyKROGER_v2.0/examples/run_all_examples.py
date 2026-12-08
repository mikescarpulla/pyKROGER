"""Runs the examples E01-E23 and prints one summary line per example with its
PASS/FAIL count (MATLAB: examples/run_all_examples.m).

    python examples/run_all_examples.py            all but the long ones (E11, E12) and E17
    python examples/run_all_examples.py 1 5 11     the examples with these numbers

E17 needs a Python dbt optics package; examples that need the G functions
fail without them.
"""

import contextlib
import glob
import io
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run_all_examples(which=None):
    if which is None:
        which = [n for n in range(1, 24) if n not in (11, 12, 17)]
    sys.path.insert(0, HERE)
    summary = []
    for path in sorted(glob.glob(os.path.join(HERE, 'E[0-9][0-9]_*.py'))):
        name = os.path.splitext(os.path.basename(path))[0]
        if int(name[1:3]) not in which:
            continue
        print(f'\n================ {name}')
        start = time.time()
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                runpy.run_path(path, run_name='__main__')
        except Exception as error:  # reported as a failure of this example
            output.write(f'[FAIL] error: {error}\n')
        text = output.getvalue()
        print(text, end='')
        summary.append(f'{name:<52s} {text.count("[PASS]"):3d} pass {text.count("[FAIL]"):3d} fail  {time.time() - start:7.1f} s')
    print('\n================ summary')
    for line in summary:
        print(line)
    return summary


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    numbers = [int(a) for a in sys.argv[1:]] or None
    run_all_examples(numbers)
