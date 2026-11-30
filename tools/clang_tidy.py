"""Runs clang-tidy, with the checks in .clang-tidy, over the tests, examples, and benchmarks of a build
(decisions.md [static-analysis]).

The headers are analyzed through the translation units that include them, so a finding in a header
is reported once however many units reach it. A finding in a file outside the repository or inside
the build directory, which the static analyzer makes when a path that starts in our code ends in
Eigen's, is left out, and so are
the negative compile tests' files, which without a case compile only what their cases share. The
build needs only to be configured: its compile_commands.json is read, and the module map arguments
that CMake adds, which name files the build writes, are dropped. Prints each finding, with the
notes clang-tidy gives for it, such as the path the static analyzer took or the fields it found
uninitialized, and a count by check; exit status 1 when there is one. With --shard K/N, only every Nth unit from the Kth of
those analyzed, in the order of their paths, so that N runs together analyze each unit once.

    python tools/clang_tidy.py build/clang
    python tools/clang_tidy.py build/clang -j 2 --clang-tidy clang-tidy-21 tests/Filters
    python tools/clang_tidy.py build/clang --shard 2/4
"""
import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
ANALYZED = ('tests/', 'examples/', 'benchmarks/')
MODULE_MAP = re.compile(r'\s@\S+\.modmap')
DIAGNOSTIC = re.compile(r'^(.+?):(\d+):(\d+): (warning|error): (.*) \[([\w.,-]+)\]$')
NOTE = re.compile(r'^(.+?):(\d+):(\d+): note: (.*)$')
NOTES_SHOWN = 20


def relative(path):
    """`path` relative to the repository, with forward slashes, or None when it is outside it."""
    try:
        return pathlib.Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None


def units(build, selected):
    """The compile database's entries for the units analyzed, with the module maps dropped."""
    entries = json.loads((build / 'compile_commands.json').read_text(encoding='utf-8'))
    kept = []
    for entry in entries:
        path = relative(pathlib.Path(entry['directory'], entry['file']))
        if path is None or not path.startswith(ANALYZED) or '/_deps/' in path or path.endswith('compile_errors.cpp'):
            continue
        if selected and not any(path.startswith(prefix) for prefix in selected):
            continue
        entry = dict(entry)
        if 'command' in entry:
            entry['command'] = MODULE_MAP.sub('', entry['command'])
        else:
            entry['arguments'] = [a for a in entry['arguments'] if not re.fullmatch(r'@\S+\.modmap', a)]
        kept.append((path, entry))
    return kept


def shard(text):
    """The (K, N) of a --shard K/N, with 1 <= K <= N."""
    match = re.fullmatch(r'(\d+)/(\d+)', text)
    if not match or not 1 <= int(match.group(1)) <= int(match.group(2)):
        raise argparse.ArgumentTypeError(f'expected K/N with 1 <= K <= N, not {text!r}')
    return int(match.group(1)), int(match.group(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('build', type=pathlib.Path, help='a configured build directory, such as build/clang')
    parser.add_argument('paths', nargs='*', help='analyze only the units under these paths')
    parser.add_argument('-j', '--jobs', type=int, default=int(os.environ.get('EMRYS_FILTER_TIDY_JOBS', 3)),
                        help='units analyzed at once; each takes up to 4 GB (default 3)')
    parser.add_argument('--clang-tidy', default='clang-tidy', help='the clang-tidy to run')
    parser.add_argument('--shard', type=shard, default=(1, 1),
                        help='K/N: analyze the Kth of N equal shares of the units (default 1/1)')
    arguments = parser.parse_args()

    selected = [p.replace('\\', '/').rstrip('/') for p in arguments.paths]
    index, count = arguments.shard
    kept = sorted(units(arguments.build.resolve(), selected), key=lambda unit: unit[0])[index - 1::count]
    if not kept:
        print('No translation unit to analyze.')
        return 1
    database = arguments.build.resolve() / 'clang-tidy'
    database.mkdir(exist_ok=True)
    (database / 'compile_commands.json').write_text(json.dumps([e for _, e in kept], indent=1), encoding='utf-8')

    def analyze(unit):
        path, entry = unit
        start = time.monotonic()
        result = subprocess.run([arguments.clang_tidy, '--quiet', '-p', str(database), entry['file']],
                                capture_output=True, encoding='utf-8', errors='replace')
        return path, result, time.monotonic() - start

    # The build directory, when inside the repository as in CI, holds Eigen and GoogleTest.
    fetched = relative(arguments.build)
    fetched = None if fetched in (None, '.') else fetched + '/'
    findings = {}
    failed = []
    with concurrent.futures.ThreadPoolExecutor(arguments.jobs) as pool:
        for count, (path, result, seconds) in enumerate(pool.map(analyze, kept), 1):
            print(f'[{count}/{len(kept)}] {path} ({seconds:.0f} s)', flush=True)
            reported = False
            notes = None
            for line in result.stdout.splitlines():
                match = DIAGNOSTIC.match(line)
                if not match:
                    note = NOTE.match(line)
                    if note and notes is not None and note.group(4) != message:
                        noted = relative(note.group(1)) or pathlib.Path(note.group(1)).name
                        notes.append(f'{noted}:{note.group(2)}:{note.group(3)}: {note.group(4)}')
                    continue
                reported = True
                notes = None
                message = match.group(5)
                where = relative(match.group(1))
                if where is None or (fetched is not None and where.startswith(fetched)):
                    continue
                key = (where, int(match.group(2)), int(match.group(3)), match.group(6))
                if key not in findings:
                    notes = []
                    findings[key] = (match.group(5), notes)
            if result.returncode != 0 and not reported:
                failed.append((path, (result.stderr.strip() or 'no output').splitlines()[-3:]))

    for (where, line, column, check), (message, notes) in sorted(findings.items()):
        print(f'{where}:{line}:{column}: {message} [{check}]')
        for note in notes[:NOTES_SHOWN]:
            print(f'    note: {note}')
        if len(notes) > NOTES_SHOWN:
            print(f'    ... and {len(notes) - NOTES_SHOWN} more notes')
    for path, tail in failed:
        print(f'{path}: clang-tidy failed: {" / ".join(tail)}')
    counts = collections.Counter(check for *_, check in findings)
    if counts:
        print(f'{len(findings)} findings:')
        for check, number in counts.most_common():
            print(f'  {number:5}  {check}')
    else:
        print(f'No findings in {len(kept)} translation units.')
    return 1 if findings or failed else 0


if __name__ == '__main__':
    sys.exit(main())
