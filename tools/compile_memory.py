"""Records the peak memory of each compile, and reports the test files over a limit (#139).

As a compiler launcher, which CMakeLists.txt puts before ccache when EMRYS_FILTER_COMPILE_MEMORY_LOG names a
directory:

    python3 tools/compile_memory.py record <log directory> -- <compiler command...>

it runs the command and writes its source, its peak resident memory, and its wall time to a file of its own in the
log directory. The peak is the largest resident set of the processes the command waited for, the compiler's under
ccache too, as Linux and macOS report it; on Windows nothing is recorded. A compile that ccache answers from its
cache records ccache's own memory, so a file that the report holds to the limit is compiled afresh: the file that
EMRYS_FILTER_COMPILE_MEMORY_FRESH names lists them, as

    python3 tools/compile_memory.py changed <base ref> <file>

writes it.

    python3 tools/compile_memory.py report <log directory> [--limit GIB] [--base REF] [--summary FILE]

prints the compiled test files by peak memory, and fails when a test file that the change from REF (default
origin/dev) adds or edits peaked over the limit: a file is held to the limit when it is next edited, and the others
are reported (decision 5 of #139). A file in EXEMPT is held to no limit, and its entry names the issue that holds the
reason.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The test files held to no limit, each with the issue that gives the reason.
EXEMPT = {
    # The only test of SqrtInfoFilter's own propagation of frame-placed noise, which costs more to compile than a
    # split can save.
    'tests/Models/group_model_info_forms.cpp': '#153',
}


def record(directory, command):
    source = next((a for a in reversed(command) if a.endswith(('.cpp', '.cc', '.c'))), None)
    if source is not None:
        path = pathlib.Path(os.path.realpath(source))
        try:
            source = path.relative_to(ROOT).as_posix()
        except ValueError:
            source = path.as_posix()
    # A file the report holds to the limit is compiled, not taken from the cache, so that its memory is the
    # compiler's (EMRYS_FILTER_COMPILE_MEMORY_FRESH names a file listing them, one per line).
    environment = dict(os.environ)
    fresh = os.environ.get('EMRYS_FILTER_COMPILE_MEMORY_FRESH')
    is_fresh = bool(fresh and source is not None and source in pathlib.Path(fresh).read_text().split())
    if is_fresh:
        environment['CCACHE_RECACHE'] = '1'
    start = time.perf_counter()
    status = subprocess.call(command, env=environment)
    wall = time.perf_counter() - start
    if source is not None and os.name != 'nt':
        import resource
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
        directory.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(' '.join(command).encode()).hexdigest()[:16] + '.json'
        (directory / name).write_text(json.dumps({'source': source, 'peak': peak, 'wall': wall, 'status': status,
                                                      'fresh': is_fresh}))
    return status


def changed(base):
    """Returns the test sources the change from base adds or edits."""
    merge_base = subprocess.run(['git', 'merge-base', 'HEAD', base], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    paths = subprocess.run(['git', 'diff', '--name-only', '--diff-filter=AM', merge_base], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    return {p for p in paths if p.startswith('tests/') and p.endswith('.cpp')}


def report(directory, limit, base, summary):
    entries = {}
    for file in directory.glob('*.json'):
        entry = json.loads(file.read_text())
        if entry['source'].startswith('tests/'):
            old = entries.get(entry['source'])
            if old is None or entry['peak'] > old['peak']:
                entries[entry['source']] = entry
    held = changed(base) if limit else set()
    lines = ['## Peak memory of the test compiles', '',
             f'Limit {limit:g} GiB for the test files the change adds or edits.' if limit else 'No limit.', '',
             '| Test file | Peak GiB | Wall s | Held to the limit |', '|---|---:|---:|---|']
    over, unmeasured = [], []
    for source, entry in sorted(entries.items(), key=lambda item: -item[1]['peak']):
        gib = entry['peak'] / 2**30
        is_held = source in held and source not in EXEMPT
        # A held file taken from the cache would report ccache's memory, not the compiler's.
        if is_held and not entry.get('fresh'):
            unmeasured.append(source)
        elif is_held and gib > limit:
            over.append(source)
        mark = 'yes' if is_held else f'exempt ({EXEMPT[source]})' if source in EXEMPT else ''
        lines.append(f'| {source} | {gib:.2f} | {entry["wall"]:.0f} | {mark} |')
    if over:
        lines += ['', f'Over the limit: {", ".join(over)}. Split the file by what it instantiates (#139, part 1).']
    if unmeasured:
        lines += ['', f'Not compiled afresh, so not measured: {", ".join(unmeasured)}. List them in the file that '
                  'EMRYS_FILTER_COMPILE_MEMORY_FRESH names.']
    text = '\n'.join(lines) + '\n'
    print(text)
    if summary:
        with summary.open('a', encoding='utf-8') as file:
            file.write(text)
    return 1 if over or unmeasured else 0


def main():
    if len(sys.argv) > 3 and sys.argv[1] == 'record' and sys.argv[3] == '--':
        return record(pathlib.Path(sys.argv[2]), sys.argv[4:])
    if len(sys.argv) == 4 and sys.argv[1] == 'changed':
        pathlib.Path(sys.argv[3]).write_text('\n'.join(sorted(changed(sys.argv[2]))) + '\n')
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('mode', choices=['report'])
    parser.add_argument('log', type=pathlib.Path)
    parser.add_argument('--limit', type=float, help='GiB a test file the change adds or edits may peak at')
    parser.add_argument('--base', default='origin/dev', help='the branch the change is from (origin/dev)')
    parser.add_argument('--summary', type=pathlib.Path, help='a file to append the report to')
    arguments = parser.parse_args()
    return report(arguments.log, arguments.limit, arguments.base, arguments.summary)


if __name__ == '__main__':
    sys.exit(main())
