"""Measures the coverage of the headers by the tests (decisions.md [coverage]), with Clang's
source-based coverage.

    python tools/coverage.py <build directory> [-j N] [--summary FILE] [--html DIRECTORY]
                             [--doxygen DIRECTORY] [--save FILE]
    python tools/coverage.py --merge FILE... [--summary FILE] [--doxygen DIRECTORY] [--output DIRECTORY]

The build directory is a build whose programs write a profile when they exit: clang-coverage
(CMakePresets.json), or clang-checked, which also runs them under the sanitizers. The script clears
the profiles of earlier runs, runs every test with ctest, merges the profiles with llvm-profdata,
and reads from llvm-cov the coverage of include/EmrysFilter/ by every program ctest ran: the tests,
the benchmarks' agreement tests, and the examples. It finds the LLVM tools beside the compiler that
built the programs, else on PATH.

What it reads is a set of tables keyed by source location, which --save writes as JSON in place of
the report; --merge reads such files, from the shards of one build (EMRYS_FILTER_TEST_SHARD), and
reports their union as one build's: a region counts as executed when a shard executed it, an
instantiation, known by its mangled name, counts once however many shards hold it, and a line is
llvm-cov's, executed when a shard's count for it is not zero.

The counts are per instantiation, merged by source location. A region is executed when it runs in
at least one instantiation, and a branch outcome likewise; a function is run when at least one of
its instantiations is; lines are llvm-cov's. A template nothing instantiates has no code and is in
no count, so the percentages are of what the tests instantiate. Regions and branches inside a
macro's expansion are left out, as llvm-cov's own report does not: they are almost all the failure
path of an EMRYS_FILTER_ASSERT, which correct code never takes; the assert-override tests check
that the assertions fire. So are regions inside the initializer of a constexpr variable, which the
compiler evaluates and never runs; a function only ever evaluated by the compiler is consteval,
which has no code to count. llvm-cov keeps one program's record of an inline function whose code differs between programs,
such as one that asserts in the assert-override tests, and warns how many it dropped.

With --doxygen, the XML directory of a Doxygen build of the headers (docs/CMakeLists.txt), it also
checks that the tests instantiate every public entity: each function with a body outside
Emrys::internal, public in its class, is instantiated when some instantiation the programs hold
begins inside its body. A class counts through its member functions, and a concept, alias, or
variable has no code to measure. A function whose body is a static_assert of internal::alwaysFalse
is a claimed compile error, the negative compile tests' to check, not the instantiations'.

Prints a Markdown table by layer, the files with the most regions not executed, and the number of
negative compile tests in the sources, which the compile-errors presets run, and appends them to
--summary too (CI passes $GITHUB_STEP_SUMMARY). Writes every region not executed, as
file:line:column, to coverage_unexecuted.txt in the build directory, every public function not
instantiated to coverage_uninstantiated.txt, and llvm-cov's annotated sources to --html. Exit status
1 when a test fails, after the report.
"""
import argparse
import bisect
import collections
import functools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree

REPOSITORY = pathlib.Path(__file__).resolve().parent.parent
HEADERS = REPOSITORY / 'include' / 'EmrysFilter'
LAYERS = ['Core', 'Spaces', 'Distributions', 'Models', 'Filters', 'Smoothers', 'Checks']
UMBRELLA = 'umbrella headers'
# The variables that are false for every argument, whose static_assert makes a claimed compile error.
ALWAYS_FALSE = ('internal::alwaysFalse<',)
# llvm-cov's RegionKind for code, as against gaps and skipped code, and for a macro's use.
CODE_REGION = 0
EXPANSION_REGION = 1


def llvm_tool(name, compiler):
    """Returns the LLVM tool beside the compiler, following its links, or the one on PATH."""
    directory = pathlib.Path(os.path.realpath(shutil.which(compiler) or compiler)).parent
    for candidate in (directory / name, directory / f'{name}.exe'):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found is None:
        sys.exit(f'{name} is neither beside {compiler} nor on PATH')
    return found


def cached_compiler(build):
    """Returns CMAKE_CXX_COMPILER from the build directory's cache."""
    cache = (build / 'CMakeCache.txt').read_text(encoding='utf-8')
    match = re.search(r'^CMAKE_CXX_COMPILER:\w+=(.+)$', cache, re.MULTILINE)
    if match is None:
        sys.exit(f'{build} has no CMAKE_CXX_COMPILER; configure it with the clang-coverage preset')
    return match.group(1).strip()


def test_listing(build):
    """Returns ctest's list of the tests in the build directory."""
    listing = subprocess.run(['ctest', '--test-dir', str(build), '--show-only=json-v1'],
                             check=True, capture_output=True, text=True)
    return json.loads(listing.stdout)['tests']


def negative_tests():
    """Returns the number of negative compile tests: the `#if defined(CASE)` blocks of the
    tests/*/compile_errors.cpp files, as tests/CMakeLists.txt finds them. A coverage build does not
    run them, since a case compiles only, and the clang build's result is the same."""
    return sum(len(re.findall(r'^#if defined\(\w+\)', source.read_text(encoding='utf-8'), re.MULTILINE))
               for source in (REPOSITORY / 'tests').rglob('compile_errors.cpp'))


def test_programs(build, tests):
    """Returns the programs in the build directory that ctest runs, each once."""
    programs = []
    for test in tests:
        command = test.get('command')
        if not command:
            continue
        program = pathlib.Path(command[0]).resolve()
        if program.is_relative_to(build) and program.is_file() and program not in programs:
            programs.append(program)
    return programs


@functools.cache
def relative(filename):
    """Returns a header's path from the repository, as include/EmrysFilter/..., or None for a file
    outside the headers."""
    try:
        return pathlib.Path(os.path.realpath(filename)).relative_to(REPOSITORY).as_posix()
    except ValueError:
        return None


def area(path):
    """Returns the layer of a header given by its path from the repository, or UMBRELLA, or None for
    a file outside the headers."""
    if path is None or not path.startswith('include/EmrysFilter/'):
        return None
    parts = path.split('/')[2:]
    return parts[0] if len(parts) > 1 else UMBRELLA


def code_regions(function):
    """Returns an instantiation's code regions, leaving out those inside a macro's expansion."""
    # A region whose file is the expansion of a macro use is the macro's, not the call site's.
    expansions = {r[6] for r in function['regions'] if r[7] == EXPANSION_REGION}
    return expansions, [r for r in function['regions']
                        if r[7] == CODE_REGION and r[5] not in expansions]


@functools.cache
def constant_initializers(path):
    """Returns the sorted (start, end) positions, as (line, column) from 1, of the initializers of
    the file's constexpr variables, which the compiler evaluates and never runs."""
    text = (REPOSITORY / path).read_text(encoding='utf-8')
    starts = [0] + [m.end() for m in re.finditer('\n', text)]

    def position(offset):
        line = bisect.bisect_right(starts, offset)
        return line, offset - starts[line - 1] + 1

    spans = []
    for match in re.finditer(r'^[ \t]*(?:static |inline )*constexpr\b', text, re.MULTILINE):
        # A variable's name is followed by = or { before any parenthesis; a function's by one.
        declaration = re.compile(r'[^=({;]*(?:\{|=(?!=))').match(text, match.end())
        if declaration is None or re.search(r'[<>!]$', declaration.group()[:-1].rstrip()):
            continue
        # A brace initializer starts at its brace.
        depth, end = 0, declaration.end() - (declaration.group()[-1] == '{')
        while end < len(text) and not (text[end] == ';' and depth == 0):
            depth += text[end] in '([{'
            depth -= text[end] in ')]}'
            end += 1
        spans.append((position(declaration.end()), position(end)))
    return spans


def in_constant_initializer(path, line, column):
    spans = constant_initializers(path)
    index = bisect.bisect_right(spans, ((line, column), (line, column))) - 1
    return index >= 0 and spans[index][0] <= (line, column) <= spans[index][1]


def tables(export, lcov):
    """Reads llvm-cov's export and its lcov export into tables keyed by source location, each file
    by its path from the repository: regions and branch outcomes, executed or not; functions, run or
    not; instantiations by mangled name, with their area and whether they ran; the lines with a
    count, executed or not; and the first line of each instantiation, by file. A region or branch is
    keyed by where it starts: a program whose macros differ, as the assertion override's does, can
    end the same region elsewhere."""
    regions, outcomes, functions, instantiations, lines = {}, {}, {}, {}, {}
    starts = collections.defaultdict(set)
    for function in export['functions']:
        filenames = [relative(f) for f in function['filenames']]
        expansions, code = code_regions(function)
        if not code:
            continue
        # A function's first code region is in its own file: its body, or a constructor's first member initializer.
        first = code[0]
        home = filenames[first[5]]
        if area(home) is None:
            continue
        starts[home].add(first[0])
        # A function is keyed by its body, the region of its file that ends last: the copy of a constructor that no
        # program calls has no regions for its member initializers, so its first region is the body.
        body = min((r for r in code if r[5] == first[5]), key=lambda r: (-r[2], -r[3], r[0], r[1]))
        if declared_consteval(home, body[0]):
            continue
        key = f'{home}:{body[0]}:{body[1]}'
        functions[key] = functions.get(key, False) or function['count'] > 0
        name = function['name']
        instantiations[name] = [area(home), (name in instantiations and instantiations[name][1])
                                or function['count'] > 0]
        for line, column, _, _, count, file_id in (r[:6] for r in code):
            path = filenames[file_id]
            if area(path) is not None and not in_constant_initializer(path, line, column):
                key = f'{path}:{line}:{column}'
                regions[key] = regions.get(key, False) or count > 0
        for branch in function.get('branches', []):
            line, column, _, _, true_count, false_count, file_id = branch[:7]
            path = filenames[file_id]
            if (file_id not in expansions and area(path) is not None
                    and not in_constant_initializer(path, line, column)):
                for outcome, count in (('true', true_count), ('false', false_count)):
                    key = f'{path}:{line}:{column}:{outcome}'
                    outcomes[key] = outcomes.get(key, False) or count > 0
    path = None
    for record in lcov.splitlines():
        if record.startswith('SF:'):
            path = relative(record[3:])
        elif record.startswith('DA:') and area(path) is not None:
            line, count = record[3:].split(',')[:2]
            key = f'{path}:{line}'
            lines[key] = lines.get(key, False) or int(count) > 0
    return {'regions': regions, 'branches': outcomes, 'functions': functions,
            'instantiations': instantiations, 'lines': lines,
            'starts': {path: sorted(found) for path, found in starts.items()}}


def merge(saved):
    """Returns the union of tables(): an entry is executed when it is in any."""
    merged = {'regions': {}, 'branches': {}, 'functions': {}, 'instantiations': {}, 'lines': {},
              'starts': {}}
    for one in saved:
        for name in ('regions', 'branches', 'functions', 'lines'):
            table = merged[name]
            for key, executed in one[name].items():
                table[key] = table.get(key, False) or executed
        for name, (home, run) in one['instantiations'].items():
            merged['instantiations'][name] = [home, merged['instantiations'].get(name, [home, False])[1] or run]
        for path, lines in one['starts'].items():
            merged['starts'][path] = sorted(set(merged['starts'].get(path, [])) | set(lines))
    return merged


def tally(found):
    """Returns the counts by area of tables() and the regions not executed, by file."""
    counts = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for name in ('regions', 'branches', 'functions', 'lines'):
        for key, executed in found[name].items():
            entry = counts[area(key.split(':')[0])][name]
            entry[0] += executed
            entry[1] += 1
    for home, run in found['instantiations'].values():
        entry = counts[home]['instantiations']
        entry[0] += run
        entry[1] += 1
    unexecuted = collections.defaultdict(list)
    for key, executed in found['regions'].items():
        if not executed:
            path, line, column = key.split(':')
            unexecuted[path].append((int(line), int(column)))
    return counts, unexecuted


def public_functions(xml):
    """Yields the file, first and last line of the body, and the name of each public function in
    the Doxygen XML with a body: outside Emrys::internal, public in its class, and neither defaulted
    nor deleted. Leaves out the claimed compile errors, and consteval functions, which the
    compiler evaluates and never emits."""
    seen = set()
    for path in sorted(xml.glob('*.xml')):
        for member in ElementTree.parse(path).getroot().iter('memberdef'):
            if member.get('kind') != 'function' or member.get('id') in seen:
                continue
            seen.add(member.get('id'))
            name = member.findtext('qualifiedname')
            location = member.find('location')
            if (member.get('prot') != 'public' or 'internal::' in name or location is None
                    or location.get('bodystart', '-1') == '-1'
                    or 'consteval' in member.findtext('definition', '').split()):
                continue
            file = HEADERS.parent / location.get('bodyfile')
            first, last = int(location.get('bodystart')), int(location.get('bodyend'))
            body = source_lines(file)[first - 1:last]
            if any(marker in line for line in body for marker in ALWAYS_FALSE):
                continue
            # Doxygen 1.18 leaves consteval out of the definition of a free function.
            if member.get('consteval') == 'yes' or declared_consteval(file.relative_to(REPOSITORY).as_posix(), first):
                continue
            yield file, first, last, name + member.findtext('argsstring')


def declared_consteval(home, line):
    """Returns whether the function whose body starts at the line `line` of the header `home` is declared
    consteval: Clang maps the body of a consteval member function of a class that is not a
    template, though nothing calls it when the program runs. The declaration is read back from the
    body to the end of the declaration or comment before it."""
    lines = source_lines(REPOSITORY / home)
    for number in range(line, max(line - 8, 0), -1):
        text = lines[number - 1].strip()
        if number < line and (text.endswith((';', '}', '*/')) or text.startswith(('//', '*'))):
            return False
        if 'consteval' in text.replace('(', ' ').split():
            return True
    return False


@functools.cache
def source_lines(file):
    return file.read_text(encoding='utf-8').splitlines()


def uninstantiated(found, xml):
    """Returns the number of public functions by area and those not instantiated, by file."""
    counts = collections.defaultdict(lambda: [0, 0])
    missing = collections.defaultdict(list)
    for file, first, last, name in public_functions(xml):
        path = relative(file)
        lines = found['starts'].get(path, [])
        index = bisect.bisect_left(lines, first)
        instantiated = index < len(lines) and lines[index] <= last
        entry = counts[area(path)]
        entry[0] += instantiated
        entry[1] += 1
        if not instantiated:
            missing[path].append((first, name))
    return counts, missing


def percent(entry):
    covered, count = entry
    return f'{covered / count:.1%} of {count}' if count else '-'


def report(counts, unexecuted, entities):
    """Returns the Markdown report, with a column of public functions instantiated if entities."""
    columns = ['regions', 'branches', 'lines', 'functions', 'instantiations']
    header = '| Area | Regions | Branch outcomes | Lines | Functions | Instantiations run |'
    if entities:
        columns.append('entities')
        header += ' Public functions instantiated |'
    rows = [header, '|---' * (len(columns) + 1) + '|']
    total = collections.defaultdict(lambda: [0, 0])
    for name in LAYERS + [UMBRELLA]:
        if name not in counts:
            continue
        for column in columns:
            total[column][0] += counts[name][column][0]
            total[column][1] += counts[name][column][1]
        rows.append(f'| {name} | ' + ' | '.join(percent(counts[name][c]) for c in columns) + ' |')
    rows.append('| **All** | ' + ' | '.join(f'**{percent(total[c])}**' for c in columns) + ' |')
    rows += ['', '| File | Regions not executed |', '|---|---|']
    worst = sorted(unexecuted.items(), key=lambda item: -len(item[1]))[:15]
    for path, places in worst:
        rows.append(f'| {path} | {len(places)} |')
    return '\n'.join(['## Coverage of include/EmrysFilter/', ''] + rows) + '\n'


def measure(build, jobs, html):
    """Runs the build's tests and returns whether they passed and their tables(), writing llvm-cov's
    annotated sources to html if given."""
    compiler = cached_compiler(build)
    profdata = llvm_tool('llvm-profdata', compiler)
    cov = llvm_tool('llvm-cov', compiler)

    profiles = build / 'profiles'
    shutil.rmtree(profiles, ignore_errors=True)
    profiles.mkdir()
    # %m merges the profiles of every run of one program into one file as they exit.
    environment = dict(os.environ, LLVM_PROFILE_FILE=str(profiles / '%m.profraw'))
    command = ['ctest', '--test-dir', str(build), '--output-on-failure']
    if jobs:
        command += ['-j', str(jobs)]
    passed = subprocess.run(command, env=environment).returncode == 0

    raw = sorted(profiles.glob('*.profraw'))
    if not raw:
        sys.exit('the tests wrote no profiles; build with the clang-coverage or clang-checked preset')
    merged = build / 'coverage.profdata'
    subprocess.run([profdata, 'merge', '-sparse', '-o', str(merged)] + [str(p) for p in raw],
                   check=True)

    tests = test_listing(build)
    programs = test_programs(build, tests)
    objects = [str(programs[0])] + [a for p in programs[1:] for a in ('-object', str(p))]
    common = [f'-instr-profile={merged}'] + objects + [str(HEADERS)]
    exported = subprocess.run([cov, 'export', '-skip-expansions'] + common,
                              check=True, stdout=subprocess.PIPE, text=True)
    lcov = subprocess.run([cov, 'export', '-format=lcov', '-skip-functions'] + common,
                          check=True, stdout=subprocess.PIPE, text=True)
    found = tables(json.loads(exported.stdout)['data'][0], lcov.stdout)
    if html:
        subprocess.run([cov, 'show', '-format=html', f'-output-dir={html}',
                        '-show-line-counts-or-regions', '-show-branches=count',
                        '-show-instantiations=false', '-project-title=EmrysFilter'] + common,
                       check=True)
    return passed, found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('build', type=pathlib.Path, nargs='?')
    parser.add_argument('-j', '--jobs', type=int, help='tests ctest runs at once')
    parser.add_argument('--summary', type=pathlib.Path, help='a file to append the report to')
    parser.add_argument('--html', type=pathlib.Path, help='a directory for the annotated sources')
    parser.add_argument('--doxygen', type=pathlib.Path,
                        help='the XML directory of a Doxygen build, to check the public entities')
    parser.add_argument('--save', type=pathlib.Path, help='write the tables to this file, not the report')
    parser.add_argument('--merge', type=pathlib.Path, nargs='+', help='report the union of saved tables')
    parser.add_argument('--output', type=pathlib.Path,
                        help='where --merge writes coverage_unexecuted.txt and coverage_uninstantiated.txt')
    arguments = parser.parse_args()
    if (arguments.build is None) == (arguments.merge is None):
        parser.error('give a build directory or --merge')
    if arguments.doxygen and not (arguments.doxygen / 'index.xml').is_file():
        sys.exit(f'{arguments.doxygen} holds no Doxygen XML; build the docs target first')

    if arguments.merge:
        passed = True
        found = merge(json.loads(file.read_text(encoding='utf-8')) for file in arguments.merge)
        output = arguments.output or pathlib.Path.cwd()
    else:
        build = arguments.build.resolve()
        passed, found = measure(build, arguments.jobs, arguments.html)
        output = build
        if arguments.save:
            arguments.save.write_text(json.dumps(found), encoding='utf-8')
            sys.exit(0 if passed else 1)

    counts, unexecuted = tally(found)
    if arguments.doxygen:
        entities, missing = uninstantiated(found, arguments.doxygen)
        for name, entry in entities.items():
            counts[name]['entities'] = entry
        with (output / 'coverage_uninstantiated.txt').open('w', encoding='utf-8') as listing:
            for path in sorted(missing):
                for line, name in sorted(missing[path]):
                    listing.write(f'{path}:{line}: {name}\n')

    text = report(counts, unexecuted, arguments.doxygen is not None)
    text += (f'\nNegative compile tests: {negative_tests()}, each a misuse that must fail to '
             'compile with its claimed diagnostic (tools/check_compile_errors.py).\n')
    print(text)
    if arguments.summary:
        with arguments.summary.open('a', encoding='utf-8') as summary:
            summary.write(text)
    with (output / 'coverage_unexecuted.txt').open('w', encoding='utf-8') as listing:
        for path in sorted(unexecuted):
            for line, column in sorted(unexecuted[path]):
                listing.write(f'{path}:{line}:{column}\n')
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
