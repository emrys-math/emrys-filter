"""Lists the checks a change needs at a stage of its way to a release (decisions.md [check-stages]).

The stages are `land`, before work goes onto `next`, and `pr`, before `next` goes to `dev` in a pull
request, where CI runs the jobs that `--ci-inputs` names; the CI jobs not run then run at `ci`,
when the user dispatches them. A check is required
at its own stage and every later one when the change touches anything it tests, and at an earlier
stage when the change touches something only it tests: a deduction guide brings MSVC to `land`, and
a claimed compile error GCC's and MSVC's negative compile tests, and a `throw` the build without
exceptions, to `pr`. The change is the diff from the merge base
with the stage's branch to the working tree, untracked files included. Prints each required check,
its reason, and its command, then the checks a later stage adds.

Before `land`, while working, `work` names the test files to build and run each as a program of its own
(test.<directory>.<file>, outside `all`): those changed, and those named after a changed header in its area
(KalmanFilter.h: tests/Filters/kalman_filter*.cpp), or, when none is, those of its area that include it.

    python tools/required_checks.py work        # against next
    python tools/required_checks.py land        # against next
    python tools/required_checks.py pr          # against origin/dev
    python tools/required_checks.py pr --base <branch>
    python tools/required_checks.py pr --base origin/dev --ci-inputs   # what a pull request runs in CI
"""
import argparse
import dataclasses
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STAGES = ['land', 'pr', 'ci']
BASES = {'land': 'next', 'pr': 'origin/dev'}

COMPILED = r'^(include|tests|examples|benchmarks|skills|cmake)/|(^|/)CMakeLists\.txt$|^CMakePresets\.json$'
HEADERS = r'^include/'
SOURCES = r'\.(h|cpp)$|(^|/)\.clang-format$'


@dataclasses.dataclass
class Trigger:
    """Brings a check to `stage` when a changed path matches `path`, or a changed line of a path
    matching `within` matches `line`."""
    stage: str
    reason: str
    path: str | None = None
    line: str | None = None
    within: str = HEADERS


@dataclasses.dataclass
class Check:
    name: str
    stage: str
    command: str
    tests: str  # the paths whose change the check tests at all
    triggers: list[Trigger] = dataclasses.field(default_factory=list)


# A guide's `-> Name<` follows its parameters' `)` or starts a line, and no body follows it, which
# tells it from a lambda or function with a trailing return type.
GUIDES = Trigger('land', 'a deduction guide changed, which MSVC deduces differently',
                 line=r'(\)|^)\s*->\s*[A-Z]\w*\s*<[^{]*$')
THREADS = Trigger('land', 'execution policies changed, which only MSVC runs on threads here',
                  path=r'^include/EmrysFilter/Core/Execution\.h$|^tests/(parallel|Core/execution)\.cpp$',
                  line=r'std::execution|\bpar(_unseq)?\b')
# The cases and the scripts that run them.
CASES = r'^tests/(\w+/)?compile_errors(_verify|_command)?\.(cpp|cmake|py)$'
CLAIMS = Trigger('pr', 'a claimed compile error changed, which GCC or MSVC may refuse differently', path=CASES,
                 line=r'static_assert|=\s*delete\b')
# What the negative compile tests check: a compiler's result, so the headers, the cases, and the
# build, and no sanitizer or coverage flag.
COMPILE_ERRORS = HEADERS + '|' + CASES + r'|^tests/CMakeLists\.txt$|^CMakeLists\.txt$|^CMakePresets\.json$|^cmake/'

CHECKS = [
    Check('clang-format', 'land', "git ls-files '*.h' '*.cpp' | xargs clang-format --dry-run --Werror",
          SOURCES),
    Check('layers', 'land', 'python tools/check_layers.py', HEADERS + r'|^tools/check_layers\.py$'),
    Check('decisions', 'land', 'python tools/check_decisions.py', r'.'),
    Check('bibliography', 'land', 'python tools/check_bibliography.py',
          r'^docs/reference/bibliography\.md$|^tools/check_bibliography\.py$'),
    Check('user pages', 'land', 'python tools/check_user_pages.py',
          r'^docs/|^examples/|^cmake/EmrysFilterUserPages\.cmake$'
          r'|^include/|^tools/(check_user_pages|doxygen_markdown_filter|doxygen_header_filter)\.py$'),
    Check('page code', 'land', 'python tools/page_snippets.py --check',
          r'^docs/|^tests/pages/|^cmake/EmrysFilterUserPages\.cmake$'
          r'|^tools/(page_snippets|doxygen_markdown_filter)\.py$'),
    Check('lookup', 'land', 'python tools/lookup_tables.py --check',
          r'^docs/lookup\.md$|^(tests|examples|benchmarks)/|^tools/lookup_tables\.py$'),
    Check('compile-error claims', 'land', 'python tools/check_compile_errors.py',
          HEADERS + r'|^tests/(\w+/)?compile_errors\.|^tools/check_compile_errors\.py$'),
    Check('clang', 'land', 'cmake --workflow --preset clang', COMPILED),
    Check('msvc', 'pr', 'cmake --workflow --preset msvc (from an x64 developer environment)', COMPILED,
          [GUIDES, THREADS]),
    Check('gcc', 'pr', 'cmake --workflow --preset gcc (in WSL; the tests at -O2 with assertions; a CI job per shard)',
          COMPILED),
    Check('clang compile errors', 'land', 'cmake --workflow --preset clang-compile-errors', COMPILE_ERRORS),
    Check('gcc compile errors', 'ci', 'cmake --workflow --preset gcc-compile-errors (in WSL)', COMPILE_ERRORS,
          [CLAIMS]),
    Check('msvc compile errors', 'ci',
          'cmake --workflow --preset msvc-compile-errors (from an x64 developer environment)', COMPILE_ERRORS,
          [CLAIMS]),
    Check('doxygen', 'pr', 'cmake --build build/docs --target docs (configured with EMRYS_FILTER_BUILD_DOCS)',
          HEADERS + r'|^docs/|^README\.md$|^tools/(doxygen_(markdown|header)_filter|link_page_names|publish_markdown)\.py$'
          r'|^cmake/EmrysFilterUserPages\.cmake$'),
    Check('policies', 'pr', 'python tools/check_policies.py build/docs/docs/xml (after the docs target)',
          HEADERS + r'|^tests/policies\.cpp$|^tools/check_policies\.py$'),
    Check('lookup groups', 'pr', 'python tools/lookup_tables.py --check build/docs/docs/xml (after the docs target)',
          HEADERS + r'|^docs/lookup\.md$|^tools/lookup_tables\.py$'),
    # A Release build defines NDEBUG, so a name only an assertion reads is unused there: the runners
    # and the compile-cost units, which include each public header alone, build with warnings as errors.
    Check('release', 'pr', 'cmake --workflow --preset clang-release, and gcc-release (in WSL)',
          HEADERS + r'|^benchmarks/|(^|/)CMakeLists\.txt$|^CMakePresets\.json$|^cmake/'),
    # The sanitizers and coverage in one build, which CI splits in shards and whose coverage it merges.
    Check('clang-checked', 'pr',
          'cmake --workflow --preset clang-checked && '
          'python tools/coverage.py build/clang-checked --doxygen build/docs/docs/xml (in WSL)',
          COMPILED + r'|^tools/coverage\.py$'),
    Check('clang-tidy', 'ci',
          'gh workflow run CI --ref next -f clang_tidy=true, or python tools/clang_tidy.py build/clang',
          HEADERS + r'|^(tests|examples|benchmarks)/|^\.clang-tidy$|^tools/clang_tidy\.py$',
          [Trigger('pr', 'the clang-tidy checks or their runner changed',
                   path=r'^\.clang-tidy$|^tools/clang_tidy\.py$')]),
    Check('gcc-no-exceptions', 'ci', 'gh workflow run CI --ref next -f gcc_no_exceptions=true', COMPILED,
          [Trigger('pr', 'exceptions or RTTI changed',
                   line=r'\b(throw|try|catch|typeid|dynamic_cast|__cpp_exceptions|__cpp_rtti)\b|<stdexcept>')]),
    Check('gcc-optimized', 'ci', 'gh workflow run CI --ref next -f gcc_optimized=true', COMPILED),
    Check('clang-libcxx', 'ci', 'gh workflow run CI --ref next -f clang_libcxx=true -f macos=true', COMPILED,
          [Trigger('pr', 'code depends on the standard library in use',
                   line=r'__cpp_lib_\w+|_LIBCPP|__GLIBCXX__|<execution>|std::execution')]),
    Check('cortex-m', 'ci', 'gh workflow run CI --ref next -f cortex_m=true', COMPILED,
          [Trigger('pr', 'code a microcontroller build cannot have changed',
                   path=r'^benchmarks/cortex_m/',
                   line=r'\bdouble\b|<iostream>|<cstdio>|std::(cout|cerr|printf|thread|mutex|function)\b'
                        r'|\bmalloc\b|\bthread_local\b')]),
    Check('vcpkg', 'ci', 'gh workflow run CI --ref next -f vcpkg=true',
          r'^packaging/vcpkg/|^tools/vcpkg_test_port\.py$|^cmake/EmrysFilterConfig|^examples/consumer/'
          r'|^CMakeLists\.txt$',
          [Trigger('pr', 'the vcpkg port or the package it installs changed',
                   path=r'^packaging/vcpkg/|^tools/vcpkg_test_port\.py$|^cmake/EmrysFilterConfig')]),
    Check('conan', 'ci', 'gh workflow run CI --ref next -f conan=true',
          r'^packaging/conan/|^tools/conan_test_recipe\.py$|^cmake/EmrysFilter|^CMakeLists\.txt$',
          [Trigger('pr', 'the Conan recipe or the package it installs changed',
                   path=r'^packaging/conan/|^tools/conan_test_recipe\.py$|^cmake/EmrysFilter')]),
    Check('gcc-arm64', 'ci', 'gh workflow run CI --ref next -f gcc_arm64=true', COMPILED,
          [Trigger('pr', 'alignment or vectorization changed',
                   line=r'\balignas\b|EIGEN_(MAX_)?(STATIC_)?ALIGN|__aarch64__|__ARM_NEON|reinterpret_cast')]),
]

# The inputs of the CI workflow (.github/workflows/ci.yml) that run each check. A pull request to
# `dev` ticks those of the checks required at `pr`.
CI_INPUTS = {
    'clang-format': ['format'],
    'layers': ['layers'],
    'decisions': ['layers'],
    'bibliography': ['layers'],
    'user pages': ['layers'],
    'page code': ['layers'],
    'lookup': ['layers'],
    'compile-error claims': ['layers'],
    'clang': ['clang'],
    'clang compile errors': ['clang'],
    'msvc': ['msvc'],
    'msvc compile errors': ['compile_errors'],
    'gcc': ['gcc'],
    'gcc compile errors': ['compile_errors'],
    'doxygen': ['docs'],
    'policies': ['docs'],
    'lookup groups': ['docs'],
    'release': ['release'],
    'clang-checked': ['clang'],
    'clang-tidy': ['clang_tidy'],
    'gcc-no-exceptions': ['gcc_no_exceptions'],
    'gcc-optimized': ['gcc_optimized'],
    'clang-libcxx': ['clang_libcxx', 'macos'],
    'cortex-m': ['cortex_m'],
    'vcpkg': ['vcpkg'],
    'conan': ['conan'],
    'gcc-arm64': ['gcc_arm64'],
}


def git(*arguments):
    return subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True, encoding='utf-8',
                          errors='replace', check=True).stdout


def change(base):
    """Returns the changed paths and, for each, its added and removed lines."""
    merge_base = git('merge-base', 'HEAD', base).strip()
    paths = {}
    for entry in git('diff', '--name-only', merge_base).splitlines():
        paths[entry] = []
    current = None
    for line in git('diff', '-U0', merge_base).splitlines():
        if line.startswith('+++ ') or line.startswith('--- '):
            if line.startswith('+++ b/') or (line.startswith('--- a/') and current is None):
                current = line[6:]
            continue
        if line.startswith('diff --git'):
            current = None
        elif current is not None and line[:1] in '+-':
            paths.setdefault(current, []).append(line[1:])
    for entry in git('ls-files', '--others', '--exclude-standard').splitlines():
        text = (ROOT / entry).read_text(encoding='utf-8', errors='replace')
        paths[entry] = text.splitlines()
    return paths


def reason(check, stage, paths):
    """Returns why `check` is required at `stage` for the change `paths`, or None."""
    if not any(re.search(check.tests, path) for path in paths):
        return None
    if STAGES.index(check.stage) <= STAGES.index(stage):
        return f'a {check.stage} check, and the change touches what it checks'
    for trigger in check.triggers:
        if STAGES.index(trigger.stage) > STAGES.index(stage):
            continue
        for path, lines in paths.items():
            if trigger.path and re.search(trigger.path, path):
                return f'{trigger.reason} ({path})'
            if trigger.line and re.search(trigger.within, path):
                for line in lines:
                    if re.search(trigger.line, line):
                        return f'{trigger.reason} ({path}: {line.strip()[:60]})'
    return None


def snake(name):
    """KalmanFilter -> kalman_filter."""
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


def unit_test_files():
    """Returns the test files that are programs of their own (tests/CMakeLists.txt, emrys_filter_unit_tests()),
    by path under tests/."""
    text = (ROOT / 'tests' / 'CMakeLists.txt').read_text(encoding='utf-8')
    files = []
    for block in re.findall(r'^\s*emrys_filter_unit_tests\(\w+\n(.*?)\n\s*\)', text, re.MULTILINE | re.DOTALL):
        files += [line.strip() for line in block.splitlines() if line.strip().endswith('.cpp')]
    return files


def work_programs(paths):
    """Returns the per-file test programs to build while working on the change `paths`, each with why: the
    changed test files, those that include a changed test header, and for each changed header the test files
    named after it in its area (KalmanFilter.h: tests/Filters/kalman_filter*.cpp), or, when none is, those of
    its area that include it by name."""
    files = unit_test_files()
    text = {f: (ROOT / 'tests' / f).read_text(encoding='utf-8', errors='replace') for f in files}
    chosen = {}
    for path in paths:
        if path.startswith('tests/') and path[len('tests/'):] in text:
            chosen.setdefault(path[len('tests/'):], 'changed')
        elif path.startswith('tests/') and path.endswith('.h'):
            local = path[len('tests/'):]
            name = pathlib.PurePosixPath(local).name
            for f in files:
                if re.search(rf'#include\s+"([\w/]*/)?{re.escape(name)}"', text[f]):
                    chosen.setdefault(f, f'includes {local}')
        match = re.match(r'^include/EmrysFilter/(\w+)/(\w+)\.h$', path)
        if not match:
            continue
        area, stem = match.groups()
        named = [f for f in files if f.startswith(f'{area}/') and
                 pathlib.PurePosixPath(f).stem.startswith(snake(stem))]
        including = [f for f in files if f.startswith(f'{area}/') and
                     re.search(rf'#include\s+<EmrysFilter/{area}/{stem}\.h>', text[f])]
        for f in named or including:
            chosen.setdefault(f, f'{"named after" if named else "includes"} {area}/{stem}.h')
    return {'test.' + f[:-len('.cpp')].replace('/', '.'): why for f, why in sorted(chosen.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=['work', *STAGES[:2]])
    parser.add_argument('--base', help='the branch to compare with (default: next for land, origin/dev for pr)')
    parser.add_argument('--ci-inputs', action='store_true',
                        help='print the CI inputs that run the required checks, as one line of JSON')
    arguments = parser.parse_args()
    paths = change(arguments.base or BASES['land' if arguments.stage == 'work' else arguments.stage])
    if arguments.stage == 'work':
        programs = work_programs(paths)
        if not programs:
            print('No test file is named after, or includes, a changed header; build the clang preset.')
            return 0
        print(f'{len(paths)} paths changed; while working, build and run with the clang preset:')
        for program, why in programs.items():
            print(f'  {program}: {why}')
        print(f'      cmake --build --preset clang --target {" ".join(programs)}')
        print('      then run each build/clang/tests/test.<file>, and at land the clang workflow')
        return 0
    if arguments.ci_inputs:
        ticked = {name for check in CHECKS if paths and reason(check, arguments.stage, paths)
                  for name in CI_INPUTS[check.name]}
        print(json.dumps({name: name in ticked for names in CI_INPUTS.values() for name in names}))
        return 0
    if not paths:
        print('No change.')
        return 0
    later = STAGES[STAGES.index(arguments.stage) + 1]
    required = [(check, reason(check, arguments.stage, paths)) for check in CHECKS]
    required = [(check, why) for check, why in required if why]
    print(f'{len(paths)} paths changed; required at {arguments.stage}:')
    for check, why in required:
        print(f'  {check.name}: {why}\n      {check.command}')
    if not required:
        print('  nothing')
    names = {check.name for check, _ in required}
    added = [check.name for check in CHECKS if check.name not in names and reason(check, later, paths)]
    if added:
        print(f'Added at {later}: {", ".join(added)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
