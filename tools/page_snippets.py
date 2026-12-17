"""Copies each C++ code block of the user's pages from the compiled file that holds it.

The code a page shows is not typed into the page. It is a region of a file in tests/pages/, which
builds and runs with the tests under every compiler, so that what a page shows compiles against
this version of the library (docs/design/style.md, Documentation). A region is the lines between
two comments that name it:

    // snippet: gps-update
    auto const updated = filter.update(Emrys::observe(gps, z));
    // end snippet: gps-update

A line that ends in `// hide` is left out of the page, for what the file needs and the reader
does not, such as a use of a variable that would otherwise be unused. In the page, the line before
the block's fence names the file and the regions, which are joined by an empty line:

    <!-- snippet: tests/pages/filters.cpp gps-update -->
    ```cpp
    auto const updated = filter.update(Emrys::observe(gps, z));
    ```

With no arguments this rewrites the blocks of the user's pages, which
cmake/EmrysFilterUserPages.cmake lists, and of the README, from their regions. With --check it changes nothing, and
exits with status 1 and one line per violation when:

- a block differs from its regions, or names a file or a region that does not exist;
- a C++ block of a page has no such line before it;
- a line of a block is longer than the 80 columns of a page's code;
- a region is opened twice or never closed, or no page shows a region of a file in tests/pages/.

    python tools/page_snippets.py [--check]
"""

import re
import sys

import doxygen_markdown_filter as markdown

SOURCES = markdown.ROOT / 'tests' / 'pages'
WIDTH = 80
NAMED = re.compile(r'<!--\s*snippet:\s*(\S+)((?:\s+[\w-]+)+)\s*-->\s*$')
OPENS = re.compile(r'\s*// snippet: ([\w-]+)\s*$')
CLOSES = re.compile(r'\s*// end snippet: ([\w-]+)\s*$')
HIDDEN = re.compile(r'// hide\s*$')
CPP_FENCE = re.compile(r'```(?:cpp|c\+\+)\s*$')


def regions(path, violations):
    """name -> lines, for each region of a source file."""
    found = {}
    name = None
    for number, line in enumerate(path.read_bytes().decode('utf-8').replace('\r\n', '\n').split('\n'), 1):
        place = f'{path.relative_to(markdown.ROOT).as_posix()}:{number}'
        opens, closes = OPENS.match(line), CLOSES.match(line)
        if opens:
            if name is not None:
                violations.append(f'{place}: the region {opens.group(1)} opens inside {name}')
            elif opens.group(1) in found:
                violations.append(f'{place}: the region {opens.group(1)} opens twice')
            name = opens.group(1)
            found.setdefault(name, [])
        elif closes:
            if closes.group(1) != name:
                violations.append(f'{place}: the region {closes.group(1)} closes but is not open')
            name = None
        elif name is not None and not HIDDEN.search(line):
            found[name].append(line)
    if name is not None:
        violations.append(f'{path.relative_to(markdown.ROOT).as_posix()}: the region {name} is never closed')
    return found


def shown(lines):
    """A region's lines as a page shows them: without their common indentation or outer empty lines."""
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    indent = min((len(line) - len(line.lstrip(' ')) for line in lines if line.strip()), default=0)
    return [line[indent:] if line.strip() else '' for line in lines]


def main():
    check = '--check' in sys.argv[1:]
    if [argument for argument in sys.argv[1:] if argument != '--check']:
        sys.exit(__doc__)
    violations = []
    sources = {}
    used = set()

    def region(file, name, place):
        path = (markdown.ROOT / file).resolve()
        if path not in sources:
            sources[path] = regions(path, violations) if path.is_file() else None
        if sources[path] is None:
            violations.append(f'{place}: {file} does not exist')
        elif name not in sources[path]:
            violations.append(f'{place}: {file} has no region {name}')
        else:
            used.add((path, name))
            return shown(sources[path][name])
        return None

    blocks = 0
    rewritten = []
    # The README is not a user's page, since those are installed with the package, but its code is
    # copied from tests/pages/ all the same.
    for page in dict.fromkeys(markdown.page_list() + [markdown.ROOT / 'README.md']):
        if not page.is_file():
            continue
        original = page.read_bytes().decode('utf-8')
        newline = '\r\n' if '\r\n' in original else '\n'
        lines = original.replace('\r\n', '\n').split('\n')
        result = []
        index = 0
        while index < len(lines):
            line = lines[index]
            result.append(line)
            index += 1
            if not CPP_FENCE.match(line):
                if line.startswith('```'):
                    # Another language's block, or one with none: copied as it is.
                    while index < len(lines) and not lines[index].startswith('```'):
                        result.append(lines[index])
                        index += 1
                    if index < len(lines):
                        result.append(lines[index])
                        index += 1
                continue
            place = f'{page.relative_to(markdown.ROOT).as_posix()}:{index}'
            end = index
            while end < len(lines) and not lines[end].startswith('```'):
                end += 1
            body = lines[index:end]
            blocks += 1
            named = NAMED.match(lines[index - 2]) if index >= 2 else None
            if not named:
                violations.append(f'{place}: a C++ block with no <!-- snippet: file region --> line before it')
            else:
                parts = [region(named.group(1), name, place) for name in named.group(2).split()]
                if None not in parts:
                    copied = []
                    for part in parts:
                        copied += ([''] if copied else []) + part
                    for offset, text in enumerate(copied):
                        if len(text) > WIDTH:
                            violations.append(f'{place}: line {offset + 1} of the block is {len(text)} columns, '
                                              f'over {WIDTH}')
                    if copied != body:
                        if check:
                            violations.append(f'{place}: the block differs from {named.group(1)}'
                                              f'{named.group(2)}; run python tools/page_snippets.py')
                        body = copied
            result += body + lines[end:end + 1]
            index = end + 1
        text = '\n'.join(result).replace('\n', newline)
        if text != original and not check:
            page.write_bytes(text.encode('utf-8'))
            rewritten.append(page)

    for path in sorted(SOURCES.glob('*')) if SOURCES.is_dir() else []:
        if path.suffix not in ('.cpp', '.h'):
            continue
        if path not in sources:
            sources[path] = regions(path, violations)
        for name in sources[path] or {}:
            if (path, name) not in used:
                violations.append(f'{path.relative_to(markdown.ROOT).as_posix()}: no page shows the region {name}')

    for page in rewritten:
        print(f'{page.relative_to(markdown.ROOT).as_posix()}: rewritten')
    for violation in violations:
        print(violation)
    print(f'{blocks} C++ blocks, {len(used)} regions, {len(violations)} violations')
    return 1 if violations else 0


if __name__ == '__main__':
    sys.exit(main())
