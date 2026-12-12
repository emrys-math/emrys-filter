"""Keeps docs/lookup.md, which call takes what, in step with the code in both directions.

The page's first table is written by hand: a row per call, with the named arguments, the marks, and
the policies it takes, and the named arguments it refuses, each cell a list of names in backticks.
This tool writes the page's other tables from it, one per kind, each a row per piece with the calls
it may be given to, between the lines

    <!-- lookup: named arguments -->
    <!-- end lookup -->

and likewise `marks` and `policies`. It then checks the first table against the code:

- each pair the table accepts is compiled somewhere: a call in the tests, the examples, or the
  benchmarks that is given the piece directly among its arguments, as `processModel(f, reads(...))`
  is for `processModel()` and `reads()`. A policy is named by its namespace, `methods::`, and any
  member of it serves;
- each pair the table refuses has a negative compile test: a case of a tests/*/compile_errors.cpp
  file in which the call is given the piece (tools/check_compile_errors.py says what a case is);
- given the directory of the Doxygen XML, each function of the reference's groups NamedArguments
  and Marks is in the table's column of its kind, each name in those columns is in the group, and
  each namespace in the policies column is one the reference has. A piece a call takes that the
  table leaves out, as it once left out sample(), fails here.

With no arguments it rewrites the generated tables; with --check it changes nothing. Either way it
prints one line per violation and exits with status 1 when there is one.

    python tools/lookup_tables.py [--check] [build/docs/docs/xml]
"""
import pathlib
import re
import sys
import xml.etree.ElementTree as ElementTree

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / 'docs' / 'lookup.md'
COMPILED = ('tests', 'examples', 'benchmarks')
KINDS = ('named arguments', 'marks', 'policies')
HEADS = {'named arguments': 'Named argument', 'marks': 'Mark', 'policies': 'Policies of'}
GROUPS = {'named arguments': 'NamedArguments', 'marks': 'Marks'}
NAME = re.compile(r'`([^`]+)`')
QUALIFIED = r'(?:\w+\s*::\s*)*\w+'
OPENS = re.compile(r'(' + QUALIFIED + r')\s*(?:<[^;(){}]*?>)?\s*([({])')
LEADS = re.compile(r'\s*(?:\[[^\]]*\]\s*)?(' + QUALIFIED + r')')
CLOSERS = {'(': ')', '{': '}', '[': ']'}
CASE = re.compile(r'^#(?:if|elif) defined\((\w+)\)', re.M)


def components(name):
    """`upkeep::resample()` -> ['upkeep', 'resample']; `methods::` -> ['methods', '']."""
    return [part.strip() for part in re.sub(r'[(){}<>.]|\.\.\.', '', name).split('::')]


def blanked(text):
    """The text with its comments and its string and character literals replaced by spaces."""
    pattern = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', re.S)
    return pattern.sub(lambda match: re.sub(r'[^\n]', ' ', match.group()), text)


def calls(text):
    """Yields (callee, [the name each argument starts with], position) for each call or braced construction of the
    blanked text, each name a list of components."""
    for match in OPENS.finditer(text):
        callee = components(match.group(1))
        start = match.end()
        stack = [CLOSERS[match.group(2)]]
        arguments = [start]
        index = start
        while index < len(text) and stack:
            character = text[index]
            if character in CLOSERS:
                stack.append(CLOSERS[character])
            elif character == stack[-1]:
                stack.pop()
            elif character == ',' and len(stack) == 1:
                arguments.append(index + 1)
            index += 1
        ends = arguments[1:] + [index]
        leading = []
        for begin, end in zip(arguments, ends):
            lead = LEADS.match(text, begin, end)
            if lead:
                leading.append(components(lead.group(1)))
        yield callee, leading, match.start()


def ends_with(name, suffix):
    return len(name) >= len(suffix) and name[-len(suffix):] == suffix


def names(piece):
    """Whether an argument's leading name is the piece: a function by the end of its name, a namespace by the
    components before the last."""
    wanted = components(piece)
    if wanted[-1] == '':
        wanted = wanted[:-1]
        return lambda name: any(name[i:i + len(wanted)] == wanted for i in range(len(name) - len(wanted)))
    return lambda name: ends_with(name, wanted)


def rows(lines):
    """The cells of each row of the Markdown table that starts at the first line of `lines`."""
    table = []
    for line in lines:
        if not line.startswith('|'):
            break
        table.append([cell.strip() for cell in line.strip().strip('|').split('|')])
    return table[2:]


def main():
    arguments = [argument for argument in sys.argv[1:] if argument != '--check']
    check = len(arguments) < len(sys.argv) - 1
    if len(arguments) > 1 or arguments and not (pathlib.Path(arguments[0]) / 'index.xml').is_file():
        sys.exit(__doc__)
    violations = []
    page = PAGE.relative_to(ROOT).as_posix()
    original = PAGE.read_bytes().decode('utf-8')
    newline = '\r\n' if '\r\n' in original else '\n'
    lines = original.replace('\r\n', '\n').split('\n')

    # The table written by hand: the first of the page.
    first = next(index for index, line in enumerate(lines) if line.startswith('| Call |'))
    takes = {kind: {} for kind in KINDS}  # kind -> piece -> [call]
    refuses = {}  # piece -> [call]
    pairs = []  # (call, piece, accepted)
    for cells in rows(lines[first:]):
        if len(cells) != 5:
            violations.append(f'{page}: the row of {cells[0]} has {len(cells)} cells, not 5')
            continue
        for call in NAME.findall(cells[0]):
            for kind, cell in zip(KINDS, cells[1:4]):
                for piece in NAME.findall(cell):
                    takes[kind].setdefault(piece, []).append(call)
                    pairs.append((call, piece, True))
            for piece in NAME.findall(cells[4]):
                refuses.setdefault(piece, []).append(call)
                pairs.append((call, piece, False))

    # The tables written from it.
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        result.append(line)
        index += 1
        opened = re.match(r'<!-- lookup: ([\w ]+) -->$', line)
        if not opened:
            continue
        kind = opened.group(1)
        end = next((later for later in range(index, len(lines)) if lines[later] == '<!-- end lookup -->'), None)
        if kind not in KINDS or end is None:
            violations.append(f'{page}:{index}: a lookup of {kind} that is not closed, or not one of {KINDS}')
            continue
        result.append('')
        if kind == 'named arguments':
            result += [f'| {HEADS[kind]} | Given to | Refused by |', '|---|---|---|']
        else:
            result += [f'| {HEADS[kind]} | Given to |', '|---|---|']
        for piece in sorted(set(takes[kind]) | (set(refuses) if kind == 'named arguments' else set()),
                            key=lambda name: name.lower()):
            given = ', '.join(f'`{call}`' for call in takes[kind].get(piece, []))
            row = f'| `{piece}` | {given} |'
            if kind == 'named arguments':
                row += ' ' + ', '.join(f'`{call}`' for call in refuses.get(piece, [])) + ' |'
            result.append(row.replace('|  |', '| |'))
        result += ['', lines[end]]
        index = end + 1
    text = '\n'.join(result).replace('\n', newline)
    if text != original:
        if check:
            violations.append(f'{page}: its generated tables differ from its first; run python tools/lookup_tables.py')
        else:
            PAGE.write_bytes(text.encode('utf-8'))
            print(f'{page}: rewritten')

    # The compiled calls, and those of the negative compile tests by case.
    compiled = []
    refused = []
    for directory in COMPILED:
        for path in sorted((ROOT / directory).rglob('*')):
            if path.suffix not in ('.cpp', '.h') or not path.is_file():
                continue
            text = blanked(path.read_bytes().decode('utf-8'))
            if path.name == 'compile_errors.cpp':
                cases = [(match.start(), match.group(1)) for match in CASE.finditer(text)]
                for callee, leading, position in calls(text):
                    inside = [name for start, name in cases if start < position]
                    if inside:
                        refused.append((callee, leading, f'{path.relative_to(ROOT).as_posix()} {inside[-1]}'))
            else:
                compiled += [(callee, leading, None) for callee, leading, _ in calls(text)]
    for call, piece, accepted in pairs:
        callee = components(call)
        is_piece = names(piece)
        found = any(ends_with(name, callee) and any(is_piece(argument) for argument in leading)
                    for name, leading, _ in (compiled if accepted else refused))
        if not found and accepted:
            violations.append(f'{page}: no compiled call of {call} is given {piece}; add one to tests/pages/lookup.cpp')
        elif not found:
            violations.append(f'{page}: no case of a compile_errors.cpp gives {piece} to {call}')

    # The reference's groups and namespaces.
    if arguments:
        xml = pathlib.Path(arguments[0])
        # Doxygen's file names differ by platform (CASE_SENSE_NAMES), so a compound is found by its name in index.xml.
        refids = {(compound.get('kind'), compound.findtext('name')): compound.get('refid')
                  for compound in ElementTree.parse(xml / 'index.xml').getroot().iter('compound')}
        for kind, group in GROUPS.items():
            if ('group', group) not in refids:
                violations.append(f'index.xml: the reference has no group {group}')
                continue
            path = xml / (refids['group', group] + '.xml')
            members = {member.findtext('name') for member in ElementTree.parse(path).getroot().iter('memberdef')
                       if member.get('kind') == 'function'}
            listed = {components(piece)[-1] for piece in takes[kind] if not piece.startswith('std::')}
            for name in sorted(members - listed):
                violations.append(f'{page}: no call is listed as taking {name}(), which the group {group} holds')
            for name in sorted(listed - members):
                violations.append(f'{page}: {name}() is listed under {kind}, and the group {group} does not hold it')
        for piece in takes['policies']:
            namespace = '::'.join(['Emrys'] + [part for part in components(piece) if part])
            if not piece.startswith('std::') and ('namespace', namespace) not in refids:
                violations.append(f'{page}: the reference has no namespace Emrys::{piece.rstrip(":")}')

    for violation in violations:
        print(violation)
    kinds = ', '.join(f'{len(takes[kind])} {kind}' for kind in KINDS)
    print(f'{sum(accepted for _, _, accepted in pairs)} accepted pairs, {sum(not accepted for _, _, accepted in pairs)} '
          f'refused, {kinds}, {len(violations)} violations')
    return 1 if violations else 0


if __name__ == '__main__':
    sys.exit(main())
