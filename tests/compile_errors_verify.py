"""Writes one translation unit of every case of a tests/*/compile_errors.cpp, for Clang's -verify
[check-stages].

A case is a block opened by `#if defined(CASE)` and a comment naming its claim, as
tests/compile_errors.cmake reads it:

    // static_assert: <header>: <text>   a static_assert of <header> fails with a message holding <text>
    // deleted: <header>: <declaration>  a call selects the deleted <declaration> of <header>
    // constraint: <header>: <concept>    a call to a function of <header> fails the constraint <concept>

The claim is the opening line's text alone: a line that continues the comment is wrapped prose, not
the message. Each case becomes a namespace of its own, since cases reuse names, holding its block and
the directive its claim makes:

    static_assert   expected-error@EmrysFilter/<area>/<header>:* {{<text>}}
    deleted         an error in this file, `call to deleted function '<name>'` (or `member function`),
                    and a note in <header> that the function is deleted
    constraint      expected-note@EmrysFilter/<area>/<header>:* {{<concept>}}

Every case's macro is defined at the top, so a block that several cases share compiles too. Writes
the translation unit and, beside it with the suffix .cases, a line `<directive line> <CASE>` for each
directive, which tests/compile_errors_verify.cmake reads to name a case whose directive was not seen.

    python tests/compile_errors_verify.py <compile_errors.cpp> <include directory> <output .cpp>
"""
import pathlib
import re
import sys

CASE = re.compile(r'^#if defined\((\w+)\)\s*// (static_assert|deleted|constraint): ([^:]+): (.+)$')


def directives(kind, header, claim, path, me):
    """The -verify directives of a case of the given kind."""
    if kind == 'static_assert':
        return [f'// expected-error@{path}:* {{{{{claim}}}}}']
    if kind == 'constraint':
        return [f'// expected-note@{path}:* {{{{{claim}}}}}']
    # The call's error names the function: `call to deleted function 'given'`, `call to deleted
    # constructor of 'MutableEntry'`, or `selected deleted operator '='`. Only what stands inside {{}}
    # in an -re directive is a regular expression; the name is matched literally.
    name = re.match(r'[A-Za-z_~][A-Za-z_0-9=]*', claim).group(0)
    named = re.sub(r'^operator', "operator{{ ?'?}}", name)
    return [
        f'// expected-error-re@{me}:* {{{{{{{{.*}}}}deleted{{{{.*}}}}{named}}}}}',
        f'// expected-note-re@{path}:* {{{{{{{{.*}}}}explicitly {{{{(marked )?}}}}deleted}}}}',
    ]


def main():
    source, include, output = (pathlib.Path(argument) for argument in sys.argv[1:4])
    headers = {}
    for header in (include / 'EmrysFilter').rglob('*.h'):
        headers.setdefault(header.name, []).append(header.relative_to(include).as_posix())
    lines = source.read_text(encoding='utf-8').split('\n')
    body, cases, index = [], [], 0
    while index < len(lines):
        match = CASE.match(lines[index])
        if not match:
            body.append(lines[index])
            index += 1
            continue
        case, kind, header, claim = match.groups()
        claim = claim.strip()
        paths = headers.get(header, [])
        if len(paths) != 1:
            sys.exit(f'{source}:{index + 1}: {case} names {header}, which is not one header of {include}')
        end, depth = index + 1, 1
        while depth:
            if end == len(lines):
                sys.exit(f'{source}:{index + 1}: {case} has no #endif')
            directive = lines[end].strip()
            if directive.startswith('#if'):
                depth += 1
            elif directive.startswith('#endif'):
                depth -= 1
            end += 1
        body.append(f'namespace case_{case}  // {kind}: {header}: {claim}')
        body.append('{')
        for line in directives(kind, header, claim, paths[0], output.name):
            cases.append((len(body), case))
            body.append(line)
        body.extend(lines[index + 1:end - 1])
        body.append(f'}}  // namespace case_{case}')
        index = end
    if not cases:
        sys.exit(f'{source} has no case')
    defined = sorted({case for _, case in cases})
    head = [f'// Generated from {source.name} by {pathlib.Path(__file__).name}; edit the cases there.']
    head += [f'#define {case}' for case in defined]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(head + body), encoding='utf-8', newline='\n')
    # Lines count from 1, after the head.
    output.with_suffix('.cases').write_text(
        ''.join(f'{len(head) + line + 1} {case}\n' for line, case in cases), encoding='utf-8', newline='\n'
    )


if __name__ == '__main__':
    main()
