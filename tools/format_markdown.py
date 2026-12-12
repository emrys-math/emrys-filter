"""Puts each paragraph and each list item of the Markdown files on one line (style.md).

Prose in a Markdown file has no column limit. With no arguments it rewrites every tracked *.md
file; with paths, those files. With --check it changes nothing, prints each file it would change,
and exits with status 1 when there is one.

It joins a line to the paragraph above it, and leaves alone what is not prose: front matter, fenced
code, display math, tables, headings, link definitions, HTML blocks, and a Doxygen command alone on
its line. A line that ends in a backslash or in two spaces is a forced line break and stays one.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The indentation and the block-quote markers before a line's text.
CONTAINER = re.compile(r'^(?:[ \t]*>)*[ \t]*')
FENCE = re.compile(r'`{3,}|~{3,}')
ITEM = re.compile(r'(?:[-*+]|\d{1,9}[.)])(?:\s+|$)')
# A list item ends the paragraph above it when it begins to the left of the paragraph's text, as the
# next item of a list does. Otherwise only one with text does, and an ordered one only when its
# number is 1, so that a year at the start of a line continues the paragraph.
INTERRUPTS = re.compile(r'(?:[-*+]|1[.)])\s+\S')
# A line that is a block by itself, which the lines around it never join.
ALONE = re.compile(r'#{1,6}(?:\s|$)'  # a heading
                   r'|\|'  # a table row
                   r'|([-*_])(?:\s*\1){2,}\s*$'  # a thematic break
                   r'|\\[a-zA-Z]+(?:\s+\S+)?\s*$')  # a Doxygen command alone, such as \anchor Name
# A link definition or an HTML block, which starts only where no paragraph is open: inside one,
# "[additive-noise]: the noise" and "<dir>" at the start of a line are its text.
DEFINITION = re.compile(r'''\[[^\]]+\]:\s+\S+(?:\s+["'(].*)?\s*$''')
HTML = re.compile(r'</?[A-Za-z!]')


def unwrap(text):
    """Returns the text with each paragraph on one line."""
    lines = text.split('\n')
    out = []
    start = 0
    if lines[0] == '---' and '---' in lines[1:]:  # front matter
        start = lines.index('---', 1) + 1
        out = lines[:start]
    fence = None  # the pattern that closes the open code fence
    math = html = False  # inside display math, inside an HTML block
    depth = None  # the block-quote depth of the paragraph the last line of out belongs to, if any
    column = 0  # the column at which that paragraph's text starts, after a list marker
    for line in lines[start:]:
        prefix = CONTAINER.match(line).group()
        body = line[len(prefix):]
        if fence:
            fence = None if fence.fullmatch(body) else fence
        elif math:
            math = not body.rstrip().endswith('$$')
        elif html and body:
            pass
        elif opening := FENCE.match(body):
            fence = re.compile(re.escape(opening.group()[0]) + '{%d,}\\s*' % len(opening.group()))
        elif body.startswith('$$'):
            math = not body.rstrip().endswith('$$') or body.rstrip() == '$$'
        elif not body or ALONE.match(body) or depth is None and DEFINITION.match(body):
            html = False
        else:
            quotes = prefix.count('>')
            item = ITEM.match(body)
            if depth is None and HTML.match(body):
                # A comment that closes on its line is the whole block, as the line that names a code
                # block's source is (tools/page_snippets.py); any other block runs to an empty line.
                html = not (body.startswith('<!--') and '-->' in body)
            elif (depth is None or quotes > depth or item and len(prefix) < column or INTERRUPTS.match(body)
                  or out[-1].endswith(('  ', '\\'))):
                # A paragraph or a list item starts here, or a forced line break ends the line above.
                depth = quotes
                column = len(prefix) + (len(item.group()) if item else 0)
                out.append(line)
                continue
            else:
                out[-1] = out[-1].rstrip() + ' ' + body.strip()
                continue
        depth = None
        out.append(line)
    return '\n'.join(out)


arguments = [argument for argument in sys.argv[1:] if argument != '--check']
check = len(arguments) < len(sys.argv) - 1
if arguments:
    paths = [pathlib.Path(argument) for argument in arguments]
else:
    listed = subprocess.run(['git', 'ls-files', '*.md'], cwd=ROOT, capture_output=True, text=True, check=True)
    paths = [ROOT / name for name in listed.stdout.splitlines()]
changed = []
for path in paths:
    original = path.read_bytes().decode('utf-8')
    newline = '\r\n' if '\r\n' in original else '\n'
    result = unwrap(original.replace('\r\n', '\n')).replace('\n', newline)
    if result != original:
        changed.append(path)
        if not check:
            path.write_bytes(result.encode('utf-8'))
for path in changed:
    print(f'{path}: {"a paragraph spans several lines" if check else "rewritten"}')
sys.exit(1 if check and changed else 0)
