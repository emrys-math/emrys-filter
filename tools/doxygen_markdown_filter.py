"""Doxygen's input filter for Markdown: prints a page as Doxygen should read it.

The user's pages in docs/ are written in the Markdown GitHub renders, with no Doxygen command, so
that one copy serves GitHub, an agent, the installed skill, and the reference
(docs/design/style.md, Documentation). Doxygen reads that Markdown but for two things, which this
changes on the way in (FILTER_PATTERNS in docs/CMakeLists.txt):

- Math. GitHub's `$...$` becomes Doxygen's `\\f$...\\f$`, and `$$...$$` becomes `\\f[...\\f]`.
- A link to a file or directory of the repository that is not a page of the reference, such as an
  example or a design document. Doxygen would drop it without a warning, so it becomes a link to
  the file on GitHub.

Text in a code block or a code span is left as it is, and so is every file but the user's pages,
which cmake/EmrysFilterUserPages.cmake lists: the pages in docs/reference/ are written for Doxygen
alone. No line is added or removed, so a warning of Doxygen's names the line of the source.

    python tools/doxygen_markdown_filter.py docs/spaces.md    # what Doxygen reads
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
REPOSITORY = 'https://github.com/emrys-math/emrys-filter'
# The branch the published reference is built from (.github/workflows/pages.yml).
BRANCH = 'dev'

FENCE = re.compile(r'\s*(```|~~~)')
CODE_SPAN = re.compile(r'(``.+?``|`[^`]*`)')
DISPLAY_MATH = re.compile(r'\$\$(.+?)\$\$')
# GitHub's rule for inline math: the opening dollar is followed by a character that is not a
# space, and the closing one follows such a character and is not followed by a letter or digit.
INLINE_MATH = re.compile(r'(?<![\\\w$])\$(?!\s)((?:[^$\\]|\\.)+?)(?<!\s)\$(?![\w$])')
LINK = re.compile(r'\]\(([^)\s]+)\)')


def user_pages():
    """The user's pages, from the list CMake reads."""
    text = (ROOT / 'cmake' / 'EmrysFilterUserPages.cmake').read_text(encoding='utf-8')
    match = re.search(r'set\(EMRYS_FILTER_USER_PAGES\s+([^)]*)\)', text)
    if not match:
        sys.exit('doxygen_markdown_filter.py: no EMRYS_FILTER_USER_PAGES in EmrysFilterUserPages.cmake')
    return {(DOCS / name).resolve() for name in match.group(1).split()}


def link(match, directory, pages):
    """A link as Doxygen should read it: unchanged, or to the file on GitHub."""
    target = match.group(1)
    path, hash_mark, fragment = target.partition('#')
    if not path or re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', path):
        return match.group(0)
    resolved = (directory / path).resolve()
    if resolved in pages or resolved.parent == DOCS / 'reference' or not resolved.exists():
        return match.group(0)
    kind = 'tree' if resolved.is_dir() else 'blob'
    relative = resolved.relative_to(ROOT).as_posix()
    return f']({REPOSITORY}/{kind}/{BRANCH}/{relative}{hash_mark}{fragment})'


def prose(text, directory, pages):
    """A stretch of a line outside any code span, as Doxygen should read it."""
    text = DISPLAY_MATH.sub(lambda match: '\\f[' + match.group(1) + '\\f]', text)
    text = INLINE_MATH.sub(lambda match: '\\f$' + match.group(1) + '\\f$', text)
    return LINK.sub(lambda match: link(match, directory, pages), text)


def filtered(text, directory, pages):
    """A user's page as Doxygen should read it."""
    lines = []
    fenced = False
    for line in text.split('\n'):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            parts = CODE_SPAN.split(line)
            parts[0::2] = [prose(part, directory, pages) for part in parts[0::2]]
            line = ''.join(parts)
        lines.append(line)
    return '\n'.join(lines)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = pathlib.Path(sys.argv[1]).resolve()
    text = path.read_bytes().decode('utf-8')
    pages = user_pages()
    if path in pages:
        text = filtered(text, path.parent, pages)
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    main()
