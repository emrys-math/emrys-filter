"""Doxygen's input filter for Markdown: prints a page as Doxygen should read it.

The user's pages in docs/ are written in the Markdown GitHub renders, with no Doxygen command, so
that one copy serves GitHub, an agent, the installed skill, and the reference
(docs/design/style.md, Documentation). This changes what Doxygen would not read as GitHub does, on
the way in (FILTER_PATTERNS in docs/CMakeLists.txt):

- Math. GitHub's `$...$` becomes Doxygen's `\\f$...\\f$`, and `$$...$$` becomes `\\f[...\\f]`.
- Ids. A page takes its file's name as its id, so docs/spaces.md is spaces.html, and a heading the
  id GitHub gives it after the page's: `spaces-scalars` for "Scalars" in spaces.md. Doxygen's own
  ids for headings are one set for all pages, so a link to a heading that two pages have would
  reach the wrong page. A link to a section, `spaces.md#scalars`, is changed to match.
- The tree. docs/usage.md is the map of the pages: each `###` heading under its "The pages" is a
  chapter, and a page is listed under one chapter. In the reference a chapter becomes a page of
  its own, under the map's, and the pages it lists become pages under it, which is what puts them
  in the navigation tree. That moves lines, so a warning of Doxygen's about docs/usage.md may name
  another line than the source's; no other page gains or loses a line.
- A link to a file or directory of the repository that is not a page of the reference, such as an
  example or a design document. Doxygen would drop it without a warning, so it becomes a link to
  the file on GitHub. A link to a module's page of the published reference becomes a reference
  to the module, so that it stays within the reference being built.

Text in a code block or a code span is left as it is, and so is every file but the user's pages,
which cmake/EmrysFilterUserPages.cmake lists: the pages in docs/reference/ are written for Doxygen
alone. tools/check_user_pages.py checks what this relies on.

    python tools/doxygen_markdown_filter.py docs/spaces.md    # what Doxygen reads
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
# The reference's main page (USE_MDFILE_AS_MAINPAGE in docs/CMakeLists.txt), filtered as a user's
# page is, but for its title, which Doxygen labels itself.
README = ROOT / 'README.md'
REPOSITORY = 'https://github.com/emrys-math/emrys-filter'
# The branch the published reference is built from (.github/workflows/pages.yml).
BRANCH = 'dev'
# Where the reference is published (AGENTS.md).
PUBLISHED = 'https://emrys-math.github.io/emrys-filter/'
# The heading of the map's section whose `###` headings are the chapters.
MAP_HEADING = 'The pages'

FENCE = re.compile(r'\s*(```|~~~)')
HEADING = re.compile(r'(#{1,6}) +(.*?)\s*$')
CODE_SPAN = re.compile(r'(``.+?``|`[^`]*`)')
DISPLAY_MATH = re.compile(r'\$\$(.+?)\$\$')
# GitHub's rule for inline math: the opening dollar is followed by a character that is not a
# space, and the closing one follows such a character and is not followed by a letter or digit.
INLINE_MATH = re.compile(r'(?<![\\\w$])\$(?!\s)((?:[^$\\]|\\.)+?)(?<!\s)\$(?![\w$])')
LINK = re.compile(r'\]\(([^)\s]+)\)')
WHOLE_LINK = re.compile(r'\[[^\]]*\]\(([^)#\s]+)\)')
# A module's page: Doxygen names the page of the group Spaces group___spaces.html, writing each
# capital as an underscore and the small letter.
MODULE_LINK = re.compile(r'\[([^\]]*)\]\(' + re.escape(PUBLISHED) + r'group__(\w+)\.html\)')


def page_list():
    """The user's pages in the order CMake lists them; the first is the map."""
    text = (ROOT / 'cmake' / 'EmrysFilterUserPages.cmake').read_text(encoding='utf-8')
    match = re.search(r'set\(EMRYS_FILTER_USER_PAGES\s+([^)]*)\)', text)
    if not match:
        sys.exit('doxygen_markdown_filter.py: no EMRYS_FILTER_USER_PAGES in EmrysFilterUserPages.cmake')
    return [(DOCS / name).resolve() for name in match.group(1).split()]


def slug(title):
    """The id GitHub gives a heading, before it numbers a repeated one."""
    title = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', title)
    return re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')


def headings(text):
    """(line index, level, title, GitHub's id) for each heading outside a code block."""
    found = []
    seen = {}
    fenced = False
    for index, line in enumerate(text.split('\n')):
        if FENCE.match(line):
            fenced = not fenced
            continue
        match = None if fenced else HEADING.match(line.rstrip('\r'))
        if match:
            base = slug(match.group(2))
            count = seen.get(base, 0)
            seen[base] = count + 1
            found.append((index, len(match.group(1)), match.group(2), base if count == 0 else f'{base}-{count}'))
    return found


def chapters(text):
    """(title, GitHub's id, first line index, end line index) for each chapter of the map."""
    lines_count = len(text.split('\n'))
    found = []
    inside = False
    for index, level, title, anchor in headings(text):
        if found and found[-1][3] is None and level <= 3:
            found[-1] = found[-1][:3] + (index,)
        if level <= 2:
            inside = level == 2 and title == MAP_HEADING
        elif level == 3 and inside:
            found.append((title, anchor, index, None))
    if found and found[-1][3] is None:
        found[-1] = found[-1][:3] + (lines_count,)
    return found


def link(match, path, pages):
    """A link as Doxygen should read it."""
    target = match.group(1)
    file, hash_mark, fragment = target.partition('#')
    if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', file):
        return match.group(0)
    resolved = (path.parent / file).resolve() if file else path
    if resolved in pages:
        return f']({file}#{resolved.stem}-{fragment})' if fragment else match.group(0)
    if resolved.parent == DOCS / 'reference' or not resolved.exists():
        return match.group(0)
    kind = 'tree' if resolved.is_dir() else 'blob'
    relative = resolved.relative_to(ROOT).as_posix()
    return f']({REPOSITORY}/{kind}/{BRANCH}/{relative}{hash_mark}{fragment})'


def module(match):
    """A link to a module's page of the published reference, as a reference to the module."""
    name = re.sub(r'_(.)', lambda letter: letter.group(1).upper(), match.group(2))
    return f'\\ref {name} "{match.group(1)}"'


def prose(text, path, pages):
    """A stretch of a line outside any code span, as Doxygen should read it."""
    text = MODULE_LINK.sub(module, text)
    text = DISPLAY_MATH.sub(lambda match: '\\f[' + match.group(1) + '\\f]', text)
    text = INLINE_MATH.sub(lambda match: '\\f$' + match.group(1) + '\\f$', text)
    return LINK.sub(lambda match: link(match, path, pages), text)


def as_tree(lines, text, path, pages):
    """The map's lines with each chapter made a page and each page it lists a page under it."""
    claimed = set()

    def subpage(match):
        resolved = (path.parent / match.group(1)).resolve()
        if resolved == path or resolved not in pages or resolved in claimed:
            return match.group(0)
        claimed.add(resolved)
        return f'\\subpage {resolved.stem}'

    found = chapters(text)
    if not found:
        return lines
    result = lines[:found[0][2]]
    result += [f'- \\subpage {path.stem}-{anchor}' for _, anchor, _, _ in found]
    result += [''] + lines[found[-1][3]:]
    for title, anchor, first, end in found:
        result += ['', f'\\page {path.stem}-{anchor} {title}', '']
        result += [WHOLE_LINK.sub(subpage, line) for line in lines[first + 1:end]]
    return result


def filtered(text, path, pages):
    """A user's page as Doxygen should read it."""
    anchors = {index: (level, anchor) for index, level, _, anchor in headings(text)}
    lines = []
    fenced = False
    for index, line in enumerate(text.split('\n')):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            parts = CODE_SPAN.split(line)
            parts[0::2] = [prose(part, path, pages) for part in parts[0::2]]
            line = ''.join(parts)
            if index in anchors and not (path == README and anchors[index][0] == 1):
                level, anchor = anchors[index]
                ending = '\r' if line.endswith('\r') else ''
                stem = path.stem.lower()
                label = stem if level == 1 else f'{stem}-{anchor}'
                line = f'{line.rstrip()} {{#{label}}}{ending}'
        lines.append(line)
    if path == pages[0]:
        lines = as_tree(lines, text, path, pages)
    return '\n'.join(lines)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = pathlib.Path(sys.argv[1]).resolve()
    text = path.read_bytes().decode('utf-8')
    pages = page_list()
    if path in pages or path == README:
        text = filtered(text, path, pages)
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    main()
