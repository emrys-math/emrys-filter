"""Doxygen's input filter for headers: prints a header with each user's page it names made a link.

A comment in a header names a user's page by its path, as docs/upkeep.md, and one section of it
by the section's title in quotes before that, as "Time" in docs/process-models.md
(docs/design/style.md, Documentation), so that the comment reads in an editor as it is written and
no Doxygen command has to be kept right by hand. On the way into Doxygen (FILTER_PATTERNS in
docs/CMakeLists.txt) the path becomes a reference to the page and the title one to the section,
by the ids tools/doxygen_markdown_filter.py gives them. A line break between the title, "in", and
the path is kept, so no line moves. A path in backticks, a file that is not one of the user's
pages, and a title that is not a heading of the page are left as they are;
tools/check_user_pages.py reports the last two.

Doxygen starts this once or more for every header, so a header that names no page is printed
before anything else is imported, and docs/CMakeLists.txt starts Python without its site
packages.

    python tools/doxygen_header_filter.py include/EmrysFilter/Filters.h    # what Doxygen reads
"""
import sys

MARK = b'docs/'


def patterns():
    """The pattern of a page's path, with a section's title before it or not."""
    import re

    # Spaces, or a line break and the next line's comment leader.
    gap = r'(?:[ \t]+|[ \t]*\r?\n[ \t]*(?:\*|///?)[ \t]*)'
    return re.compile(r'(?:"(?P<title>[^"\n]+)"(?P<before>' + gap + r')in(?P<after>' + gap + r'))?'
                      r'(?<![\w/.`-])docs/(?P<stem>[\w-]+)\.md(?![\w`])')


def mentions(text):
    """(match, the page's path, the section's title or None) for each page a header's text names."""
    import doxygen_markdown_filter as markdown

    return [(match, (markdown.DOCS / (match.group('stem') + '.md')).resolve(), match.group('title'))
            for match in patterns().finditer(text)]


def sections(pages):
    """The id GitHub gives a heading, by title, for each of the user's pages that exists."""
    import doxygen_markdown_filter as markdown

    found = {}
    for page in pages:
        if page.is_file():
            text = page.read_bytes().decode('utf-8')
            found[page] = {title: anchor for _, level, title, anchor in markdown.headings(text) if level > 1}
    return found


def filtered(text):
    """A header as Doxygen should read it."""
    import doxygen_markdown_filter as markdown

    titles = None

    def reference(match):
        nonlocal titles
        page = (markdown.DOCS / (match.group('stem') + '.md')).resolve()
        if titles is None:
            titles = sections(markdown.page_list())
        if page not in titles:
            return match.group(0)
        path = f'\\ref {page.stem} "docs/{page.name}"'
        title = match.group('title')
        if title is None:
            return path
        section = f'\\ref {page.stem}-{titles[page][title]} "{title}"' if title in titles[page] else f'"{title}"'
        return f'{section}{match.group("before")}in{match.group("after")}{path}'

    return patterns().sub(reference, text)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1], 'rb') as file:
        data = file.read()
    if MARK in data:
        data = filtered(data.decode('utf-8')).encode('utf-8')
    sys.stdout.buffer.write(data)


if __name__ == '__main__':
    main()
