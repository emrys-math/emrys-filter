"""Checks the user's pages in docs/: their links, and the map of them in docs/usage.md.

The pages are the files cmake/EmrysFilterUserPages.cmake lists, the first of which is the map. They
are read on GitHub, by an agent in the repository, in an installed skill, and in the reference,
where tools/doxygen_markdown_filter.py makes the map's chapters and the pages a tree. This checks
what each of those relies on and none of them reports:

- Each listed page exists, and its name is not one Doxygen gives a page of its own, such as
  index or files, which the page's HTML file would replace.
- Each page but the map is listed under exactly one chapter of the map, by a link to the page
  whole, which is what places it in the reference's tree.
- Each relative link reaches a file or directory of the repository, and a link to a section of a
  user's page names a heading of that page by the id GitHub gives it. GitHub shows a broken link
  as any other, and Doxygen drops one without a warning.
- No two headings get the same id in the reference, where a heading's id is the page's name and
  then GitHub's id.
- Each file of docs/ that a header's comment names by its path, as docs/upkeep.md, exists, and a
  section's title in quotes before the path of a user's page, as "Time" in docs/process-models.md,
  is a heading of that page: tools/doxygen_header_filter.py makes those the reference's links
  from a module to its pages.

Exit status 1 and one line per violation when there is one.

    python tools/check_user_pages.py
"""
import collections
import re
import sys

import doxygen_header_filter as header
import doxygen_markdown_filter as markdown

# Pages Doxygen writes itself, and ids the reference's own pages have (docs/reference/).
RESERVED = {'index', 'pages', 'files', 'topics', 'modules', 'concepts', 'namespaces', 'namespacemembers',
            'classes', 'annotated', 'hierarchy', 'functions', 'globals', 'examples', 'search', 'todo',
            'deprecated', 'citelist', 'mainpage', 'bibliography'}
TARGET = re.compile(r'\]\(([^)\s]+)\)')
WHOLE_LINK = re.compile(r'\[[^\]]*\]\(([^)#\s]+)\)')


def links(text):
    """(line number, target) for each link outside code."""
    found = []
    fenced = False
    for number, line in enumerate(text.split('\n'), 1):
        if markdown.FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            for part in markdown.CODE_SPAN.split(line)[0::2]:
                found += [(number, match.group(1)) for match in TARGET.finditer(part)]
    return found


def main():
    pages = markdown.page_list()
    violations = []

    def name(path):
        return path.relative_to(markdown.ROOT).as_posix()

    for page, count in collections.Counter(pages).items():
        if count > 1:
            violations.append(f'cmake/EmrysFilterUserPages.cmake: {page.name} is listed {count} times')
        if page.stem in RESERVED:
            violations.append(f'{name(page)}: Doxygen writes a page named {page.stem}.html itself; rename the file')
    texts = {}
    for page in dict.fromkeys(pages):
        if page.is_file():
            texts[page] = page.read_bytes().decode('utf-8').replace('\r\n', '\n')
        else:
            violations.append(f'cmake/EmrysFilterUserPages.cmake: {name(page)} does not exist')
    anchors = {page: {anchor for _, _, _, anchor in markdown.headings(text)} for page, text in texts.items()}

    labels = collections.defaultdict(list)
    for page, text in texts.items():
        labels[page.stem].append(name(page))
        for index, level, title, anchor in markdown.headings(text):
            if level > 1:
                labels[f'{page.stem}-{anchor}'].append(f'{name(page)}:{index + 1}')
    for label, places in labels.items():
        if len(places) > 1:
            violations.append(f'{places[0]}: the id {label} in the reference is also that of {", ".join(places[1:])}')

    count = 0
    for page, text in texts.items():
        for number, target in links(text):
            file, _, fragment = target.partition('#')
            if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', file):
                continue
            count += 1
            resolved = (page.parent / file).resolve() if file else page
            if not resolved.exists():
                violations.append(f'{name(page)}:{number}: {target} reaches no file')
            elif not resolved.is_relative_to(markdown.ROOT):
                violations.append(f'{name(page)}:{number}: {target} leaves the repository')
            elif fragment and resolved in anchors and fragment not in anchors[resolved]:
                violations.append(f'{name(page)}:{number}: {target} names no heading of {name(resolved)}')

    if pages and pages[0] in texts:
        root = pages[0]
        lines = texts[root].split('\n')
        placed = collections.defaultdict(list)
        chapters = markdown.chapters(texts[root])
        if not chapters:
            violations.append(f'{name(root)}: no chapter, a ### heading under "## {markdown.MAP_HEADING}"')
        for title, _, first, end in chapters:
            listed = set()
            for line in lines[first + 1:end]:
                for match in WHOLE_LINK.finditer(line):
                    listed.add((root.parent / match.group(1)).resolve())
            for page in listed:
                placed[page].append(title)
        for page in dict.fromkeys(pages[1:]):
            if not placed[page]:
                violations.append(f'{name(root)}: {page.name} is under no chapter of "{markdown.MAP_HEADING}"')
            elif len(placed[page]) > 1:
                violations.append(f'{name(root)}: {page.name} is under {len(placed[page])} chapters: '
                                  + ', '.join(placed[page]))

    titles = header.sections(pages)
    named = 0
    for path in sorted((markdown.ROOT / 'include').rglob('*.h')):
        text = path.read_bytes().decode('utf-8')
        for match, page, title in header.mentions(text):
            named += 1
            place = f'{name(path)}:{text.count(chr(10), 0, match.start()) + 1}'
            if not page.is_file():
                violations.append(f'{place}: docs/{page.name} does not exist')
            elif title is not None and page in titles and title not in titles[page]:
                violations.append(f'{place}: "{title}" is no heading of docs/{page.name}')

    for violation in violations:
        print(violation)
    print(f'{len(texts)} pages, {count} relative links, {named} pages named in headers, '
          f'{len(violations)} violations')
    return 1 if violations else 0


if __name__ == '__main__':
    sys.exit(main())
