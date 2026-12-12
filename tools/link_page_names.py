"""Links the names in the user's pages of the built reference to their documentation.

A user's page names the library's types and functions in code spans and without `Emrys::`, as
its code would with a using-directive: `KalmanFilter`, `upkeep::resample()`. Doxygen links a name
in a page only when it is qualified from the global namespace, since a Markdown page has no
namespace of its own, so in the HTML it wrote those names are plain text. This runs over that HTML
after Doxygen (docs/CMakeLists.txt) and makes each a link, from the index of the XML Doxygen wrote
in the same run, which names every documented entity and, by its id, the HTML file and anchor of
its documentation.

In a code span of a page, outside a heading and outside a link, each name not reached through
`.` or `->` is looked up in the namespace Emrys: `KalmanFilter` as a class, a concept, or a
namespace, or as a function, a variable, or an alias of the namespace itself, and
`ParticleSet::resample` as a member of the class or namespace before the last `::`. A qualified
name whose last part is unknown links what is known of it, so the `GaussianParams` of
`GaussianParams::unknown`. A member named without its class is not linked, since several classes
may have one, and neither is a function of the namespace that some class outside `internal` has a
member named as, such as `propagate()`, which a page writes of a filter's more often than of the
namespace's. A function links to the first of its overloads.

The pages are the HTML files of the pages cmake/EmrysFilterUserPages.cmake lists and of the map's
chapters. Fails when a page's HTML is missing, when a link it would write reaches no file or no
anchor of the HTML, or when no name at all was linked, each of which would mean Doxygen writes a
code span or an id otherwise than this reads them. With --list it also prints each linked name
and how often it was linked.

    python tools/link_page_names.py build/docs/docs/html build/docs/docs/xml
"""
import collections
import html
import pathlib
import re
import sys
import xml.etree.ElementTree

import doxygen_markdown_filter as markdown

NAMESPACE = 'Emrys'
INTERNAL = 'internal'
# How Doxygen writes a Markdown code span whose text has no markup of its own.
SPAN = re.compile(r'(<span class="tt">)([^<]*)(</span>)')
# Where a name is left as it is: a link, and a heading, which the page's contents list copies.
SKIPPED = re.compile(r'(<a\b.*?</a>|<h[1-6]\b.*?</h[1-6]>)', re.DOTALL)
NAME = re.compile(r'(?<![\w.:])(?<!->)[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*')


def targets(xml_directory):
    """The address of each entity's documentation, by its qualified name, and the names not to link.

    An entity's id is the name of its HTML file, and a member's is its file's, `_1`, and its
    anchor, where the file is its group's when it is in one. The names not to link are the
    namespace's own members that a class has a member named as, but for the class's constructors
    and the classes of `internal`, which the published reference leaves out and no page writes of.
    """
    found = {}
    of_classes = set()
    index = xml.etree.ElementTree.parse(pathlib.Path(xml_directory) / 'index.xml')
    for compound in index.getroot().iter('compound'):
        if compound.get('kind') not in ('class', 'struct', 'concept', 'namespace'):
            continue
        name = compound.findtext('name')
        if '<' in name:
            continue
        found.setdefault(name, compound.get('refid') + '.html')
        for member in compound.iter('member'):
            file, _, anchor = member.get('refid').rpartition('_1')
            found.setdefault(f'{name}::{member.findtext("name")}', f'{file}.html#{anchor}')
            if compound.get('kind') == 'namespace' or f'::{INTERNAL}::' in name:
                continue
            if member.findtext('name') != name.rpartition('::')[2]:
                of_classes.add(member.findtext('name'))
    for name in of_classes:
        found.pop(f'{NAMESPACE}::{name}', None)
    return found


def reached(address, out, texts):
    """Whether the HTML holds the file, and in it the anchor, of an address."""
    file, _, anchor = address.partition('#')
    if file not in texts:
        path = out / file
        texts[file] = path.read_bytes().decode('utf-8') if path.is_file() else None
    return texts[file] is not None and (not anchor or f'id="{anchor}"' in texts[file])


def linked(text, known, counts, used):
    """A code span's text, as HTML, with each name that is documented a link to it."""
    text = html.unescape(text)
    result = []
    last = 0
    for match in NAME.finditer(text):
        parts = match.group(0).split('::')
        if parts[0] == NAMESPACE and len(parts) > 1:
            parts = parts[1:]
        # The longest leading part of the name that is documented.
        for count in range(len(parts), 0, -1):
            address = known.get('::'.join([NAMESPACE] + parts[:count]))
            if address:
                break
        else:
            continue
        end = match.end() - sum(len(part) + 2 for part in parts[count:])
        result.append(html.escape(text[last:match.start()], quote=False))
        result.append(f'<a class="el" href="{address}">{html.escape(text[match.start():end], quote=False)}</a>')
        counts['::'.join(parts[:count])] += 1
        used.add(address)
        last = end
    result.append(html.escape(text[last:], quote=False))
    return ''.join(result)


def main():
    arguments = [argument for argument in sys.argv[1:] if argument != '--list']
    if len(arguments) != 2:
        sys.exit(__doc__)
    out = pathlib.Path(arguments[0])
    known = targets(arguments[1])
    pages = markdown.page_list()
    files = [out / f'{page.stem}.html' for page in pages] + sorted(out.glob(f'{pages[0].stem}-*.html'))
    counts = collections.Counter()
    used = set()
    missing = [file for file in files if not file.is_file()]
    for file in files:
        if file in missing:
            continue
        pieces = SKIPPED.split(file.read_bytes().decode('utf-8'))
        pieces[0::2] = [
            SPAN.sub(lambda match: match.group(1) + linked(match.group(2), known, counts, used) + match.group(3),
                     piece) for piece in pieces[0::2]
        ]
        file.write_bytes(''.join(pieces).encode('utf-8'))

    if '--list' in sys.argv:
        for name, count in sorted(counts.items()):
            print(f'{count:5} {name}')
    for file in missing:
        print(f'{file}: no HTML for this page')
    texts = {}
    broken = sorted(address for address in used if not reached(address, out, texts))
    for address in broken:
        print(f'{address}: a link to this was written, and the HTML has no such file or anchor')
    total = sum(counts.values())
    if not total:
        print('no name was linked: is a code span still <span class="tt">, and index.xml a list of compounds?')
    print(f'link_page_names.py: {len(files)} pages, {total} links to {len(counts)} names')
    sys.exit(1 if missing or broken or not total else 0)


if __name__ == '__main__':
    main()
