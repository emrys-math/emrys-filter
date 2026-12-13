"""Puts the user's pages beside the reference's HTML as the Markdown they are written in.

The user's pages in docs/ are one copy for a person and for an agent (docs/design/style.md,
Documentation). An agent in the repository or with the installed skill reads the files. One that
has only the published reference would read HTML that Doxygen wrote from them, so the docs build
(docs/CMakeLists.txt) runs this over its HTML directory after Doxygen, and writes there:

- Each page cmake/EmrysFilterUserPages.cmake lists, under its own name, so that spaces.md is
  beside spaces.html, and docs/reference/bibliography.md beside them, as in an installed skill
  (tools/install_skills.cmake).
- The example programs, in examples/.
- llms.txt, the index an agent asks a site for (https://llmstxt.org): the pages by the chapters
  of the map, docs/usage.md, each with its title and the task the map gives it, and the examples,
  each with the first sentence of its leading comment. Nothing in it is written here but the
  sentences that say what the files are.
- The home page's title, and its meta description, the first sentence of README.md, which a
  search engine shows under the title. The DESCRIPTION of project() is checked to be the same
  sentence, since the reference shows it under the project's name.

A link between two of the copied files stays relative. A link to another file or directory of the
repository becomes a link to it on GitHub, as in the reference (tools/doxygen_markdown_filter.py).
After writing, every relative link in the copy is checked to reach a file of the copy.

    python tools/publish_markdown.py build/docs/docs/html
"""
import pathlib
import re
import sys

import doxygen_markdown_filter as markdown

ROW = re.compile(r'\|\s*(.+?)\s*\|\s*\[[^\]]*\]\(([^)#\s]+)\)\s*\|\s*$')
SENTENCE_END = re.compile(r'\.(?=\s|$)')
TITLE = re.compile(r'<title>[^<]*</title>')
# The home page's title, the heading of its search result and the name of its browser tab.
HOME_TITLE = 'EmrysFilter: Kalman, particle, and grid filters in C++23'


def read(path):
    return path.read_bytes().decode('utf-8').replace('\r\n', '\n')


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode('utf-8'))


def prose_parts(text):
    """The text as a list whose even entries are prose and whose odd ones are code, in order."""
    parts = []
    fenced = False
    for line in text.split('\n'):
        if markdown.FENCE.match(line):
            fenced = not fenced
            pieces = ['', line]
        elif fenced:
            pieces = ['', line]
        else:
            pieces = markdown.CODE_SPAN.split(line)
        if parts:
            parts[-1] += '\n'
            parts[-1] += pieces[0]
            parts += pieces[1:]
        else:
            parts = pieces
        if len(parts) % 2 == 0:
            parts.append('')
    return parts


def first_sentence(text):
    """The first sentence of a paragraph, with a link in it as its text alone."""
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', ' '.join(text.split()))
    match = SENTENCE_END.search(text)
    return text[:match.end()] if match else text


def readme_sentence():
    """The first sentence of README.md's first paragraph of prose, without its emphasis."""
    for paragraph in read(markdown.ROOT / 'README.md').split('\n\n'):
        text = paragraph.strip()
        if text and not text.startswith(('#', '[![', '```')):
            return first_sentence(text.replace('**', ''))
    return None


def project_description():
    """The DESCRIPTION of project() in the top-level CMakeLists.txt, the reference's subtitle."""
    match = re.search(r'\bDESCRIPTION\s+"([^"]*)"', read(markdown.ROOT / 'CMakeLists.txt'))
    return match.group(1) if match else None


def escaped(text):
    return text.replace('&', '&amp;').replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;')


def describe_home(out, sentence, violations):
    """Gives the home page, the README, its title and its meta description, the text a search engine
    shows for it, and checks that the subtitle is the same sentence. Doxygen titles the page with the
    project's name and the README's heading, which are both "EmrysFilter", and has no setting for a
    description."""
    if project_description() != sentence:
        violations.append(f'CMakeLists.txt: the DESCRIPTION of project() is not the first sentence of README.md, '
                          f'"{sentence}"')
    home = out / 'index.html'
    text = read(home)
    if 'name="description"' in text:
        violations.append('index.html: already has a meta description')
    elif '</head>' not in text or not TITLE.search(text):
        violations.append('index.html: no <title> and </head> to write the title and meta description into')
    else:
        text = TITLE.sub(f'<title>{escaped(HOME_TITLE)}</title>', text, count=1)
        write(home, text.replace('</head>', f'<meta name="description" content="{escaped(sentence)}"/>\n</head>', 1))


def title(text):
    """A page's title, its first heading."""
    return next(found[2] for found in markdown.headings(text))


def example_summary(text):
    """The first sentence of the comment an example program begins with."""
    lines = []
    for line in text.split('\n'):
        if not line.startswith('//'):
            break
        lines.append(line[2:].strip())
    return first_sentence(' '.join(lines))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = pathlib.Path(sys.argv[1]).resolve()
    if not out.is_dir():
        sys.exit(f'publish_markdown.py: {out} is not a directory; build the reference first')
    pages = markdown.page_list()
    bibliography = markdown.DOCS / 'reference' / 'bibliography.md'
    examples = sorted((markdown.ROOT / 'examples').glob('*.cpp'))
    # Where each copied file goes, from the HTML directory.
    copied = {page: page.name for page in pages}
    copied[bibliography] = bibliography.name
    copied.update({example: f'examples/{example.name}' for example in examples})
    violations = []

    def link(match, path):
        target = match.group(1)
        file, hash_mark, fragment = target.partition('#')
        if not file or re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', file):
            return match.group(0)
        resolved = (path.parent / file).resolve()
        if resolved in copied:
            return f']({copied[resolved]}{hash_mark}{fragment})'
        if not resolved.exists():
            violations.append(f'{path.relative_to(markdown.ROOT).as_posix()}: the link {target} reaches no file')
            return match.group(0)
        kind = 'tree' if resolved.is_dir() else 'blob'
        relative = resolved.relative_to(markdown.ROOT).as_posix()
        return f']({markdown.REPOSITORY}/{kind}/{markdown.BRANCH}/{relative}{hash_mark}{fragment})'

    texts = {}
    for page in pages:
        parts = prose_parts(read(page))
        parts[0::2] = [markdown.LINK.sub(lambda match: link(match, page), part) for part in parts[0::2]]
        texts[page] = ''.join(parts)
        write(out / copied[page], texts[page])
    write(out / copied[bibliography], read(bibliography))
    for example in examples:
        write(out / copied[example], read(example))

    def url(path):
        return markdown.PUBLISHED + copied[path]

    usage = pages[0]
    map_text = read(usage)
    map_lines = map_text.split('\n')
    summary = first_sentence(next(line for line in map_lines[1:] if line.strip()))
    index = [
        '# EmrysFilter', '', f'> {summary}', '',
        "These are the library's pages for a user, each on one task, as the Markdown they are written in. Each is "
        'the source of the HTML page of the same name beside it, so `spaces.md` is `spaces.html`, and a link '
        f'between two of them is relative. The reference for every class and function is the HTML at '
        f'{markdown.PUBLISHED}, and the repository is {markdown.REPOSITORY}.', '',
        '## Map', '',
        f'- [{title(map_text)}]({url(usage)}): The pages by chapter, as below, with each chapter\'s module of the '
        'reference, and what is not built yet.',
    ]
    listed = {usage}
    for chapter, _, first, end in markdown.chapters(map_text):
        index += ['', f'## {chapter}', '']
        for line in map_lines[first + 1:end]:
            match = ROW.match(line)
            page = (usage.parent / match.group(2)).resolve() if match else None
            if page in texts and page not in listed:
                listed.add(page)
                index.append(f'- [{title(texts[page])}]({url(page)}): {match.group(1)}.')
    violations += [f'llms.txt: no chapter of the map lists {page.name}' for page in pages if page not in listed]
    index += ['', '## Examples', '',
              'Each program simulates a system, runs a filter on it, and fails when the filter\'s consistency '
              'check fails. Each is built and run with the tests.', '']
    index += [f'- [{example.name}]({url(example)}): {example_summary(read(example))}' for example in examples]
    index += ['', '## Sources', '',
              f'- [Bibliography]({url(bibliography)}): The sources the library implements. A page cites an entry '
              'by its anchor, the first author and the year.', '']
    write(out / 'llms.txt', '\n'.join(index))

    sentence = readme_sentence()
    if sentence:
        describe_home(out, sentence, violations)
    else:
        violations.append('README.md: no paragraph of prose to take the meta description from')

    # Every relative link of the copy reaches a file of the copy.
    for name in copied.values():
        if not name.endswith('.md'):
            continue
        for part in prose_parts(read(out / name))[0::2]:
            for match in markdown.LINK.finditer(part):
                file = match.group(1).partition('#')[0]
                relative = file and not re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', file)
                if relative and not (out / name).parent.joinpath(file).is_file():
                    violations.append(f'{name}: the link {match.group(1)} reaches no file of the copy')

    for violation in violations:
        print(violation)
    print(f'publish_markdown.py: {len(pages)} pages, {len(examples)} examples, {len(violations)} violations')
    sys.exit(1 if violations else 0)


if __name__ == '__main__':
    main()
