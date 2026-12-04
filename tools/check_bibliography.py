"""Checks docs/reference/bibliography.md against the rules in its opening, and finds free copies.

An entry is a line `\\anchor Name` followed by one line of text. With no option, this checks offline
that the entries are in alphabetical order by anchor, that each has a DOI link
(`[doi:10.x](https://doi.org/10.x)`, a parenthesis in the DOI percent-encoded in the link) or says `No DOI.`, and that each has a free copy (`Free:`) or
says `No free copy found.`; exit status 1 and one line per violation when there is one. The options
go online or report:

    python tools/check_bibliography.py              # the offline check, which the land checks run
    python tools/check_bibliography.py --lookup     # each entry's DOI and open-access copies, from OpenAlex
    python tools/check_bibliography.py --lookup Kalman1960 Rauch1965
    python tools/check_bibliography.py --links      # every link in the bibliography still answers
    python tools/check_bibliography.py --queue      # entries with no free copy, most cited first

`--lookup` searches Crossref (https://www.crossref.org) by the citation for an entry with no DOI,
then asks OpenAlex (https://openalex.org) for the work at the DOI, and prints the DOI and every
open-access location OpenAlex knows that the entry does not already link. Neither needs an account,
and only the citation text is sent. A search's match is a candidate: compare its title and year
before copying the DOI.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIBLIOGRAPHY = ROOT / 'docs' / 'reference' / 'bibliography.md'
DOI = re.compile(r'\[doi:(10\.[^\]\s]+)\]\(https://doi\.org/([^)\s]+)\)')
LINK = re.compile(r'\]\((https?://[^)\s]+)\)')
AGENT = 'emrys-filter-bibliography-check'


def entries():
    """Returns (line number, anchor, text) for each entry."""
    lines = BIBLIOGRAPHY.read_text(encoding='utf-8').splitlines()
    found = []
    for number, line in enumerate(lines, 1):
        match = re.fullmatch(r'\\anchor (\w+)', line.strip())
        if match:
            text = lines[number] if number < len(lines) else ''
            found.append((number, match.group(1), text))
    return found


def check():
    where = BIBLIOGRAPHY.relative_to(ROOT).as_posix()
    found = entries()
    violations = []
    for (_, previous, _), (number, anchor, _) in zip(found, found[1:]):
        if anchor.casefold() < previous.casefold():
            violations.append(f'{where}:{number}: {anchor} comes after {previous}, out of alphabetical order')
    for number, anchor, text in found:
        if not text.strip():
            violations.append(f'{where}:{number}: {anchor} has no text on the line after its anchor')
            continue
        for doi, url in DOI.findall(text):
            if urllib.parse.unquote(url) != doi:
                violations.append(f'{where}:{number}: {anchor} links doi:{doi} to https://doi.org/{url}')
        if not DOI.search(text) and 'No DOI.' not in text:
            violations.append(f'{where}:{number}: {anchor} has no DOI link and does not say "No DOI."')
        if 'Free:' not in text and 'No free copy found.' not in text:
            violations.append(f'{where}:{number}: {anchor} has no "Free:" link and does not say "No free copy found."')
    for v in violations:
        print(v)
    print(f'{len(found)} entries, {len(violations)} violations')
    return 1 if violations else 0


def fetch(url):
    """Returns the JSON at `url`, waiting and asking again while the service says it is asked too often."""
    request = urllib.request.Request(url, headers={'User-Agent': AGENT})
    for wait in (2, 8, 30, None):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or wait is None:
                raise
            time.sleep(wait)


def citation(anchor, text):
    """Returns the citation of an entry with markup removed, up to its year, and the year."""
    year = re.search(r'\d{4}', anchor).group(0)
    plain = re.sub(r'[*%]|\\ref \w+ |\\f\$[^$]*\\f\$', '', text)
    end = plain.find(year)
    return (plain[:end] if end > 0 else plain[:200]), int(year)


def lookup(selected):
    for _, anchor, text in entries():
        if selected and anchor not in selected:
            continue
        doi = DOI.search(text)
        found, state = None, 'search'
        try:
            if doi:
                found, state = doi.group(1), 'has'
            else:
                query, year = citation(anchor, text)
                items = fetch('https://api.crossref.org/works?rows=1&query.bibliographic='
                              + urllib.parse.quote(f'{query} {year}'))['message']['items']
                if not items:
                    print(f'{anchor}: no match')
                    continue
                item = items[0]
                issued = (item.get('issued', {}).get('date-parts') or [[None]])[0][0]
                print(f'{anchor}: candidate {item["DOI"]} "{" ".join(item.get("title", []))}" ({issued})')
                found, state = item['DOI'], 'candidate'
            work = fetch('https://api.openalex.org/works/doi:' + urllib.parse.quote(found))
        except urllib.error.HTTPError as error:
            where = f'{state} {found}, not in OpenAlex' if found else 'Crossref search failed'
            print(f'{anchor}: {where} ({error.code})')
            continue
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            print(f'{anchor}: {error}')
            continue
        linked = set(LINK.findall(text))
        if state == 'has':
            print(f'{anchor}: has {found} "{work.get("title")}" ({work.get("publication_year")})')
        for location in work.get('locations', []):
            url = location.get('pdf_url') or location.get('landing_page_url')
            if location.get('is_oa') and url and url not in linked:
                source = (location.get('source') or {}).get('display_name', '')
                print(f'    open access: {url} ({source}, {location.get("version")})')
        time.sleep(0.2)
    return 0


def links():
    """Checks each DOI against doi.org's register, since publishers refuse scripts, and fetches every
    other link."""
    failures = 0
    for _, anchor, text in entries():
        for url in LINK.findall(text):
            doi = url.startswith('https://doi.org/10.')
            target = 'https://doi.org/api/handles/' + url[len('https://doi.org/'):] if doi else url
            request = urllib.request.Request(target, headers={'User-Agent': AGENT})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    status = response.status
            except urllib.error.HTTPError as error:
                status = error.code
            except OSError as error:
                status = error
            if not (isinstance(status, int) and 200 <= status < 300):
                failures += 1
                print(f'{anchor}: {status} {url}')
            time.sleep(0.2)
    print(f'{failures} links failed; a site that refuses scripts may still open in a browser')
    return 1 if failures else 0


def queue():
    files = subprocess.run(['git', 'ls-files'], cwd=ROOT, capture_output=True, encoding='utf-8',
                           check=True).stdout.splitlines()
    texts = [(ROOT / f).read_text(encoding='utf-8', errors='replace') for f in files
             if (ROOT / f).is_file() and not f.endswith('bibliography.md')]
    rows = []
    for _, anchor, text in entries():
        if 'Free:' in text:
            continue
        cited = sum(len(re.findall(rf'\\ref {anchor}\b', t)) for t in texts)
        rows.append((cited, anchor, 'not read' if 'Not read.' in text else 'read'))
    for cited, anchor, state in sorted(rows, key=lambda row: (-row[0], row[1])):
        print(f'{cited:4}  {anchor}  ({state})')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--lookup', nargs='*', metavar='ANCHOR', help='look up DOIs and free copies on OpenAlex')
    mode.add_argument('--links', action='store_true', help='check that every link answers')
    mode.add_argument('--queue', action='store_true', help='list the entries with no free copy, most cited first')
    arguments = parser.parse_args()
    if arguments.lookup is not None:
        return lookup(set(arguments.lookup))
    if arguments.links:
        return links()
    if arguments.queue:
        return queue()
    return check()


if __name__ == '__main__':
    sys.exit(main())
