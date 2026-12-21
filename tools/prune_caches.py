"""Deletes the compiler caches that no CI run will restore again (#139).

Each CI job saves its ccache directory under a key of its own run, `ccache-<job>-<run id>-<attempt>`, since a
cache's key can't be saved twice, and a run restores the newest cache whose key starts with `ccache-<job>-`, from
its own ref (a pull request's) or else from dev. So on a ref only each job's newest cache is ever restored, and the
caches of a pull request no longer open are never restored at all: the repository's 10 GB of caches would fill with
them, and GitHub would evict the caches still in use. CI's prune-caches job runs

    python3 tools/prune_caches.py --ref <ref> [--closed-pull-requests] [--dry-run]

which keeps each job's newest cache on the ref and deletes the others, and with --closed-pull-requests, as on a
push to dev, also deletes every cache of a pull request that is not open. It calls the GitHub API through `gh`,
whose token needs `actions: write`; --dry-run only prints what it would delete.
"""
import argparse
import json
import os
import re
import subprocess
import sys

# A key as ci.yml saves it: the job, then the run's id and attempt.
KEY = re.compile(r'^(ccache-.+)-\d+-\d+$')


def gh(*arguments):
    return subprocess.run(['gh', *arguments], capture_output=True, text=True, check=True).stdout


def caches(repository, ref=None):
    query = '?per_page=100' + (f'&ref={ref}' if ref else '')
    lines = gh('api', '--paginate', f'repos/{repository}/actions/caches{query}', '--jq', '.actions_caches[] | @json')
    return [json.loads(line) for line in lines.splitlines() if line]


def delete(repository, cache, dry_run):
    print(f'delete {cache["ref"]} {cache["key"]} ({cache["size_in_bytes"] / 2**30:.2f} GiB)')
    if not dry_run:
        gh('api', '-X', 'DELETE', f'repos/{repository}/actions/caches/{cache["id"]}')


def superseded(entries):
    """Returns the caches of entries that a newer cache of the same job replaces."""
    newest = {}
    for cache in entries:
        match = KEY.match(cache['key'])
        if match is None:
            continue
        job = match.group(1)
        if job not in newest or cache['created_at'] > newest[job]['created_at']:
            newest[job] = cache
    return [c for c in entries if KEY.match(c['key']) and c is not newest[KEY.match(c['key']).group(1)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--ref', required=True, help='the ref whose superseded caches to delete, as refs/heads/dev')
    parser.add_argument('--closed-pull-requests', action='store_true',
                        help='also delete the caches of every pull request that is not open')
    parser.add_argument('--repository', default=os.environ.get('GITHUB_REPOSITORY', 'emrys-math/emrys-filter'))
    parser.add_argument('--dry-run', action='store_true', help='print what would be deleted, and delete nothing')
    arguments = parser.parse_args()

    doomed = superseded(caches(arguments.repository, arguments.ref))
    if arguments.closed_pull_requests:
        states = {}
        for cache in caches(arguments.repository):
            match = re.match(r'^refs/pull/(\d+)/', cache['ref'])
            if match is None or not KEY.match(cache['key']):
                continue
            number = match.group(1)
            if number not in states:
                states[number] = gh('api', f'repos/{arguments.repository}/pulls/{number}', '--jq', '.state').strip()
            if states[number] != 'open':
                doomed.append(cache)
    for cache in doomed:
        delete(arguments.repository, cache, arguments.dry_run)
    print(f'{len(doomed)} cache(s) {"to delete" if arguments.dry_run else "deleted"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
