#!/usr/bin/env bash
# Installs the ccache release the builds compile through, for CI's Linux jobs, on x86-64 or arm64,
# in /usr/local/bin. Ubuntu 24.04's package is 4.9; the same release as the Windows jobs'
# (tools/install_ccache.ps1) caches the same way on both. The archive is checked against its SHA-256
# before it is unpacked.
set -euo pipefail

version=4.14.4
case "$(uname -m)" in
  x86_64) machine=x86_64 sha256=dbc51b98cf6813a9c46b410d1859a010043a20e161f762e483079f87af6f34ba ;;
  aarch64) machine=aarch64 sha256=c39dee23d2c9f65d1cfff62d44d93511d7f618978b4b436da806b137fe9799b4 ;;
  *) echo "no ccache release for $(uname -m)" >&2; exit 1 ;;
esac
name="ccache-$version-linux-$machine-glibc"
dir="${RUNNER_TEMP:-/tmp}/ccache"
archive="$dir/$name.tar.xz"

mkdir -p "$dir"
curl -fsSL -o "$archive" "https://github.com/ccache/ccache/releases/download/v$version/$name.tar.xz"
echo "$sha256  $archive" | sha256sum --check --quiet
tar -xJf "$archive" -C "$dir"
sudo install -m 755 "$dir/$name/ccache" /usr/local/bin/ccache
ccache --version | head -n 1
