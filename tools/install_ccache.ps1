# Installs the ccache release the builds compile through, for CI's Windows jobs, and puts it on
# GITHUB_PATH: the same release as the Linux jobs' (tools/install_ccache.sh). The archive is checked
# against its SHA-256 before it is unpacked.
$ErrorActionPreference = 'Stop'

$version = '4.14.4'
$sha256 = 'e3084bd3660319dd27d561edb95e33a926b11ca1617985ea50ed8a2ec24fe80e'
$name = "ccache-$version-windows-x86_64"
$directory = Join-Path ($env:RUNNER_TEMP ?? $env:TEMP) 'ccache'
$archive = Join-Path $directory "$name.zip"

New-Item -ItemType Directory -Force $directory | Out-Null
Invoke-WebRequest "https://github.com/ccache/ccache/releases/download/v$version/$name.zip" -OutFile $archive
if ((Get-FileHash -Algorithm SHA256 $archive).Hash -ne $sha256) {
    throw "$archive does not have the SHA-256 $sha256"
}
Expand-Archive $archive -DestinationPath $directory -Force
& (Join-Path $directory "$name\ccache.exe") --version | Select-Object -First 1
if ($env:GITHUB_PATH) {
    Join-Path $directory $name | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
}
