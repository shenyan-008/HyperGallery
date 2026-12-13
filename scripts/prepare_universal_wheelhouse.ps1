# PURPOSE: Stage verified universal Worker Linux wheels inside the repository Docker context.
# WHEN: An operator prepares the universal NVIDIA Worker build context.
# MAINTAIN: Resume partial downloads and publish only exact size and SHA256 matches.
# DO NOT: Set proxy variables, print credentials, overwrite invalid finals, or invoke Docker.
[CmdletBinding()]
param(
    [string]$OutputDirectory = '',
    [string]$CurlExecutable = 'curl.exe'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $repositoryRoot 'wheelhouse\universal'
}
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$manifestPath = Join-Path $repositoryRoot 'requirements\universal-wheelhouse.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw 'The universal wheelhouse manifest is missing.'
}

function Test-VerifiedArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][Int64]$ExpectedSize,
        [Parameter(Mandatory = $true)][string]$ExpectedSha256
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    if ((Get-Item -LiteralPath $Path).Length -ne $ExpectedSize) {
        return $false
    }
    return ((Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash -ieq $ExpectedSha256)
}

$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
if (-not $manifest.PURPOSE -or -not $manifest.artifacts) {
    throw 'The universal wheelhouse manifest is invalid.'
}
$curlCommand = (
    Get-Command $CurlExecutable -CommandType Application -ErrorAction Stop |
        Select-Object -First 1
).Source
[System.IO.Directory]::CreateDirectory($OutputDirectory) | Out-Null
$lockPath = Join-Path $OutputDirectory '.wheelhouse.lock'
$lockHandle = $null

try {
    try {
        $lockHandle = [System.IO.File]::Open(
            $lockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    } catch [System.IO.IOException] {
        throw 'Wheelhouse preparation is already in progress.'
    }

    foreach ($artifact in @($manifest.artifacts)) {
        $filename = [string]$artifact.filename
        $expectedSha256 = ([string]$artifact.sha256).ToLowerInvariant()
        $expectedSize = [Int64]$artifact.size
        if (
            -not $filename -or
            [System.IO.Path]::GetFileName($filename) -ne $filename -or
            $expectedSha256 -notmatch '^[0-9a-f]{64}$' -or
            $expectedSize -le 0 -or
            -not $artifact.url
        ) {
            throw 'The universal wheelhouse manifest contains an invalid artifact.'
        }

        $finalPath = Join-Path $OutputDirectory $filename
        if (Test-Path -LiteralPath $finalPath -PathType Leaf) {
            if (-not (
                Test-VerifiedArtifact -Path $finalPath -ExpectedSize $expectedSize `
                    -ExpectedSha256 $expectedSha256
            )) {
                throw "Refusing to overwrite invalid wheelhouse artifact: $filename"
            }
            continue
        }

        $partialPath = "$finalPath.partial"
        $completed = $false
        for ($attempt = 1; $attempt -le 5; $attempt++) {
            $previousErrorActionPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                $curlOutput = & $curlCommand --fail --location --continue-at - `
                    --connect-timeout 30 --max-time 900 --output $partialPath `
                    ([string]$artifact.url) 2>&1
                $curlExitCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $previousErrorActionPreference
            }
            foreach ($line in @($curlOutput)) {
                Write-Verbose ([string]$line)
            }
            if ($curlExitCode -eq 0) {
                $completed = $true
                break
            }
        }
        if (-not $completed) {
            throw "Unable to download wheelhouse artifact after five attempts: $filename"
        }
        if (-not (
            Test-VerifiedArtifact -Path $partialPath -ExpectedSize $expectedSize `
                -ExpectedSha256 $expectedSha256
        )) {
            throw "Wheelhouse artifact failed size or SHA256 verification: $filename"
        }
        Move-Item -LiteralPath $partialPath -Destination $finalPath
    }
} finally {
    if ($null -ne $lockHandle) {
        $lockHandle.Dispose()
    }
}

Write-Output $OutputDirectory
