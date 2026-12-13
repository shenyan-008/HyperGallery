# PURPOSE: Run one formal Scene campaign child while preserving redirected evidence and its exit code.
# WHEN: A unique approved Scene runtime launcher needs a reliable PowerShell 5.1 wait boundary.
# MAINTAIN: Use Start-Process -Wait -PassThru and fail when the child exit code is unavailable.
# DO NOT: Add retries, credentials, Worker startup, database selection, or evidence overwrite logic.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$FilePath,
    [Parameter(Mandatory = $true)]
    [string]$WorkingDirectory,
    [Parameter(Mandatory = $true)]
    [string]$StandardOutputPath,
    [Parameter(Mandatory = $true)]
    [string]$StandardErrorPath,
    [Parameter(Mandatory = $true)]
    [string]$ArgumentsFile
)

$ErrorActionPreference = 'Stop'
foreach ($path in @($FilePath, $WorkingDirectory, $ArgumentsFile)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "required launcher input is unavailable: $path"
    }
}
foreach ($path in @($StandardOutputPath, $StandardErrorPath)) {
    if (Test-Path -LiteralPath $path) {
        throw "launcher evidence already exists: $path"
    }
}
$decodedArguments = (
    Get-Content -LiteralPath $ArgumentsFile -Raw -Encoding UTF8 |
        ConvertFrom-Json
)
if (
    $decodedArguments -isnot [System.Array] -or
    @(
        $decodedArguments.GetEnumerator() |
            Where-Object { $_ -isnot [string] }
    ).Count -ne 0
) {
    throw 'launcher arguments must be a non-empty JSON string array'
}
[string[]]$arguments = $decodedArguments
if ($arguments.Count -lt 1) {
    throw 'launcher arguments must be a non-empty JSON string array'
}

function ConvertTo-WindowsProcessArgument {
    param([Parameter(Mandatory = $true)][AllowEmptyString()][string]$Argument)

    $needsQuotes = (
        $Argument.Length -eq 0 -or
        $Argument.Contains(' ') -or
        $Argument.Contains("`t")
    )
    $builder = [System.Text.StringBuilder]::new()
    if ($needsQuotes) {
        [void]$builder.Append('"')
    }
    $backslashes = 0
    foreach ($character in $Argument.ToCharArray()) {
        if ($character -eq '\') {
            $backslashes += 1
            continue
        }
        if ($character -eq '"') {
            if ($backslashes -gt 0) {
                [void]$builder.Append(('\' * ($backslashes * 2)))
            }
            [void]$builder.Append('\')
            [void]$builder.Append('"')
        } else {
            if ($backslashes -gt 0) {
                [void]$builder.Append(('\' * $backslashes))
            }
            [void]$builder.Append($character)
        }
        $backslashes = 0
    }
    if ($backslashes -gt 0) {
        $count = if ($needsQuotes) { $backslashes * 2 } else { $backslashes }
        [void]$builder.Append(('\' * $count))
    }
    if ($needsQuotes) {
        [void]$builder.Append('"')
    }
    return $builder.ToString()
}

$argumentLine = @(
    $arguments | ForEach-Object { ConvertTo-WindowsProcessArgument $_ }
) -join ' '

$process = Start-Process `
    -FilePath $FilePath `
    -ArgumentList $argumentLine `
    -WorkingDirectory $WorkingDirectory `
    -WindowStyle Hidden `
    -RedirectStandardOutput $StandardOutputPath `
    -RedirectStandardError $StandardErrorPath `
    -Wait `
    -PassThru
if ($null -eq $process.ExitCode) {
    throw 'Scene campaign child exit code is unavailable'
}
exit [int]$process.ExitCode
