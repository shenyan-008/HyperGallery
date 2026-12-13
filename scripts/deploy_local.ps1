# PURPOSE: Deploy one immutable Gallery App and one isolated Worker per Docker-visible GPU.
# WHEN: Run once from a Windows checkout for beginner-friendly local Docker deployment.
# MAINTAIN: Require exact image digests and use distinct projects, ports, and GPU bindings.
# DO NOT: Overwrite .env, replace an existing token, print secrets, or start Gallery data processing.
[CmdletBinding()]
param(
    [ValidatePattern('^https?://[^\s]+$')]
    [string]$Proxy = '',
    [string]$ModelDir = '',
    [Parameter(Mandatory = $true)]
    [string]$AppImageId,
    [string]$WorkerImageId = '',
    [string]$CertificatePath = '',
    [string]$KeyPath = '',
    [string]$CaPath = '',
    [string]$Release = '',
    [string]$ModelVersion = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location $repositoryRoot

$imagePattern = '^[^\s@]+@sha256:[0-9a-f]{64}$'
if ($AppImageId -notmatch $imagePattern) {
    throw 'AppImageId must be an exact image digest such as repository@sha256:<64 hex>.'
}
$env:GALLERY_APP_IMAGE_ID = $AppImageId

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker is not installed. Install and start Docker Desktop, then run this script again.'
}
& docker info *> $null
if ($LASTEXITCODE -ne 0) {
    throw 'Docker is installed but its engine is not running.'
}

if ($Proxy) {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
    $env:http_proxy = $Proxy
    $env:https_proxy = $Proxy
}

$tokenPath = Join-Path $repositoryRoot 'secrets\worker_token.txt'
if (Test-Path -LiteralPath $tokenPath) {
    if ((Get-Item -LiteralPath $tokenPath).Length -eq 0) {
        throw 'The existing Worker token file is empty; refusing to overwrite it.'
    }
} else {
    $tokenDirectory = Split-Path -Parent $tokenPath
    [System.IO.Directory]::CreateDirectory($tokenDirectory) | Out-Null
    $random = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $bytes = New-Object byte[] 32
        $random.GetBytes($bytes)
    } finally {
        $random.Dispose()
    }
    $token = ($bytes | ForEach-Object { $_.ToString('x2') }) -join ''
    [System.IO.File]::WriteAllText($tokenPath, $token + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    & icacls.exe $tokenPath /inheritance:r /grant:r "$($identity):F" *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'Worker token was created, but Windows ACL hardening failed.'
    }
}

$gpuIds = @()
$modelRoot = ''
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuIds = @(& nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>$null) |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ -match '^\d+$' }
}

$useGpu = $false
if ($gpuIds.Count -gt 0) {
    if (-not $ModelDir) {
        throw 'NVIDIA GPUs were detected. Pass -ModelDir with an authorized universal model root.'
    }
    $modelRoot = [System.IO.Path]::GetFullPath($ModelDir)
    & python scripts/verify_universal_model_layout.py --model-root $modelRoot
    if ($LASTEXITCODE -ne 0) {
        throw 'The authorized universal model root is incomplete; see the missing-file list above.'
    }
    & docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi -L *> $null
    if ($LASTEXITCODE -eq 0) {
        $useGpu = $true
    } else {
        throw 'NVIDIA GPUs were detected, but Docker cannot access them. Start Docker Desktop with WSL2 GPU support and run this script again.'
    }
}

if ($useGpu) {
    if ($WorkerImageId -notmatch $imagePattern) {
        throw 'WorkerImageId must be an exact image digest when NVIDIA GPUs are available.'
    }
    if (-not $CertificatePath -or -not (Test-Path -LiteralPath $CertificatePath)) {
        throw 'CertificatePath must point to an existing Worker TLS certificate file when NVIDIA GPUs are available.'
    }
    if (-not $KeyPath -or -not (Test-Path -LiteralPath $KeyPath)) {
        throw 'KeyPath must point to an existing Worker TLS private key file when NVIDIA GPUs are available.'
    }
    if (-not $CaPath -or -not (Test-Path -LiteralPath $CaPath)) {
        throw 'CaPath must point to an existing Controller CA file when NVIDIA GPUs are available.'
    }
    $resolvedCertPath = [System.IO.Path]::GetFullPath($CertificatePath)
    $resolvedKeyPath = [System.IO.Path]::GetFullPath($KeyPath)
    $resolvedCaPath = [System.IO.Path]::GetFullPath($CaPath)
    $workerRelease = if ($Release) { $Release } else { $AppImageId }
    $workerModelVersion = if ($ModelVersion) { $ModelVersion } else { 'local-verified' }
    $env:GALLERY_MODEL_DIR = $modelRoot
    $env:GALLERY_GPU_WORKER_IMAGE_ID = $WorkerImageId
}

if ($useGpu) {
    $workerUrls = @()
    foreach ($gpuId in $gpuIds) {
        $projectName = "gallery-worker-$gpuId"
        $port = 8787 + [int]$gpuId
        & python scripts/run_gpu_worker_compose.py `
            --token-path $tokenPath `
            --certificate-path $resolvedCertPath `
            --key-path $resolvedKeyPath `
            --ca-path $resolvedCaPath `
            --release $workerRelease `
            --model-version $workerModelVersion `
            --model-dir $env:GALLERY_MODEL_DIR `
            --compose-file (Join-Path $repositoryRoot 'compose.worker.yaml') `
            --worker-image-id $WorkerImageId `
            --project-name $projectName `
            --gpu-id $gpuId `
            --port $port
        if ($LASTEXITCODE -ne 0) {
            throw "GPU Worker project $projectName failed to start."
        }
        $workerUrls += "https://host.docker.internal:$port"
        $env:GALLERY_WORKER_GPU_ID = [string]$gpuId
        $env:GALLERY_WORKER_BIND = "0.0.0.0:$port"
    }
    $env:GALLERY_GPU_WORKER_URLS = $workerUrls -join ','
    $env:GALLERY_GPU_PROCESS_TRANSPORT = 'worker-api'
    $env:GALLERY_FACE_PROCESS_TRANSPORT = 'worker-api'
}

& docker compose -f compose.yaml up -d app
if ($LASTEXITCODE -ne 0) {
    throw 'Gallery Docker deployment failed.'
}

# CPU mode waits only for the App; GPU mode additionally checks every isolated Worker port.
if ($useGpu) {
    foreach ($gpuId in $gpuIds) {
        $port = 8787 + [int]$gpuId
        $ready = $false
        for ($attempt = 1; $attempt -le 30; $attempt++) {
            try {
                $result = Invoke-RestMethod -Uri "http://127.0.0.1:$port/ready" -TimeoutSec 3
                if ($result.status -eq 'ready') {
                    $ready = $true
                    break
                }
            } catch {
                Start-Sleep -Seconds 2
            }
        }
        if (-not $ready) {
            throw "Worker did not become ready at http://127.0.0.1:$port/ready."
        }
    }
}

$appReady = $false
for ($attempt = 1; $attempt -le 30; $attempt++) {
    try {
        $health = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:37423/health' -TimeoutSec 5
        if ($health.StatusCode -eq 200) {
            $appReady = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $appReady) {
    throw 'Gallery App did not become healthy at http://127.0.0.1:37423/health.'
}
Write-Host (if ($useGpu) { 'Gallery is ready with one isolated Worker per NVIDIA GPU.' } else { 'Gallery App is ready in CPU mode.' })
Write-Host 'Open http://127.0.0.1:37423/'
