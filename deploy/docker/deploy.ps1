# PURPOSE: Zero-thought interactive wizard & CLI deployer for AISmart Gallery on Windows (Docker Desktop + WSL2).
# Double-click start_docker.bat at repository root for full interactive Chinese menu!
[CmdletBinding()]
param(
    [ValidateSet("menu", "up", "status", "token", "models", "pull-models", "logs", "restart", "down", "toggle-autostart", "export-nas", "check-env")]
    [string]$Action = "up",
    [ValidateSet("", "nas", "worker", "all-in-one")]
    [string]$Mode = "",
    [switch]$ChinaMirror,
    [string]$Proxy = "",
    [string]$Gpus = "",
    [string]$WorkerId = "",
    [string]$NasPort = "",
    [string]$WorkerPort = "",
    [string]$SourceDir = "",
    [string]$DataDir = "",
    [string]$ModelsRoot = "",
    [string]$FromModelsDir = "",
    [string]$Suites = "all",
    [ValidateSet("", "unless-stopped", "no")]
    [string]$RestartPolicy = "",
    [switch]$NoBuild,
    [switch]$BuildOnly,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$ComposeFile = Join-Path $RepoRoot "compose.unified.yaml"
$EnvFile = Join-Path $ScriptDir ".env"
$EnvTemplate = Join-Path $ScriptDir ".env.example"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Read-EnvMap([string]$Path) {
    $map = @{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($line in [System.IO.File]::ReadAllLines($Path, $Utf8NoBom)) {
        if ($line -match '^\s*#' -or $line -notmatch '=') { continue }
        $idx = $line.IndexOf('=')
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim()
        $map[$k] = $v
    }
    return $map
}

function Set-EnvKv([string]$Path, [string]$Key, [string]$Val) {
    $lines = New-Object System.Collections.Generic.List[string]
    if (Test-Path $Path) {
        foreach ($l in [System.IO.File]::ReadAllLines($Path, $Utf8NoBom)) { $lines.Add($l) }
    }
    $found = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i].StartsWith("$Key=")) {
            $lines[$i] = "$Key=$Val"
            $found = $true
        }
    }
    if (-not $found) { $lines.Add("$Key=$Val") }
    [System.IO.File]::WriteAllText($Path, ($lines -join "`n") + "`n", $Utf8NoBom)
}

function Ensure-DockerEngine {
    docker info --format "{{.ServerVersion}}" 1>$null 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Output "[gallery-docker] Docker Desktop 未启动，正在为你自动拉起 Docker Desktop ..."
        docker desktop start
        if ($LASTEXITCODE -ne 0) {
            throw "无法自动启动 Docker Desktop，请确认已安装 Docker Desktop 并开启 WSL2 引擎。"
        }
    }
    docker compose version 1>$null 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "未检测到 docker compose v2。"
    }
}

function Select-FolderDialog([string]$Description, [string]$DefaultPath) {
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        $dlg.Description = $Description
        if ($DefaultPath -and (Test-Path $DefaultPath)) { $dlg.SelectedPath = (Resolve-Path $DefaultPath).Path }
        $res = $dlg.ShowDialog()
        if ($res -eq [System.Windows.Forms.DialogResult]::OK -and $dlg.SelectedPath) {
            return $dlg.SelectedPath
        }
    } catch {}
    return ""
}

function Get-LanIpv4 {
    try {
        $ips = [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
            Where-Object { $_.AddressFamily -eq 'InterNetwork' -and $_.IPAddressToString -notmatch '^(127\.|169\.254\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)' }
        if ($ips) { return $ips[0].IPAddressToString }
    } catch {}
    return "127.0.0.1"
}

function Find-HostPython {
    foreach ($cand in @(
        (Join-Path $RepoRoot ".envs\rtx3050\python.exe"),
        "$env:USERPROFILE\miniconda3\python.exe",
        "python.exe"
    )) {
        try {
            if (Test-Path $cand) { return $cand }
            $cmd = Get-Command $cand -ErrorAction SilentlyContinue
            if ($cmd) { return $cmd.Source }
        } catch {}
    }
    return ""
}

function Invoke-ModelTool([string[]]$ToolArgs) {
    $envMap = Read-EnvMap $EnvFile
    $mRoot = if ($ModelsRoot) { $ModelsRoot } else { $RepoRoot }
    $py = Find-HostPython
    if ($py -and ($ToolArgs -contains "--status")) {
        & $py (Join-Path $RepoRoot "scripts\pull_worker_models.py") --models-root $mRoot @ToolArgs
        return $LASTEXITCODE
    }
    $wImg = if ($envMap["GALLERY_WORKER_IMAGE"]) { $envMap["GALLERY_WORKER_IMAGE"] } else { "aismart-gallery-worker-gpu:latest" }
    docker image inspect $wImg 1>$null 2>$null
    if ($LASTEXITCODE -eq 0) {
        foreach ($sub in @("models\scene", "models\tagging", "models_cache", ".envs\clip-checkpoints", ".envs\tokenizers")) {
            New-Item -ItemType Directory -Force -Path (Join-Path $mRoot $sub) | Out-Null
        }
        $mp = ($mRoot -replace '\\', '/')
        $rp = ($RepoRoot -replace '\\', '/')
        docker run --rm --entrypoint python `
            -v "$rp/scripts/pull_worker_models.py:/app/scripts/pull_worker_models.py:ro" `
            -v "$mp/models/scene:/models_root/models/scene:rw" `
            -v "$mp/models/tagging:/models_root/models/tagging:rw" `
            -v "$mp/models_cache:/models_root/models_cache:rw" `
            -v "$mp/.envs/clip-checkpoints:/models_root/.envs/clip-checkpoints:rw" `
            -v "$mp/.envs/tokenizers:/models_root/.envs/tokenizers:rw" `
            $wImg /app/scripts/pull_worker_models.py --models-root /models_root @ToolArgs
        return $LASTEXITCODE
    }
    if ($py) {
        & $py (Join-Path $RepoRoot "scripts\pull_worker_models.py") --models-root $mRoot @ToolArgs
        return $LASTEXITCODE
    }
    throw "未找到本机 Python 且尚未构建 Worker 镜像，请先执行一次一键部署构建镜像。"
}

function Invoke-Dc([string]$ActiveMode, [string[]]$ExtraArgs) {
    & docker compose -f $ComposeFile --env-file $EnvFile --profile $ActiveMode @ExtraArgs
    if ($LASTEXITCODE -ne 0) { throw "docker compose 执行失败 (exit=$LASTEXITCODE)" }
}

function Wait-HttpOk([string]$Url, [string]$Label, [int]$MaxSec = 90) {
    for ($i = 1; $i -le $MaxSec; $i++) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 $Url
            if ($r.StatusCode -eq 200) {
                Write-Output "[gallery-docker] ✓ $Label 已就绪 ($Url)"
                return $true
            }
        } catch {}
        Start-Sleep -Seconds 1
    }
    Write-Warning "[gallery-docker] $Label 在 ${MaxSec}s 内未响应，请查看日志。"
    return $false
}

function Show-TokenCard {
    $envMap = Read-EnvMap $EnvFile
    $wCtr = if ($envMap["GALLERY_WORKER_CONTAINER_NAME"]) { $envMap["GALLERY_WORKER_CONTAINER_NAME"] } else { "aismart-gallery-worker" }
    $wPort = if ($envMap["GALLERY_WORKER_PORT"]) { $envMap["GALLERY_WORKER_PORT"] } else { "8790" }
    $wId = if ($envMap["GALLERY_WORKER_ID"]) { $envMap["GALLERY_WORKER_ID"] } else { "gpu-worker" }
    $ip = Get-LanIpv4
    $tok = (docker exec $wCtr python /app/scripts/docker_worker_entrypoint.py --print-token | Select-Object -Last 1).Trim()
    Write-Output ""
    Write-Output "=================================================================="
    Write-Output "  GPU 算力节点配对信息（直接复制到群晖网页端 → 计算节点）"
    Write-Output "=================================================================="
    Write-Output "  节点名称 : $wId"
    Write-Output "  节点地址 : http://${ip}:${wPort}"
    Write-Output "  访问密钥 : $tok"
    Write-Output "=================================================================="
}

function Invoke-ToggleAutostart([string]$Forced = "") {
    if (-not (Test-Path $EnvFile)) { Copy-Item $EnvTemplate $EnvFile }
    $envMap = Read-EnvMap $EnvFile
    $cur = if ($envMap["GALLERY_RESTART_POLICY"]) { $envMap["GALLERY_RESTART_POLICY"] } else { "unless-stopped" }
    $next = if ($Forced) { $Forced } elseif ($cur -eq "no") { "unless-stopped" } else { "no" }
    Set-EnvKv $EnvFile "GALLERY_RESTART_POLICY" $next
    foreach ($c in @("aismart-gallery-nas", "aismart-gallery-worker")) {
        docker inspect $c 1>$null 2>$null
        if ($LASTEXITCODE -eq 0) {
            docker update --restart=$next $c | Out-Null
            Write-Output "[gallery-docker] 已实时更新容器 $c 重启策略为: $next"
        }
    }
    if ($next -eq "no") {
        Write-Output "[gallery-docker] ✓ 已切换为【纯手动启动模式 (no)】：重启电脑后不会自动运行。"
    } else {
        Write-Output "[gallery-docker] ✓ 已切换为【随 Docker 自动恢复模式 (unless-stopped)】。"
    }
}

function Invoke-UpFlow {
    if (-not (Test-Path $EnvFile)) {
        Copy-Item $EnvTemplate $EnvFile
        Write-Output "[gallery-docker] 已初始化配置文件 $EnvFile"
    }
    $envMap = Read-EnvMap $EnvFile
    $activeMode = $Mode
    $activeSource = $SourceDir
    $activeRestart = $RestartPolicy
    $useChina = $ChinaMirror.IsPresent

    if (-not $useChina) {
        try {
            $null = Invoke-WebRequest -UseBasicParsing -Method Head -TimeoutSec 3 "https://mirrors.tuna.tsinghua.edu.cn"
            $useChina = $true
        } catch {}
    }

    if (-not $activeMode) {
        if ($NonInteractive) {
            $activeMode = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
        } else {
            $defaultMode = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
            Write-Output ""
            Write-Output "请选择部署模式:"
            Write-Output "  1) all-in-one  单机一体（Web 界面 + 本机多卡 GPU 算力自动配对）"
            Write-Output "  2) worker      纯多卡 GPU/CPU 算力节点（供群晖 NAS 远程调度）"
            Write-Output "  3) nas         极轻量 CPU 控制端（零 PyTorch，照片只读保护）"
            $pick = Read-Host "输入序号 [1/2/3，直接回车默认 $defaultMode]"
            switch ($pick) {
                "1" { $activeMode = "all-in-one" }
                "2" { $activeMode = "worker" }
                "3" { $activeMode = "nas" }
                ""  { $activeMode = $defaultMode }
                default { throw "无效序号: $pick" }
            }

            if (-not $activeSource -and $activeMode -in @("nas", "all-in-one")) {
                $curSrc = if ($envMap["GALLERY_SOURCE_DIR"]) { $envMap["GALLERY_SOURCE_DIR"] } else { "./photos" }
                $ansSrc = Read-Host "照片目录 [直接回车保持 $curSrc，输入 b 弹出文件夹选择窗口，或直接粘贴路径]"
                if ($ansSrc -eq "b" -or $ansSrc -eq "B") {
                    $picked = Select-FolderDialog "请选择照片库所在的文件夹（将以只读保护模式挂载）" $RepoRoot
                    if ($picked) { $activeSource = $picked }
                } elseif ($ansSrc) {
                    $activeSource = $ansSrc
                }
            }

            if (-not $activeRestart) {
                $curRst = if ($envMap["GALLERY_RESTART_POLICY"]) { $envMap["GALLERY_RESTART_POLICY"] } else { "no" }
                $ansRst = Read-Host "启动方式 [回车保持 $curRst | n=纯手动启动 | y=随 Docker 自动恢复]"
                if ($ansRst -match '^[Nn]') { $activeRestart = "no" }
                elseif ($ansRst -match '^[Yy]') { $activeRestart = "unless-stopped" }
                elseif (-not $envMap["GALLERY_RESTART_POLICY"]) { $activeRestart = "no" }
            }
        }
    }

    Set-EnvKv $EnvFile "GALLERY_DEPLOY_MODE" $activeMode
    if ($useChina) {
        Set-EnvKv $EnvFile "APT_MIRROR" "mirrors.tuna.tsinghua.edu.cn"
        Set-EnvKv $EnvFile "PIP_INDEX_URL" "https://pypi.tuna.tsinghua.edu.cn/simple"
    }
    if ($Proxy) {
        Set-EnvKv $EnvFile "HTTP_PROXY" $Proxy
        Set-EnvKv $EnvFile "HTTPS_PROXY" $Proxy
    }
    if ($Gpus) { Set-EnvKv $EnvFile "GALLERY_WORKER_GPUS" $Gpus }
    if ($WorkerId) { Set-EnvKv $EnvFile "GALLERY_WORKER_ID" $WorkerId }
    if ($NasPort) { Set-EnvKv $EnvFile "GALLERY_NAS_PORT" $NasPort }
    if ($WorkerPort) { Set-EnvKv $EnvFile "GALLERY_WORKER_PORT" $WorkerPort }
    if ($activeSource) { Set-EnvKv $EnvFile "GALLERY_SOURCE_DIR" ($activeSource -replace '\\', '/') }
    if ($DataDir) { Set-EnvKv $EnvFile "GALLERY_DATA_DIR" ($DataDir -replace '\\', '/') }
    if ($activeRestart) { Set-EnvKv $EnvFile "GALLERY_RESTART_POLICY" $activeRestart }
    if ($ModelsRoot) {
        $mr = ($ModelsRoot -replace '\\', '/').TrimEnd('/')
        Set-EnvKv $EnvFile "GALLERY_WORKER_DATA_DIR" "$mr/database/worker"
        Set-EnvKv $EnvFile "GALLERY_MODELS_SCENE_DIR" "$mr/models/scene"
        Set-EnvKv $EnvFile "GALLERY_MODELS_TAGGING_DIR" "$mr/models/tagging"
        Set-EnvKv $EnvFile "GALLERY_MODELS_CACHE_DIR" "$mr/models_cache"
        Set-EnvKv $EnvFile "GALLERY_CLIP_CHECKPOINTS_DIR" "$mr/.envs/clip-checkpoints"
        Set-EnvKv $EnvFile "GALLERY_TOKENIZERS_DIR" "$mr/.envs/tokenizers"
    }

    $envMap = Read-EnvMap $EnvFile
    if ($activeMode -in @("nas", "all-in-one")) {
        foreach ($rel in @($envMap["GALLERY_DATA_DIR"], $envMap["GALLERY_SOURCE_DIR"])) {
            if ($rel) {
                $full = if ([System.IO.Path]::IsPathRooted($rel)) { $rel } else { Join-Path $RepoRoot $rel }
                New-Item -ItemType Directory -Force -Path $full | Out-Null
            }
        }
    }
    if ($activeMode -in @("worker", "all-in-one")) {
        foreach ($key in @("GALLERY_WORKER_DATA_DIR", "GALLERY_MODELS_SCENE_DIR", "GALLERY_MODELS_TAGGING_DIR", "GALLERY_MODELS_CACHE_DIR", "GALLERY_CLIP_CHECKPOINTS_DIR", "GALLERY_TOKENIZERS_DIR")) {
            $rel = $envMap[$key]
            if ($rel) {
                $full = if ([System.IO.Path]::IsPathRooted($rel)) { $rel } else { Join-Path $RepoRoot $rel }
                New-Item -ItemType Directory -Force -Path $full | Out-Null
            }
        }
    }

    if (-not $NoBuild) { Invoke-Dc $activeMode @("build") }
    if ($BuildOnly) {
        Write-Output "[gallery-docker] 镜像构建完成 (-BuildOnly)。"
        return
    }

    if ($activeMode -in @("worker", "all-in-one") -and -not $NonInteractive) {
        $mRc = Invoke-ModelTool @("--status")
        if ($mRc -ne 0) {
            $dl = Read-Host "检测到部分 AI 模型尚未就绪，是否现在一键从国内高速镜像下载补齐？[Y/n]"
            if (-not $dl -or $dl -match '^[Yy]') {
                [void](Invoke-ModelTool @("--suites", "all", "--mirror", "auto"))
            }
        }
    }

    Invoke-Dc $activeMode @("up", "-d", "--remove-orphans")

    $wPort = if ($envMap["GALLERY_WORKER_PORT"]) { $envMap["GALLERY_WORKER_PORT"] } else { "8790" }
    $nPort = if ($envMap["GALLERY_NAS_PORT"]) { $envMap["GALLERY_NAS_PORT"] } else { "37424" }
    $wCtr = if ($envMap["GALLERY_WORKER_CONTAINER_NAME"]) { $envMap["GALLERY_WORKER_CONTAINER_NAME"] } else { "aismart-gallery-worker" }
    $wId = if ($envMap["GALLERY_WORKER_ID"]) { $envMap["GALLERY_WORKER_ID"] } else { "gpu-worker" }

    if ($activeMode -in @("worker", "all-in-one")) { Wait-HttpOk "http://127.0.0.1:$wPort/health" "多卡 GPU Worker" 90 | Out-Null }
    if ($activeMode -in @("nas", "all-in-one")) { Wait-HttpOk "http://127.0.0.1:$nPort/health" "Gallery Web 控制端" 90 | Out-Null }

    if ($activeMode -eq "all-in-one") {
        try {
            $token = (docker exec $wCtr python /app/scripts/docker_worker_entrypoint.py --print-token | Select-Object -Last 1).Trim()
            if ($token) {
                $body = @{
                    node_id = $wId
                    endpoint = "http://gallery-worker:8790"
                    access_key = $token
                    priority = 100
                    allow_lan_http = $true
                } | ConvertTo-Json -Compress
                Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$nPort/api/compute/nodes/lan" -Headers @{"X-Requested-With"="XMLHttpRequest"} -ContentType "application/json" -Body $body -TimeoutSec 20 | Out-Null
                Write-Output "[gallery-docker] ✓ 已自动配对本地多卡 GPU Worker: $wId -> http://gallery-worker:8790"
            }
        } catch {}
    }

    Write-Output ""
    Write-Output "=================================================================="
    Write-Output "  AISmart Gallery 启动成功！(模式: $activeMode)"
    Write-Output "=================================================================="
    if ($activeMode -in @("nas", "all-in-one")) {
        Write-Output "  网页访问地址 : http://127.0.0.1:$nPort/"
        if (-not $NonInteractive) { Start-Process "http://127.0.0.1:$nPort/" }
    }
    if ($activeMode -eq "worker") { Show-TokenCard }
    Write-Output "=================================================================="
}

if ($Action -eq "menu") {
    Ensure-DockerEngine
    while ($true) {
        $envMap = Read-EnvMap $EnvFile
        $curMode = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "未配置" }
        $curRst = if ($envMap["GALLERY_RESTART_POLICY"]) { $envMap["GALLERY_RESTART_POLICY"] } else { "no" }
        $rstText = if ($curRst -eq "no") { "纯手动启动 (no)" } else { "随 Docker 自动恢复 ($curRst)" }
        Write-Output ""
        Write-Output "=================================================================="
        Write-Output "       AISmart Gallery · Docker 傻瓜化一键控制台"
        Write-Output "  当前模式: $curMode  |  启动方式: $rstText"
        Write-Output "=================================================================="
        Write-Output "  1) 一键向导部署 / 启动服务（支持弹窗选照片文件夹）"
        Write-Output "  2) 查看运行状态与显卡 / 11 项负载巡检"
        Write-Output "  3) AI 模型权重体检 / 一键国内镜像断点续传下载 (8.9 GB)"
        Write-Output "  4) 查看 Worker 配对地址与密钥（复制给群晖 NAS）"
        Write-Output "  5) 查看实时运行日志 (Ctrl+C 返回)"
        Write-Output "  6) 重启服务"
        Write-Output "  7) 停止服务（保留全部数据库与模型）"
        Write-Output "  8) 切换「纯手动启动」↔「随 Docker 自动恢复」"
        Write-Output "  9) 一键生成群晖 NAS 傻瓜覆盖离线包 (dist/)"
        Write-Output "  0) 退出"
        Write-Output "=================================================================="
        $c = Read-Host "请输入数字 [0-9]"
        switch ($c) {
            "1" { $Mode = ""; $RestartPolicy = ""; Invoke-UpFlow }
            "2" {
                $m = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
                Invoke-Dc $m @("ps")
                $wCtr = if ($envMap["GALLERY_WORKER_CONTAINER_NAME"]) { $envMap["GALLERY_WORKER_CONTAINER_NAME"] } else { "aismart-gallery-worker" }
                $running = (docker ps --filter "name=$wCtr" --format "{{.Names}}")
                if ($running) { docker exec $wCtr python /app/scripts/docker_worker_entrypoint.py --check }
            }
            "3" {
                [void](Invoke-ModelTool @("--status"))
                $ans = Read-Host "是否现在一键下载/补齐缺失模型？[y=国内高速镜像自动下载 / d=从本地目录秒拷 / 回车返回]"
                if ($ans -match '^[Yy]') {
                    [void](Invoke-ModelTool @("--suites", "all", "--mirror", "auto"))
                } elseif ($ans -match '^[Dd]') {
                    $picked = Select-FolderDialog "请选择已有模型所在的 Gallery 根目录" $RepoRoot
                    if ($picked) { [void](Invoke-ModelTool @("--suites", "all", "--from-dir", $picked)) }
                }
            }
            "4" { Show-TokenCard }
            "5" {
                $m = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
                try { Invoke-Dc $m @("logs", "-f", "--tail=100") } catch {}
            }
            "6" {
                $m = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
                Invoke-Dc $m @("restart")
            }
            "7" {
                $m = if ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
                Invoke-Dc $m @("down")
                Write-Output "[gallery-docker] ✓ 服务已停止（数据与模型完整保留）。"
            }
            "8" { Invoke-ToggleAutostart }
            "9" { & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ScriptDir "export_nas_bundle.ps1") -ChinaMirror }
            "0" { exit 0 }
            default { Write-Warning "请输入 0 到 9 之间的数字。" }
        }
    }
}

Ensure-DockerEngine

switch ($Action) {
    "check-env" {
        docker --version
        docker compose version
    }
    "up" { Invoke-UpFlow }
    "models" { exit (Invoke-ModelTool @("--status")) }
    "pull-models" {
        $tArgs = @("--suites", $Suites, "--mirror", $(if ($ChinaMirror) { "china" } else { "auto" }))
        if ($Proxy) { $tArgs += @("--proxy", $Proxy) }
        if ($FromModelsDir) { $tArgs += @("--from-dir", $FromModelsDir) }
        exit (Invoke-ModelTool $tArgs)
    }
    "status" {
        $envMap = Read-EnvMap $EnvFile
        $m = if ($Mode) { $Mode } elseif ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
        Invoke-Dc $m @("ps")
        if ($m -in @("worker", "all-in-one")) {
            $wCtr = if ($envMap["GALLERY_WORKER_CONTAINER_NAME"]) { $envMap["GALLERY_WORKER_CONTAINER_NAME"] } else { "aismart-gallery-worker" }
            docker exec $wCtr python /app/scripts/docker_worker_entrypoint.py --check
        }
    }
    "token" {
        $envMap = Read-EnvMap $EnvFile
        $wCtr = if ($envMap["GALLERY_WORKER_CONTAINER_NAME"]) { $envMap["GALLERY_WORKER_CONTAINER_NAME"] } else { "aismart-gallery-worker" }
        docker exec $wCtr python /app/scripts/docker_worker_entrypoint.py --print-token
    }
    "toggle-autostart" { Invoke-ToggleAutostart $RestartPolicy }
    "export-nas" { & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ScriptDir "export_nas_bundle.ps1") -ChinaMirror:$ChinaMirror }
    "logs" {
        $envMap = Read-EnvMap $EnvFile
        $m = if ($Mode) { $Mode } elseif ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
        Invoke-Dc $m @("logs", "-f", "--tail=120")
    }
    "restart" {
        $envMap = Read-EnvMap $EnvFile
        $m = if ($Mode) { $Mode } elseif ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
        Invoke-Dc $m @("restart")
    }
    "down" {
        $envMap = Read-EnvMap $EnvFile
        $m = if ($Mode) { $Mode } elseif ($envMap["GALLERY_DEPLOY_MODE"]) { $envMap["GALLERY_DEPLOY_MODE"] } else { "all-in-one" }
        Invoke-Dc $m @("down")
    }
}
